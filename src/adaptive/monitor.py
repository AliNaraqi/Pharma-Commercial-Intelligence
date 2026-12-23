"""Adaptive analytics: detect new CMS releases, measure drift, trigger retraining.

CMS republishes this dataset once a year, which makes the platform's models
quietly perishable: a model trained on 2020-2023 is not automatically valid for
2025 prescribing. This module makes that explicit by answering four questions
on every run:

1. Has CMS published a year we have not ingested?
2. Have the input distributions shifted since the model was trained?
3. Have prescribing patterns themselves changed - which drugs and specialties
   moved, and by how much?
4. Given 1-3, is retraining indicated?

Drift is measured with the Population Stability Index (PSI), the standard
measure in regulated analytics. Decile bins are fixed from the BASELINE year;
scoring the current year against bins derived from itself would hide the very
shift being looked for.

    PSI < 0.10   stable
    0.10 - 0.25  moderate shift, worth watching
    > 0.25       material shift, retraining indicated
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src import config as cfg
from src.data_acquisition import cms


# ------------------------------------------------------------------ PSI ----
def population_stability_index(
    expected: np.ndarray, actual: np.ndarray, bins: int = 10, epsilon: float = 1e-6
) -> tuple[float, pd.DataFrame]:
    """PSI between a baseline and a current distribution.

    Bin edges come from the EXPECTED (baseline) distribution's quantiles, so a
    shift in the actual distribution shows up as mass moving between fixed
    bins. Empty bins are floored at `epsilon` to keep the log finite.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if expected.size == 0 or actual.size == 0:
        return float("nan"), pd.DataFrame()

    edges = np.unique(np.nanquantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:                      # near-constant feature
        return 0.0, pd.DataFrame()
    edges[0], edges[-1] = -np.inf, np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.maximum(exp_counts / exp_counts.sum(), epsilon)
    act_pct = np.maximum(act_counts / act_counts.sum(), epsilon)

    contributions = (act_pct - exp_pct) * np.log(act_pct / exp_pct)
    detail = pd.DataFrame({
        "bin_low": edges[:-1], "bin_high": edges[1:],
        "expected_pct": exp_pct, "actual_pct": act_pct,
        "contribution": contributions,
    })
    return float(np.sum(contributions)), detail


def classify_psi(psi: float) -> str:
    if psi is None or not np.isfinite(psi):
        return "unknown"
    if psi >= cfg.DRIFT_PSI_ALERT:
        return "material"
    if psi >= cfg.DRIFT_PSI_WARN:
        return "moderate"
    return "stable"


# ------------------------------------------------------------- releases ----
@dataclass
class ReleaseStatus:
    ingested_years: list[int]
    published_years: list[int]
    new_years: list[int]
    latest_ingested: int | None
    latest_published: int | None

    @property
    def is_stale(self) -> bool:
        return bool(self.new_years)


def check_for_new_releases(offline: bool = False) -> ReleaseStatus:
    """Compare the CMS catalog against what has been ingested."""
    ingested = cms.ingested_years()
    try:
        published = sorted(cms.discover_years()) if not offline else ingested
    except Exception:
        # Monitoring must never be the reason a pipeline run fails.
        published = ingested
    new = [y for y in published if y > (max(ingested) if ingested else -1)]
    return ReleaseStatus(
        ingested_years=ingested, published_years=published, new_years=new,
        latest_ingested=max(ingested) if ingested else None,
        latest_published=max(published) if published else None,
    )


# ---------------------------------------------------------------- drift ----
DRIFT_FEATURES = [
    "total_claims", "total_drug_cost", "cost_per_claim",
    "generic_share", "distinct_drugs", "days_per_claim",
]


def feature_drift(con, baseline_year: int, current_year: int,
                  sample: int = 200_000) -> pd.DataFrame:
    """PSI per prescriber-level feature between two years.

    Sampled for tractability: PSI is a distributional statistic, and 200k
    prescribers estimate these deciles far more precisely than the decision
    thresholds require.
    """
    rows = []
    for feature in DRIFT_FEATURES:
        base = con.execute(f"""
            SELECT {feature} FROM fact_provider_year
            WHERE year = ? AND {feature} IS NOT NULL
            USING SAMPLE {int(sample)} ROWS
        """, [baseline_year]).df()[feature].to_numpy()
        curr = con.execute(f"""
            SELECT {feature} FROM fact_provider_year
            WHERE year = ? AND {feature} IS NOT NULL
            USING SAMPLE {int(sample)} ROWS
        """, [current_year]).df()[feature].to_numpy()

        psi, _ = population_stability_index(base, curr)
        rows.append({
            "feature": feature, "baseline_year": baseline_year,
            "current_year": current_year, "psi": psi,
            "status": classify_psi(psi),
            "baseline_median": float(np.nanmedian(base)) if base.size else np.nan,
            "current_median": float(np.nanmedian(curr)) if curr.size else np.nan,
        })

    out = pd.DataFrame(rows)
    out["median_change"] = (
        out["current_median"] / out["baseline_median"].replace(0, np.nan) - 1.0)
    return out.sort_values("psi", ascending=False)


# ------------------------------------------------- prescribing pattern -----
def prescribing_shifts(con, top_n: int = 15) -> dict[str, pd.DataFrame]:
    """What actually changed between the two most recent years.

    Movers are filtered to drugs with a meaningful base so that a drug going
    from 12 claims to 60 does not top the list at +400%.
    """
    years = con.execute(
        "SELECT DISTINCT year FROM vw_drug_year ORDER BY year DESC LIMIT 2"
    ).df()["year"].tolist()
    if len(years) < 2:
        return {}
    current, prior = int(years[0]), int(years[1])

    # Both sides MUST be grouped at the same grain. A brand maps to several
    # generic formulations, so grouping the current year by (brand, generic)
    # while grouping the prior year by brand alone compares one variant's
    # claims against the brand's entire prior total - which reported Mesalamine
    # as -100% in a year it actually grew 273k -> 308k. Group by brand on both
    # sides and carry the modal generic name only as a label.
    movers = con.execute("""
        WITH c AS (SELECT brand_name,
                          MODE(generic_name)   AS generic_name,
                          SUM(total_claims)    AS claims,
                          SUM(total_drug_cost) AS cost
                   FROM vw_drug_year WHERE year = ? GROUP BY brand_name),
             p AS (SELECT brand_name,
                          SUM(total_claims)    AS prior_claims,
                          SUM(total_drug_cost) AS prior_cost
                   FROM vw_drug_year WHERE year = ? GROUP BY brand_name)
        SELECT c.brand_name, c.generic_name,
               c.claims, p.prior_claims,
               c.claims - p.prior_claims                       AS claim_delta,
               (c.claims - p.prior_claims) / p.prior_claims    AS claim_growth,
               c.cost, p.prior_cost,
               c.cost - p.prior_cost                           AS cost_delta
        FROM c JOIN p USING (brand_name)
        WHERE p.prior_claims >= 50000
    """, [current, prior]).df()

    specialty = con.execute("""
        WITH c AS (SELECT specialty, SUM(total_claims) AS claims,
                          SUM(total_drug_cost) AS cost,
                          AVG(generic_share) AS generic_share
                   FROM vw_specialty_year WHERE year = ? GROUP BY 1),
             p AS (SELECT specialty, SUM(total_claims) AS prior_claims,
                          AVG(generic_share) AS prior_generic_share
                   FROM vw_specialty_year WHERE year = ? GROUP BY 1)
        SELECT c.specialty, c.claims, p.prior_claims,
               (c.claims - p.prior_claims) / NULLIF(p.prior_claims, 0) AS claim_growth,
               c.generic_share, p.prior_generic_share,
               c.generic_share - p.prior_generic_share AS generic_share_delta
        FROM c JOIN p USING (specialty)
        WHERE p.prior_claims >= 100000
        ORDER BY c.claims DESC
    """, [current, prior]).df()

    return {
        "years": pd.DataFrame([{"current_year": current, "prior_year": prior}]),
        "fastest_growing": movers.nlargest(top_n, "claim_growth"),
        "fastest_declining": movers.nsmallest(top_n, "claim_growth"),
        "largest_claim_gains": movers.nlargest(top_n, "claim_delta"),
        "largest_cost_gains": movers.nlargest(top_n, "cost_delta"),
        "specialty_shifts": specialty,
    }


# -------------------------------------------------------- model health -----
def model_health(con) -> dict[str, float | str]:
    """Is the stored forecast still performing as it did at training time?"""
    try:
        metrics = con.execute("SELECT * FROM forecast_metrics").df().set_index("model")
    except Exception:
        return {"status": "no_model", "detail": "No forecast has been trained yet."}

    xgb_wape = float(metrics.loc["xgboost", "wape"])
    baselines = metrics.drop(index="xgboost", errors="ignore")["wape"]
    best_base = float(baselines.min()) if len(baselines) else float("nan")
    best_name = str(baselines.idxmin()) if len(baselines) else "n/a"

    margin = (best_base - xgb_wape) / best_base if best_base else float("nan")
    if not np.isfinite(margin):
        status = "unknown"
    elif margin <= 0:
        status = "underperforming"      # the model is no better than naive
    elif margin < 0.02:
        status = "marginal"
    else:
        status = "healthy"

    return {
        "status": status, "wape": xgb_wape, "best_baseline": best_name,
        "best_baseline_wape": best_base, "margin_vs_baseline": margin,
    }


# ------------------------------------------------------- retrain policy ----
@dataclass
class RetrainDecision:
    should_retrain: bool
    reasons: list[str] = field(default_factory=list)
    signals: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def decide_retrain(release: ReleaseStatus, drift: pd.DataFrame,
                   health: dict) -> RetrainDecision:
    """Combine release, drift, and performance signals into one decision.

    Deliberately conservative about what counts: a new CMS year is the only
    unconditional trigger, because retraining on unchanged data cannot improve
    anything and merely churns the model registry.
    """
    reasons: list[str] = []

    if release.is_stale:
        reasons.append(
            f"CMS has published {release.new_years} which are not yet ingested."
        )

    if not drift.empty:
        material = drift[drift["status"] == "material"]
        if not material.empty:
            worst = material.iloc[0]
            reasons.append(
                f"Material input drift: {len(material)} feature(s) exceed PSI "
                f"{cfg.DRIFT_PSI_ALERT:.2f}, worst is {worst['feature']} "
                f"(PSI {worst['psi']:.3f})."
            )

    if health.get("status") == "underperforming":
        reasons.append(
            f"Model no longer beats its best baseline "
            f"({health.get('best_baseline')}): WAPE {health.get('wape', float('nan')):.4f} "
            f"vs {health.get('best_baseline_wape', float('nan')):.4f}."
        )

    signals = {
        "new_years": release.new_years,
        "material_drift_features": (
            drift[drift["status"] == "material"]["feature"].tolist()
            if not drift.empty else []
        ),
        "moderate_drift_features": (
            drift[drift["status"] == "moderate"]["feature"].tolist()
            if not drift.empty else []
        ),
        "model_status": health.get("status"),
    }
    return RetrainDecision(should_retrain=bool(reasons), reasons=reasons,
                           signals=signals)


# ------------------------------------------------------------ orchestrator -
def run_monitoring(con, offline: bool = False) -> dict:
    """Full adaptive sweep; results are persisted for the dashboard/assistant."""
    release = check_for_new_releases(offline=offline)
    years = cms.ingested_years()

    drift = pd.DataFrame()
    if len(years) >= 2:
        drift = feature_drift(con, baseline_year=years[0], current_year=years[-1])

    health = model_health(con)
    shifts = prescribing_shifts(con)
    decision = decide_retrain(release, drift, health)

    if not drift.empty:
        con.register("_drift", drift)
        con.execute("CREATE OR REPLACE TABLE drift_metrics AS SELECT * FROM _drift")
        con.unregister("_drift")
        drift.to_csv(cfg.ARTIFACT_DIR / "drift_metrics.csv", index=False)

    for name, df in shifts.items():
        if isinstance(df, pd.DataFrame) and not df.empty:
            con.register(f"_sh_{name}", df)
            con.execute(
                f"CREATE OR REPLACE TABLE shift_{name} AS SELECT * FROM _sh_{name}")
            con.unregister(f"_sh_{name}")

    summary = {
        "release": asdict(release),
        "drift": drift.to_dict("records") if not drift.empty else [],
        "model_health": health,
        "decision": decision.to_dict(),
    }
    (cfg.ARTIFACT_DIR / "adaptive_report.json").write_text(
        json.dumps(summary, indent=2, default=str))
    return summary
