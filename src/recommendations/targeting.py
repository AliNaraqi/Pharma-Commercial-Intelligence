"""Prescriber targeting: peer-benchmark opportunity sizing on real CMS claims.

What this is - and deliberately is not
--------------------------------------
The earlier synthetic version of this platform ranked actions by a predicted
P(response) learned from campaign engagement logs. CMS Part D contains no
campaign, engagement, opt-in, or outreach data of any kind, so no such
probability can be estimated here. Inventing one would mean fabricating the
single number the ranking most depends on.

So this module answers a narrower question that the data genuinely supports:

    Which prescribers write materially less of a drug than statistically
    comparable peers, and how much volume does that gap represent?

That is OPPORTUNITY SIZING, not response prediction. The output ranks
whitespace, not likelihood of conversion.

Method
------
Each prescriber is placed in a cohort of peers: same specialty, same total-volume
decile. Within a cohort we observe how many peers prescribe the target drug
(adoption rate) and how much the adopters write (typical volume). A prescriber's
benchmark is adoption_rate x typical_adopter_volume, and their headroom is the
shortfall against it.

Eligibility gates are real data constraints, not invented compliance rules:
cohorts too small to benchmark against, prescribers too small to be worth
engaging, and rows where CMS suppression makes the comparison unreliable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config as cfg

MIN_COHORT_PEERS = 30         # below this, a cohort benchmark is noise
MIN_PROVIDER_CLAIMS = 200     # total annual claims to be worth targeting
MIN_ADOPTION_RATE = 0.02      # cohorts where almost nobody writes it tell us nothing
VOLUME_DECILES = 10


@dataclass
class TargetingResult:
    targets: pd.DataFrame
    cohorts: pd.DataFrame
    eligibility: pd.DataFrame
    drug: str
    year: int
    total_opportunity_claims: float
    total_opportunity_cost: float


def available_drugs(con, limit: int = 200) -> list[str]:
    """Drugs with enough prescriber-level detail to benchmark."""
    return con.execute("""
        SELECT brand_name FROM fact_provider_drug
        GROUP BY 1 HAVING COUNT(DISTINCT npi) >= 500
        ORDER BY SUM(total_claims) DESC LIMIT ?
    """, [limit]).df()["brand_name"].tolist()


def _detail_year(con) -> int:
    return int(con.execute(
        "SELECT MAX(year) FROM fact_provider_drug").fetchone()[0])


def build_cohorts(con, drug: str, year: int) -> pd.DataFrame:
    """Specialty x volume-decile cohorts, with observed adoption of the drug.

    The decile is computed over every prescriber in the specialty, so cohort
    membership does not depend on whether a prescriber writes the drug - which
    is exactly what makes non-adopters comparable to adopters.
    """
    return con.execute("""
        WITH base AS (
            SELECT npi, specialty, state, region, total_claims, total_drug_cost
            FROM fact_provider_year
            WHERE year = ? AND specialty IS NOT NULL AND total_claims >= ?
        ),
        deciled AS (
            SELECT *, NTILE(?) OVER (
                       PARTITION BY specialty ORDER BY total_claims
                   ) AS volume_decile
            FROM base
        ),
        drug_rx AS (
            SELECT npi, SUM(total_claims) AS drug_claims,
                   SUM(total_drug_cost)   AS drug_cost
            FROM fact_provider_drug
            WHERE year = ? AND brand_name = ?
            GROUP BY npi
        ),
        joined AS (
            SELECT d.*, COALESCE(r.drug_claims, 0) AS drug_claims,
                   COALESCE(r.drug_cost, 0)        AS drug_cost,
                   (r.drug_claims IS NOT NULL)     AS is_adopter
            FROM deciled d LEFT JOIN drug_rx r USING (npi)
        )
        SELECT specialty, volume_decile,
               COUNT(*)                                        AS cohort_size,
               SUM(CASE WHEN is_adopter THEN 1 ELSE 0 END)     AS adopters,
               SUM(CASE WHEN is_adopter THEN 1 ELSE 0 END)::DOUBLE
                   / COUNT(*)                                  AS adoption_rate,
               MEDIAN(CASE WHEN is_adopter THEN drug_claims END) AS median_adopter_claims,
               AVG(CASE WHEN is_adopter THEN drug_claims END)    AS mean_adopter_claims,
               MEDIAN(CASE WHEN is_adopter THEN drug_cost / NULLIF(drug_claims, 0) END)
                                                                 AS median_cost_per_claim,
               AVG(total_claims)                                 AS cohort_mean_total_claims
        FROM joined
        GROUP BY specialty, volume_decile
        ORDER BY specialty, volume_decile
    """, [year, MIN_PROVIDER_CLAIMS, VOLUME_DECILES, year, drug]).df()


def apply_eligibility(cohorts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter to cohorts that can support a benchmark; log why the rest were cut."""
    checks = {
        "cohort_large_enough": cohorts["cohort_size"] >= MIN_COHORT_PEERS,
        "adoption_observed": cohorts["adoption_rate"] >= MIN_ADOPTION_RATE,
        "benchmark_defined": cohorts["median_adopter_claims"].notna(),
    }
    for name, passed in checks.items():
        cohorts[f"check_{name}"] = passed
    eligible_mask = np.logical_and.reduce([c.to_numpy() for c in checks.values()])

    ledger = pd.DataFrame([
        {"rule": name, "cohorts_checked": len(cohorts),
         "rejected": int((~passed).sum()),
         "rejection_rate": float((~passed).mean())}
        for name, passed in checks.items()
    ])
    ledger.loc[len(ledger)] = {
        "rule": "ALL_RULES", "cohorts_checked": len(cohorts),
        "rejected": int((~eligible_mask).sum()),
        "rejection_rate": float((~eligible_mask).mean()),
    }
    return cohorts[eligible_mask].copy(), ledger


def score_targets(con, drug: str, year: int, cohorts: pd.DataFrame,
                  top_n: int = 5000) -> pd.DataFrame:
    """Rank prescribers by benchmarked whitespace for the target drug."""
    providers = con.execute("""
        WITH base AS (
            SELECT npi, specialty, state, region, total_claims, total_drug_cost,
                   generic_share
            FROM fact_provider_year
            WHERE year = ? AND specialty IS NOT NULL AND total_claims >= ?
        ),
        deciled AS (
            SELECT *, NTILE(?) OVER (
                       PARTITION BY specialty ORDER BY total_claims
                   ) AS volume_decile
            FROM base
        ),
        drug_rx AS (
            SELECT npi, SUM(total_claims) AS drug_claims,
                   SUM(total_drug_cost)   AS drug_cost
            FROM fact_provider_drug
            WHERE year = ? AND brand_name = ?
            GROUP BY npi
        )
        SELECT d.*, COALESCE(r.drug_claims, 0) AS drug_claims,
               COALESCE(r.drug_cost, 0) AS drug_cost
        FROM deciled d LEFT JOIN drug_rx r USING (npi)
    """, [year, MIN_PROVIDER_CLAIMS, VOLUME_DECILES, year, drug]).df()

    df = providers.merge(
        cohorts[["specialty", "volume_decile", "adoption_rate",
                 "median_adopter_claims", "median_cost_per_claim", "cohort_size"]],
        on=["specialty", "volume_decile"], how="inner",
    )
    if df.empty:
        return df

    # Expected volume for a prescriber in this cohort, blending the chance a
    # peer writes the drug at all with how much adopters write.
    df["benchmark_claims"] = df["adoption_rate"] * df["median_adopter_claims"]
    df["headroom_claims"] = (df["benchmark_claims"] - df["drug_claims"]).clip(lower=0)

    # Index vs peers: 1.0 means writing exactly the cohort benchmark.
    df["vs_benchmark"] = (
        df["drug_claims"] / df["benchmark_claims"].replace(0, np.nan)).fillna(0)

    cost_per_claim = df["median_cost_per_claim"].fillna(
        df["median_cost_per_claim"].median())
    df["opportunity_cost"] = df["headroom_claims"] * cost_per_claim

    df["adopter_status"] = np.where(
        df["drug_claims"] > 0,
        np.where(df["vs_benchmark"] >= 1.0, "at_or_above_benchmark", "below_benchmark"),
        "non_adopter",
    )
    df["priority_score"] = df["headroom_claims"]
    df["rationale"] = [_rationale(r, drug) for r in df.itertuples(index=False)]

    ranked = df.nlargest(min(top_n, len(df)), "priority_score").reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["target_drug"] = drug
    ranked["year"] = year
    return ranked


def _rationale(r, drug: str) -> str:
    """Plain-language justification, stated as a gap - never as a prediction."""
    parts = [f"{r.specialty}, volume decile {int(r.volume_decile)} "
             f"({r.total_claims:,.0f} total claims)"]
    if r.drug_claims > 0:
        parts.append(
            f"writes {r.drug_claims:,.0f} {drug} claims vs a cohort benchmark of "
            f"{r.benchmark_claims:,.0f} ({r.vs_benchmark:.0%} of peers)")
    else:
        parts.append(
            f"writes no {drug}, while {r.adoption_rate:.0%} of their "
            f"{int(r.cohort_size):,}-peer cohort does")
    parts.append(f"gap of {r.headroom_claims:,.0f} claims "
                 f"(~${r.opportunity_cost:,.0f} at cohort cost per claim)")
    return "; ".join(parts)


def run_targeting(con, drug: str | None = None, top_n: int = 5000,
                  persist: bool = True) -> TargetingResult:
    year = _detail_year(con)
    if drug is None:
        drugs = available_drugs(con, limit=1)
        if not drugs:
            raise RuntimeError("No drug has enough prescriber detail to benchmark.")
        drug = drugs[0]

    cohorts = build_cohorts(con, drug, year)
    eligible, ledger = apply_eligibility(cohorts)
    targets = score_targets(con, drug, year, eligible, top_n=top_n)

    result = TargetingResult(
        targets=targets, cohorts=cohorts, eligibility=ledger, drug=drug, year=year,
        total_opportunity_claims=float(targets["headroom_claims"].sum())
        if not targets.empty else 0.0,
        total_opportunity_cost=float(targets["opportunity_cost"].sum())
        if not targets.empty else 0.0,
    )

    if persist:
        keep = [
            "rank", "npi", "specialty", "state", "region", "volume_decile",
            "total_claims", "drug_claims", "benchmark_claims", "vs_benchmark",
            "headroom_claims", "opportunity_cost", "adoption_rate", "cohort_size",
            "adopter_status", "priority_score", "rationale", "target_drug", "year",
        ]
        out = targets[[c for c in keep if c in targets.columns]]
        con.register("_tg", out)
        con.execute("CREATE OR REPLACE TABLE prescriber_targets AS SELECT * FROM _tg")
        con.unregister("_tg")
        con.register("_tg_elig", ledger)
        con.execute(
            "CREATE OR REPLACE TABLE targeting_eligibility AS SELECT * FROM _tg_elig")
        con.unregister("_tg_elig")
        out.head(5000).to_csv(cfg.ARTIFACT_DIR / "prescriber_targets.csv", index=False)
        ledger.to_csv(cfg.ARTIFACT_DIR / "targeting_eligibility.csv", index=False)

    return result


def evaluate(result: TargetingResult) -> dict[str, float]:
    """Diagnostics for the targeting output.

    There is no held-out outcome to score against - CMS never observes whether
    anyone was engaged - so this reports the CONCENTRATION and COMPOSITION of
    the opportunity rather than a precision metric that the data cannot support.
    """
    t = result.targets
    if t.empty:
        return {"targets": 0.0}

    total = t["headroom_claims"].sum()
    top_decile = max(1, len(t) // 10)
    status = t["adopter_status"].value_counts(normalize=True)
    return {
        "targets": float(len(t)),
        "cohorts_eligible": float(result.eligibility.loc[
            result.eligibility["rule"] == "ALL_RULES", "cohorts_checked"].iloc[0]
            - result.eligibility.loc[
                result.eligibility["rule"] == "ALL_RULES", "rejected"].iloc[0]),
        "cohort_rejection_rate": float(result.eligibility.loc[
            result.eligibility["rule"] == "ALL_RULES", "rejection_rate"].iloc[0]),
        "total_opportunity_claims": float(total),
        "total_opportunity_cost": float(t["opportunity_cost"].sum()),
        "opportunity_in_top_decile": float(
            t.nlargest(top_decile, "headroom_claims")["headroom_claims"].sum() / total)
        if total else float("nan"),
        "share_non_adopters": float(status.get("non_adopter", 0.0)),
        "share_below_benchmark": float(status.get("below_benchmark", 0.0)),
        "median_headroom": float(t["headroom_claims"].median()),
    }
