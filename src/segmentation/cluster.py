"""Prescriber segmentation on real CMS Part D claims.

Clusters providers on prescribing BEHAVIOUR and SPECIALTY context. Two feature
families are used together:

  absolute      what the prescriber does - volume, breadth, generic share,
                cost per claim, days supplied per claim, momentum
  peer-relative how that compares with the median of their OWN specialty

The peer-relative block is what stops the model simply rediscovering specialty.
A cardiologist and a family physician have very different absolute volumes;
without normalisation, k-means mostly recovers "which specialty is this",
which the data already tells us. Indexing against specialty peers surfaces the
commercially interesting signal instead: who is unusual *for their field*.

Scale note: this runs over ~1.1M prescribers. MiniBatchKMeans is used for the
fit, and silhouette is computed on a bounded random subsample, because
silhouette is O(n^2) and would never finish on the full panel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config as cfg
from src.tracking import mlflow_run

# Right-skewed counts are log1p-transformed before scaling.
#
# The transform is chosen from the data, not by habit. Real CMS prescriber
# volumes are extremely heavy-tailed - measured on 2024, raw skew is +30 for
# claims and +185 for beneficiaries, because a handful of institutional
# prescribers write six-figure claim counts. A square-root transform still
# leaves +2 to +3 residual skew there, so those few prescribers would continue
# to dominate Euclidean distance and pull cluster centroids toward themselves.
# log1p brings all three to roughly +0.1 to +0.3.
#
# (On mildly skewed data the opposite holds and log1p over-corrects into a
# strong LEFT skew. The test asserts the principle - residual |skew| must be
# small - rather than the specific function, so this stays honest if CMS
# changes.)
COUNT_FEATURES = ["total_claims", "distinct_drugs", "total_beneficiaries"]
RATIO_FEATURES = [
    "generic_share", "cost_per_claim_log", "days_per_claim",
    "claims_per_bene", "yoy_growth",
]
PEER_FEATURES = [
    "claims_vs_peers", "cost_per_claim_vs_peers", "generic_share_vs_peers",
    "breadth_vs_peers",
]
FEATURES = COUNT_FEATURES + RATIO_FEATURES + PEER_FEATURES

SILHOUETTE_SAMPLE = 25_000
MIN_SPECIALTY_PEERS = 30     # below this, a specialty median is not a stable peer set
MIN_ACTIONABLE_SEGMENT = 5_000   # a segment a commercial team could actually work


@dataclass
class SegmentationResult:
    assignments: pd.DataFrame
    profiles: pd.DataFrame
    k: int
    silhouette: float
    search: pd.DataFrame
    model: Pipeline
    n_providers: int


# --------------------------------------------------------------- features --
def load_features(con, min_claims: int = cfg.MIN_CLAIMS_FOR_SEGMENTATION) -> pd.DataFrame:
    """Latest-year prescriber profile with peer-relative indices.

    Peer medians are computed in SQL over the full panel so the comparison is
    against every prescriber in the specialty, not just a sample.
    """
    df = con.execute(
        f"""
        WITH base AS (
            SELECT
                npi, specialty, state, region, year,
                total_claims, total_drug_cost, total_beneficiaries,
                distinct_drugs, distinct_generics, generic_claims,
                cost_per_claim, generic_share, days_per_claim,
                years_active, claims_cv, yoy_claims_ratio,
                total_claims::DOUBLE / NULLIF(total_beneficiaries, 0) AS claims_per_bene
            FROM vw_provider_profile
            WHERE total_claims >= {int(min_claims)}
              AND specialty IS NOT NULL
        ),
        peers AS (
            SELECT specialty,
                   COUNT(*)                        AS peer_count,
                   MEDIAN(total_claims)            AS peer_claims,
                   MEDIAN(cost_per_claim)          AS peer_cost_per_claim,
                   MEDIAN(generic_share)           AS peer_generic_share,
                   MEDIAN(distinct_drugs)          AS peer_distinct_drugs
            FROM base GROUP BY specialty
        )
        SELECT b.*, p.peer_count, p.peer_claims, p.peer_cost_per_claim,
               p.peer_generic_share, p.peer_distinct_drugs
        FROM base b JOIN peers p USING (specialty)
        WHERE p.peer_count >= {MIN_SPECIALTY_PEERS}
        ORDER BY npi
        """
    ).df()

    # Momentum: a first-year prescriber has no prior, which is "unknown", not
    # "flat" - but k-means cannot take NaN, so it is set to 1.0 (no change) and
    # the fact is retained separately via years_active.
    df["yoy_growth"] = df["yoy_claims_ratio"].fillna(1.0).clip(0, 5)
    df["claims_per_bene"] = df["claims_per_bene"].fillna(0).clip(0, 200)
    df["days_per_claim"] = df["days_per_claim"].fillna(0).clip(0, 365)
    df["generic_share"] = df["generic_share"].fillna(0).clip(0, 1)

    # Cost per claim spans cents to tens of thousands; log it before it ever
    # reaches a distance metric.
    df["cost_per_claim_log"] = np.log1p(df["cost_per_claim"].fillna(0).clip(0, 1e6))

    # Peer-relative indices: 1.0 means "typical for this specialty".
    df["claims_vs_peers"] = (
        df["total_claims"] / df["peer_claims"].replace(0, np.nan)).fillna(1).clip(0, 20)
    df["cost_per_claim_vs_peers"] = (
        df["cost_per_claim"] / df["peer_cost_per_claim"].replace(0, np.nan)
    ).fillna(1).clip(0, 20)
    df["generic_share_vs_peers"] = (
        df["generic_share"] / df["peer_generic_share"].replace(0, np.nan)
    ).fillna(1).clip(0, 5)
    df["breadth_vs_peers"] = (
        df["distinct_drugs"] / df["peer_distinct_drugs"].replace(0, np.nan)
    ).fillna(1).clip(0, 20)
    return df


def _transform(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in COUNT_FEATURES:
        X[c] = np.log1p(df[c].astype(float).clip(lower=0))
    for c in RATIO_FEATURES + PEER_FEATURES:
        X[c] = df[c].astype(float)
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


# ------------------------------------------------------------ k selection --
def _sample_index(n: int, size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=min(size, n), replace=False)


def select_k(X: pd.DataFrame, k_range: tuple[int, int], seed: int) -> pd.DataFrame:
    """Score candidate k values.

    Silhouette, Davies-Bouldin and Calinski-Harabasz are all evaluated on the
    same bounded subsample; computing silhouette on 1.1M points is quadratic
    and would not finish.
    """
    idx = _sample_index(len(X), SILHOUETTE_SAMPLE, seed)
    rows = []
    for k in range(k_range[0], k_range[1] + 1):
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("km", MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=5,
                                   batch_size=4096, max_iter=200)),
        ])
        labels = pipe.fit_predict(X)
        scaled = pipe.named_steps["scale"].transform(X)
        sub_scaled, sub_labels = scaled[idx], labels[idx]
        rows.append({
            "k": k,
            "silhouette": float(silhouette_score(sub_scaled, sub_labels)),
            "davies_bouldin": float(davies_bouldin_score(sub_scaled, sub_labels)),
            "calinski_harabasz": float(calinski_harabasz_score(sub_scaled, sub_labels)),
            "inertia": float(pipe.named_steps["km"].inertia_),
            "min_cluster_share": float(pd.Series(labels).value_counts(normalize=True).min()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- naming ---
# Each naming axis maps to an adjective for the high and low end. Names are
# composed from whichever axes a segment is most extreme on, rather than from a
# fixed if/elif cascade.
NAMING_AXES: dict[str, tuple[str, str]] = {
    "claims_vs_peers":          ("High-Volume", "Low-Volume"),
    "cost_per_claim_vs_peers":  ("High-Cost", "Low-Cost"),
    "generic_share":            ("Generic-Heavy", "Branded-Leaning"),
    "yoy_growth":               ("Expanding", "Declining"),
    "breadth_vs_peers":         ("Broad-Formulary", "Narrow-Formulary"),
}

# Axes with a meaningful absolute anchor. The peer indices and the growth ratio
# are all 1.0-centred by construction, so 1.0 is "typical" / "no change"
# regardless of how the other segments happen to be distributed.
#
# This separation is load-bearing. Z-scores decide which axes are most
# DISTINCTIVE; the anchor decides the DIRECTION. Using z for both produced a
# segment growing at 1.15x that was labelled "Declining", purely because
# another segment happened to grow at 4.55x and dragged the cross-segment mean
# above it. Relative salience must never invert an absolute fact.
AXIS_ANCHORS: dict[str, float] = {
    "claims_vs_peers": 1.0,
    "cost_per_claim_vs_peers": 1.0,
    "breadth_vs_peers": 1.0,
    "yoy_growth": 1.0,
}

# Minimum deviation from the anchor before an adjective is justified; 1.02x is
# not meaningfully "High-Volume".
ANCHOR_TOLERANCE = 0.08

AXIS_PHRASE: dict[str, tuple[str, str]] = {
    "claims_vs_peers": ("writes far more than specialty peers",
                        "writes far less than specialty peers"),
    "cost_per_claim_vs_peers": ("cost per claim far above peers",
                                "cost per claim far below peers"),
    "generic_share": ("unusually heavy generic use",
                      "unusually heavy branded use"),
    "yoy_growth": ("volume rising sharply year over year",
                   "volume falling year over year"),
    "breadth_vs_peers": ("unusually broad formulary",
                         "unusually narrow formulary"),
}


def _name_segments(profiles: pd.DataFrame) -> pd.DataFrame:
    """Name each segment from the axes it is most extreme on.

    An earlier version used a fixed if/elif rubric. That works at k=4 but
    collapses at k=8: several genuinely different segments fall into the same
    branch and end up as "Growing Prescribers 1/2/3", which is no more useful
    to a field team than "Cluster 3".

    Instead, each segment is z-scored across segments on every naming axis, and
    its label is composed from the two axes it deviates most on. That
    guarantees the label describes what actually makes the segment distinctive,
    and adapts automatically as k changes. Z-scores are computed across
    SEGMENTS (not across prescribers) because the question is which segment
    stands out from the others.
    """
    segs = profiles.drop(index="population_mean")
    axes = [a for a in NAMING_AXES if a in segs.columns]

    z = pd.DataFrame(index=segs.index)
    for axis in axes:
        values = segs[axis].astype(float)
        spread = values.std(ddof=0)
        z[axis] = 0.0 if spread == 0 or pd.isna(spread) else (
            (values - values.mean()) / spread)

    def _direction(seg, axis) -> int | None:
        """+1 high, -1 low, or None when the segment is simply typical."""
        value = float(segs.loc[seg, axis])
        anchor = AXIS_ANCHORS.get(axis)
        if anchor is None:                       # no absolute anchor (generic share)
            anchor = float(segs[axis].mean())
            tolerance = abs(anchor) * ANCHOR_TOLERANCE
        else:
            tolerance = anchor * ANCHOR_TOLERANCE
        if abs(value - anchor) < tolerance:
            return None
        return 1 if value > anchor else -1

    names, descriptions = [], []
    for seg in segs.index:
        ordered = z.loc[seg].abs().sort_values(ascending=False)
        # Salience from the z-score, direction from the absolute anchor; an axis
        # the segment is merely typical on is skipped however salient it looks.
        candidates = [
            (a, _direction(seg, a)) for a in ordered.index
            if abs(z.loc[seg, a]) >= 0.5 and _direction(seg, a) is not None
        ][:2]
        if not candidates:
            candidates = [
                (a, _direction(seg, a)) for a in ordered.index
                if _direction(seg, a) is not None
            ][:1]

        adjectives, phrases = [], []
        for axis, direction in candidates:
            high, low = NAMING_AXES[axis]
            phrase_high, phrase_low = AXIS_PHRASE[axis]
            adjectives.append(high if direction > 0 else low)
            phrases.append(phrase_high if direction > 0 else phrase_low)

        names.append((" ".join(adjectives) + " Prescribers") if adjectives
                     else "Typical Prescribers")
        descriptions.append(
            ", ".join(phrases).capitalize() + "."
            if phrases else "Close to population norms on every measure."
        )

    out = segs.copy()
    out["segment_name"] = names
    out["description"] = descriptions

    # If two segments still land on the same pair of axes, break the tie with
    # the next most distinctive axis rather than a bare number.
    dupes = out["segment_name"].duplicated(keep=False)
    if dupes.any():
        for label, grp in out[dupes].groupby("segment_name", sort=False):
            for seg in grp.index:
                ordered = z.loc[seg].abs().sort_values(ascending=False)
                used = {a for a in ordered.index[:2]}
                extra = next((a for a in ordered.index
                               if a not in used and _direction(seg, a) is not None),
                              None)
                if extra is not None:
                    high, low = NAMING_AXES[extra]
                    qualifier = high if _direction(seg, extra) > 0 else low
                    out.loc[seg, "segment_name"] = f"{qualifier} {label}"

    # Absolute last resort, so downstream joins never see a duplicate key.
    still = out["segment_name"].duplicated(keep=False)
    if still.any():
        for label, grp in out[still].groupby("segment_name", sort=False):
            for rank, seg in enumerate(
                grp["total_claims"].sort_values(ascending=False).index, start=1
            ):
                out.loc[seg, "segment_name"] = f"{label} {rank}"
    return out


PROFILE_COLS = FEATURES + [
    "total_drug_cost", "distinct_generics", "years_active", "claims_cv",
]


def profile_segments(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    work = df.copy()
    work["segment_id"] = labels
    cols = [c for c in PROFILE_COLS if c in work.columns]

    numeric = work.groupby("segment_id")[cols].mean()
    numeric.loc["population_mean"] = work[cols].mean()

    def _mode(s: pd.Series):
        m = s.mode()
        return m.iloc[0] if len(m) else None

    numeric["provider_count"] = work.groupby("segment_id").size()
    numeric["share_of_providers"] = numeric["provider_count"] / len(work)
    numeric["claims_share"] = (
        work.groupby("segment_id")["total_claims"].sum() / work["total_claims"].sum())
    numeric["cost_share"] = (
        work.groupby("segment_id")["total_drug_cost"].sum()
        / work["total_drug_cost"].sum())

    for col, src in (("top_specialty", "specialty"), ("top_state", "state"),
                     ("top_region", "region")):
        numeric[col] = work.groupby("segment_id")[src].agg(_mode)
        numeric.loc["population_mean", col] = _mode(work[src])

    numeric.loc["population_mean", ["provider_count", "share_of_providers",
                                    "claims_share", "cost_share"]] = [
        len(work), 1.0, 1.0, 1.0]
    return _name_segments(numeric)


# ----------------------------------------------------------- orchestration -
def run_segmentation(con, k_range: tuple[int, int] = cfg.SEGMENT_COUNT_RANGE,
                     seed: int = cfg.RANDOM_SEED, track: bool = True
                     ) -> SegmentationResult:
    df = load_features(con)
    if df.empty:
        raise RuntimeError("No prescribers met the segmentation thresholds.")
    X = _transform(df)

    search = select_k(X, k_range, seed)
    # Reject splits that strand a cluster too small to act on - judged by
    # ABSOLUTE size, not share. A pure percentage rule does not survive a change
    # of scale: 2% of a 900-prescriber panel is 18 people and useless, while 2%
    # of 884,000 is 17,000 and perfectly actionable. Requiring a real headcount
    # (plus a token share floor) keeps the guard meaningful at either size.
    min_size = max(MIN_ACTIONABLE_SEGMENT, 0.005 * len(X))
    viable = search[search["min_cluster_share"] * len(X) >= min_size]
    chosen = (viable if not viable.empty else search).sort_values(
        "silhouette", ascending=False).iloc[0]
    k = int(chosen["k"])

    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("km", MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10,
                               batch_size=4096, max_iter=300)),
    ])
    labels = pipe.fit_predict(X)

    profiles = profile_segments(df, labels)
    assignments = df[[
        "npi", "specialty", "state", "region", "total_claims", "total_drug_cost",
        "cost_per_claim", "generic_share", "distinct_drugs", "claims_vs_peers",
        "cost_per_claim_vs_peers", "yoy_growth", "years_active",
    ]].copy()
    assignments["segment_id"] = labels
    assignments["segment_name"] = assignments["segment_id"].map(
        profiles["segment_name"])

    result = SegmentationResult(
        assignments=assignments, profiles=profiles.reset_index(), k=k,
        silhouette=float(chosen["silhouette"]), search=search, model=pipe,
        n_providers=len(df),
    )
    _persist(result, con)
    if track:
        _log_mlflow(result)
    return result


def _persist(result: SegmentationResult, con) -> None:
    con.register("_seg", result.assignments)
    con.execute("CREATE OR REPLACE TABLE provider_segments AS SELECT * FROM _seg")
    con.unregister("_seg")
    con.register("_prof", result.profiles)
    con.execute("CREATE OR REPLACE TABLE segment_profiles AS SELECT * FROM _prof")
    con.unregister("_prof")
    result.profiles.to_csv(cfg.ARTIFACT_DIR / "segment_profiles.csv", index=False)
    result.search.to_csv(cfg.ARTIFACT_DIR / "segmentation_k_search.csv", index=False)


def _log_mlflow(result: SegmentationResult) -> None:
    with mlflow_run("segmentation", f"minibatch_kmeans_k{result.k}") as run:
        if run is None:
            return
        import mlflow
        mlflow.log_params({
            "algorithm": "MiniBatchKMeans", "k": result.k,
            "n_features": len(FEATURES), "n_providers": result.n_providers,
            "count_transform": "log1p", "scaler": "StandardScaler",
            "silhouette_sample": SILHOUETTE_SAMPLE,
        })
        best = result.search.set_index("k").loc[result.k]
        mlflow.log_metrics({
            "silhouette": result.silhouette,
            "davies_bouldin": float(best["davies_bouldin"]),
            "calinski_harabasz": float(best["calinski_harabasz"]),
            "inertia": float(best["inertia"]),
            "min_cluster_share": float(best["min_cluster_share"]),
        })
        mlflow.log_artifact(str(cfg.ARTIFACT_DIR / "segment_profiles.csv"))
