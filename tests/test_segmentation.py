"""Prescriber segmentation: transforms, peer indexing, naming rubric, scale."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config as cfg
from src.segmentation import cluster as C

from .conftest import requires_warehouse


# ------------------------------------------------------------ transform ---
def _frame(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """A fixture shaped like the real thing.

    Counts are drawn log-normal to mirror measured CMS skew (raw skew of roughly
    +30 for claims, +2 for distinct drugs, +185 for beneficiaries). A Poisson
    fixture would be near-symmetric and would quietly validate a transform that
    fails on the actual data.
    """
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "total_claims": rng.lognormal(6, 1.2, n),
        "distinct_drugs": rng.lognormal(3.2, 0.8, n) + 1,
        "total_beneficiaries": rng.lognormal(5, 1.0, n),
        "generic_share": rng.beta(8, 2, n),
        "cost_per_claim_log": np.log1p(rng.lognormal(4, 1.0, n)),
        "days_per_claim": rng.normal(45, 12, n).clip(0, 365),
        "claims_per_bene": rng.normal(6, 2, n).clip(0, 200),
        "yoy_growth": rng.normal(1.0, 0.25, n).clip(0, 5),
        "claims_vs_peers": rng.lognormal(0, 0.5, n).clip(0, 20),
        "cost_per_claim_vs_peers": rng.lognormal(0, 0.5, n).clip(0, 20),
        "generic_share_vs_peers": rng.normal(1, 0.2, n).clip(0, 5),
        "breadth_vs_peers": rng.lognormal(0, 0.4, n).clip(0, 20),
    })


def test_transform_produces_expected_schema():
    X = C._transform(_frame())
    assert list(X.columns) == C.FEATURES
    assert not X.isna().any().any()
    assert np.isfinite(X.to_numpy()).all()


def test_count_transform_reduces_skew_toward_symmetry():
    """Assert the PRINCIPLE, not the specific function.

    Real CMS prescriber volumes are extremely heavy-tailed (raw skew +30 for
    claims, +185 for beneficiaries), so a few institutional prescribers would
    otherwise dominate Euclidean distance. The transform must pull |skew|
    substantially toward zero without flipping it into a strong left skew -
    either failure mode hands the outlier role to the wrong tail.
    """
    df = _frame(5000)
    X = C._transform(df)
    for col in C.COUNT_FEATURES:
        raw, transformed = df[col].skew(), X[col].skew()
        # Only meaningful for features that are actually skewed; on a roughly
        # symmetric feature any transform is a wash and the comparison is noise.
        if abs(raw) > 0.5:
            assert abs(transformed) < abs(raw), f"{col} skew got worse"
        assert abs(transformed) < 1.5, (
            f"{col} residual skew {transformed:+.2f} is too large")


def test_transform_survives_infinities():
    df = _frame(100)
    df.loc[0, "claims_vs_peers"] = np.inf
    df.loc[1, "cost_per_claim_vs_peers"] = -np.inf
    X = C._transform(df)
    assert np.isfinite(X.to_numpy()).all()


def test_peer_features_are_part_of_the_feature_set():
    """Peer indexing is what stops k-means simply rediscovering specialty."""
    for f in C.PEER_FEATURES:
        assert f in C.FEATURES


# ---------------------------------------------------------- k selection ---
def test_select_k_covers_range_and_reports_diagnostics():
    X = C._transform(_frame(3000))
    search = C.select_k(X, (3, 5), cfg.RANDOM_SEED)
    assert list(search["k"]) == [3, 4, 5]
    assert search["silhouette"].between(-1, 1).all()
    assert (search["min_cluster_share"] > 0).all()
    assert (search["min_cluster_share"] <= 1).all()


def test_silhouette_is_subsampled_for_tractability():
    """Silhouette is O(n^2); on 1.1M prescribers it would never finish."""
    assert C.SILHOUETTE_SAMPLE <= 50_000
    idx = C._sample_index(1_000_000, C.SILHOUETTE_SAMPLE, 42)
    assert len(idx) == C.SILHOUETTE_SAMPLE
    assert len(np.unique(idx)) == len(idx)


def test_sample_index_handles_small_populations():
    idx = C._sample_index(100, C.SILHOUETTE_SAMPLE, 42)
    assert len(idx) == 100


# -------------------------------------------------------- naming rubric ---
def _profiles(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).set_index("segment_id")
    df.loc["population_mean"] = df.mean(numeric_only=True)
    return df


BASE = {"claims_vs_peers": 1.0, "cost_per_claim_vs_peers": 1.0,
        "generic_share": 0.80, "breadth_vs_peers": 1.0, "yoy_growth": 1.0,
        "total_claims": 1000.0}


def test_naming_identifies_the_distinctive_axis():
    prof = _profiles([
        {"segment_id": 0, **{**BASE, "claims_vs_peers": 5.0}},
        {"segment_id": 1, **BASE},
        {"segment_id": 2, **BASE},
    ])
    assert "High-Volume" in C._name_segments(prof).loc[0, "segment_name"]


def test_naming_identifies_high_cost():
    prof = _profiles([
        {"segment_id": 0, **{**BASE, "cost_per_claim_vs_peers": 8.0}},
        {"segment_id": 1, **BASE},
        {"segment_id": 2, **BASE},
    ])
    assert "High-Cost" in C._name_segments(prof).loc[0, "segment_name"]


def test_naming_never_inverts_an_absolute_fact():
    """Regression: a growing segment was once labelled "Declining".

    Z-scores are computed across segments, so one runaway segment can drag the
    mean above a genuinely growing segment and flip its sign. Direction must
    come from the absolute anchor (1.0 = no change), never from relative rank.
    """
    prof = _profiles([
        {"segment_id": 0, **{**BASE, "yoy_growth": 1.15}},   # growing
        {"segment_id": 1, **{**BASE, "yoy_growth": 4.55}},   # growing much faster
        {"segment_id": 2, **{**BASE, "yoy_growth": 1.10}},
    ])
    named = C._name_segments(prof)
    assert "Declining" not in named.loc[0, "segment_name"], (
        "a segment growing 1.15x must never be labelled Declining")
    assert "Declining" not in named.loc[1, "segment_name"]


def test_naming_labels_genuine_decline():
    prof = _profiles([
        {"segment_id": 0, **{**BASE, "yoy_growth": 0.60}},
        {"segment_id": 1, **{**BASE, "yoy_growth": 1.05}},
        {"segment_id": 2, **{**BASE, "yoy_growth": 1.10}},
    ])
    assert "Declining" in C._name_segments(prof).loc[0, "segment_name"]


def test_naming_never_calls_a_low_volume_segment_high_volume():
    prof = _profiles([
        {"segment_id": 0, **{**BASE, "claims_vs_peers": 0.35}},
        {"segment_id": 1, **{**BASE, "claims_vs_peers": 0.40}},
        {"segment_id": 2, **{**BASE, "claims_vs_peers": 0.45}},
    ])
    named = C._name_segments(prof)
    for seg in named.index:
        assert "High-Volume" not in named.loc[seg, "segment_name"]


def test_naming_ignores_negligible_deviations():
    """1.02x is not meaningfully 'High-Volume'."""
    prof = _profiles([
        {"segment_id": 0, **{**BASE, "claims_vs_peers": 1.02}},
        {"segment_id": 1, **{**BASE, "claims_vs_peers": 0.99}},
        {"segment_id": 2, **{**BASE, "claims_vs_peers": 1.01}},
    ])
    named = C._name_segments(prof)
    assert all("High-Volume" not in n for n in named["segment_name"])


def test_naming_produces_unique_labels_at_high_k():
    """Regression: a fixed cascade collapsed k=8 into 'Growing 1/2/3'."""
    rng = np.random.default_rng(7)
    rows = []
    for i in range(8):
        rows.append({
            "segment_id": i,
            "claims_vs_peers": float(rng.uniform(0.3, 6.0)),
            "cost_per_claim_vs_peers": float(rng.uniform(0.5, 8.0)),
            "generic_share": float(rng.uniform(0.3, 0.95)),
            "breadth_vs_peers": float(rng.uniform(0.4, 4.0)),
            "yoy_growth": float(rng.uniform(0.6, 3.0)),
            "total_claims": float(rng.uniform(100, 10000)),
        })
    named = C._name_segments(_profiles(rows))
    assert named["segment_name"].is_unique
    assert not named["segment_name"].str.match(r".* \d$").any(), (
        "fell back to numbered duplicates")


def test_naming_excludes_the_population_reference_row():
    prof = _profiles([{"segment_id": 0, **BASE}, {"segment_id": 1, **BASE}])
    named = C._name_segments(prof)
    assert "population_mean" not in named.index
    assert len(named) == 2


def test_every_segment_gets_a_description():
    prof = _profiles([
        {"segment_id": 0, **{**BASE, "claims_vs_peers": 4.0}},
        {"segment_id": 1, **{**BASE, "yoy_growth": 0.5}},
        {"segment_id": 2, **{**BASE, "generic_share": 0.35}},
    ])
    named = C._name_segments(prof)
    assert named["description"].str.len().min() > 15
    assert named["description"].str.endswith(".").all()


def test_naming_is_deterministic():
    prof = _profiles([
        {"segment_id": 0, **{**BASE, "claims_vs_peers": 3.0}},
        {"segment_id": 1, **{**BASE, "yoy_growth": 0.5}},
        {"segment_id": 2, **BASE},
    ])
    assert (C._name_segments(prof)["segment_name"].tolist()
            == C._name_segments(prof)["segment_name"].tolist())


# -------------------------------------------------------------- profiles --
def test_profile_segments_shares_sum_to_one():
    df = _frame(600)
    df["specialty"] = ["Cardiology"] * 300 + ["Family Practice"] * 300
    df["state"] = "CA"
    df["region"] = "West"
    df["total_drug_cost"] = df["total_claims"] * 50
    labels = np.array([0] * 300 + [1] * 300)
    prof = C.profile_segments(df, labels)
    assert prof["share_of_providers"].sum() == pytest.approx(1.0, abs=1e-6)
    assert prof["claims_share"].sum() == pytest.approx(1.0, abs=1e-6)
    assert prof["cost_share"].sum() == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------- warehouse --
@requires_warehouse
def test_segmentation_features_load_and_are_peer_indexed(con):
    df = C.load_features(con)
    assert not df.empty
    # A peer index of 1.0 means "typical for this specialty"; the median
    # prescriber should sit near it by construction.
    assert 0.3 < df["claims_vs_peers"].median() < 3.0
    assert df["generic_share"].between(0, 1).all()


@requires_warehouse
def test_every_segmented_provider_appears_once(con):
    try:
        seg = con.execute("SELECT * FROM provider_segments").df()
    except Exception:
        pytest.skip("Segmentation has not been run")
    assert seg["npi"].is_unique
    assert not seg["segment_name"].isna().any()
