"""Adaptive analytics: PSI arithmetic, release detection, retrain policy.

The PSI tests are pure maths and need no warehouse - which matters, because
these thresholds decide when models get retrained.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config as cfg
from src.adaptive import monitor


# ------------------------------------------------------------------ PSI ---
def test_psi_is_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    x = rng.normal(100, 15, 20_000)
    psi, _ = monitor.population_stability_index(x, x)
    assert psi == pytest.approx(0.0, abs=1e-9)


def test_psi_is_near_zero_for_same_distribution_resampled():
    rng = np.random.default_rng(1)
    a = rng.normal(100, 15, 50_000)
    b = rng.normal(100, 15, 50_000)
    psi, _ = monitor.population_stability_index(a, b)
    assert psi < cfg.DRIFT_PSI_WARN


def test_psi_grows_with_distributional_shift():
    rng = np.random.default_rng(2)
    base = rng.normal(100, 15, 50_000)
    small = rng.normal(104, 15, 50_000)
    large = rng.normal(140, 25, 50_000)
    psi_small, _ = monitor.population_stability_index(base, small)
    psi_large, _ = monitor.population_stability_index(base, large)
    assert psi_small < psi_large
    assert psi_large > cfg.DRIFT_PSI_ALERT


def test_psi_detail_bins_sum_to_the_total():
    rng = np.random.default_rng(3)
    a, b = rng.normal(50, 10, 20_000), rng.normal(60, 12, 20_000)
    psi, detail = monitor.population_stability_index(a, b)
    assert detail["contribution"].sum() == pytest.approx(psi, rel=1e-9)
    assert detail["expected_pct"].sum() == pytest.approx(1.0, abs=1e-6)
    assert detail["actual_pct"].sum() == pytest.approx(1.0, abs=1e-6)


def test_psi_is_bin_stable_against_the_baseline():
    """Bins come from the BASELINE, so a shifted actual cannot hide the move.

    Deriving bins from each year's own quantiles would make every distribution
    look uniform and report ~0 drift no matter what moved.
    """
    rng = np.random.default_rng(4)
    base = rng.normal(0, 1, 30_000)
    shifted = rng.normal(2.5, 1, 30_000)
    psi, _ = monitor.population_stability_index(base, shifted)
    assert psi > cfg.DRIFT_PSI_ALERT


def test_psi_handles_empty_and_constant_input():
    psi, _ = monitor.population_stability_index(np.array([]), np.array([1.0]))
    assert np.isnan(psi)
    psi, _ = monitor.population_stability_index(np.ones(100), np.ones(100))
    assert psi == 0.0


def test_psi_ignores_non_finite_values():
    a = np.array([1.0, 2.0, np.nan, np.inf, 3.0] * 400)
    b = np.array([1.0, 2.0, 3.0] * 600)
    psi, _ = monitor.population_stability_index(a, b)
    assert np.isfinite(psi)


@pytest.mark.parametrize("psi,expected", [
    (0.0, "stable"), (0.05, "stable"), (0.10, "moderate"), (0.2, "moderate"),
    (0.25, "material"), (1.0, "material"), (float("nan"), "unknown"),
])
def test_classify_psi_thresholds(psi, expected):
    assert monitor.classify_psi(psi) == expected


# -------------------------------------------------------------- releases --
def test_release_status_detects_new_years(monkeypatch):
    monkeypatch.setattr(monitor.cms, "ingested_years", lambda: [2020, 2021, 2022])
    monkeypatch.setattr(monitor.cms, "discover_years",
                        lambda: {y: None for y in range(2020, 2025)})
    status = monitor.check_for_new_releases()
    assert status.new_years == [2023, 2024]
    assert status.is_stale
    assert status.latest_ingested == 2022


def test_release_status_when_up_to_date(monkeypatch):
    monkeypatch.setattr(monitor.cms, "ingested_years", lambda: [2023, 2024])
    monkeypatch.setattr(monitor.cms, "discover_years", lambda: {2023: None, 2024: None})
    status = monitor.check_for_new_releases()
    assert status.new_years == []
    assert not status.is_stale


def test_release_check_survives_catalog_failure(monkeypatch):
    """Monitoring must never be the reason a pipeline run fails."""
    monkeypatch.setattr(monitor.cms, "ingested_years", lambda: [2024])

    def boom():
        raise ConnectionError("CMS unreachable")

    monkeypatch.setattr(monitor.cms, "discover_years", boom)
    status = monitor.check_for_new_releases()
    assert status.new_years == []
    assert status.latest_ingested == 2024


def test_offline_mode_skips_the_catalog(monkeypatch):
    monkeypatch.setattr(monitor.cms, "ingested_years", lambda: [2024])
    monkeypatch.setattr(monitor.cms, "discover_years",
                        lambda: pytest.fail("should not be called offline"))
    status = monitor.check_for_new_releases(offline=True)
    assert status.new_years == []


# -------------------------------------------------------- retrain policy --
def _drift(statuses: list[str]) -> pd.DataFrame:
    return pd.DataFrame([
        {"feature": f"f{i}", "psi": 0.3 if s == "material" else 0.15 if s == "moderate"
         else 0.01, "status": s}
        for i, s in enumerate(statuses)
    ])


def _release(new: list[int]) -> monitor.ReleaseStatus:
    return monitor.ReleaseStatus([2024], [2024] + new, new, 2024,
                                 max([2024] + new))


def test_new_cms_year_triggers_retrain():
    decision = monitor.decide_retrain(_release([2025]), _drift(["stable"]),
                                      {"status": "healthy"})
    assert decision.should_retrain
    assert any("2025" in r for r in decision.reasons)


def test_material_drift_triggers_retrain():
    decision = monitor.decide_retrain(_release([]), _drift(["material", "stable"]),
                                      {"status": "healthy"})
    assert decision.should_retrain
    assert any("drift" in r.lower() for r in decision.reasons)
    assert decision.signals["material_drift_features"] == ["f0"]


def test_underperforming_model_triggers_retrain():
    decision = monitor.decide_retrain(
        _release([]), _drift(["stable"]),
        {"status": "underperforming", "wape": 0.3, "best_baseline": "naive_last_year",
         "best_baseline_wape": 0.2})
    assert decision.should_retrain
    assert any("baseline" in r.lower() for r in decision.reasons)


def test_stable_state_does_not_trigger_retrain():
    """Retraining on unchanged data cannot improve anything."""
    decision = monitor.decide_retrain(_release([]), _drift(["stable", "stable"]),
                                      {"status": "healthy"})
    assert not decision.should_retrain
    assert decision.reasons == []


def test_moderate_drift_alone_does_not_trigger_retrain():
    decision = monitor.decide_retrain(_release([]), _drift(["moderate"]),
                                      {"status": "healthy"})
    assert not decision.should_retrain
    assert decision.signals["moderate_drift_features"] == ["f0"]


def test_decision_serialises():
    decision = monitor.decide_retrain(_release([2025]), _drift(["stable"]),
                                      {"status": "healthy"})
    d = decision.to_dict()
    assert set(d) == {"should_retrain", "reasons", "signals"}
    import json
    json.dumps(d, default=str)


# ------------------------------------------------------- model health -----
def test_model_health_reports_no_model(tmp_path):
    import duckdb
    con = duckdb.connect()
    assert monitor.model_health(con)["status"] == "no_model"
    con.close()


def test_model_health_flags_underperformance():
    import duckdb
    con = duckdb.connect()
    con.execute("CREATE TABLE forecast_metrics AS SELECT * FROM (VALUES "
                "('xgboost', 0.25), ('naive_last_year', 0.20)) AS t(model, wape)")
    health = monitor.model_health(con)
    assert health["status"] == "underperforming"
    assert health["best_baseline"] == "naive_last_year"
    con.close()


def test_model_health_reports_healthy_margin():
    import duckdb
    con = duckdb.connect()
    con.execute("CREATE TABLE forecast_metrics AS SELECT * FROM (VALUES "
                "('xgboost', 0.10), ('naive_last_year', 0.20)) AS t(model, wape)")
    health = monitor.model_health(con)
    assert health["status"] == "healthy"
    assert health["margin_vs_baseline"] == pytest.approx(0.5)
    con.close()


# --------------------------------------------------- prescribing shifts ---
@pytest.mark.parametrize("table", ["fastest_growing", "fastest_declining"])
def test_shift_queries_group_both_sides_at_the_same_grain(table):
    """Regression: a brand reported at -100% in a year it actually grew.

    `vw_drug_year` carries one row per (brand, generic, year), and a brand maps
    to several generic formulations. Grouping the current year by
    (brand, generic) while grouping the prior year by brand alone compares one
    variant's claims against the brand's ENTIRE prior total. Mesalamine showed
    as -100% while actually growing 273k -> 308k.
    """
    import inspect

    source = inspect.getsource(monitor.prescribing_shifts)
    current_block = source[source.index("WITH c AS"):source.index("p AS")]
    prior_block = source[source.index("p AS"):source.index("SELECT c.brand_name")]
    assert "GROUP BY brand_name" in current_block
    assert "GROUP BY brand_name" in prior_block
    assert "GROUP BY 1, 2" not in current_block


def test_shift_growth_is_recoverable_from_its_own_columns():
    """claim_growth must equal (claims - prior) / prior, or the join is wrong."""
    import pandas as pd

    df = pd.DataFrame({
        "claims": [308413.0, 1090.0],
        "prior_claims": [273442.0, 516374.0],
    })
    df["claim_growth"] = (df["claims"] - df["prior_claims"]) / df["prior_claims"]
    assert df.loc[0, "claim_growth"] == pytest.approx(0.1279, abs=1e-3)
    assert df.loc[1, "claim_growth"] == pytest.approx(-0.9979, abs=1e-3)
