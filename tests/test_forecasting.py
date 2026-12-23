"""Forecasting: metrics, leakage safety, panel features, baselines, model quality."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config as cfg
from src.forecasting import baseline, features as F, metrics as M

from .conftest import requires_warehouse


# ------------------------------------------------------------- metrics ---
def test_metrics_are_zero_for_a_perfect_forecast():
    y = np.array([100.0, 200.0, 300.0])
    m = M.evaluate(y, y)
    assert m["mae"] == 0 and m["rmse"] == 0 and m["wape"] == 0
    assert m["smape"] == 0 and m["bias"] == 0


def test_mae_and_rmse_known_values():
    y_true, y_pred = np.array([10.0, 20.0]), np.array([12.0, 16.0])
    assert M.mae(y_true, y_pred) == pytest.approx(3.0)
    assert M.rmse(y_true, y_pred) == pytest.approx(np.sqrt((4 + 16) / 2))


def test_wape_is_volume_weighted():
    """A big series' error must dominate a tiny series' error."""
    y_true = np.array([1000.0, 10.0])
    y_pred = np.array([900.0, 20.0])
    assert M.wape(y_true, y_pred) == pytest.approx(110 / 1010)


def test_wape_handles_all_zero_actuals():
    assert np.isnan(M.wape(np.zeros(3), np.ones(3)))


def test_smape_is_bounded():
    """Unlike MAPE, sMAPE cannot explode on a near-zero actual."""
    assert M.smape(np.array([0.001]), np.array([1000.0])) <= 2.0


def test_bias_sign_indicates_direction():
    assert M.bias([10, 10], [12, 12]) == pytest.approx(2.0)
    assert M.bias([10, 10], [8, 8]) == pytest.approx(-2.0)


def test_evaluate_by_group_splits_correctly():
    df = pd.DataFrame({
        "g": ["a", "a", "b", "b"],
        "actual": [100.0, 100.0, 10.0, 10.0],
        "forecast": [100.0, 100.0, 5.0, 5.0],
    })
    out = M.evaluate_by_group(df, "g").set_index("g")
    assert out.loc["a", "wape"] == pytest.approx(0.0)
    assert out.loc["b", "wape"] == pytest.approx(0.5)


# --------------------------------------------------- feature construction -
def _synthetic_panel() -> pd.DataFrame:
    """A deterministic mini-panel; feature maths must not need 20 GB to verify."""
    rows = []
    for brand, base in (("DrugA", 1000), ("DrugB", 500)):
        for state in ("CA", "TX"):
            for i, year in enumerate(range(2020, 2025)):
                rows.append({
                    "brand_name": brand, "generic_name": brand.lower(),
                    "state": state, "region": "West" if state == "CA" else "South",
                    "year": year,
                    "total_claims": base * (1 + 0.1 * i) + (100 if state == "CA" else 0),
                    "total_drug_cost": base * 10.0 * (1 + 0.1 * i),
                    "total_beneficiaries": base / 2,
                    "prescribers": 50 + i,
                    "cost_per_claim": 10.0,
                })
    return pd.DataFrame(rows)


def test_lag_features_look_strictly_backward():
    panel = _synthetic_panel()
    feat = F.add_panel_features(panel)
    one = feat[(feat["brand_name"] == "DrugA") & (feat["state"] == "CA")] \
        .sort_values("year").reset_index(drop=True)
    pd.testing.assert_series_equal(
        one["lag_1"], one["total_claims"].shift(1),
        check_names=False, check_dtype=False)
    pd.testing.assert_series_equal(
        one["lag_2"], one["total_claims"].shift(2),
        check_names=False, check_dtype=False)


def test_lags_never_cross_series_boundaries():
    feat = F.add_panel_features(_synthetic_panel())
    firsts = feat.sort_values("year").groupby(F.SERIES_KEYS).head(1)
    assert firsts["lag_1"].isna().all()


def test_growth_is_computed_from_prior_years_only():
    feat = F.add_panel_features(_synthetic_panel())
    row = feat[(feat["brand_name"] == "DrugA") & (feat["state"] == "CA") &
               (feat["year"] == 2024)].iloc[0]
    assert row["growth_1"] == pytest.approx(row["lag_1"] / row["lag_2"])


def test_feature_columns_exclude_current_year_outcomes():
    """Cost, prescribers and beneficiaries for year Y are unknown when
    forecasting Y; only their lagged forms may be inputs."""
    feat = F.build_feature_frame(_synthetic_panel())
    cols = set(F.feature_columns(feat))
    for leak in ("total_claims", "total_drug_cost", "prescribers",
                 "cost_per_claim", "total_beneficiaries"):
        assert leak not in cols, f"{leak} would leak the target year"
    assert "lag_1" in cols and "prescribers_lag_1" in cols


def test_feature_columns_exclude_identifiers():
    feat = F.build_feature_frame(_synthetic_panel())
    cols = set(F.feature_columns(feat))
    assert not cols & {"brand_name", "state", "region", "series_id", "year"}


def test_brand_is_not_one_hot_encoded():
    """3,000 brand dummies on five years of data would invite memorisation."""
    feat = F.build_feature_frame(_synthetic_panel())
    encoded = F.encode_entities(feat)
    # "brand_name" is the raw identifier column, not a dummy; look for dummies
    # specifically, i.e. a brand_<value> column per distinct brand.
    dummies = [c for c in encoded.columns
               if c.startswith("brand_") and c != "brand_name"]
    assert not dummies, f"brand was one-hot encoded: {dummies[:5]}"
    assert [c for c in encoded.columns if c.startswith("reg_")]


def test_build_feature_frame_drops_rows_without_lag_1():
    feat = F.build_feature_frame(_synthetic_panel())
    assert not feat["lag_1"].isna().any()
    assert feat["year"].min() == 2021       # 2020 has no prior year


def test_state_share_is_bounded_and_sensible():
    feat = F.build_feature_frame(_synthetic_panel())
    shares = feat["state_share_lag_1"].dropna()
    assert (shares > 0).all() and (shares <= 1.0001).all()


def test_chronological_split_has_no_overlap():
    feat = F.build_feature_frame(_synthetic_panel())
    train, test = F.chronological_split(feat, holdout_years=1)
    assert train["year"].max() < test["year"].min()
    assert test["year"].nunique() == 1
    assert len(train) and len(test)


def test_chronological_split_rejects_impossible_holdout():
    feat = F.build_feature_frame(_synthetic_panel())
    with pytest.raises(ValueError, match="more than"):
        F.chronological_split(feat, holdout_years=99)


# ----------------------------------------------------------- baselines ----
def test_naive_baseline_returns_last_year():
    feat = F.build_feature_frame(_synthetic_panel())
    _, test = F.chronological_split(feat, 1)
    np.testing.assert_allclose(baseline.naive(test), test["lag_1"].to_numpy())


def test_drift_baseline_clips_extreme_growth():
    test = pd.DataFrame({"lag_1": [100.0, 100.0], "growth_1": [50.0, 0.001]})
    out = baseline.drift(test)
    assert out[0] == pytest.approx(200.0)    # clipped at 2.0x
    assert out[1] == pytest.approx(50.0)     # clipped at 0.5x


def test_baselines_are_aligned_and_non_negative():
    feat = F.build_feature_frame(_synthetic_panel())
    _, test = F.chronological_split(feat, 1)
    for name, pred in baseline.all_baselines(test).items():
        assert len(pred) == len(test), name
        assert not np.isnan(pred).any(), name
        assert (pred >= 0).all(), name


def test_baselines_handle_missing_growth():
    test = pd.DataFrame({"lag_1": [100.0], "growth_1": [np.nan],
                         "national_growth_1": [np.nan]})
    assert baseline.drift(test)[0] == pytest.approx(100.0)
    assert baseline.national_scaled(test)[0] == pytest.approx(100.0)


# ------------------------------------------------------- trained model ----
@requires_warehouse
def test_panel_loads_from_warehouse(con):
    panel = F.load_panel(con)
    assert not panel.empty
    assert set(F.SERIES_KEYS).issubset(panel.columns)
    assert panel["year"].nunique() >= cfg.MIN_YEARS_FOR_FORECAST


@requires_warehouse
def test_forecast_metrics_exist_and_are_sane(con):
    try:
        m = con.execute("SELECT * FROM forecast_metrics").df().set_index("model")
    except Exception:
        pytest.skip("No forecast trained yet")
    wape = float(m.loc["xgboost", "wape"])
    assert 0.0 < wape < 1.0, f"WAPE {wape} is outside the plausible range"


@requires_warehouse
def test_future_forecast_starts_after_history(con):
    try:
        first_fc = con.execute(
            "SELECT MIN(year) FROM forecast_future").fetchone()[0]
        last_actual = con.execute(
            "SELECT MAX(year) FROM fact_drug_geo_year").fetchone()[0]
    except Exception:
        pytest.skip("No forecast trained yet")
    assert first_fc == last_actual + 1


@requires_warehouse
def test_forecast_values_are_non_negative(con):
    try:
        bad = con.execute(
            "SELECT COUNT(*) FROM forecast_future "
            "WHERE forecast_claims < 0 OR forecast_cost < 0").fetchone()[0]
    except Exception:
        pytest.skip("No forecast trained yet")
    assert bad == 0
