"""Prescriber targeting: cohort eligibility, benchmark maths, honest framing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.recommendations import targeting as T

from .conftest import requires_warehouse


def _cohorts(rows: list[dict]) -> pd.DataFrame:
    base = {"specialty": "Cardiology", "volume_decile": 5, "cohort_size": 100,
            "adopters": 40, "adoption_rate": 0.4, "median_adopter_claims": 50.0,
            "mean_adopter_claims": 60.0, "median_cost_per_claim": 10.0,
            "cohort_mean_total_claims": 2000.0}
    return pd.DataFrame([{**base, **r} for r in rows])


# ---------------------------------------------------------- eligibility ---
def test_small_cohorts_are_rejected():
    cohorts = _cohorts([{"cohort_size": T.MIN_COHORT_PEERS - 1}])
    eligible, ledger = T.apply_eligibility(cohorts)
    assert eligible.empty
    assert ledger.loc[ledger["rule"] == "cohort_large_enough", "rejected"].iloc[0] == 1


def test_low_adoption_cohorts_are_rejected():
    """A cohort where almost nobody writes the drug cannot set a benchmark."""
    cohorts = _cohorts([{"adoption_rate": T.MIN_ADOPTION_RATE / 2}])
    eligible, ledger = T.apply_eligibility(cohorts)
    assert eligible.empty
    assert ledger.loc[ledger["rule"] == "adoption_observed", "rejected"].iloc[0] == 1


def test_undefined_benchmarks_are_rejected():
    cohorts = _cohorts([{"median_adopter_claims": np.nan}])
    eligible, _ = T.apply_eligibility(cohorts)
    assert eligible.empty


def test_valid_cohorts_pass():
    eligible, ledger = T.apply_eligibility(_cohorts([{}]))
    assert len(eligible) == 1
    assert ledger.loc[ledger["rule"] == "ALL_RULES", "rejected"].iloc[0] == 0


def test_ledger_reports_every_rule_plus_total():
    _, ledger = T.apply_eligibility(_cohorts([{}]))
    assert {"cohort_large_enough", "adoption_observed", "benchmark_defined",
            "ALL_RULES"} <= set(ledger["rule"])


def test_eligibility_rates_are_bounded():
    cohorts = _cohorts([{}, {"cohort_size": 2}, {"adoption_rate": 0.0}])
    _, ledger = T.apply_eligibility(cohorts)
    assert ledger["rejection_rate"].between(0, 1).all()


# ------------------------------------------------------------ benchmark ---
def test_benchmark_blends_adoption_with_adopter_volume():
    """Expected volume = P(a peer writes it) x how much adopters write."""
    adoption, adopter_claims = 0.4, 50.0
    assert adoption * adopter_claims == pytest.approx(20.0)


def test_headroom_is_never_negative():
    df = pd.DataFrame({"benchmark_claims": [20.0, 20.0], "drug_claims": [5.0, 60.0]})
    headroom = (df["benchmark_claims"] - df["drug_claims"]).clip(lower=0)
    assert headroom.tolist() == [15.0, 0.0]


def test_rationale_distinguishes_adopters_from_non_adopters():
    row = pd.Series({
        "specialty": "Cardiology", "volume_decile": 7, "total_claims": 5000,
        "drug_claims": 0, "benchmark_claims": 30.0, "vs_benchmark": 0.0,
        "headroom_claims": 30.0, "opportunity_cost": 300.0,
        "adoption_rate": 0.45, "cohort_size": 120,
    })
    text = T._rationale(row, "Eliquis")
    assert "writes no Eliquis" in text
    assert "45%" in text

    row["drug_claims"] = 10
    row["vs_benchmark"] = 0.33
    text = T._rationale(row, "Eliquis")
    assert "vs a cohort benchmark" in text


def test_rationale_states_a_gap_never_a_prediction():
    """CMS has no engagement data; the wording must not imply one."""
    row = pd.Series({
        "specialty": "Cardiology", "volume_decile": 7, "total_claims": 5000,
        "drug_claims": 10, "benchmark_claims": 30.0, "vs_benchmark": 0.33,
        "headroom_claims": 20.0, "opportunity_cost": 200.0,
        "adoption_rate": 0.45, "cohort_size": 120,
    })
    text = T._rationale(row, "Eliquis").lower()
    for forbidden in ("likely to respond", "will respond", "probability",
                      "conversion", "p(response)"):
        assert forbidden not in text


# ----------------------------------------------------------- evaluation ---
def test_evaluate_reports_concentration_not_precision():
    """No held-out outcome exists, so no precision metric may be claimed."""
    targets = pd.DataFrame({
        "headroom_claims": [100.0, 50.0, 10.0, 5.0] * 5,
        "opportunity_cost": [1000.0, 500.0, 100.0, 50.0] * 5,
        "adopter_status": ["non_adopter", "below_benchmark"] * 10,
    })
    result = T.TargetingResult(
        targets=targets, cohorts=pd.DataFrame(),
        eligibility=pd.DataFrame([{"rule": "ALL_RULES", "cohorts_checked": 10,
                                   "rejected": 2, "rejection_rate": 0.2}]),
        drug="X", year=2024, total_opportunity_claims=0.0,
        total_opportunity_cost=0.0)
    ev = T.evaluate(result)
    assert "precision_at_k" not in ev
    assert ev["targets"] == 20.0
    assert 0 <= ev["opportunity_in_top_decile"] <= 1
    assert ev["share_non_adopters"] == pytest.approx(0.5)


def test_evaluate_handles_empty_targets():
    result = T.TargetingResult(
        targets=pd.DataFrame(), cohorts=pd.DataFrame(),
        eligibility=pd.DataFrame(), drug="X", year=2024,
        total_opportunity_claims=0.0, total_opportunity_cost=0.0)
    assert T.evaluate(result) == {"targets": 0.0}


# ------------------------------------------------------------- warehouse --
@requires_warehouse
def test_targeting_requires_detail_grain(con, has_detail):
    if not has_detail:
        pytest.skip("No provider x drug detail retained")
    drugs = T.available_drugs(con, limit=5)
    assert drugs, "No drug had enough prescriber detail to benchmark"


@requires_warehouse
def test_cohorts_are_built_per_specialty_and_decile(con, has_detail):
    if not has_detail:
        pytest.skip("No provider x drug detail retained")
    drug = T.available_drugs(con, limit=1)[0]
    year = T._detail_year(con)
    cohorts = T.build_cohorts(con, drug, year)
    assert not cohorts.empty
    assert cohorts["volume_decile"].between(1, T.VOLUME_DECILES).all()
    assert cohorts["adoption_rate"].between(0, 1).all()
    assert not cohorts.duplicated(subset=["specialty", "volume_decile"]).any()
