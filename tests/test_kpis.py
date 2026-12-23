"""KPI layer: filter semantics, arithmetic, and reconciliation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import kpis
from src.kpis import Filters

from .conftest import requires_warehouse


# --------------------------------------------------------------- filters --
def test_filters_default_to_everything():
    f = Filters()
    assert f.active == {}
    assert "no filters" in f.describe()


def test_filters_report_only_active_dimensions():
    f = Filters(drug="Eliquis", specialty="All", region="West", year=2024)
    assert f.active == {"drug": "Eliquis", "region": "West", "year": "2024"}
    assert "specialty" not in f.describe()


def test_filter_describe_is_human_readable():
    f = Filters(drug="Eliquis", year=2024)
    assert "drug=Eliquis" in f.describe() and "year=2024" in f.describe()


def test_provider_where_builds_parameterised_sql():
    where, params = kpis._provider_where(Filters(specialty="Cardiology"), 2024)
    assert "year = ?" in where and "specialty = ?" in where
    assert params == [2024, "Cardiology"]
    # Values go in params, never interpolated into the SQL string.
    assert "Cardiology" not in where


def test_drug_where_builds_parameterised_sql():
    where, params = kpis._drug_where(Filters(drug="Eliquis", region="West"), 2023)
    assert params == [2023, "Eliquis", "West"]
    assert "Eliquis" not in where


def test_where_clauses_are_empty_without_filters():
    where, params = kpis._provider_where(Filters())
    assert where == "" and params == []


def test_pct_change_arithmetic():
    assert kpis._pct_change(110, 100) == pytest.approx(0.10)
    assert kpis._pct_change(90, 100) == pytest.approx(-0.10)
    assert np.isnan(kpis._pct_change(100, 0))


# ------------------------------------------------------------- warehouse --
@requires_warehouse
def test_headline_reconciles_with_the_warehouse(con):
    k = kpis.headline_kpis(con)
    row = con.execute(
        "SELECT SUM(total_claims), SUM(total_drug_cost), COUNT(DISTINCT npi) "
        "FROM fact_provider_year WHERE year = ?", [k.latest_year]).fetchone()
    assert k.total_claims == pytest.approx(float(row[0]), rel=1e-9)
    assert k.total_cost == pytest.approx(float(row[1]), rel=1e-9)
    assert k.prescribers == int(row[2])


@requires_warehouse
def test_cost_per_claim_is_internally_consistent(con):
    k = kpis.headline_kpis(con)
    assert k.cost_per_claim == pytest.approx(k.total_cost / k.total_claims, rel=1e-9)


@requires_warehouse
def test_growth_is_consistent_with_its_components(con):
    k = kpis.headline_kpis(con)
    prior = con.execute(
        "SELECT SUM(total_claims) FROM fact_provider_year WHERE year = ?",
        [k.prior_year]).fetchone()[0]
    assert k.claims_growth == pytest.approx(
        (k.total_claims - float(prior)) / float(prior), rel=1e-9)


@requires_warehouse
def test_generic_share_is_a_valid_fraction(con):
    k = kpis.headline_kpis(con)
    assert 0.0 <= k.generic_share <= 1.0
    # Part D is overwhelmingly generic; a value near zero would mean the
    # brand/generic comparison broke.
    assert k.generic_share > 0.5


@requires_warehouse
def test_specialty_filter_reduces_totals(con):
    everything = kpis.headline_kpis(con)
    specs = kpis.by_specialty(con, Filters(year=everything.latest_year), limit=1)
    top = specs.iloc[0]["specialty"]
    filtered = kpis.headline_kpis(con, Filters(specialty=top))
    assert filtered.total_claims < everything.total_claims
    assert filtered.prescribers < everything.prescribers


@requires_warehouse
def test_region_filter_reduces_totals(con):
    everything = kpis.headline_kpis(con)
    filtered = kpis.headline_kpis(con, Filters(region="West"))
    assert filtered.total_claims < everything.total_claims


@requires_warehouse
def test_drug_filter_uses_the_drug_grain(con):
    """A drug filter must not be silently ignored by a provider-grain query."""
    drugs = kpis.top_drugs(con, Filters(), limit=1)
    top = drugs.iloc[0]["brand_name"]
    filtered = kpis.headline_kpis(con, Filters(drug=top))
    everything = kpis.headline_kpis(con)
    assert filtered.total_claims < everything.total_claims
    assert filtered.total_claims == pytest.approx(
        float(drugs.iloc[0]["total_claims"]), rel=0.02)


@requires_warehouse
def test_regions_sum_to_the_national_total(con):
    k = kpis.headline_kpis(con)
    regions = kpis.by_region(con, Filters(year=k.latest_year))
    assert regions["total_claims"].sum() == pytest.approx(k.total_claims, rel=1e-9)


@requires_warehouse
def test_states_sum_to_the_national_total(con):
    k = kpis.headline_kpis(con)
    states = kpis.by_state(con, Filters(year=k.latest_year))
    # State is nullable in CMS, so the sum may fall marginally short.
    assert states["total_claims"].sum() == pytest.approx(k.total_claims, rel=0.01)


@requires_warehouse
def test_national_trend_covers_every_ingested_year(con, years):
    trend = kpis.national_trend(con)
    assert sorted(trend["year"].astype(int)) == years


@requires_warehouse
def test_trend_is_filterable_by_drug(con):
    drugs = kpis.top_drugs(con, Filters(), limit=1)
    trend = kpis.national_trend(con, Filters(drug=drugs.iloc[0]["brand_name"]))
    assert not trend.empty
    assert trend["total_claims"].sum() < kpis.national_trend(con)["total_claims"].sum()


@requires_warehouse
def test_filter_options_are_populated(con):
    opts = kpis.filter_options(con)
    assert len(opts["drugs"]) > 50
    assert len(opts["specialties"]) > 10
    assert "West" in opts["regions"]
    assert len(opts["years"]) >= 3


@requires_warehouse
def test_kpis_serialise_to_json(con):
    import json
    json.dumps(kpis.headline_kpis(con).to_dict(), default=str)
