"""ETL: validation framework behaviour and warehouse/view integrity."""
from __future__ import annotations

import duckdb
import pytest

from src import config as cfg
from src.etl import pipeline as etl
from src.etl import validation as v

from .conftest import requires_warehouse


@pytest.fixture()
def mem():
    con = duckdb.connect()
    yield con
    con.close()


# ------------------------------------------------ validation primitives --
def test_unique_key_detects_duplicates(mem):
    mem.execute("CREATE TABLE t AS SELECT * FROM (VALUES (1,1),(2,1),(2,2)) AS x(a,b)")
    assert not v.check_unique_key(mem, "t", ["a"]).passed
    assert v.check_unique_key(mem, "t", ["a", "b"]).passed


def test_non_negative_detects_negatives(mem):
    mem.execute("CREATE TABLE t AS SELECT * FROM (VALUES (1),(-2)) AS x(a)")
    assert not v.check_non_negative(mem, "t", ["a"]).passed


def test_null_rate_respects_tolerance(mem):
    mem.execute("CREATE TABLE t AS SELECT * FROM (VALUES (1),(NULL),(3),(4),(5),"
                "(6),(7),(8),(9),(10)) AS x(a)")
    assert v.check_null_rate(mem, "t", "a", tolerance=0.2).passed
    assert not v.check_null_rate(mem, "t", "a", tolerance=0.05).passed


def test_null_rate_records_the_metric_either_way(mem):
    mem.execute("CREATE TABLE t AS SELECT * FROM (VALUES (1),(NULL)) AS x(a)")
    assert v.check_null_rate(mem, "t", "a", tolerance=0.9).metric == pytest.approx(0.5)


def test_value_range_flags_implausible_magnitudes(mem):
    mem.execute("CREATE TABLE t AS SELECT * FROM (VALUES (5),(999999)) AS x(a)")
    assert not v.check_value_range(mem, "t", "a", 0, 1000).passed
    assert v.check_value_range(mem, "t", "a", 0, 10_000_000).passed


def test_year_coverage_reports_missing_years(mem):
    mem.execute("CREATE TABLE t AS SELECT * FROM (VALUES (2022),(2024)) AS x(year)")
    result = v.check_year_coverage(mem, "t", [2022, 2023, 2024])
    assert not result.passed and "2023" in result.detail


def test_monotonic_scale_detects_a_collapsed_year(mem):
    """A year that loaded partially shows up as a sudden volume collapse."""
    mem.execute("CREATE TABLE t AS SELECT * FROM (VALUES "
                "(2022, 1000),(2023, 1050),(2024, 50)) AS x(year, total_claims)")
    assert not v.check_monotonic_scale(mem, "t").passed


def test_monotonic_scale_accepts_normal_growth(mem):
    mem.execute("CREATE TABLE t AS SELECT * FROM (VALUES "
                "(2022, 1000),(2023, 1060),(2024, 1130)) AS x(year, total_claims)")
    assert v.check_monotonic_scale(mem, "t").passed


def test_report_separates_errors_from_warnings():
    r = v.ValidationReport()
    r.add(v.CheckResult("t", "ok", True))
    r.add(v.CheckResult("t", "warn", False, severity="warning"))
    assert r.ok and len(r.warnings) == 1 and not r.errors
    r.add(v.CheckResult("t", "bad", False))
    assert not r.ok and len(r.errors) == 1


def test_report_renders_a_frame():
    r = v.ValidationReport()
    r.add(v.CheckResult("t", "c", True, "detail", metric=0.5))
    df = r.to_frame()
    assert list(df.columns) == ["table", "check", "status", "detail", "metric"]


# --------------------------------------------------------- region mapping -
def test_region_case_sql_is_built_from_the_single_mapping(mem):
    """SQL and Python must never disagree about which region a state is in."""
    sql = etl._region_case("s")
    mem.execute("CREATE TABLE t AS SELECT * FROM (VALUES ('TX'),('NY'),('CA'),"
                "('PR'),('ZZ'),('QQ')) AS x(s)")
    rows = dict(mem.execute(f"SELECT s, {sql} FROM t").fetchall())
    assert rows["TX"] == cfg.region_for_state("TX") == "South"
    assert rows["NY"] == cfg.region_for_state("NY") == "Northeast"
    assert rows["PR"] == cfg.region_for_state("PR") == "Territories"
    assert rows["ZZ"] == "Unknown"
    assert rows["QQ"] == "Unknown"          # unmapped falls through safely


def test_pacific_territories_are_mapped():
    """Regression: PW and FM fell through the map and tripped a warning."""
    for code in ("PW", "FM", "MH"):
        assert cfg.region_for_state(code) == "Territories"


def test_cms_placeholder_codes_are_deliberately_unknown():
    for code in cfg.DELIBERATELY_UNKNOWN_STATES:
        assert cfg.region_for_state(code) == "Unknown"


def test_region_for_state_handles_messy_input():
    assert cfg.region_for_state(None) == "Unknown"
    assert cfg.region_for_state("") == "Unknown"
    assert cfg.region_for_state(" tx ") == "South"


# ------------------------------------------------------------- warehouse --
EXPECTED_VIEWS = [
    "fact_provider_year", "fact_drug_geo_year", "fact_drug_specialty_year",
    "dim_drug", "dim_specialty", "vw_drug_year", "vw_drug_region_year",
    "vw_national_year", "vw_provider_profile", "vw_region_year",
    "vw_specialty_year", "vw_state_year",
]


@requires_warehouse
@pytest.mark.parametrize("view", EXPECTED_VIEWS)
def test_view_is_queryable(con, view):
    con.execute(f"SELECT * FROM {view} LIMIT 1").df()


@requires_warehouse
def test_provider_year_grain_is_unique(con):
    assert v.check_unique_key(con, "fact_provider_year", ["npi", "year"]).passed


@requires_warehouse
def test_drug_geo_grain_is_unique(con):
    assert v.check_unique_key(
        con, "fact_drug_geo_year",
        ["brand_name", "generic_name", "state", "year"]).passed


@requires_warehouse
def test_rollups_reconcile(con):
    """Provider and drug rollups derive from the same rows and must agree."""
    result = etl._claims_reconcile(con)
    assert result.passed, result.detail


@requires_warehouse
def test_all_state_codes_are_mapped(con):
    assert etl._unmapped_regions(con).passed, etl._unmapped_regions(con).detail


@requires_warehouse
def test_generic_share_is_bounded(con):
    bad = con.execute("""
        SELECT COUNT(*) FROM fact_provider_year
        WHERE generic_share < 0 OR generic_share > 1.0001
    """).fetchone()[0]
    assert bad == 0


@requires_warehouse
def test_full_validation_passes(con):
    report = etl.validate(con)
    assert report.ok, "\n".join(str(e) for e in report.errors)


@requires_warehouse
def test_provider_profile_covers_the_latest_year(con):
    latest = con.execute("SELECT MAX(year) FROM fact_provider_year").fetchone()[0]
    n_profile = con.execute("SELECT COUNT(*) FROM vw_provider_profile").fetchone()[0]
    n_latest = con.execute(
        "SELECT COUNT(*) FROM fact_provider_year WHERE year = ?", [latest]).fetchone()[0]
    assert n_profile == n_latest


@requires_warehouse
def test_suppression_is_tracked_not_imputed(con):
    """CMS suppresses beneficiary counts of 1-10; that must be recorded."""
    total = con.execute(
        "SELECT SUM(suppressed_rows) FROM fact_provider_year").fetchone()[0]
    assert total > 0, "no suppression recorded - the flag may have been dropped"
