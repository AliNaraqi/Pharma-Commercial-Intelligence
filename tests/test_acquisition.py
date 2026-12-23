"""CMS acquisition: catalog parsing, year discovery, provenance."""
from __future__ import annotations

import json

import pytest

from src import config as cfg
from src.data_acquisition import cms


# ----------------------------------------------------- catalog parsing ----
def _entry(year: int, modified: str = "2025-01-01", fmt: str = "CSV",
           url: str = "https://example.gov/file.csv") -> dict:
    return {
        "title": f"{cfg.CMS_DATASET_TITLE} : {year}-12-31",
        "modified": modified,
        "distribution": [{"format": fmt, "downloadURL": url}],
    }


def test_discover_years_parses_titles():
    catalog = {"dataset": [_entry(2022), _entry(2023), _entry(2024)]}
    found = cms.discover_years(catalog)
    assert sorted(found) == [2022, 2023, 2024]
    assert found[2024].year == 2024
    assert found[2024].csv_url.endswith(".csv")


def test_discover_years_ignores_unrelated_datasets():
    catalog = {"dataset": [
        _entry(2024),
        {"title": "Medicare Part B Spending : 2024-12-31",
         "distribution": [{"format": "CSV", "downloadURL": "x.csv"}]},
        {"title": "Some Other Dataset", "distribution": []},
    ]}
    assert sorted(cms.discover_years(catalog)) == [2024]


def test_discover_years_skips_entries_without_csv():
    catalog = {"dataset": [_entry(2024, fmt="API")]}
    assert cms.discover_years(catalog) == {}


def test_discover_years_prefers_most_recent_vintage():
    """CMS republishes a year across release vintages; the newest must win."""
    catalog = {"dataset": [
        _entry(2023, modified="2024-06-04", url="https://example.gov/old.csv"),
        _entry(2023, modified="2025-09-09", url="https://example.gov/new.csv"),
    ]}
    found = cms.discover_years(catalog)
    assert found[2023].csv_url.endswith("new.csv")
    assert found[2023].modified == "2025-09-09"


def test_discover_years_handles_empty_catalog():
    assert cms.discover_years({"dataset": []}) == {}
    assert cms.discover_years({}) == {}


def test_year_spec_paths_are_derived_from_year():
    spec = cms.CMSYear(2024, "t", "https://x/y.csv", "2026-05-21")
    assert spec.csv_path.name == "part_d_2024.csv"
    assert spec.detail_parquet.name == "provider_drug_2024.parquet"
    assert spec.detail_parquet.parent == cfg.PARQUET_DIR


# --------------------------------------------------------- select clause --
def test_select_clause_drops_identifying_columns():
    """Prescriber names must never enter the Parquet store."""
    clause = cms._select_clause().lower()
    for banned in ("last_org_name", "first_name"):
        assert banned not in clause


def test_select_clause_keeps_analytical_columns():
    clause = cms._select_clause()
    for col in ("npi", "state", "specialty", "brand_name", "generic_name",
                "total_claims", "total_drug_cost", "benes_suppressed"):
        assert col in clause


def test_select_clause_uses_try_cast_for_numerics():
    """Suppressed cells are blank or flagged; a hard CAST would abort the load."""
    clause = cms._select_clause()
    assert clause.count("TRY_CAST") >= 5


def test_suppression_is_recorded_not_imputed():
    assert "benes_suppressed" in cms._select_clause()


# ------------------------------------------------------------ manifest ----
def _year(y: int) -> cms.CMSYear:
    return cms.CMSYear(y, f"Part D : {y}-12-31",
                       f"https://example.gov/{y}.csv", "2026-05-21")


def test_manifest_round_trips(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "PARQUET_DIR", tmp_path)
    (tmp_path / "provider_year_2024.parquet").touch()
    cms._write_manifest([2024], {2024: _year(2024)}, detail={2024})
    written = json.loads((tmp_path / "manifest.json").read_text())
    assert written["source"].startswith("U.S. Centers")
    assert written["years"]["2024"]["cms_modified"] == "2026-05-21"
    assert written["years"]["2024"]["detail_retained"] is True
    assert written["landing_page"] == cfg.CMS_LANDING_PAGE


def test_manifest_merges_across_incremental_ingests(tmp_path, monkeypatch):
    """Regression: a second ingest erased the first run's provenance.

    Ingest is incremental - adding a newly published year is a one-year job -
    so writing the manifest must merge rather than replace.
    """
    monkeypatch.setattr(cfg, "PARQUET_DIR", tmp_path)
    for y in (2023, 2024):
        (tmp_path / f"provider_year_{y}.parquet").touch()

    cms._write_manifest([2024], {2024: _year(2024)}, detail={2024})
    cms._write_manifest([2023], {2023: _year(2023)}, detail=set())

    years = cms.load_manifest()["years"]
    assert sorted(years) == ["2023", "2024"], "earlier provenance was lost"
    assert years["2024"]["detail_retained"] is True
    assert years["2023"]["detail_retained"] is False


def test_manifest_drops_years_no_longer_on_disk(tmp_path, monkeypatch):
    """The manifest describes what is present, not what was ever downloaded."""
    monkeypatch.setattr(cfg, "PARQUET_DIR", tmp_path)
    (tmp_path / "provider_year_2024.parquet").touch()
    cms._write_manifest([2024], {2024: _year(2024)}, detail={2024})

    (tmp_path / "provider_year_2023.parquet").touch()
    cms._write_manifest([2023], {2023: _year(2023)}, detail=set())
    assert sorted(cms.load_manifest()["years"]) == ["2023", "2024"]

    (tmp_path / "provider_year_2024.parquet").unlink()
    cms._write_manifest([2023], {2023: _year(2023)}, detail=set())
    assert sorted(cms.load_manifest()["years"]) == ["2023"]


def test_ingested_years_reads_rollups(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "PARQUET_DIR", tmp_path)
    for y in (2022, 2020, 2021):
        (tmp_path / f"provider_year_{y}.parquet").touch()
    assert cms.ingested_years() == [2020, 2021, 2022]


def test_ingest_rejects_unpublished_years(monkeypatch):
    monkeypatch.setattr(cms, "discover_years", lambda: {
        2024: cms.CMSYear(2024, "t", "u", "m")})
    with pytest.raises(ValueError, match="no published data"):
        cms.ingest(years=[1999])
