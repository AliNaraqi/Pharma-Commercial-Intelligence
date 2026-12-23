"""Acquire Medicare Part D prescriber data from CMS.

Source: U.S. Centers for Medicare & Medicaid Services, "Medicare Part D
Prescribers - by Provider and Drug". One dataset per calendar year, published
annually, free and public.

Ingest strategy
---------------
Each year's CSV is roughly 4 GB (~28M rows), so nothing is held in memory and
nothing large is kept on disk longer than it must be:

    stream CSV to a temp file
      -> DuckDB reads it, pruning to the 11 analytical columns
      -> write one Parquet file per year (typed, compressed)
      -> build the rollups every downstream module actually queries
      -> delete the CSV, and the detail Parquet for older years

Dataset URLs are resolved from the CMS catalog at runtime rather than
hard-coded, because CMS republishes every file under a new path at each annual
release - a hard-coded URL silently rots within a year.

Privacy
-------
These are aggregate provider-level claim counts. No patient-level data exists in
the source. Prescriber names are dropped on ingest; the NPI (a public provider
identifier) is retained as the join key. CMS suppresses beneficiary counts of
1-10, and that suppression is recorded rather than imputed.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import requests

from src import config as cfg

log = logging.getLogger(__name__)

_YEAR_RE = re.compile(r":\s*(\d{4})-\d{2}-\d{2}\s*$")
CHUNK_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class CMSYear:
    """A single published year of the Part D prescriber dataset."""
    year: int
    title: str
    csv_url: str
    modified: str

    @property
    def csv_path(self) -> Path:
        return cfg.CMS_RAW_DIR / f"part_d_{self.year}.csv"

    @property
    def detail_parquet(self) -> Path:
        return cfg.PARQUET_DIR / f"provider_drug_{self.year}.parquet"


# ------------------------------------------------------------- catalog -----
def fetch_catalog(force: bool = False, timeout: int = 120) -> dict:
    """Download (and cache) the CMS data.json catalog."""
    if cfg.CATALOG_CACHE.exists() and not force:
        age_days = (time.time() - cfg.CATALOG_CACHE.stat().st_mtime) / 86400
        if age_days < 7:
            return json.loads(cfg.CATALOG_CACHE.read_text())

    log.info("Fetching CMS data catalog …")
    resp = requests.get(cfg.CMS_CATALOG_URL, timeout=timeout)
    resp.raise_for_status()
    catalog = resp.json()
    cfg.CATALOG_CACHE.write_text(json.dumps(catalog))
    return catalog


def discover_years(catalog: dict | None = None) -> dict[int, CMSYear]:
    """Find every published year of the Part D prescriber-and-drug dataset.

    New annual releases are picked up automatically - this is what lets the
    adaptive layer notice that a new year exists without a code change.
    """
    # Explicit None check, not truthiness: an empty catalog passed deliberately
    # (a test, or a genuinely empty response) must not silently trigger a
    # network fetch of the real 18 MB catalog.
    if catalog is None:
        catalog = fetch_catalog()
    found: dict[int, CMSYear] = {}

    for entry in catalog.get("dataset", []):
        title = entry.get("title", "")
        if not title.startswith(cfg.CMS_DATASET_TITLE):
            continue
        match = _YEAR_RE.search(title)
        if not match:
            continue
        year = int(match.group(1))

        csv_url = next(
            (
                d.get("downloadURL")
                for d in entry.get("distribution", [])
                if (d.get("format") or "").upper() == "CSV" and d.get("downloadURL")
            ),
            None,
        )
        if not csv_url:
            continue

        # A year can appear more than once across release vintages; keep the
        # most recently modified entry.
        existing = found.get(year)
        modified = entry.get("modified", "")
        if existing is None or modified > existing.modified:
            found[year] = CMSYear(year=year, title=title, csv_url=csv_url,
                                  modified=modified)

    return dict(sorted(found.items()))


# ------------------------------------------------------------ download -----
def download_year(
    spec: CMSYear, force: bool = False, timeout: int = 60
) -> Path:
    """Stream one year's CSV to disk, resuming is not attempted - it retries."""
    target = spec.csv_path
    if target.exists() and not force and target.stat().st_size > 10_000_000:
        log.info("  %d CSV already present (%.1f GB)", spec.year,
                 target.stat().st_size / 1e9)
        return target

    tmp = target.with_suffix(".csv.part")
    log.info("  downloading %d from CMS …", spec.year)
    started = time.perf_counter()

    with requests.get(spec.csv_url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=CHUNK_BYTES):
                if chunk:
                    fh.write(chunk)

    tmp.replace(target)
    size_gb = target.stat().st_size / 1e9
    elapsed = time.perf_counter() - started
    log.info("  %d downloaded: %.2f GB in %.0fs (%.1f MB/s)",
             spec.year, size_gb, elapsed, size_gb * 1000 / max(elapsed, 1))
    return target


# ----------------------------------------------------------- conversion ----
def _select_clause() -> str:
    """Typed, renamed projection of the CMS columns we keep.

    Numeric columns arrive as text because suppressed cells are blank or carry
    a flag character, so each is cast with TRY_CAST: an unparseable cell becomes
    NULL instead of aborting a 28-million-row load.
    """
    return """
        CAST("Prscrbr_NPI" AS BIGINT)                      AS npi,
        NULLIF(TRIM("Prscrbr_City"), '')                   AS city,
        UPPER(NULLIF(TRIM("Prscrbr_State_Abrvtn"), ''))    AS state,
        NULLIF(TRIM("Prscrbr_Type"), '')                   AS specialty,
        NULLIF(TRIM("Brnd_Name"), '')                      AS brand_name,
        NULLIF(TRIM("Gnrc_Name"), '')                      AS generic_name,
        TRY_CAST("Tot_Clms"          AS BIGINT)            AS total_claims,
        TRY_CAST("Tot_30day_Fills"   AS DOUBLE)            AS total_30day_fills,
        TRY_CAST("Tot_Day_Suply"     AS BIGINT)            AS total_day_supply,
        TRY_CAST("Tot_Drug_Cst"      AS DOUBLE)            AS total_drug_cost,
        TRY_CAST("Tot_Benes"         AS BIGINT)            AS total_beneficiaries,
        -- CMS blanks Tot_Benes when the true count is 1-10. That is a known
        -- small cell, not an unknown value, and the distinction matters when
        -- summing beneficiaries.
        ("Tot_Benes" IS NULL OR TRIM("Tot_Benes") = '')    AS benes_suppressed
    """


def convert_year_to_parquet(
    spec: CMSYear, con: duckdb.DuckDBPyConnection, force: bool = False
) -> Path:
    """CSV -> pruned, typed, compressed Parquet for one year."""
    out = spec.detail_parquet
    if out.exists() and not force:
        log.info("  %d parquet already present", spec.year)
        return out

    log.info("  converting %d to parquet …", spec.year)
    started = time.perf_counter()
    con.execute(
        f"""
        COPY (
            SELECT {_select_clause()}, {spec.year} AS year
            FROM read_csv(
                '{spec.csv_path.as_posix()}',
                header = true,
                all_varchar = true,
                sample_size = -1,
                ignore_errors = true
            )
            WHERE "Prscrbr_NPI" IS NOT NULL
        )
        TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    log.info("  %d parquet written: %.2f GB in %.0fs", spec.year,
             out.stat().st_size / 1e9, time.perf_counter() - started)
    return out


# ------------------------------------------------------------- rollups -----
def build_rollups(spec: CMSYear, con: duckdb.DuckDBPyConnection) -> dict[str, Path]:
    """Aggregate one year into the three grains the platform actually queries.

    Rollups are tiny relative to the detail file, so they are retained for every
    year while provider x drug detail is kept only for recent years.
    """
    src = spec.detail_parquet.as_posix()
    paths: dict[str, Path] = {}

    # 1. Provider x year - the segmentation feature base.
    provider = cfg.PARQUET_DIR / f"provider_year_{spec.year}.parquet"
    con.execute(f"""
        COPY (
            SELECT
                npi, year,
                ANY_VALUE(specialty)                     AS specialty,
                ANY_VALUE(state)                         AS state,
                ANY_VALUE(city)                          AS city,
                SUM(total_claims)                        AS total_claims,
                SUM(total_30day_fills)                   AS total_30day_fills,
                SUM(total_day_supply)                    AS total_day_supply,
                SUM(total_drug_cost)                     AS total_drug_cost,
                SUM(total_beneficiaries)                 AS total_beneficiaries,
                COUNT(*)                                 AS distinct_drugs,
                COUNT(DISTINCT generic_name)             AS distinct_generics,
                -- A brand row whose brand equals its generic name is a generic
                -- dispense; the share is a core prescribing-behaviour signal.
                SUM(CASE WHEN LOWER(brand_name) = LOWER(generic_name)
                         THEN total_claims ELSE 0 END)   AS generic_claims,
                SUM(CASE WHEN benes_suppressed THEN 1 ELSE 0 END) AS suppressed_rows
            FROM read_parquet('{src}')
            GROUP BY npi, year
        ) TO '{provider.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    paths["provider_year"] = provider

    # 2. Drug x state x year - the forecasting grain.
    drug_geo = cfg.PARQUET_DIR / f"drug_geo_year_{spec.year}.parquet"
    con.execute(f"""
        COPY (
            SELECT
                brand_name, generic_name, state, year,
                SUM(total_claims)        AS total_claims,
                SUM(total_30day_fills)   AS total_30day_fills,
                SUM(total_day_supply)    AS total_day_supply,
                SUM(total_drug_cost)     AS total_drug_cost,
                SUM(total_beneficiaries) AS total_beneficiaries,
                COUNT(DISTINCT npi)      AS prescribers
            FROM read_parquet('{src}')
            WHERE brand_name IS NOT NULL AND state IS NOT NULL
            GROUP BY brand_name, generic_name, state, year
        ) TO '{drug_geo.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    paths["drug_geo_year"] = drug_geo

    # 3. Drug x specialty x year - therapeutic-area and targeting analysis.
    drug_spec = cfg.PARQUET_DIR / f"drug_specialty_year_{spec.year}.parquet"
    con.execute(f"""
        COPY (
            SELECT
                brand_name, generic_name, specialty, year,
                SUM(total_claims)        AS total_claims,
                SUM(total_drug_cost)     AS total_drug_cost,
                SUM(total_beneficiaries) AS total_beneficiaries,
                COUNT(DISTINCT npi)      AS prescribers
            FROM read_parquet('{src}')
            WHERE brand_name IS NOT NULL AND specialty IS NOT NULL
            GROUP BY brand_name, generic_name, specialty, year
        ) TO '{drug_spec.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    paths["drug_specialty_year"] = drug_spec

    return paths


def prune_year(spec: CMSYear, keep_detail: bool) -> None:
    """Delete the CSV always; delete detail Parquet unless this year is recent."""
    if spec.csv_path.exists():
        spec.csv_path.unlink()
        log.info("  %d CSV removed", spec.year)
    if not keep_detail and spec.detail_parquet.exists():
        spec.detail_parquet.unlink()
        log.info("  %d detail parquet pruned (rollups retained)", spec.year)


# ---------------------------------------------------------- orchestration --
def ingest(
    years: list[int] | None = None,
    detail_years: int = cfg.DETAIL_YEARS_RETAINED,
    force: bool = False,
    con: duckdb.DuckDBPyConnection | None = None,
) -> dict[int, dict[str, Path]]:
    """Download, convert, and roll up the requested years.

    Years already rolled up are skipped unless `force`, so re-running after a new
    CMS release costs one year of work rather than twelve.
    """
    available = discover_years()
    if not available:
        raise RuntimeError(
            "No Part D prescriber datasets found in the CMS catalog. "
            f"Check {cfg.CMS_LANDING_PAGE}"
        )

    wanted = sorted(years) if years else sorted(available)
    missing = [y for y in wanted if y not in available]
    if missing:
        raise ValueError(f"CMS has no published data for: {missing}. "
                         f"Available: {sorted(available)}")

    recent = set(sorted(wanted)[-detail_years:]) if detail_years else set()
    owns_con = con is None
    con = con or duckdb.connect()
    results: dict[int, dict[str, Path]] = {}

    try:
        for year in wanted:
            spec = available[year]
            rollup_marker = cfg.PARQUET_DIR / f"provider_year_{year}.parquet"
            needs_detail = year in recent and not spec.detail_parquet.exists()

            if rollup_marker.exists() and not force and not needs_detail:
                log.info("[%d] already ingested - skipping", year)
                results[year] = _existing_paths(year)
                continue

            log.info("[%d] ingesting (published %s)", year, spec.modified[:10])
            download_year(spec, force=force)
            convert_year_to_parquet(spec, con, force=force)
            results[year] = build_rollups(spec, con)
            prune_year(spec, keep_detail=year in recent)

        _write_manifest(wanted, available, recent)
    finally:
        if owns_con:
            con.close()

    return results


def _existing_paths(year: int) -> dict[str, Path]:
    return {
        name: cfg.PARQUET_DIR / f"{name}_{year}.parquet"
        for name in ("provider_year", "drug_geo_year", "drug_specialty_year")
        if (cfg.PARQUET_DIR / f"{name}_{year}.parquet").exists()
    }


def _write_manifest(years: list[int], available: dict[int, CMSYear],
                    detail: set[int]) -> None:
    """Record what was ingested, from where, and when - the provenance trail.

    MERGES with any existing manifest rather than replacing it. Ingest is
    incremental by design: adding a newly published year is a one-year job, and
    overwriting would silently erase the provenance of every year already on
    disk. (It did exactly that - a second run for 2020-2023 dropped the record
    of the 2024 ingest that preceded it.)
    """
    path = cfg.PARQUET_DIR / "manifest.json"
    manifest = load_manifest() if path.exists() else {}

    manifest.update({
        "source": "U.S. Centers for Medicare & Medicaid Services",
        "dataset": cfg.CMS_DATASET_TITLE,
        "landing_page": cfg.CMS_LANDING_PAGE,
        "last_ingest_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    entries = dict(manifest.get("years", {}))
    for y in years:
        entries[str(y)] = {
            "title": available[y].title,
            "csv_url": available[y].csv_url,
            "cms_modified": available[y].modified,
            "detail_retained": y in detail,
            "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    # Drop years whose rollups are no longer on disk, so the manifest describes
    # what is actually present rather than what was ever downloaded.
    on_disk = {str(y) for y in ingested_years()}
    manifest["years"] = {y: e for y, e in sorted(entries.items()) if y in on_disk}
    path.write_text(json.dumps(manifest, indent=2))


def load_manifest() -> dict:
    path = cfg.PARQUET_DIR / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {}


def ingested_years() -> list[int]:
    """Years with rollups on disk, newest last."""
    return sorted(
        int(p.stem.rsplit("_", 1)[1])
        for p in cfg.PARQUET_DIR.glob("provider_year_*.parquet")
    )
