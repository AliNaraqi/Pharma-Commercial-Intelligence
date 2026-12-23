"""ETL: CMS Parquet store -> validated DuckDB warehouse with analytic views.

The warehouse holds almost no data of its own. Views read the Parquet files in
place via `read_parquet`, so DuckDB prunes columns and row groups on every
query and the database file stays a few megabytes rather than tens of
gigabytes. That is also what makes adding a new CMS year cheap: drop in the
Parquet, recreate the views, and every downstream module sees the new year.
"""
from __future__ import annotations

import logging

import duckdb

from src import config as cfg
from src.data_acquisition import cms
from src.etl import validation as v

log = logging.getLogger(__name__)


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(cfg.DUCKDB_PATH), read_only=read_only)


def _glob(prefix: str) -> str:
    return (cfg.PARQUET_DIR / f"{prefix}_*.parquet").as_posix()


def _region_case(column: str = "state") -> str:
    """Inline SQL CASE mapping states to census regions.

    Built from the single mapping in config so SQL and Python can never drift
    apart on what region a state belongs to.
    """
    whens = "\n".join(
        f"            WHEN '{s}' THEN '{r}'" for s, r in cfg.STATE_TO_REGION.items()
    )
    return f"CASE {column}\n{whens}\n            ELSE 'Unknown' END"


# --------------------------------------------------------------- views -----
def build_views(con: duckdb.DuckDBPyConnection) -> None:
    years = cms.ingested_years()
    if not years:
        raise RuntimeError(
            "No ingested CMS years found. Run `python main.py ingest` first."
        )
    detail_years = sorted(
        int(p.stem.rsplit("_", 1)[1])
        for p in cfg.PARQUET_DIR.glob("provider_drug_*.parquet")
    )
    region = _region_case()

    # ---- base facts -------------------------------------------------------
    con.execute(f"""
    CREATE OR REPLACE VIEW fact_provider_year AS
    SELECT
        npi, year, specialty, state, city,
        {region} AS region,
        total_claims, total_30day_fills, total_day_supply, total_drug_cost,
        total_beneficiaries, distinct_drugs, distinct_generics,
        generic_claims, suppressed_rows,
        total_drug_cost / NULLIF(total_claims, 0)   AS cost_per_claim,
        generic_claims::DOUBLE / NULLIF(total_claims, 0) AS generic_share,
        total_day_supply::DOUBLE / NULLIF(total_claims, 0) AS days_per_claim
    FROM read_parquet('{_glob("provider_year")}');
    """)

    con.execute(f"""
    CREATE OR REPLACE VIEW fact_drug_geo_year AS
    SELECT
        brand_name, generic_name, state, year,
        {region} AS region,
        total_claims, total_30day_fills, total_day_supply, total_drug_cost,
        total_beneficiaries, prescribers,
        total_drug_cost / NULLIF(total_claims, 0) AS cost_per_claim
    FROM read_parquet('{_glob("drug_geo_year")}');
    """)

    con.execute(f"""
    CREATE OR REPLACE VIEW fact_drug_specialty_year AS
    SELECT brand_name, generic_name, specialty, year,
           total_claims, total_drug_cost, total_beneficiaries, prescribers
    FROM read_parquet('{_glob("drug_specialty_year")}');
    """)

    if detail_years:
        con.execute(f"""
        CREATE OR REPLACE VIEW fact_provider_drug AS
        SELECT npi, year, specialty, state, city,
               {region} AS region,
               brand_name, generic_name,
               total_claims, total_30day_fills, total_day_supply,
               total_drug_cost, total_beneficiaries, benes_suppressed
        FROM read_parquet('{_glob("provider_drug")}');
        """)

    # ---- dimensions -------------------------------------------------------
    con.execute("""
    CREATE OR REPLACE VIEW dim_drug AS
    SELECT brand_name, generic_name,
           SUM(total_claims)    AS lifetime_claims,
           SUM(total_drug_cost) AS lifetime_cost,
           MIN(year)            AS first_year,
           MAX(year)            AS last_year,
           COUNT(DISTINCT year) AS years_present,
           LOWER(brand_name) = LOWER(generic_name) AS is_generic
    FROM fact_drug_geo_year
    GROUP BY brand_name, generic_name;
    """)

    con.execute("""
    CREATE OR REPLACE VIEW dim_specialty AS
    SELECT specialty,
           COUNT(DISTINCT npi)  AS prescribers,
           SUM(total_claims)    AS total_claims,
           SUM(total_drug_cost) AS total_cost
    FROM fact_provider_year
    WHERE specialty IS NOT NULL
    GROUP BY specialty;
    """)

    # ---- national and regional time series (the forecasting grain) --------
    con.execute("""
    CREATE OR REPLACE VIEW vw_drug_year AS
    SELECT brand_name, generic_name, year,
           SUM(total_claims)        AS total_claims,
           SUM(total_30day_fills)   AS total_30day_fills,
           SUM(total_day_supply)    AS total_day_supply,
           SUM(total_drug_cost)     AS total_drug_cost,
           SUM(total_beneficiaries) AS total_beneficiaries,
           SUM(prescribers)         AS prescriber_rows,
           COUNT(DISTINCT state)    AS states
    FROM fact_drug_geo_year
    GROUP BY brand_name, generic_name, year;
    """)

    con.execute("""
    CREATE OR REPLACE VIEW vw_drug_region_year AS
    SELECT brand_name, generic_name, region, year,
           SUM(total_claims)    AS total_claims,
           SUM(total_drug_cost) AS total_drug_cost,
           SUM(prescribers)     AS prescriber_rows
    FROM fact_drug_geo_year
    GROUP BY brand_name, generic_name, region, year;
    """)

    con.execute("""
    CREATE OR REPLACE VIEW vw_national_year AS
    SELECT year,
           SUM(total_claims)          AS total_claims,
           SUM(total_drug_cost)       AS total_drug_cost,
           SUM(total_beneficiaries)   AS total_beneficiaries,
           COUNT(DISTINCT npi)        AS prescribers,
           SUM(generic_claims)::DOUBLE / NULLIF(SUM(total_claims), 0) AS generic_share,
           SUM(total_drug_cost) / NULLIF(SUM(total_claims), 0)        AS cost_per_claim
    FROM fact_provider_year
    GROUP BY year;
    """)

    # ---- provider profile: latest year plus own-history trajectory --------
    latest = max(years)
    con.execute(f"""
    CREATE OR REPLACE VIEW vw_provider_profile AS
    WITH latest AS (
        SELECT * FROM fact_provider_year WHERE year = {latest}
    ),
    prior AS (
        SELECT npi,
               total_claims    AS prior_claims,
               total_drug_cost AS prior_cost
        FROM fact_provider_year WHERE year = {latest - 1}
    ),
    history AS (
        SELECT npi,
               COUNT(DISTINCT year) AS years_active,
               MIN(year)            AS first_year,
               AVG(total_claims)    AS mean_claims,
               -- Volatility of a prescriber's own volume across years.
               STDDEV_SAMP(total_claims) / NULLIF(AVG(total_claims), 0) AS claims_cv
        FROM fact_provider_year GROUP BY npi
    )
    SELECT l.*,
           COALESCE(p.prior_claims, 0)  AS prior_claims,
           COALESCE(p.prior_cost, 0)    AS prior_cost,
           h.years_active, h.first_year, h.mean_claims,
           COALESCE(h.claims_cv, 0)     AS claims_cv,
           CASE WHEN COALESCE(p.prior_claims, 0) > 0
                THEN l.total_claims::DOUBLE / p.prior_claims END AS yoy_claims_ratio,
           l.total_claims - COALESCE(p.prior_claims, 0)          AS yoy_claims_delta
    FROM latest l
    LEFT JOIN prior p USING (npi)
    LEFT JOIN history h USING (npi);
    """)

    # ---- regional and specialty summaries for the dashboard ---------------
    con.execute("""
    CREATE OR REPLACE VIEW vw_region_year AS
    SELECT region, year,
           SUM(total_claims)    AS total_claims,
           SUM(total_drug_cost) AS total_drug_cost,
           COUNT(DISTINCT npi)  AS prescribers,
           SUM(total_drug_cost) / NULLIF(SUM(total_claims), 0) AS cost_per_claim
    FROM fact_provider_year
    GROUP BY region, year;
    """)

    con.execute("""
    CREATE OR REPLACE VIEW vw_specialty_year AS
    SELECT specialty, year,
           SUM(total_claims)    AS total_claims,
           SUM(total_drug_cost) AS total_drug_cost,
           COUNT(DISTINCT npi)  AS prescribers,
           SUM(generic_claims)::DOUBLE / NULLIF(SUM(total_claims), 0) AS generic_share
    FROM fact_provider_year
    WHERE specialty IS NOT NULL
    GROUP BY specialty, year;
    """)

    con.execute("""
    CREATE OR REPLACE VIEW vw_state_year AS
    SELECT state, year,
           SUM(total_claims)    AS total_claims,
           SUM(total_drug_cost) AS total_drug_cost,
           COUNT(DISTINCT npi)  AS prescribers
    FROM fact_provider_year
    WHERE state IS NOT NULL
    GROUP BY state, year;
    """)

    log.info("Views built over %d CMS years (%d-%d); detail years: %s",
             len(years), min(years), max(years), detail_years or "none")


# ------------------------------------------------------------ validate -----
def validate(con: duckdb.DuckDBPyConnection) -> v.ValidationReport:
    r = v.ValidationReport()
    years = cms.ingested_years()

    for table in ("fact_provider_year", "fact_drug_geo_year", "fact_drug_specialty_year"):
        r.add(v.check_not_empty(con, table))

    r.add(v.check_columns_present(con, "fact_provider_year",
          ["npi", "year", "specialty", "state", "region", "total_claims",
           "total_drug_cost", "generic_share"]))
    r.add(v.check_unique_key(con, "fact_provider_year", ["npi", "year"]))
    r.add(v.check_non_negative(con, "fact_provider_year",
          ["total_claims", "total_drug_cost", "distinct_drugs"]))
    r.add(v.check_year_coverage(con, "fact_provider_year", years))
    r.add(v.check_monotonic_scale(con, "fact_provider_year"))
    r.add(v.check_suppression_rate(con, "fact_provider_year"))

    # Real CMS files genuinely carry missing specialties and odd state codes;
    # these are quantified as warnings, not treated as load failures.
    r.add(v.check_null_rate(con, "fact_provider_year", "specialty", tolerance=0.05))
    r.add(v.check_null_rate(con, "fact_provider_year", "state", tolerance=0.02))
    r.add(v.check_null_rate(con, "fact_provider_year", "total_claims", tolerance=0.001,
                            severity="error"))

    # A single prescriber writing more than 2M claims in a year, or a cost per
    # claim above $500k, would indicate a parsing or unit error.
    r.add(v.check_value_range(con, "fact_provider_year", "total_claims", 0, 2_000_000))
    r.add(v.check_value_range(con, "fact_provider_year", "cost_per_claim", 0, 500_000))
    r.add(v.check_value_range(con, "fact_provider_year", "generic_share", 0, 1))

    r.add(v.check_unique_key(con, "fact_drug_geo_year",
                             ["brand_name", "generic_name", "state", "year"]))
    r.add(v.check_non_negative(con, "fact_drug_geo_year",
                               ["total_claims", "total_drug_cost"]))
    r.add(v.check_year_coverage(con, "fact_drug_geo_year", years))
    r.add(v.check_null_rate(con, "fact_drug_geo_year", "brand_name", tolerance=0.001,
                            severity="error"))

    r.add(_unmapped_regions(con))
    r.add(_claims_reconcile(con))
    return r


def _unmapped_regions(con) -> v.CheckResult:
    """State codes that fell through the region map entirely.

    CMS's own 'XX' and 'ZZ' placeholders map to Unknown on purpose, so
    filtering on region='Unknown' alone would report a permanent false
    positive. Only codes absent from the mapping are real gaps.
    """
    known = ", ".join(f"'{s}'" for s in sorted(cfg.STATE_TO_REGION))
    rows = con.execute(f"""
        SELECT DISTINCT state FROM fact_provider_year
        WHERE state IS NOT NULL AND state NOT IN ({known})
    """).df()["state"].tolist()
    return v.CheckResult(
        "fact_provider_year", "region_mapping", not rows,
        "all state codes mapped" if not rows
        else f"{len(rows)} unmapped codes: {rows[:8]}",
        severity="warning", metric=float(len(rows)),
    )


def _claims_reconcile(con) -> v.CheckResult:
    """Provider and drug rollups derive from the same rows and must agree.

    They are aggregated independently, so a mismatch means one rollup is built
    from a different or partial source - exactly the failure that would quietly
    skew every downstream number.
    """
    provider, drug = con.execute("""
        SELECT
          (SELECT SUM(total_claims) FROM fact_provider_year),
          (SELECT SUM(total_claims) FROM fact_drug_geo_year)
    """).fetchone()
    provider, drug = float(provider or 0), float(drug or 0)
    # The drug rollup drops rows with a null brand or state, so it is expected
    # to be slightly smaller; a gap beyond 2% is a real problem.
    gap = abs(provider - drug) / provider if provider else 1.0
    return v.CheckResult(
        "rollups", "claims_reconcile", gap <= 0.02,
        f"provider {provider:,.0f} vs drug {drug:,.0f} claims ({gap:.2%} gap)",
        severity="warning" if gap <= 0.05 else "error", metric=gap,
    )


def run_etl(strict: bool = True) -> v.ValidationReport:
    con = connect()
    try:
        build_views(con)
        report = validate(con)
        report.to_frame().to_csv(cfg.ARTIFACT_DIR / "validation_report.csv", index=False)
        if strict and not report.ok:
            raise ValueError("Data validation failed:\n"
                             + "\n".join(str(e) for e in report.errors))
    finally:
        con.close()
    return report
