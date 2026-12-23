"""Commercial KPI layer over CMS Medicare Part D claims.

One module computes every headline number, so the dashboard, the printed run
summary, and the grounded LLM assistant can never disagree with each other.

All filters (drug, specialty, region, year) are applied here rather than in the
dashboard, which keeps filtered KPIs consistent with filtered charts and lets
the assistant answer questions about the user's current selection.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class Filters:
    """The dashboard's filter state, shared with the assistant."""
    drug: str = "All"
    specialty: str = "All"
    region: str = "All"
    year: int | None = None

    @property
    def active(self) -> dict[str, str]:
        out = {}
        for key in ("drug", "specialty", "region"):
            value = getattr(self, key)
            if value and value != "All":
                out[key] = value
        if self.year:
            out["year"] = str(self.year)
        return out

    def describe(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.active.items()) or "no filters (national, all drugs)"


@dataclass
class HeadlineKPIs:
    latest_year: int
    prior_year: int | None
    total_claims: float
    total_cost: float
    claims_growth: float
    cost_growth: float
    prescribers: int
    beneficiaries: float
    cost_per_claim: float
    generic_share: float
    distinct_drugs: int
    distinct_specialties: int
    forecast_claims_next_year: float
    forecast_cost_next_year: float
    forecast_growth: float
    years_covered: int

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------- filtering ---
def _provider_where(f: Filters, year: int | None = None) -> tuple[str, list]:
    """WHERE clause for provider-grain views (no drug dimension available)."""
    clauses, params = [], []
    if year is not None:
        clauses.append("year = ?")
        params.append(year)
    if f.specialty and f.specialty != "All":
        clauses.append("specialty = ?")
        params.append(f.specialty)
    if f.region and f.region != "All":
        clauses.append("region = ?")
        params.append(f.region)
    return (f"WHERE {' AND '.join(clauses)}" if clauses else ""), params


def _drug_where(f: Filters, year: int | None = None) -> tuple[str, list]:
    """WHERE clause for drug x geography grain."""
    clauses, params = [], []
    if year is not None:
        clauses.append("year = ?")
        params.append(year)
    if f.drug and f.drug != "All":
        clauses.append("brand_name = ?")
        params.append(f.drug)
    if f.region and f.region != "All":
        clauses.append("region = ?")
        params.append(f.region)
    return (f"WHERE {' AND '.join(clauses)}" if clauses else ""), params


def available_years(con) -> list[int]:
    return con.execute(
        "SELECT DISTINCT year FROM fact_provider_year ORDER BY year"
    ).df()["year"].astype(int).tolist()


def _effective_year(con, f: Filters) -> int:
    """The year a point-in-time view should use.

    Every point-in-time function resolves an unset year to the LATEST year
    rather than summing across all of them. Silently adding five years of
    claims into one "top drugs" figure would be indefensible on a KPI card,
    and it would disagree with headline_kpis, which has always used the latest
    year. Trends are the exception and deliberately span every year.
    """
    return f.year or max(available_years(con))


# ------------------------------------------------------------- headline ----
def headline_kpis(con, f: Filters | None = None) -> HeadlineKPIs:
    f = f or Filters()
    years = available_years(con)
    latest = f.year or max(years)
    prior = latest - 1 if (latest - 1) in years else None

    # A drug filter forces the drug-grain view, which carries no specialty
    # dimension; a specialty filter forces the provider-grain view, which
    # carries no drug dimension. The source is chosen accordingly so a filter
    # is never silently ignored.
    use_drug_grain = bool(f.drug and f.drug != "All")

    if use_drug_grain:
        where, params = _drug_where(f, latest)
        row = con.execute(f"""
            SELECT SUM(total_claims), SUM(total_drug_cost),
                   SUM(total_beneficiaries), SUM(prescribers),
                   COUNT(DISTINCT brand_name)
            FROM fact_drug_geo_year {where}
        """, params).fetchone()
        claims, cost, benes, prescribers, drugs = (
            float(row[0] or 0), float(row[1] or 0), float(row[2] or 0),
            int(row[3] or 0), int(row[4] or 0))
        generic_share = float(con.execute(f"""
            SELECT SUM(CASE WHEN LOWER(brand_name) = LOWER(generic_name)
                            THEN total_claims ELSE 0 END)
                   / NULLIF(SUM(total_claims), 0)
            FROM fact_drug_geo_year {where}
        """, params).fetchone()[0] or 0)
        specialties = 0
        if prior:
            pw, pp = _drug_where(f, prior)
            prow = con.execute(
                f"SELECT SUM(total_claims), SUM(total_drug_cost) "
                f"FROM fact_drug_geo_year {pw}", pp).fetchone()
        else:
            prow = (None, None)
    else:
        where, params = _provider_where(f, latest)
        row = con.execute(f"""
            SELECT SUM(total_claims), SUM(total_drug_cost),
                   SUM(total_beneficiaries), COUNT(DISTINCT npi),
                   COUNT(DISTINCT specialty),
                   SUM(generic_claims)::DOUBLE / NULLIF(SUM(total_claims), 0)
            FROM fact_provider_year {where}
        """, params).fetchone()
        claims, cost, benes = float(row[0] or 0), float(row[1] or 0), float(row[2] or 0)
        prescribers, specialties = int(row[3] or 0), int(row[4] or 0)
        generic_share = float(row[5] or 0)
        drugs = int(con.execute(
            "SELECT COUNT(*) FROM dim_drug").fetchone()[0] or 0)
        if prior:
            pw, pp = _provider_where(f, prior)
            prow = con.execute(
                f"SELECT SUM(total_claims), SUM(total_drug_cost) "
                f"FROM fact_provider_year {pw}", pp).fetchone()
        else:
            prow = (None, None)

    prior_claims = float(prow[0] or 0)
    prior_cost = float(prow[1] or 0)

    fc_claims, fc_cost = _forecast_totals(con, f)
    return HeadlineKPIs(
        latest_year=int(latest), prior_year=int(prior) if prior else None,
        total_claims=claims, total_cost=cost,
        claims_growth=_pct_change(claims, prior_claims),
        cost_growth=_pct_change(cost, prior_cost),
        prescribers=prescribers, beneficiaries=benes,
        cost_per_claim=(cost / claims) if claims else float("nan"),
        generic_share=generic_share, distinct_drugs=drugs,
        distinct_specialties=specialties,
        forecast_claims_next_year=fc_claims, forecast_cost_next_year=fc_cost,
        forecast_growth=_pct_change(fc_claims, claims),
        years_covered=len(years),
    )


def _forecast_totals(con, f: Filters) -> tuple[float, float]:
    try:
        clauses, params = [], []
        if f.drug and f.drug != "All":
            clauses.append("brand_name = ?")
            params.append(f.drug)
        if f.region and f.region != "All":
            clauses.append("region = ?")
            params.append(f.region)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        row = con.execute(
            f"SELECT SUM(forecast_claims), SUM(forecast_cost) "
            f"FROM forecast_future {where}", params).fetchone()
        return float(row[0] or 0), float(row[1] or 0)
    except Exception:
        return 0.0, 0.0


# ---------------------------------------------------------------- trends ---
def national_trend(con, f: Filters | None = None) -> pd.DataFrame:
    """Claims and cost by year under the current filters."""
    f = f or Filters()
    if f.drug and f.drug != "All":
        where, params = _drug_where(f)
        return con.execute(f"""
            SELECT year, SUM(total_claims) AS total_claims,
                   SUM(total_drug_cost) AS total_cost,
                   SUM(total_beneficiaries) AS beneficiaries
            FROM fact_drug_geo_year {where} GROUP BY 1 ORDER BY 1
        """, params).df()
    where, params = _provider_where(f)
    return con.execute(f"""
        SELECT year, SUM(total_claims) AS total_claims,
               SUM(total_drug_cost) AS total_cost,
               SUM(total_beneficiaries) AS beneficiaries,
               COUNT(DISTINCT npi) AS prescribers,
               SUM(generic_claims)::DOUBLE / NULLIF(SUM(total_claims), 0) AS generic_share
        FROM fact_provider_year {where} GROUP BY 1 ORDER BY 1
    """, params).df()


def top_drugs(con, f: Filters | None = None, limit: int = 20) -> pd.DataFrame:
    f = f or Filters()
    clauses, params = ["year = ?"], [_effective_year(con, f)]
    if f.region and f.region != "All":
        clauses.append("region = ?")
        params.append(f.region)
    if f.drug and f.drug != "All":
        clauses.append("brand_name = ?")
        params.append(f.drug)
    where = f"WHERE {' AND '.join(clauses)}"
    params.append(limit)
    return con.execute(f"""
        SELECT brand_name, generic_name,
               SUM(total_claims)        AS total_claims,
               SUM(total_drug_cost)     AS total_cost,
               SUM(total_beneficiaries) AS beneficiaries,
               SUM(total_drug_cost) / NULLIF(SUM(total_claims), 0) AS cost_per_claim
        FROM fact_drug_geo_year {where}
        GROUP BY 1, 2 ORDER BY total_claims DESC LIMIT ?
    """, params).df()


def drug_by_specialty(con, f: Filters | None = None, limit: int = 20) -> pd.DataFrame:
    """Which specialties write a given drug - only meaningful with a drug filter."""
    f = f or Filters()
    clauses, params = ["year = ?"], [_effective_year(con, f)]
    if f.drug and f.drug != "All":
        clauses.append("brand_name = ?")
        params.append(f.drug)
    if f.specialty and f.specialty != "All":
        clauses.append("specialty = ?")
        params.append(f.specialty)
    where = f"WHERE {' AND '.join(clauses)}"
    params.append(limit)
    return con.execute(f"""
        SELECT specialty, SUM(total_claims) AS total_claims,
               SUM(total_drug_cost) AS total_cost,
               SUM(prescribers) AS prescriber_rows
        FROM fact_drug_specialty_year {where}
        GROUP BY 1 ORDER BY total_claims DESC LIMIT ?
    """, params).df()


def by_region(con, f: Filters | None = None) -> pd.DataFrame:
    f = f or Filters()
    year = _effective_year(con, f)
    if f.drug and f.drug != "All":
        where, params = _drug_where(f, year)
        return con.execute(f"""
            SELECT region, SUM(total_claims) AS total_claims,
                   SUM(total_drug_cost) AS total_cost
            FROM fact_drug_geo_year {where} GROUP BY 1 ORDER BY total_claims DESC
        """, params).df()
    where, params = _provider_where(f, year)
    return con.execute(f"""
        SELECT region, SUM(total_claims) AS total_claims,
               SUM(total_drug_cost) AS total_cost,
               COUNT(DISTINCT npi) AS prescribers
        FROM fact_provider_year {where} GROUP BY 1 ORDER BY total_claims DESC
    """, params).df()


def by_state(con, f: Filters | None = None) -> pd.DataFrame:
    f = f or Filters()
    year = _effective_year(con, f)
    if f.drug and f.drug != "All":
        where, params = _drug_where(f, year)
        return con.execute(f"""
            SELECT state, SUM(total_claims) AS total_claims,
                   SUM(total_drug_cost) AS total_cost
            FROM fact_drug_geo_year {where} GROUP BY 1 ORDER BY total_claims DESC
        """, params).df()
    where, params = _provider_where(f, year)
    return con.execute(f"""
        SELECT state, SUM(total_claims) AS total_claims,
               SUM(total_drug_cost) AS total_cost,
               COUNT(DISTINCT npi) AS prescribers
        FROM fact_provider_year {where} GROUP BY 1 ORDER BY total_claims DESC
    """, params).df()


def by_specialty(con, f: Filters | None = None, limit: int = 25) -> pd.DataFrame:
    f = f or Filters()
    clauses, params = ["year = ?"], [_effective_year(con, f)]
    if f.specialty and f.specialty != "All":
        clauses.append("specialty = ?")
        params.append(f.specialty)
    where = f"WHERE {' AND '.join(clauses)}"
    params.append(limit)
    return con.execute(f"""
        SELECT specialty, SUM(total_claims) AS total_claims,
               SUM(total_drug_cost) AS total_cost,
               SUM(prescribers) AS prescribers,
               AVG(generic_share) AS generic_share
        FROM vw_specialty_year {where}
        GROUP BY 1 ORDER BY total_claims DESC LIMIT ?
    """, params).df()


def filter_options(con) -> dict[str, list]:
    """Values for the dashboard's filter controls.

    Drugs are capped to the 300 highest-volume brands: a select box with 3,000
    entries is unusable, and the tail is individually negligible.
    """
    drugs = con.execute("""
        SELECT brand_name FROM dim_drug
        ORDER BY lifetime_claims DESC LIMIT 300
    """).df()["brand_name"].tolist()
    specialties = con.execute("""
        SELECT specialty FROM dim_specialty ORDER BY total_claims DESC LIMIT 100
    """).df()["specialty"].tolist()
    regions = con.execute("""
        SELECT DISTINCT region FROM fact_provider_year ORDER BY 1
    """).df()["region"].tolist()
    return {"drugs": drugs, "specialties": specialties,
            "regions": regions, "years": available_years(con)}


def _pct_change(current: float, previous: float) -> float:
    return (current - previous) / previous if previous else float("nan")
