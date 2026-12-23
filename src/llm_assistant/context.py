"""Builds the factual context the assistant is allowed to reason over.

Every number here is COMPUTED by the pipeline from CMS claims - SQL, the
forecaster, the segmentation model, the targeting engine, the drift monitor -
and rendered as text. The model never calculates anything itself; it reads,
selects, and explains. That is what makes its output checkable.

Context is FILTER-AWARE: whatever drug, specialty, region and year the user has
selected in the dashboard is applied to the figures before they reach the
model, so "why is this falling?" is answered about the data actually on screen.

Two rendering decisions exist for the benefit of a small local model:

* tables render one labelled line per row ("- Atorvastatin: claims=72,474,420,
  ...") rather than as a column grid, because a 3B model reliably mis-binds
  values to the wrong row when it has to track column position across lines;
* every "best / worst / largest" comparison is pre-resolved in a DIRECT ANSWERS
  block, because small models are far better at paraphrasing a stated
  conclusion than at deriving one by ranking rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src import kpis
from src.kpis import Filters


@dataclass
class ContextSection:
    name: str
    keywords: tuple[str, ...]
    body: str
    always_include: bool = False


# ----------------------------------------------------------- formatting ---
def _fmt_money(x: float) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    a = abs(x)
    if a >= 1e9:
        return f"${x / 1e9:.2f}B"
    if a >= 1e6:
        return f"${x / 1e6:.1f}M"
    if a >= 1e3:
        return f"${x / 1e3:.1f}K"
    return f"${x:,.0f}"


def _fmt_num(x: float) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    a = abs(x)
    if a >= 1e9:
        return f"{x / 1e9:.2f}B"
    if a >= 1e6:
        return f"{x / 1e6:.1f}M"
    if a >= 1e3:
        return f"{x / 1e3:.1f}K"
    return f"{x:,.0f}"


def _fmt_pct(x: float, signed: bool = True) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def _table(df: pd.DataFrame, cols: dict[str, str], limit: int = 10) -> str:
    """One labelled line per row - see the module docstring for why."""
    if df.empty:
        return "(no data for the current filters)"
    sub = df.head(limit)[list(cols)].rename(columns=cols)
    label_col = sub.columns[0]
    lines = []
    for row in sub.itertuples(index=False):
        values = dict(zip(sub.columns, row))
        label = values.pop(label_col)
        lines.append(f"- {label}: " + ", ".join(f"{k}={v}" for k, v in values.items()))
    return "\n".join(lines)


def _rank_line(df: pd.DataFrame, label_col: str, value_col: str, fmt,
               best: str = "max", noun: str = "") -> str:
    clean = df.dropna(subset=[value_col])
    if clean.empty:
        return ""
    idx = clean[value_col].idxmax() if best == "max" else clean[value_col].idxmin()
    row = clean.loc[idx]
    return f"- {noun}: {row[label_col]} ({fmt(row[value_col])})"


# ------------------------------------------------------------- sections ---
def build_sections(con, f: Filters | None = None) -> list[ContextSection]:
    f = f or Filters()
    sections = [
        _provenance_section(con, f),
        _headline_section(con, f),
        _direct_answers_section(con, f),
        _trend_section(con, f),
        _drug_section(con, f),
        _geography_section(con, f),
        _specialty_section(con, f),
        _forecast_section(con, f),
        _segment_section(con),
        _targeting_section(con),
        _adaptive_section(con),
    ]
    return [s for s in sections if s is not None]


def _provenance_section(con, f: Filters) -> ContextSection:
    years = kpis.available_years(con)
    return ContextSection(
        "provenance",
        ("source", "data", "where", "cms", "medicare", "reliable", "suppress"),
        always_include=True,
        body=(
            "DATA SOURCE: U.S. Centers for Medicare & Medicaid Services (CMS), "
            "'Medicare Part D Prescribers - by Provider and Drug'. Real "
            "prescription claims, published annually, covering years "
            f"{min(years)}-{max(years)}.\n"
            "SCOPE LIMITS, which apply to every figure below:\n"
            "- Medicare Part D only. It excludes commercial insurance, Medicaid, "
            "cash-pay, and Part B drugs, so it is NOT total US prescribing.\n"
            "- Counts are claims (fills), not patients and not units dispensed.\n"
            "- CMS suppresses beneficiary counts of 1-10, so beneficiary totals "
            "are understated.\n"
            "- Data is annual with a roughly 18-month publication lag.\n"
            f"CURRENT DASHBOARD FILTERS: {f.describe()}."
        ),
    )


def _headline_section(con, f: Filters) -> ContextSection:
    k = kpis.headline_kpis(con, f)
    prior = f"vs {k.prior_year}" if k.prior_year else "no prior year"
    lines = [
        f"HEADLINE METRICS for {k.latest_year} ({f.describe()}):",
        f"- Total claims: {_fmt_num(k.total_claims)} "
        f"({_fmt_pct(k.claims_growth)} {prior})",
        f"- Total drug cost: {_fmt_money(k.total_cost)} "
        f"({_fmt_pct(k.cost_growth)} {prior})",
        f"- Cost per claim: ${k.cost_per_claim:,.2f}",
        f"- Prescribers: {k.prescribers:,}",
        f"- Beneficiaries (understated by suppression): {_fmt_num(k.beneficiaries)}",
        f"- Generic share of claims: {_fmt_pct(k.generic_share, signed=False)}",
    ]
    if k.forecast_claims_next_year:
        lines.append(
            f"- Forecast for {k.latest_year + 1}: "
            f"{_fmt_num(k.forecast_claims_next_year)} claims "
            f"({_fmt_pct(k.forecast_growth)} vs {k.latest_year}), "
            f"{_fmt_money(k.forecast_cost_next_year)} at last year's cost per claim"
        )
    return ContextSection(
        "headline",
        ("total", "overall", "summary", "kpi", "how many", "claims", "cost",
         "spend", "growth", "performance"),
        "\n".join(lines), always_include=True,
    )


def _direct_answers_section(con, f: Filters) -> ContextSection:
    """Pre-resolved superlatives - the comparisons a small model gets wrong."""
    lines: list[str] = []

    drugs = kpis.top_drugs(con, f, limit=50)
    if not drugs.empty:
        lines.append(_rank_line(drugs, "brand_name", "total_claims",
                                lambda v: f"{_fmt_num(v)} claims", "max",
                                "Highest-volume drug"))
        lines.append(_rank_line(drugs, "brand_name", "total_cost", _fmt_money,
                                "max", "Highest-cost drug"))
        lines.append(_rank_line(drugs, "brand_name", "cost_per_claim",
                                lambda v: f"${v:,.2f} per claim", "max",
                                "Most expensive drug per claim"))

    regions = kpis.by_region(con, f)
    if not regions.empty:
        lines.append(_rank_line(regions, "region", "total_claims",
                                lambda v: f"{_fmt_num(v)} claims", "max",
                                "Highest-volume region"))
    states = kpis.by_state(con, f)
    if not states.empty:
        lines.append(_rank_line(states, "state", "total_claims",
                                lambda v: f"{_fmt_num(v)} claims", "max",
                                "Highest-volume state"))
    # Under a drug filter the specialty ranking MUST come from the drug-scoped
    # rollup. `by_specialty` reads vw_specialty_year, which has no drug
    # dimension and silently ignores the filter; quoting it here reported a
    # specialty's all-drug total as if it were the drug's - and because the
    # model is told to trust DIRECT ANSWERS above all, it repeated that number
    # verbatim.
    if f.drug and f.drug != "All":
        specs = kpis.drug_by_specialty(con, f, limit=100)
        noun = f"Specialty prescribing the most {f.drug}"
    else:
        specs = kpis.by_specialty(con, f, limit=100)
        noun = "Highest-volume specialty (all drugs)"
    if not specs.empty:
        lines.append(_rank_line(specs, "specialty", "total_claims",
                                lambda v: f"{_fmt_num(v)} claims", "max", noun))

    try:
        fm = con.execute("SELECT * FROM forecast_metrics").df()
        if not fm.empty:
            winner = fm.loc[fm["wape"].idxmin()]
            lines.append(
                f"- Most accurate forecasting model (lowest WAPE wins): "
                f"{winner['model']} (WAPE {winner['wape']:.2%})")
    except Exception:
        pass

    # The movers tables are computed nationally across every drug, so they are
    # only quoted when no drug filter narrows the question. Offering a
    # market-wide superlative under a single-drug filter invites exactly the
    # confusion this block exists to prevent.
    if not (f.drug and f.drug != "All"):
        try:
            growers = con.execute(
                "SELECT brand_name, claim_growth FROM shift_fastest_growing "
                "ORDER BY claim_growth DESC LIMIT 1").df()
            if not growers.empty:
                lines.append(f"- Fastest-growing drug year over year "
                             f"(all drugs): {growers.iloc[0]['brand_name']} "
                             f"({growers.iloc[0]['claim_growth']:+.1%})")
            decliners = con.execute(
                "SELECT brand_name, claim_growth FROM shift_fastest_declining "
                "ORDER BY claim_growth ASC LIMIT 1").df()
            if not decliners.empty:
                lines.append(f"- Fastest-declining drug year over year "
                             f"(all drugs): {decliners.iloc[0]['brand_name']} "
                             f"({decliners.iloc[0]['claim_growth']:+.1%})")
        except Exception:
            pass

    return ContextSection(
        "direct_answers",
        ("best", "worst", "highest", "lowest", "top", "most", "least", "which",
         "biggest", "largest", "fastest", "leader", "rank"),
        "DIRECT ANSWERS (pre-computed under the current filters; these "
        "comparisons are already resolved - quote them and do not re-rank the "
        "detail lines yourself):\n" + "\n".join(l for l in lines if l.strip(" -")),
        always_include=True,
    )


def _trend_section(con, f: Filters) -> ContextSection:
    trend = kpis.national_trend(con, f)
    if trend.empty:
        return ContextSection("trend", ("trend",), "TREND: no data for these filters.")
    disp = trend.assign(
        claims_f=trend["total_claims"].map(_fmt_num),
        cost_f=trend["total_cost"].map(_fmt_money),
    )
    cols = {"year": "year", "claims_f": "claims", "cost_f": "cost"}
    if "generic_share" in trend.columns:
        disp["gs"] = trend["generic_share"].map(lambda v: _fmt_pct(v, signed=False))
        cols["gs"] = "generic_share"
    first, last = trend.iloc[0], trend.iloc[-1]
    cagr = ((last["total_claims"] / first["total_claims"]) **
            (1 / max(len(trend) - 1, 1)) - 1) if first["total_claims"] else float("nan")
    return ContextSection(
        "trend",
        ("trend", "year", "over time", "history", "growth", "change", "declin",
         "rising", "falling", "cagr"),
        f"CLAIMS AND COST BY YEAR ({f.describe()}):\n"
        + _table(disp, cols, limit=15)
        + f"\n- Compound annual growth in claims across "
          f"{int(first['year'])}-{int(last['year'])}: {_fmt_pct(cagr)}",
    )


def _drug_section(con, f: Filters) -> ContextSection:
    drugs = kpis.top_drugs(con, f, limit=15)
    if drugs.empty:
        return ContextSection("drugs", ("drug",), "DRUGS: no data for these filters.")
    disp = drugs.assign(
        claims_f=drugs["total_claims"].map(_fmt_num),
        cost_f=drugs["total_cost"].map(_fmt_money),
        cpc_f=drugs["cost_per_claim"].map(lambda v: f"${v:,.2f}"),
    )
    return ContextSection(
        "drugs",
        ("drug", "brand", "generic", "medication", "product", "statin",
         "prescribed", "volume", "portfolio"),
        f"TOP DRUGS BY CLAIM VOLUME ({f.describe()}):\n" + _table(
            disp, {"brand_name": "drug", "generic_name": "generic",
                   "claims_f": "claims", "cost_f": "cost", "cpc_f": "cost_per_claim"},
            limit=15),
    )


def _geography_section(con, f: Filters) -> ContextSection:
    regions = kpis.by_region(con, f)
    states = kpis.by_state(con, f).head(10)
    body = [f"CLAIMS BY REGION ({f.describe()}):"]
    if not regions.empty:
        disp = regions.assign(
            claims_f=regions["total_claims"].map(_fmt_num),
            cost_f=regions["total_cost"].map(_fmt_money))
        body.append(_table(disp, {"region": "region", "claims_f": "claims",
                                  "cost_f": "cost"}))
    if not states.empty:
        disp = states.assign(
            claims_f=states["total_claims"].map(_fmt_num),
            cost_f=states["total_cost"].map(_fmt_money))
        body.append("\nTOP STATES:\n" + _table(
            disp, {"state": "state", "claims_f": "claims", "cost_f": "cost"}))
    return ContextSection(
        "geography",
        ("region", "state", "geograph", "where", "northeast", "south", "west",
         "midwest", "california", "texas", "florida", "territor"),
        "\n".join(body),
    )


def _specialty_section(con, f: Filters) -> ContextSection:
    """Specialty breakdown.

    When a drug filter is active this shows ONLY the drug-specific table.
    `vw_specialty_year` has no drug dimension, so the all-drug specialty
    rollup silently ignores a drug filter - presenting it under a heading that
    names the drug produced a confidently wrong answer in testing ("Family
    Practice prescribes Eliquis the most, with 371.1M claims", which is Family
    Practice's total across every drug). A context that mislabels its own
    numbers will mislead any model reading it, so the ambiguous table is
    removed rather than merely annotated.
    """
    if f.drug and f.drug != "All":
        by_drug = kpis.drug_by_specialty(con, f, limit=12)
        if by_drug.empty:
            return ContextSection(
                "specialty", ("specialty",),
                f"SPECIALTIES PRESCRIBING {f.drug}: no data for these filters.")
        d2 = by_drug.assign(
            claims_f=by_drug["total_claims"].map(_fmt_num),
            cost_f=by_drug["total_cost"].map(_fmt_money))
        body = (
            f"WHICH SPECIALTIES PRESCRIBE {f.drug} (claims for this drug only):\n"
            + _table(d2, {"specialty": "specialty", "claims_f": "claims",
                          "cost_f": "cost", "prescriber_rows": "prescribers"},
                     limit=12)
            + f"\n\nNOTE: these figures are {f.drug} claims only. Totals for a "
              "specialty across all drugs are a different and much larger number; "
              "do not confuse the two."
        )
        return ContextSection(
            "specialty",
            ("specialty", "specialit", "physician", "prescriber", "provider",
             "cardiolog", "family practice", "internal medicine", "nurse",
             "who prescribes", "doctor"),
            body,
        )

    specs = kpis.by_specialty(con, f, limit=12)
    if specs.empty:
        return ContextSection("specialty", ("specialty",), "SPECIALTIES: no data.")
    disp = specs.assign(
        claims_f=specs["total_claims"].map(_fmt_num),
        cost_f=specs["total_cost"].map(_fmt_money),
        gs_f=specs["generic_share"].map(lambda v: _fmt_pct(v, signed=False)),
    )
    body = (f"CLAIMS BY PRESCRIBER SPECIALTY, ALL DRUGS ({f.describe()}):\n"
            + _table(disp, {"specialty": "specialty", "claims_f": "claims",
                            "cost_f": "cost", "prescribers": "prescribers",
                            "gs_f": "generic_share"}, limit=12))
    return ContextSection(
        "specialty",
        ("specialty", "specialit", "physician", "prescriber", "provider",
         "cardiolog", "family practice", "internal medicine", "nurse",
         "who prescribes", "doctor"),
        body,
    )


def _forecast_section(con, f: Filters) -> ContextSection:
    try:
        metrics = con.execute("SELECT * FROM forecast_metrics").df().set_index("model")
        meta = con.execute(
            "SELECT MIN(year) AS y0, MAX(year) AS y1 FROM forecast_future").df()
    except Exception:
        return ContextSection("forecast", ("forecast",),
                              "FORECAST: not yet computed.")

    lines = [
        "FORECAST MODEL ACCURACY (chronological holdout of the most recent "
        "published year; XGBoost pooled across drug x state series):",
        "METRIC DEFINITIONS: MAE = mean absolute error (claims). RMSE = root "
        "mean squared error. WAPE = weighted absolute percentage error, i.e. "
        "total absolute error divided by total actual claims.",
        "NOTE ON DIRECTION: MAE, RMSE, WAPE and sMAPE are ERROR metrics - "
        "LOWER IS BETTER. A model with a lower WAPE is MORE accurate, not less.",
        "",
    ]
    for model in metrics.index:
        lines.append(
            f"- {model}: MAE={metrics.loc[model, 'mae']:,.0f}, "
            f"RMSE={metrics.loc[model, 'rmse']:,.0f}, "
            f"WAPE={metrics.loc[model, 'wape']:.2%}")

    baselines = metrics.drop(index="xgboost", errors="ignore")["wape"]
    if len(baselines):
        best, best_name = float(baselines.min()), str(baselines.idxmin())
        xgb_wape = float(metrics.loc["xgboost", "wape"])
        verdict = "more accurate than" if xgb_wape < best else "no better than"
        lines += ["", f"VERDICT: XGBoost (WAPE {xgb_wape:.2%}) is {verdict} the best "
                      f"baseline, {best_name} (WAPE {best:.2%}). Because lower WAPE is "
                      f"better, XGBoost changes forecast error by "
                      f"{(best - xgb_wape) / best:+.1%} relative to that baseline."]

    fc = con.execute("""
        SELECT brand_name, SUM(forecast_claims) AS claims,
               SUM(forecast_cost) AS cost
        FROM forecast_future GROUP BY 1 ORDER BY claims DESC LIMIT 10
    """).df()
    if not fc.empty:
        year = int(meta.iloc[0]["y1"])
        disp = fc.assign(c_f=fc["claims"].map(_fmt_num),
                         cost_f=fc["cost"].map(_fmt_money))
        lines += ["", f"FORECAST FOR {year} BY DRUG (top 10 by projected claims):",
                  _table(disp, {"brand_name": "drug", "c_f": "forecast_claims",
                                "cost_f": "forecast_cost"}, limit=10),
                  "",
                  "FORECAST CAVEAT: cost is projected by carrying the most recent "
                  "cost per claim forward; it is an assumption, not a price "
                  "forecast. Only one year ahead is projected, because annual "
                  "data gives few points per series."]
    return ContextSection(
        "forecast",
        ("forecast", "predict", "next year", "future", "projection", "outlook",
         "expect", "accuracy", "wape", "mae", "rmse", "model", "xgboost"),
        "\n".join(lines),
    )


def _segment_section(con) -> ContextSection:
    try:
        prof = con.execute(
            "SELECT * FROM segment_profiles ORDER BY claims_share DESC").df()
    except Exception:
        return ContextSection("segments", ("segment",), "SEGMENTS: not yet computed.")
    if prof.empty:
        return ContextSection("segments", ("segment",), "SEGMENTS: none produced.")

    lines = ["PRESCRIBER SEGMENTS (K-Means on prescribing behaviour, indexed "
             "against each prescriber's own specialty peers):"]
    for r in prof.itertuples(index=False):
        lines.append(
            f"- {r.segment_name}: {int(r.provider_count):,} prescribers "
            f"({r.share_of_providers:.1%} of panel, {r.claims_share:.1%} of claims, "
            f"{r.cost_share:.1%} of cost). Volume vs peers {r.claims_vs_peers:.2f}x, "
            f"cost per claim vs peers {r.cost_per_claim_vs_peers:.2f}x, "
            f"generic share {r.generic_share:.1%}, "
            f"YoY growth {r.yoy_growth:.2f}x, top specialty {r.top_specialty}. "
            f"{r.description}")
    return ContextSection(
        "segments",
        ("segment", "cluster", "prescriber type", "provider type", "profile",
         "behaviour", "behavior", "who are", "group"),
        "\n".join(lines),
    )


def _targeting_section(con) -> ContextSection:
    try:
        targets = con.execute("""
            SELECT target_drug, year, COUNT(*) AS targets,
                   SUM(headroom_claims) AS opportunity_claims,
                   SUM(opportunity_cost) AS opportunity_cost
            FROM prescriber_targets GROUP BY 1, 2
        """).df()
        top = con.execute("""
            SELECT specialty, state, total_claims, drug_claims, benchmark_claims,
                   headroom_claims, adopter_status
            FROM prescriber_targets ORDER BY headroom_claims DESC LIMIT 8
        """).df()
        elig = con.execute("SELECT * FROM targeting_eligibility").df()
    except Exception:
        return ContextSection("targeting", ("target",), "TARGETING: not yet computed.")
    if targets.empty:
        return ContextSection("targeting", ("target",), "TARGETING: no results.")

    row = targets.iloc[0]
    disp = top.assign(
        tc=top["total_claims"].map(_fmt_num),
        dc=top["drug_claims"].map(_fmt_num),
        bc=top["benchmark_claims"].map(lambda v: f"{v:,.0f}"),
        hc=top["headroom_claims"].map(lambda v: f"{v:,.0f}"))
    reject = elig.loc[elig["rule"] == "ALL_RULES", "rejection_rate"]

    return ContextSection(
        "targeting",
        ("target", "opportunity", "whitespace", "headroom", "prioriti",
         "which prescribers", "who should", "engage", "gap", "benchmark",
         "underprescrib", "recommend", "action"),
        f"PRESCRIBER TARGETING for {row['target_drug']} ({int(row['year'])}):\n"
        f"- {int(row['targets']):,} prescribers ranked by benchmarked whitespace\n"
        f"- Total opportunity: {_fmt_num(row['opportunity_claims'])} claims "
        f"({_fmt_money(row['opportunity_cost'])} at cohort cost per claim)\n"
        f"- {reject.iloc[0]:.1%} of specialty x volume-decile cohorts were excluded "
        f"as too small or too low-adoption to benchmark against\n\n"
        "TOP OPPORTUNITIES BY HEADROOM:\n"
        + _table(disp, {"specialty": "specialty", "state": "state",
                        "tc": "total_claims", "dc": "drug_claims",
                        "bc": "benchmark", "hc": "headroom",
                        "adopter_status": "status"}, limit=8)
        + "\n\nMETHOD CAVEAT: this is OPPORTUNITY SIZING, not response prediction. "
          "CMS contains no engagement, campaign, or outreach data, so no "
          "probability that a prescriber would respond to contact can be "
          "estimated. A large gap versus peers may reflect legitimate clinical "
          "differences in patient mix, not an addressable opportunity.",
    )


def _adaptive_section(con) -> ContextSection:
    try:
        drift = con.execute(
            "SELECT * FROM drift_metrics ORDER BY psi DESC").df()
    except Exception:
        drift = pd.DataFrame()

    lines = []
    if not drift.empty:
        base, curr = int(drift.iloc[0]["baseline_year"]), int(drift.iloc[0]["current_year"])
        lines.append(
            f"PRESCRIBING PATTERN DRIFT, {base} vs {curr} "
            f"(Population Stability Index; <0.10 stable, 0.10-0.25 moderate, "
            f">0.25 material):")
        disp = drift.assign(
            psi_f=drift["psi"].map(lambda v: f"{v:.3f}"),
            chg=drift["median_change"].map(_fmt_pct))
        lines.append(_table(disp, {"feature": "feature", "psi_f": "psi",
                                   "status": "status", "chg": "median_change"},
                            limit=10))
    try:
        growing = con.execute("""
            SELECT brand_name, claims, prior_claims, claim_growth
            FROM shift_fastest_growing ORDER BY claim_growth DESC LIMIT 8
        """).df()
        if not growing.empty:
            disp = growing.assign(
                c=growing["claims"].map(_fmt_num),
                g=growing["claim_growth"].map(_fmt_pct))
            lines.append("\nFASTEST-GROWING DRUGS YEAR OVER YEAR (base of 50k+ "
                         "prior claims):\n" + _table(
                             disp, {"brand_name": "drug", "c": "claims",
                                    "g": "growth"}, limit=8))
        declining = con.execute("""
            SELECT brand_name, claims, claim_growth
            FROM shift_fastest_declining ORDER BY claim_growth ASC LIMIT 8
        """).df()
        if not declining.empty:
            disp = declining.assign(
                c=declining["claims"].map(_fmt_num),
                g=declining["claim_growth"].map(_fmt_pct))
            lines.append("\nFASTEST-DECLINING DRUGS YEAR OVER YEAR:\n" + _table(
                disp, {"brand_name": "drug", "c": "claims", "g": "growth"}, limit=8))
    except Exception:
        pass

    if not lines:
        return ContextSection("adaptive", ("drift",), "ADAPTIVE MONITORING: not run.")
    return ContextSection(
        "adaptive",
        ("drift", "chang", "shift", "retrain", "stable", "monitor", "new data",
         "update", "pattern", "growing", "declining", "trend"),
        "\n".join(lines),
    )


# ------------------------------------------------------------- retrieval ---
def select_context(sections: list[ContextSection], question: str,
                   max_sections: int = 4) -> list[ContextSection]:
    q = question.lower()
    always = [s for s in sections if s.always_include]
    scored = [(sum(1 for kw in s.keywords if kw in q), s)
              for s in sections if not s.always_include]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    picked = [s for score, s in scored if score > 0][:max_sections]
    if not picked:
        wanted = {"trend", "drugs", "forecast", "segments"}
        picked = [s for _, s in scored if s.name in wanted][:max_sections]
    return always + picked


def render_context(con, question: str, f: Filters | None = None,
                   max_sections: int = 4) -> str:
    sections = select_context(build_sections(con, f), question, max_sections)
    return "\n\n".join(s.body for s in sections)


def full_context(con, f: Filters | None = None) -> str:
    return "\n\n".join(s.body for s in build_sections(con, f))
