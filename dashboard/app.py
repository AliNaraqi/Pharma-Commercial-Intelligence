"""Pharmaceutical Commercial Intelligence dashboard (Streamlit).

Real Medicare Part D prescribing claims from CMS. Six views: Overview,
Demand Forecast, Prescriber Segments, Targeting, Adaptive Monitoring, and the
local AI assistant.

Filters for drug, specialty, region and year live in the sidebar and apply to
every view AND to the AI assistant, so the assistant answers about the data the
user is actually looking at. Every figure is read from the DuckDB warehouse that
`main.py` produced - the dashboard computes no business logic of its own, so it
can never disagree with the pipeline or the assistant.

Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as cfg                      # noqa: E402
from src import kpis                               # noqa: E402
from src.kpis import Filters                       # noqa: E402
from src.data_acquisition import cms               # noqa: E402
from src.etl.pipeline import connect               # noqa: E402
from src.llm_assistant import assistant as ai      # noqa: E402

import theme as T                                  # noqa: E402

st.set_page_config(page_title="Part D Commercial Intelligence", page_icon="💊",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(T.CSS, unsafe_allow_html=True)


# --------------------------------------------------------------- data -----
@st.cache_resource
def _con():
    if not cfg.DUCKDB_PATH.exists():
        return None
    return connect(read_only=True)


@st.cache_data(ttl=600)
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = _con()
    return pd.DataFrame() if con is None else con.execute(sql, list(params)).df()


def _exists(name: str) -> bool:
    con = _con()
    if con is None:
        return False
    try:
        con.execute(f"SELECT 1 FROM {name} LIMIT 1")
        return True
    except Exception:
        return False


@st.cache_data(ttl=600)
def _filter_options() -> dict:
    return kpis.filter_options(_con())


# ------------------------------------------------------------ helpers -----
def money(x: float) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    a = abs(x)
    if a >= 1e9:
        return f"${x / 1e9:.2f}B"
    if a >= 1e6:
        return f"${x / 1e6:.1f}M"
    if a >= 1e3:
        return f"${x / 1e3:.0f}K"
    return f"${x:,.0f}"


def num(x: float) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    a = abs(x)
    if a >= 1e9:
        return f"{x / 1e9:.2f}B"
    if a >= 1e6:
        return f"{x / 1e6:.1f}M"
    if a >= 1e3:
        return f"{x / 1e3:.0f}K"
    return f"{x:,.0f}"


def pct(x: float, signed: bool = True) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def as_pct_points(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Scale fractional rates to percentage points for display.

    st.column_config.NumberColumn applies its printf format to the RAW value, so
    a fraction of 0.0608 under "%.2f%%" renders as "0.06%" rather than "6.08%".
    """
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].astype(float) * 100.0
    return out


def viz(title: str, subtitle: str = "") -> None:
    """Render a compact chart heading."""
    st.markdown(T.section(title, subtitle), unsafe_allow_html=True)


def _index_of(options: list, value, default: int = 0) -> int:
    """Index of `value` in `options`, falling back when it is absent."""
    try:
        return options.index(value)
    except (ValueError, TypeError):
        return default


def sidebar_filters() -> Filters:
    """Filter controls, with their state mirrored into the URL.

    Reading the selection back from `st.query_params` makes any view
    shareable and deep-linkable - paste a colleague the exact drug, specialty,
    region and year you are looking at, rather than describing it.
    """
    opts = _filter_options()
    qp = st.query_params

    st.sidebar.markdown("### Filters")
    drugs = ["All"] + opts["drugs"]
    specialties = ["All"] + opts["specialties"]
    regions = ["All"] + opts["regions"]
    years = opts["years"]

    drug = st.sidebar.selectbox(
        "Drug (brand)", drugs, index=_index_of(drugs, qp.get("drug")),
        help="Top 300 brands by lifetime claim volume.")
    specialty = st.sidebar.selectbox(
        "Prescriber specialty", specialties,
        index=_index_of(specialties, qp.get("specialty")))
    region = st.sidebar.selectbox(
        "Region", regions, index=_index_of(regions, qp.get("region")))
    try:
        year_default = _index_of(years, int(qp.get("year")), len(years) - 1)
    except (TypeError, ValueError):
        year_default = len(years) - 1
    year = st.sidebar.selectbox("Year", years, index=year_default)

    f = Filters(drug=drug, specialty=specialty, region=region, year=int(year))
    _sync_url(f)
    if f.active:
        st.sidebar.caption(f"Active: {f.describe()}")
    return f


def _sync_url(f: Filters) -> None:
    """Write the active selection back to the URL, omitting defaults."""
    params = {"view": st.session_state.get("view", "Overview")}
    for key in ("drug", "specialty", "region"):
        value = getattr(f, key)
        if value and value != "All":
            params[key] = value
    if f.year:
        params["year"] = str(f.year)
    if dict(st.query_params) != params:
        st.query_params.clear()
        st.query_params.update(params)


def _filter_note(f: Filters) -> None:
    if f.drug != "All" and f.specialty != "All":
        st.info(
            f"**{f.drug}** is filtered at drug grain and **{f.specialty}** at "
            "prescriber grain. CMS publishes these as separate rollups, so KPI "
            "cards follow the drug filter; the specialty breakdown below applies "
            "both.", icon="ℹ️",
        )


# ============================================================== pages =====
def page_overview(f: Filters) -> None:
    st.subheader("Medicare Part D commercial overview")
    _filter_note(f)
    con = _con()
    k = kpis.headline_kpis(con, f)

    c = st.columns(5)
    c[0].metric(f"Claims · {k.latest_year}", num(k.total_claims), pct(k.claims_growth))
    c[1].metric("Drug cost", money(k.total_cost), pct(k.cost_growth))
    c[2].metric("Cost per claim", f"${k.cost_per_claim:,.0f}")
    c[3].metric("Prescribers", num(k.prescribers))
    c[4].metric("Generic share", pct(k.generic_share, signed=False))

    st.divider()
    left, right = st.columns([3, 2], gap="large")
    with left:
        viz("Claims by year",
            "Solid line is published CMS data; the dashed arm is the model's "
            "one-year projection.")
        trend = kpis.national_trend(con, f)
        fig = go.Figure()
        if not trend.empty:
            fig.add_trace(go.Scatter(
                x=trend["year"], y=trend["total_claims"], name="Actual",
                mode="lines+markers", line=dict(color=T.SERIES_1, width=2),
                marker=dict(size=8, color=T.SERIES_1,
                            line=dict(width=2, color=T.SURFACE)),
                hovertemplate="<b>%{x}</b><br>%{y:,.0f} claims<extra></extra>"))
        fut = _future_trend(f)
        if not fut.empty and not trend.empty:
            bridge = pd.concat([trend.tail(1)[["year", "total_claims"]], fut],
                               ignore_index=True)
            fig.add_trace(go.Scatter(
                x=bridge["year"], y=bridge["total_claims"], name="Forecast",
                mode="lines+markers",
                line=dict(color=T.SERIES_2, width=2, dash="dash"),
                marker=dict(size=8, color=T.SERIES_2,
                            line=dict(width=2, color=T.SURFACE)),
                hovertemplate="<b>%{x}</b><br>%{y:,.0f} forecast<extra></extra>"))
            # Direct-label the endpoint only: the one value a reader looks for.
            tip = bridge.iloc[-1]
            fig.add_annotation(
                x=tip["year"], y=tip["total_claims"], text=num(tip["total_claims"]),
                showarrow=False, yshift=18, font=dict(color=T.SERIES_2, size=12))
        fig.update_xaxes(dtick=1)
        all_y = list(trend["total_claims"]) + (
            list(fut["total_claims"]) if not fut.empty else [])
        T.compact_axis(fig, "y", all_y)
        st.plotly_chart(T.style(fig, height=330, legend=True),
                        use_container_width=True)

    with right:
        viz("Top drugs by claims", f"{k.latest_year}, ranked by fill volume.")
        drugs = kpis.top_drugs(con, f, limit=10)
        if not drugs.empty:
            st.plotly_chart(
                T.ranked_bar(drugs, "total_claims", "brand_name",
                             value_fmt=num, suffix=" claims"),
                use_container_width=True)

    a, b = st.columns(2, gap="large")
    with a:
        viz("Claims by region", "US census regions.")
        reg = kpis.by_region(con, f)
        if not reg.empty:
            st.plotly_chart(
                T.ranked_bar(reg, "total_claims", "region", value_fmt=num, suffix=" claims"),
                use_container_width=True)
    with b:
        viz("Claims by prescriber specialty", "Top 10 by fill volume.")
        spec = kpis.by_specialty(con, f, limit=10)
        if not spec.empty:
            st.plotly_chart(
                T.ranked_bar(spec, "total_claims", "specialty", value_fmt=num, suffix=" claims"),
                use_container_width=True)

    viz("Drug detail", "Sortable; click a column header to re-rank.")
    drugs = kpis.top_drugs(con, f, limit=50)
    if not drugs.empty:
        st.dataframe(
            drugs.rename(columns={
                "brand_name": "Brand", "generic_name": "Generic",
                "total_claims": "Claims", "total_cost": "Cost",
                "beneficiaries": "Beneficiaries", "cost_per_claim": "Cost/claim"}),
            use_container_width=True, hide_index=True, height=320,
            column_config={
                "Claims": st.column_config.NumberColumn(format="%d"),
                "Cost": st.column_config.NumberColumn(format="$%d"),
                "Beneficiaries": st.column_config.NumberColumn(format="%d"),
                "Cost/claim": st.column_config.NumberColumn(format="$%.2f"),
            })

    with st.expander("Data source, scope limits, and validation"):
        manifest = cms.load_manifest()
        st.markdown(
            f"**Source:** {manifest.get('source', 'CMS')} — "
            f"*{manifest.get('dataset', 'Medicare Part D Prescribers')}*  \n"
            f"[CMS landing page]({cfg.CMS_LANDING_PAGE})")
        st.markdown(
            "**Scope limits that apply to every figure on this dashboard:**\n"
            "- Medicare Part D only — excludes commercial insurance, Medicaid, "
            "cash-pay and Part B drugs. This is *not* total US prescribing.\n"
            "- Counts are **claims (fills)**, not patients and not units dispensed.\n"
            "- CMS suppresses beneficiary counts of 1–10, so beneficiary totals "
            "are understated.\n"
            "- Published annually with roughly an 18-month lag.")
        path = cfg.ARTIFACT_DIR / "validation_report.csv"
        if path.exists():
            rep = pd.read_csv(path)
            failed = rep[rep["status"] != "pass"]
            if failed.empty:
                st.success(f"All {len(rep)} validation checks passed.")
            else:
                st.warning(f"{len(failed)} of {len(rep)} checks flagged "
                           "(warnings are expected on real published data).")
            st.dataframe(rep, use_container_width=True, hide_index=True)


def _future_trend(f: Filters) -> pd.DataFrame:
    """Forecast totals under the active drug/region filters."""
    if not _exists("forecast_future"):
        return pd.DataFrame()
    clauses, params = [], []
    if f.drug != "All":
        clauses.append("brand_name = ?")
        params.append(f.drug)
    if f.region != "All":
        clauses.append("region = ?")
        params.append(f.region)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return q(f"SELECT year, SUM(forecast_claims) AS total_claims "
             f"FROM forecast_future {where} GROUP BY 1 ORDER BY 1", tuple(params))


def page_forecast(f: Filters) -> None:
    st.subheader("Annual demand forecast")
    if not _exists("forecast_metrics"):
        st.info("No forecast yet. Run `python main.py`.")
        return

    m = q("SELECT * FROM forecast_metrics")
    xgb = m[m["model"] == "xgboost"].iloc[0]
    base = m[m["model"] != "xgboost"]
    best = base.loc[base["wape"].idxmin()]

    c = st.columns(4)
    c[0].metric("XGBoost WAPE", f"{xgb['wape']:.2%}",
                f"{(best['wape'] - xgb['wape']) / best['wape']:+.1%} vs baseline",
                help="Weighted absolute percentage error. Lower is better.")
    # Shown in full, not abbreviated: "1K" throws away the precision that makes
    # an error metric worth reading at all.
    c[1].metric("MAE", f"{xgb['mae']:,.0f}",
                help="Mean absolute error, claims per drug × state series.")
    c[2].metric("sMAPE", f"{xgb['smape']:.1%}")
    c[3].metric("Best baseline", str(best["model"]).replace("_", " "),
                f"{best['wape']:.2%}", delta_color="off")

    meta_path = cfg.ARTIFACT_DIR / "forecast_metrics.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        st.caption(
            f"Trained on {meta['train_years']}, held out {meta['holdout_years']} "
            "entirely. A pooled panel across drug × state series — annual data "
            "gives only a few points per series, so the model borrows strength "
            "across thousands of them rather than fitting each one.")

    st.divider()
    a, b = st.columns(2, gap="large")
    with a:
        viz("Model vs baselines", "WAPE — lower is better. The model is highlighted.")
        st.plotly_chart(
            T.highlight_bar(m, "wape", "model", winner="xgboost", value_fmt=lambda v: f"{v:.2%}", ascending=False),
            use_container_width=True)
    with b:
        viz("What drives the forecast", "Gain-based feature importance, top 10.")
        path = cfg.ARTIFACT_DIR / "forecast_feature_importance.csv"
        if path.exists():
            imp = pd.read_csv(path).head(10)
            st.plotly_chart(
                T.ranked_bar(imp, "gain", "feature", value_fmt=lambda v: f"{v:.2f}"),
                use_container_width=True)

    clause, params = ("WHERE brand_name = ?", (f.drug,)) if f.drug != "All" else ("", ())
    viz("Holdout accuracy", "Actual versus forecast on the held-out year, "
                            "top 15 drugs by volume.")
    ho = q(f"""
        SELECT brand_name, SUM(actual) AS actual, SUM(forecast) AS forecast,
               SUM(ABS(actual - forecast)) / NULLIF(SUM(actual), 0) AS wape
        FROM forecast_holdout {clause}
        GROUP BY 1 ORDER BY actual DESC LIMIT 15
    """, params)
    if not ho.empty:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=ho["brand_name"], y=ho["actual"], name="Actual",
            marker=dict(color=T.SERIES_1, line=dict(width=0)),
            hovertemplate="<b>%{x}</b><br>Actual %{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Bar(
            x=ho["brand_name"], y=ho["forecast"], name="Forecast",
            marker=dict(color=T.SERIES_2, line=dict(width=0)),
            hovertemplate="<b>%{x}</b><br>Forecast %{y:,.0f}<extra></extra>"))
        # 2px surface gap between adjacent fills rather than a drawn border.
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
        fig.update_xaxes(tickangle=-35, tickfont=dict(size=10))
        T.compact_axis(fig, "y", list(ho["actual"]) + list(ho["forecast"]))
        st.plotly_chart(T.style(fig, height=360, legend=True),
                        use_container_width=True)
        st.dataframe(
            as_pct_points(ho, ["wape"]).rename(columns={
                "brand_name": "Drug", "actual": "Actual", "forecast": "Forecast",
                "wape": "WAPE"}),
            use_container_width=True, hide_index=True, height=260,
            column_config={
                "Actual": st.column_config.NumberColumn(format="%d"),
                "Forecast": st.column_config.NumberColumn(format="%d"),
                "WAPE": st.column_config.NumberColumn(format="%.2f%%")})

    viz("Projection by drug", "Next year, ranked by projected claims.")
    fut = q(f"""
        SELECT brand_name, year, SUM(forecast_claims) AS claims,
               SUM(forecast_cost) AS cost
        FROM forecast_future {clause}
        GROUP BY 1, 2 ORDER BY claims DESC LIMIT 50
    """, params)
    if not fut.empty:
        st.dataframe(
            fut.rename(columns={"brand_name": "Drug", "year": "Year",
                                "claims": "Forecast claims", "cost": "Forecast cost"}),
            use_container_width=True, hide_index=True, height=300,
            column_config={
                "Year": st.column_config.NumberColumn(format="%d"),
                "Forecast claims": st.column_config.NumberColumn(format="%d"),
                "Forecast cost": st.column_config.NumberColumn(format="$%d")})
        st.caption(
            "Forecast cost carries the most recent cost per claim forward — an "
            "assumption, not a price forecast. Only one year ahead is projected.")


def _label_positions(x: pd.Series) -> list[str]:
    """Alternate label placement by x-ORDER, not row order.

    Collisions happen between points that are near each other on the axis, so
    the alternation has to follow the sorted order; alternating by dataframe
    index leaves genuine neighbours sharing a position. Points at the extremes
    are labelled inward so the text cannot run off the plot edge.
    """
    order = list(x.sort_values().index)
    positions: dict = {}
    for rank, idx in enumerate(order):
        if rank == 0:
            positions[idx] = "middle right"
        elif rank == len(order) - 1:
            positions[idx] = "middle left"
        else:
            positions[idx] = "top center" if rank % 2 else "bottom center"
    return [positions[i] for i in x.index]


def _trim_words(text: str, limit: int) -> str:
    """Shorten to roughly `limit` characters without splitting a word."""
    if len(text) <= limit:
        return text
    words = text.split()
    out = ""
    for word in words:
        if out and len(out) + 1 + len(word) > limit:
            break
        out = f"{out} {word}".strip()
    return out or text[:limit]


def _short(name: str, limit: int = 22) -> str:
    """Trim a segment label for use as a direct label on a chart."""
    name = name.replace(" Prescribers", "")
    return name if len(name) <= limit else name[: limit - 1] + "\u2026"


def page_segments(f: Filters) -> None:
    st.subheader("Prescriber segmentation")
    if not _exists("segment_profiles"):
        st.info("No segmentation yet. Run `python main.py`.")
        return

    prof = q("SELECT * FROM segment_profiles ORDER BY claims_share DESC")
    search_path = cfg.ARTIFACT_DIR / "segmentation_k_search.csv"
    search = pd.read_csv(search_path) if search_path.exists() else pd.DataFrame()

    c = st.columns(4)
    c[0].metric("Segments", len(prof))
    c[1].metric("Prescribers", num(int(prof["provider_count"].sum())))
    if not search.empty:
        c[2].metric("Silhouette", f"{search['silhouette'].max():.3f}",
                    help="Real prescribing behaviour overlaps heavily; ~0.25 is a "
                         "usable but soft structure, not a flawed fit.")
    c[3].metric("Largest segment", pct(prof["claims_share"].max(), signed=False),
                help="Share of total claims held by the largest segment.")

    st.caption(
        "Clustered on prescribing behaviour **indexed against each prescriber's "
        "own specialty peers**. Without that normalisation k-means mostly "
        "recovers specialty, which the data already tells us.")
    st.divider()

    left, right = st.columns([2, 3], gap="large")
    with left:
        viz("Prescribers vs claims",
            "Where a segment holds more claims than headcount, a few prescribers "
            "carry disproportionate volume.")
        melted = prof.assign(label=prof["segment_name"].map(_short))
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=melted["label"], x=melted["share_of_providers"], orientation="h",
            name="Share of prescribers",
            marker=dict(color=T.NEUTRAL_MARK, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>%{x:.1%} of prescribers<extra></extra>"))
        fig.add_trace(go.Bar(
            y=melted["label"], x=melted["claims_share"], orientation="h",
            name="Share of claims",
            marker=dict(color=T.SERIES_1, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>%{x:.1%} of claims<extra></extra>"))
        fig.update_layout(barmode="group", bargap=0.32, bargroupgap=0.1)
        fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=T.GRID)
        fig.update_yaxes(showgrid=False, tickfont=dict(size=10))
        st.plotly_chart(T.style(fig, height=420, legend=True, hover="closest",
                                ygrid=False), use_container_width=True)

    with right:
        viz("Segment positioning",
            "Volume against cost per claim, both indexed to the prescriber's own "
            "specialty peers. The crosshair marks 1.0 — typical for their field.")
        # One hue plus direct labels, not eight categorical hues: a scatter puts
        # every pair of colours side by side, where eight cannot stay
        # distinguishable under colour-vision deficiency. Labels carry identity.
        sizes = prof["claims_share"].clip(lower=0.004)
        fig = go.Figure(go.Scatter(
            x=prof["claims_vs_peers"], y=prof["cost_per_claim_vs_peers"],
            mode="markers+text",
            text=prof["segment_name"].map(lambda n: _short(n, 20)),
            textposition=_label_positions(prof["claims_vs_peers"]),
            textfont=dict(size=10, color=T.INK_SECONDARY),
            marker=dict(size=sizes, sizemode="area",
                        sizeref=float(sizes.max()) / 48**2, sizemin=7,
                        color=T.SERIES_1, opacity=0.85,
                        line=dict(width=2, color=T.SURFACE)),
            customdata=prof[["provider_count", "claims_share", "generic_share"]],
            hovertemplate=("<b>%{text}</b><br>Volume vs peers %{x:.2f}×"
                           "<br>Cost/claim vs peers %{y:.2f}×"
                           "<br>%{customdata[0]:,.0f} prescribers"
                           "<br>%{customdata[1]:.1%} of claims<extra></extra>")))
        fig.add_hline(y=1.0, line_color=T.AXIS, line_width=1)
        fig.add_vline(x=1.0, line_color=T.AXIS, line_width=1)
        # Log scales on both axes. These are RATIO indices against peers, so
        # 0.5x and 2x are equal and opposite deviations from typical and should
        # sit equidistant from the 1.0 crosshair - a linear axis puts 2x twice
        # as far from 1.0 as 0.5x. It also decompresses the cluster: one
        # segment at 11x was squeezing five others into the lower-left corner
        # until their labels overlapped into an illegible block.
        # Padded range so an edge label has room to sit inside the plot.
        lo = float(prof["claims_vs_peers"].min()) / 2.6
        hi = float(prof["claims_vs_peers"].max()) * 2.6
        fig.update_xaxes(title="Claim volume vs specialty peers  (log)",
                         type="log", showgrid=True, gridcolor=T.GRID,
                         range=[math.log10(lo), math.log10(hi)],
                         tickmode="array", tickvals=[0.25, 0.5, 1, 2, 4, 8, 16],
                         ticktext=["0.25×", "0.5×", "1×", "2×", "4×", "8×", "16×"])
        fig.update_yaxes(title="Cost per claim vs peers  (log)", type="log",
                         tickmode="array", tickvals=[0.5, 1, 2, 4, 8, 16],
                         ticktext=["0.5×", "1×", "2×", "4×", "8×", "16×"])
        st.plotly_chart(T.style(fig, height=430, hover="closest"),
                        use_container_width=True)
        st.caption("Bubble area is the segment's share of total claims. Both "
                   "axes are log-scaled so equal-and-opposite ratios sit "
                   "equidistant from the 1.0 crosshair.")

    viz("Segment profiles", "Every figure is an index against specialty peers "
                            "unless labelled otherwise.")
    show = as_pct_points(prof, ["share_of_providers", "claims_share", "cost_share",
                                "generic_share"])[
        ["segment_name", "provider_count", "share_of_providers", "claims_share",
         "cost_share", "claims_vs_peers", "cost_per_claim_vs_peers",
         "generic_share", "yoy_growth", "top_specialty", "description"]
    ].rename(columns={
        "segment_name": "Segment", "provider_count": "Prescribers",
        "share_of_providers": "% of panel", "claims_share": "% of claims",
        "cost_share": "% of cost", "claims_vs_peers": "Volume vs peers",
        "cost_per_claim_vs_peers": "Cost/claim vs peers",
        "generic_share": "Generic share", "yoy_growth": "YoY growth",
        "top_specialty": "Top specialty", "description": "Interpretation"})
    st.dataframe(
        show, use_container_width=True, hide_index=True, height=330,
        column_config={
            "Prescribers": st.column_config.NumberColumn(format="%d"),
            "% of panel": st.column_config.NumberColumn(format="%.1f%%"),
            "% of claims": st.column_config.NumberColumn(format="%.1f%%"),
            "% of cost": st.column_config.NumberColumn(format="%.1f%%"),
            "Volume vs peers": st.column_config.NumberColumn(format="%.2f"),
            "Cost/claim vs peers": st.column_config.NumberColumn(format="%.2f"),
            "Generic share": st.column_config.NumberColumn(format="%.1f%%"),
            "YoY growth": st.column_config.NumberColumn(format="%.2f"),
            "Interpretation": st.column_config.TextColumn(width="large")})

    if f.specialty != "All" and _exists("provider_segments"):
        viz(f"Segment mix within {f.specialty}", "Share of that specialty's claims.")
        mix = q("""
            SELECT segment_name, COUNT(*) AS prescribers, SUM(total_claims) AS claims
            FROM provider_segments WHERE specialty = ?
            GROUP BY 1 ORDER BY claims DESC
        """, (f.specialty,))
        if not mix.empty:
            # A ranked bar, not a pie: eight slices of similar size cannot be
            # compared by angle, and part-to-whole at a glance caps at ~6.
            mix["label"] = mix["segment_name"].map(_short)
            mix["share"] = mix["claims"] / mix["claims"].sum()
            st.plotly_chart(
                T.ranked_bar(mix, "share", "label", value_fmt=lambda v: f"{v:.1%}"),
                use_container_width=True)

    with st.expander("How many segments? (k selection)"):
        if not search.empty:
            st.caption(
                "Two separate scales, two separate charts — plotting them on one "
                "pair of axes would invent a relationship the data does not have. "
                "Silhouette is computed on a bounded random subsample; it is "
                "O(n²) and would not finish on 884,000 prescribers.")
            chosen = int(search.loc[search["silhouette"].idxmax(), "k"])
            k1, k2 = st.columns(2, gap="large")
            with k1:
                viz("Silhouette by k", "Higher is better. Selected k highlighted.")
                fig = go.Figure(go.Bar(
                    x=search["k"].astype(str), y=search["silhouette"],
                    marker=dict(color=[T.SERIES_2 if int(k) == chosen
                                       else T.NEUTRAL_MARK for k in search["k"]],
                                line=dict(width=0)),
                    text=[f"{v:.3f}" for v in search["silhouette"]],
                    textposition="outside",
                    textfont=dict(size=10, color=T.INK_SECONDARY),
                    hovertemplate="k=%{x}<br>silhouette %{y:.3f}<extra></extra>",
                    cliponaxis=False))
                fig.update_xaxes(title="k")
                fig.update_yaxes(range=[0, search["silhouette"].max() * 1.25])
                st.plotly_chart(T.style(fig, height=260, hover="closest"),
                                use_container_width=True)
            with k2:
                viz("Davies-Bouldin by k", "Lower is better.")
                fig = go.Figure(go.Bar(
                    x=search["k"].astype(str), y=search["davies_bouldin"],
                    marker=dict(color=[T.SERIES_2 if int(k) == chosen
                                       else T.NEUTRAL_MARK for k in search["k"]],
                                line=dict(width=0)),
                    text=[f"{v:.2f}" for v in search["davies_bouldin"]],
                    textposition="outside",
                    textfont=dict(size=10, color=T.INK_SECONDARY),
                    hovertemplate="k=%{x}<br>Davies-Bouldin %{y:.2f}<extra></extra>",
                    cliponaxis=False))
                fig.update_xaxes(title="k")
                fig.update_yaxes(range=[0, search["davies_bouldin"].max() * 1.25])
                st.plotly_chart(T.style(fig, height=260, hover="closest"),
                                use_container_width=True)


def page_targeting(f: Filters) -> None:
    st.subheader("Prescriber targeting — peer-benchmark opportunity")
    if not _exists("prescriber_targets"):
        st.info("No targeting output yet. Run `python main.py --drug \"<brand>\"`.")
        return

    meta = q("SELECT DISTINCT target_drug, year FROM prescriber_targets").iloc[0]
    st.warning(
        "**This is opportunity sizing, not response prediction.** CMS Part D "
        "contains no campaign, engagement or outreach data, so no probability "
        "that a prescriber would respond to contact can be estimated from it. "
        "These rankings measure how far a prescriber sits below statistically "
        "comparable peers — a gap that may reflect legitimate clinical "
        "differences in patient mix rather than an addressable opportunity.",
        icon="⚠️")

    tg = q("SELECT * FROM prescriber_targets")
    elig = q("SELECT * FROM targeting_eligibility")

    c = st.columns(4)
    # Truncating on a character count cuts mid-word ("Atorvastatin Calci");
    # trim on a word boundary instead, and keep the full name in the tooltip.
    drug_name = str(meta["target_drug"])
    c[0].metric("Target drug", _trim_words(drug_name, 16),
                f"{int(meta['year'])}", delta_color="off", help=drug_name)
    c[1].metric("Prescribers ranked", f"{len(tg):,}")
    c[2].metric("Opportunity", f"{num(tg['headroom_claims'].sum())} claims")
    c[3].metric("At cohort cost", money(tg["opportunity_cost"].sum()),
                help="Headroom valued at the cohort's median cost per claim.")

    st.divider()
    a, b = st.columns(2, gap="large")
    with a:
        viz("Opportunity by prescriber status",
            "Non-adopters write none of the drug; below-benchmark write some, "
            "but less than peers.")
        comp = tg.groupby("adopter_status", as_index=False).agg(
            headroom=("headroom_claims", "sum"))
        comp["label"] = comp["adopter_status"].str.replace("_", " ").str.capitalize()
        st.plotly_chart(
            T.ranked_bar(comp, "headroom", "label", value_fmt=num,
                         suffix=" claims"),
            use_container_width=True)
    with b:
        viz("Cohorts excluded as unbenchmarkable",
            "Specialty × volume-decile cohorts too small or too low-adoption to "
            "set a reliable benchmark.")
        rl = elig[elig["rule"] != "ALL_RULES"].copy()
        rl["label"] = rl["rule"].str.replace("_", " ").str.capitalize()
        st.plotly_chart(
            T.ranked_bar(rl, "rejection_rate", "label", color=T.SERIES_2,
                         value_fmt=lambda v: f"{v:.0%}"),
            use_container_width=True)

    viz("Top opportunities", "Filter the ranked list, then export it.")
    cols = st.columns(3)
    spec = cols[0].selectbox("Specialty", ["All"] + sorted(tg["specialty"].unique()))
    status = cols[1].selectbox("Status", ["All"] + sorted(tg["adopter_status"].unique()))
    region = cols[2].selectbox("Region", ["All"] + sorted(tg["region"].dropna().unique()))

    view = tg.copy()
    if spec != "All":
        view = view[view["specialty"] == spec]
    if status != "All":
        view = view[view["adopter_status"] == status]
    if region != "All":
        view = view[view["region"] == region]

    st.caption(f"{len(view):,} prescribers · {num(view['headroom_claims'].sum())} "
               f"claims of headroom")
    show = view.nlargest(300, "headroom_claims")[[
        "npi", "specialty", "state", "region", "volume_decile", "total_claims",
        "drug_claims", "benchmark_claims", "headroom_claims", "opportunity_cost",
        "adopter_status", "rationale"]].rename(columns={
            "npi": "NPI", "specialty": "Specialty", "state": "State",
            "region": "Region", "volume_decile": "Decile",
            "total_claims": "Total claims", "drug_claims": "Drug claims",
            "benchmark_claims": "Peer benchmark", "headroom_claims": "Headroom",
            "opportunity_cost": "Opportunity $", "adopter_status": "Status",
            "rationale": "Why"})
    st.dataframe(
        show, use_container_width=True, hide_index=True, height=380,
        column_config={
            "NPI": st.column_config.NumberColumn(format="%d"),
            "Total claims": st.column_config.NumberColumn(format="%d"),
            "Drug claims": st.column_config.NumberColumn(format="%d"),
            "Peer benchmark": st.column_config.NumberColumn(format="%.0f"),
            "Headroom": st.column_config.NumberColumn(format="%.0f"),
            "Opportunity $": st.column_config.NumberColumn(format="$%d"),
            "Why": st.column_config.TextColumn(width="large")})
    st.caption(
        "NPI is a public prescriber identifier published by CMS. Prescriber "
        "names are dropped at ingest and never stored by this platform.")
    st.download_button("Download target list (CSV)",
                       view.to_csv(index=False).encode(),
                       file_name=f"targets_{meta['target_drug']}.csv",
                       mime="text/csv")


def page_adaptive(f: Filters) -> None:
    st.subheader("Adaptive analytics — drift and retraining")
    path = cfg.ARTIFACT_DIR / "adaptive_report.json"
    if not path.exists():
        st.info("No monitoring run yet. Run `python main.py`.")
        return
    report = json.loads(path.read_text())
    rel, decision, health = report["release"], report["decision"], report["model_health"]

    c = st.columns(4)
    c[0].metric("Ingested through", str(rel["latest_ingested"]))
    c[1].metric("CMS published", str(rel["latest_published"]),
                "new data available" if rel["new_years"] else "up to date",
                delta_color="inverse" if rel["new_years"] else "off")
    c[2].metric("Model health", str(health.get("status", "unknown")).replace("_", " "))
    c[3].metric("Retraining", "indicated" if decision["should_retrain"] else "not needed",
                delta_color="off")

    if decision["should_retrain"]:
        st.warning("**Retraining indicated**\n\n"
                   + "\n".join(f"- {r}" for r in decision["reasons"]), icon="🔄")
    else:
        st.success("Inputs stable, model performing, and no new CMS release. "
                   "Retraining would churn the registry without improving anything.",
                   icon="✅")

    st.divider()
    viz("Input drift",
        "Population Stability Index, comparing the earliest ingested year with "
        "the latest using decile bins fixed from the baseline. "
        "Under 0.10 stable · 0.10–0.25 moderate · above 0.25 material.")
    drift = q("SELECT * FROM drift_metrics ORDER BY psi DESC") if _exists("drift_metrics") \
        else pd.DataFrame()
    if not drift.empty:
        data = drift.sort_values("psi")
        # Status colours, never series colours - and each bar carries its status
        # as text, so the meaning never rests on hue alone.
        # Status colour is RESERVED for a state worth acting on. When every
        # feature is stable, painting six saturated green bars spends the
        # attention channel on "nothing is wrong" - so stable recedes to the
        # neutral mark and only a moderate or material reading takes a status
        # hue. An alert then actually pops. The status word is printed on every
        # bar regardless, so meaning never rests on colour alone.
        colors = [T.NEUTRAL_MARK if s == "stable"
                  else T.STATUS[T.DRIFT_STATUS.get(s, "warning")]
                  for s in data["status"]]
        fig = go.Figure(go.Bar(
            x=data["psi"], y=data["feature"].str.replace("_", " "),
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.3f}  {s}" for v, s in zip(data["psi"], data["status"])],
            textposition="outside",
            textfont=dict(size=11, color=T.INK_SECONDARY),
            hovertemplate="<b>%{y}</b><br>PSI %{x:.3f}<extra></extra>",
            cliponaxis=False))
        fig.add_vline(x=cfg.DRIFT_PSI_WARN, line_color=T.STATUS["warning"],
                      line_width=1, opacity=0.6)
        fig.add_vline(x=cfg.DRIFT_PSI_ALERT, line_color=T.STATUS["critical"],
                      line_width=1, opacity=0.6)
        fig.update_xaxes(visible=False,
                         range=[0, max(float(data["psi"].max()) * 1.9,
                                       cfg.DRIFT_PSI_ALERT * 1.15)])
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(T.style(fig, height=300, hover="closest", ygrid=False),
                        use_container_width=True)
        st.dataframe(
            as_pct_points(drift, ["median_change"]).rename(columns={
                "feature": "Feature", "psi": "PSI", "status": "Status",
                "baseline_year": "Baseline", "current_year": "Current",
                "baseline_median": "Baseline median",
                "current_median": "Current median",
                "median_change": "Median change"}),
            use_container_width=True, hide_index=True,
            column_config={
                "Baseline": st.column_config.NumberColumn(format="%d"),
                "Current": st.column_config.NumberColumn(format="%d"),
                "PSI": st.column_config.NumberColumn(format="%.3f"),
                "Median change": st.column_config.NumberColumn(format="%.1f%%")})

    viz("Where prescribing moved",
        "Year-over-year change, restricted to drugs with at least 50,000 prior "
        "claims so a small base cannot top the list.")
    a, b = st.columns(2, gap="large")
    with a:
        grow = q("SELECT * FROM shift_fastest_growing ORDER BY claim_growth DESC LIMIT 10") \
            if _exists("shift_fastest_growing") else pd.DataFrame()
        if not grow.empty:
            st.markdown('<div class="viz-sub">Fastest growing</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(
                T.diverging_bar(grow, "claim_growth", "brand_name", value_fmt=lambda v: f"{v:+.0%}"),
                use_container_width=True)
    with b:
        decl = q("SELECT * FROM shift_fastest_declining ORDER BY claim_growth ASC LIMIT 10") \
            if _exists("shift_fastest_declining") else pd.DataFrame()
        if not decl.empty:
            st.markdown('<div class="viz-sub">Fastest declining</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(
                T.diverging_bar(decl, "claim_growth", "brand_name", value_fmt=lambda v: f"{v:+.0%}"),
                use_container_width=True)

    if _exists("shift_specialty_shifts"):
        viz("Specialty mix shift", "Claim growth and change in generic share.")
        sp = q("SELECT * FROM shift_specialty_shifts ORDER BY claims DESC LIMIT 20")
        if not sp.empty:
            st.dataframe(
                as_pct_points(sp, ["claim_growth", "generic_share",
                                   "generic_share_delta"]).rename(columns={
                    "specialty": "Specialty", "claims": "Claims",
                    "prior_claims": "Prior claims", "claim_growth": "Claim growth",
                    "generic_share": "Generic share",
                    "generic_share_delta": "Generic share change"}),
                use_container_width=True, hide_index=True, height=320,
                column_config={
                    "Claims": st.column_config.NumberColumn(format="%d"),
                    "Prior claims": st.column_config.NumberColumn(format="%d"),
                    "Claim growth": st.column_config.NumberColumn(format="%.1f%%"),
                    "Generic share": st.column_config.NumberColumn(format="%.1f%%"),
                    "Generic share change": st.column_config.NumberColumn(format="%.2f%%")})


def page_assistant(f: Filters) -> None:
    st.subheader("Commercial AI assistant")
    con = _con()

    if ai.ollama_available():
        models = ai.available_models()
        st.success(f"Ollama connected · models: {', '.join(models) or 'none'}")
    else:
        st.warning(
            f"Ollama is not reachable at {cfg.OLLAMA_HOST}. Start it with "
            f"`ollama serve` and run `ollama pull {cfg.OLLAMA_MODEL}`. Questions "
            "still return the computed figures, just without a written answer.")

    st.info(f"**Answering for your current filters:** {f.describe()}", icon="🎯")
    st.caption(
        "Answers are grounded in figures computed from CMS claims under your "
        "active filters. The assistant is instructed not to calculate or invent "
        "numbers, and every reply is audited for two failure modes: figures "
        "absent from the context, and figures attached to the wrong entity. "
        "Commercial scope only — clinical questions are declined."
    )

    model = st.sidebar.selectbox(
        "Assistant model", ai.available_models() or [cfg.OLLAMA_MODEL],
        help="llama3.2 (3B) is fast; a larger local model reads tables more reliably.")

    examples = [
        "What is driving the claim volume trend for my current selection?",
        "Which drugs are growing fastest year over year, and which are declining?",
        "How accurate is the demand forecast and what does it project for next year?",
        "Which prescriber segments account for most of the cost, and why?",
        "Where are the largest peer-benchmark gaps, and what are the caveats?",
        "Has prescribing drifted enough to justify retraining the model?",
    ]
    choice = st.selectbox("Example questions", ["(write your own)"] + examples)
    default = "" if choice == "(write your own)" else choice
    question = st.text_area("Question", value=default, height=80,
                            placeholder="Ask about volumes, costs, forecasts, "
                                        "segments, targeting, or drift…")

    col_a, col_b = st.columns([1, 3])
    ask_clicked = col_a.button("Ask", type="primary", disabled=not question.strip())
    summary_clicked = col_b.button("Generate executive summary for these filters")

    reply = None
    if ask_clicked:
        with st.spinner("Composing a grounded answer from computed results…"):
            reply = ai.ask(con, question, filters=f, model=model)
    elif summary_clicked:
        with st.spinner("Summarising your current selection…"):
            reply = ai.summarise_insights(con, filters=f, model=model)

    if reply is None:
        return

    if reply.refused:
        st.error(reply.answer)
    else:
        st.markdown(reply.answer)

    cols = st.columns(4)
    cols[0].metric("Latency", f"{reply.latency_s:.1f}s")
    cols[1].metric("Model", reply.model)
    cols[2].metric("Context", f"{reply.context_chars:,} chars")
    cols[3].metric("Grounding", pct(reply.grounding.grounding_rate, signed=False))

    issues = reply.grounding.issues()
    if issues:
        st.error("**Grounding audit flagged this answer:**\n\n"
                 + "\n".join(f"- {i}" for i in issues))
        st.caption("Treat flagged answers as unreliable and check the dashboard "
                   "tabs for the authoritative numbers.")
    elif not reply.refused and not reply.degraded:
        st.success("Grounding audit passed: every figure traces to a computed result.")

    with st.expander("Show the exact context the model was given"):
        from src.llm_assistant import context as ctxmod
        st.code(ctxmod.render_context(con, question or "summary", f), language="text")


# ================================================================ main ====
def main() -> None:
    st.sidebar.markdown(
        "<div style='font-size:1.05rem;font-weight:650;letter-spacing:-0.01em;"
        "line-height:1.3;margin-bottom:2px;'>💊 Part D Commercial Intelligence</div>"
        "<div style='font-size:0.72rem;color:#898781;line-height:1.45;'>"
        "Real CMS Medicare Part D claims<br>Fully local · no cloud services</div>",
        unsafe_allow_html=True)
    st.sidebar.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    if _con() is None:
        st.error(
            f"No warehouse found at `{cfg.DUCKDB_PATH}`.\n\n"
            "Build it first (downloads ~20 GB from CMS on the first run):\n"
            "```bash\npython main.py\n```")
        st.stop()

    pages = {
        "Overview": page_overview,
        "Demand forecast": page_forecast,
        "Prescriber segments": page_segments,
        "Targeting": page_targeting,
        "Adaptive monitoring": page_adaptive,
        "AI assistant": page_assistant,
    }
    requested = st.query_params.get("view")
    page = st.sidebar.radio(
        "View", list(pages), label_visibility="collapsed",
        index=_index_of(list(pages), requested))
    st.session_state["view"] = page
    st.sidebar.divider()
    filters = sidebar_filters()
    st.sidebar.divider()

    summary_path = cfg.ARTIFACT_DIR / "run_summary.json"
    if summary_path.exists():
        run = json.loads(summary_path.read_text())
        years = run.get("years_available", [])
        span = f"{min(years)}–{max(years)}" if years else "n/a"
        st.sidebar.markdown(
            f"<div style='font-size:0.7rem;color:#898781;line-height:1.6;'>"
            f"<b style='color:#c3c2b7;'>Last pipeline run</b><br>"
            f"{run.get('started_at', 'n/a')[:16].replace('T', ' ')} · "
            f"{run.get('duration_s', '?')}s<br>"
            f"CMS years {span}</div>", unsafe_allow_html=True)
    st.sidebar.markdown(
        "<div style='font-size:0.68rem;color:#6b6a66;line-height:1.5;"
        "margin-top:14px;border-top:1px solid rgba(255,255,255,0.08);"
        "padding-top:10px;'>Commercial analytics only. Not for clinical, "
        "diagnostic, treatment, or prescribing decisions.</div>",
        unsafe_allow_html=True)

    pages[page](filters)


main()
