"""Visual tokens and chart chrome for the dashboard.

Colour is assigned by the JOB it does, not by taste:

  categorical   identity (which series is this)   - fixed order, never cycled
  sequential    magnitude (how much)              - one hue, light to dark
  diverging     polarity (above/below a midpoint) - two opposed hues + grey
  status        state (good/warning/critical)     - reserved, never a series

Every categorical set used here was checked with the data-viz validator against
this dashboard's actual dark surface (#0e1117), not eyeballed. The previous
palette failed two gates on that surface: slate `#64748b` fell below the chroma
floor (it reads as grey, so it cannot carry identity) and `#ca8a04` sat outside
the dark lightness band.

Most charts here are SINGLE-series, so they take one hue rather than a
categorical set - colouring eight bars eight ways would burn the only free
channel on information the bar lengths already convey.
"""
from __future__ import annotations

import math

import plotly.graph_objects as go

# --- surfaces & ink ---------------------------------------------------------
SURFACE = "#0e1117"          # Streamlit's dark canvas; the validator's reference
INK = "#fafafa"
INK_SECONDARY = "#c3c2b7"
INK_MUTED = "#898781"
GRID = "#2c2c2a"             # hairline, one shade off the surface
AXIS = "#383835"
BORDER = "rgba(255,255,255,0.10)"

# --- categorical (identity) -------------------------------------------------
# Validated dark steps. Adjacent pairs clear the CVD gate as an eight-set; the
# first three also clear the stricter all-pairs gate used by scatter and bubble
# forms. Nothing here uses more than three at once.
CATEGORICAL = [
    "#3987e5",  # 1 blue
    "#d95926",  # 2 orange
    "#199e70",  # 3 aqua
    "#c98500",  # 4 yellow
    "#d55181",  # 5 magenta
    "#008300",  # 6 green
    "#9085e9",  # 7 violet
    "#e66767",  # 8 red
]
SERIES_1, SERIES_2, SERIES_3 = CATEGORICAL[0], CATEGORICAL[1], CATEGORICAL[2]

# --- sequential (magnitude) -------------------------------------------------
# One hue, light to dark. Used for ordered magnitude only - never to re-encode
# bar length as colour on nominal categories.
SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"]

# --- diverging (polarity) ---------------------------------------------------
# Warm/cool poles with a neutral grey midpoint, so "no change" reads as nothing.
DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS = "#e66767", "#383835", "#3987e5"

# --- status (reserved) ------------------------------------------------------
# Never reused as a series colour, and always shipped with a text label so the
# meaning never rests on hue alone.
STATUS = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}
NEUTRAL_MARK = "#5a5a57"     # de-emphasised marks (the "rest" behind a highlight)

DRIFT_STATUS = {"stable": "good", "moderate": "warning", "material": "critical"}

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


# ---------------------------------------------------------------- chrome ----
def style(fig: go.Figure, height: int = 340, legend: bool = False,
          hover: str = "x unified", ygrid: bool = True) -> go.Figure:
    """Apply recessive chrome: hairline grid, muted axes, generous padding.

    Legend defaults to OFF because most charts here are single-series, where a
    legend box restates the title. Pass legend=True for two or more series,
    where identity must never rest on colour alone.
    """
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=16, t=28, b=8),
        hovermode=hover,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left",
                    x=0, font=dict(size=12, color=INK_SECONDARY),
                    bgcolor="rgba(0,0,0,0)"),
        font=dict(size=12, color=INK_SECONDARY, family=FONT),
        hoverlabel=dict(bgcolor="#1a1d24", bordercolor=BORDER,
                        font=dict(color=INK, size=12, family=FONT)),
        separators=".,",
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=AXIS,
                     tickfont=dict(color=INK_MUTED, size=11), title_font=dict(size=11))
    fig.update_yaxes(showgrid=ygrid, gridcolor=GRID, gridwidth=1, zeroline=False,
                     linecolor="rgba(0,0,0,0)",
                     tickfont=dict(color=INK_MUTED, size=11), title_font=dict(size=11))
    return fig


def compact_axis(fig: go.Figure, axis: str = "y", values=None) -> go.Figure:
    """Label a magnitude axis in B/M/K rather than SI prefixes.

    Plotly's `.2s` format renders 1.5 billion as "1.5G". Giga is correct SI and
    wrong for this audience - a commercial reader reads claims in billions, not
    gigaclaims. Explicit ticks keep the notation in the reader's units.
    """
    if values is None or len(values) == 0:
        return fig
    lo, hi = float(min(values)), float(max(values))
    span = hi - lo if hi > lo else (hi or 1.0)
    step = 10 ** int(round(math.log10(span / 4))) if span > 0 else 1
    for mult in (1, 2, 2.5, 5, 10):
        if span / (step * mult) <= 6:
            step *= mult
            break
    start = (int(lo / step)) * step
    ticks, labels = [], []
    v = start
    while v <= hi + step * 0.5:
        if v >= lo - step * 0.5:
            ticks.append(v)
            a = abs(v)
            if a >= 1e9:
                labels.append(f"{v / 1e9:g}B")
            elif a >= 1e6:
                labels.append(f"{v / 1e6:g}M")
            elif a >= 1e3:
                labels.append(f"{v / 1e3:g}K")
            else:
                labels.append(f"{v:g}")
        v += step
    updater = fig.update_yaxes if axis == "y" else fig.update_xaxes
    updater(tickmode="array", tickvals=ticks, ticktext=labels)
    return fig


ROW_PX = 40          # vertical space per category
CHROME_PX = 70       # title, padding, axis


def _bar_width(n: int) -> float:
    """Bar thickness as a fraction of its category slot."""
    return 0.6


def bar_height(n: int, minimum: int = 150, maximum: int = 620) -> int:
    """Size a horizontal bar chart to its row count.

    Plotly sizes bars as a fraction of the category slot, so a FIXED height
    makes thickness a function of how many categories there are: two rows in a
    300px plot become 90px slabs, which read loud and crowd out the value
    labels. Sizing the canvas to roughly `ROW_PX` per row keeps mark weight
    constant across every chart on the dashboard - and removes the dead space
    a sparse chart otherwise leaves behind.
    """
    return max(minimum, min(maximum, int(n * ROW_PX + CHROME_PX)))


def ranked_bar(df, value: str, label: str, *, color: str = SERIES_1,
               height: int | None = None, value_fmt=None, suffix: str = "") -> go.Figure:
    """Horizontal ranked bar - the default form for 'magnitude by category'.

    One series, one colour. Values are direct-labelled at the bar end, which
    removes the need for an x-axis entirely: the reader gets the number without
    tracing a line back to a tick.
    """
    data = df.sort_values(value)
    height = height or bar_height(len(data))
    text = [value_fmt(v) if value_fmt else f"{v:,.0f}" for v in data[value]]
    fig = go.Figure(go.Bar(
        x=data[value], y=data[label], orientation="h",
        marker=dict(color=color, line=dict(width=0)),
        text=text, textposition="outside",
        textfont=dict(color=INK_SECONDARY, size=11),
        hovertemplate=f"<b>%{{y}}</b><br>%{{x:,.0f}}{suffix}<extra></extra>",
        cliponaxis=False,
        # Thin marks. Without a cap, a two-category chart stretches each bar
        # into a saturated slab a hundred pixels tall, which reads loud and
        # buries the value it is supposed to communicate.
        width=_bar_width(len(data)),
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(showgrid=False)
    # Headroom so the outside labels are never clipped by the plot edge.
    span = float(data[value].max()) if len(data) else 1.0
    fig.update_xaxes(range=[0, span * 1.18])
    return style(fig, height=height, hover="closest", ygrid=False)


def diverging_bar(df, value: str, label: str, *, height: int | None = None,
                  value_fmt=None) -> go.Figure:
    """Horizontal bars around zero - polarity, not magnitude.

    Two opposed hues with a neutral baseline, so "no change" reads as nothing
    and the sign is legible without reading the axis.
    """
    data = df.sort_values(value)
    height = height or bar_height(len(data))
    colors = [DIVERGING_POS if v >= 0 else DIVERGING_NEG for v in data[value]]
    text = [value_fmt(v) if value_fmt else f"{v:+,.0f}" for v in data[value]]
    fig = go.Figure(go.Bar(
        x=data[value], y=data[label], orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=text, textposition="outside",
        textfont=dict(color=INK_SECONDARY, size=11),
        hovertemplate="<b>%{y}</b><br>%{x:+.1%}<extra></extra>",
        cliponaxis=False, width=_bar_width(len(data)),
    ))
    fig.add_vline(x=0, line_color=AXIS, line_width=1)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(showgrid=False)
    lo, hi = float(data[value].min()), float(data[value].max())
    pad = max(abs(lo), abs(hi)) * 0.35
    fig.update_xaxes(range=[min(lo, 0) - pad, max(hi, 0) + pad])
    return style(fig, height=height, hover="closest", ygrid=False)


def highlight_bar(df, value: str, label: str, winner: str, *,
                  height: int | None = None, value_fmt=None,
                  ascending: bool = True) -> go.Figure:
    """Emphasis form: one mark carries the story, the rest recede.

    Used where the question is "which one wins" - colouring every bar
    differently would imply eight identities when there is really one answer
    and a set of comparators.
    """
    data = df.sort_values(value, ascending=ascending)
    height = height or bar_height(len(data))
    colors = [SERIES_2 if str(n) == str(winner) else NEUTRAL_MARK
              for n in data[label]]
    text = [value_fmt(v) if value_fmt else f"{v:,.2f}" for v in data[value]]
    fig = go.Figure(go.Bar(
        x=data[value], y=data[label], orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=text, textposition="outside",
        textfont=dict(color=INK_SECONDARY, size=11),
        hovertemplate="<b>%{y}</b><br>%{x}<extra></extra>",
        cliponaxis=False, width=_bar_width(len(data)),
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(showgrid=False)
    span = float(data[value].max()) if len(data) else 1.0
    fig.update_xaxes(range=[0, span * 1.22])
    return style(fig, height=height, hover="closest", ygrid=False)


# ------------------------------------------------------------------ CSS ----
CSS = """
<style>
  /* Tighten Streamlit's default block padding so the content starts higher
     and more of the page is data rather than chrome. */
  .block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1600px; }

  h1, h2, h3 { letter-spacing: -0.015em; }

  /* KPI tiles: a hairline card instead of floating text, so a row of numbers
     reads as one group and the label/value hierarchy is explicit. */
  div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 10px;
    padding: 14px 16px 12px 16px;
  }
  div[data-testid="stMetricLabel"] p {
    font-size: 0.74rem !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #898781 !important;
    font-weight: 500;
  }
  div[data-testid="stMetricValue"] {
    font-size: 1.65rem !important;
    font-weight: 600;
    letter-spacing: -0.02em;
    line-height: 1.15;
  }
  div[data-testid="stMetricDelta"] { font-size: 0.8rem !important; }

  /* Section headings above each chart - small, quiet, consistent. */
  .viz-title {
    font-size: 0.82rem; font-weight: 600; letter-spacing: 0.02em;
    color: #fafafa; margin: 0.35rem 0 0.1rem 0;
  }
  .viz-sub {
    font-size: 0.74rem; color: #898781; margin: 0 0 0.35rem 0; line-height: 1.45;
  }

  /* A quiet rule between page sections. */
  hr { margin: 1.4rem 0 1.1rem 0; border-color: rgba(255,255,255,0.08); }

  /* Sidebar: calmer, with the filter group visually distinct from nav. */
  section[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,0.08); }
  section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }

  /* Dataframes sit flush with the hairline language of the cards. */
  div[data-testid="stDataFrame"] { border: 1px solid rgba(255,255,255,0.09);
    border-radius: 10px; }

  /* Tabs read as navigation, not buttons. */
  button[data-baseweb="tab"] { font-size: 0.86rem; }
</style>
"""


def section(title: str, subtitle: str = "") -> str:
    """A compact chart heading: title plus an optional one-line explainer."""
    sub = f'<div class="viz-sub">{subtitle}</div>' if subtitle else ""
    return f'<div class="viz-title">{title}</div>{sub}'
