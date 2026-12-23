# Output

Rendered output from the platform: dashboard screenshots plus the script that
produces them.

```text
output/
├── capture_screenshots.py     # regenerates every screenshot below
├── screenshots/               # one PNG per dashboard view
└── README.md
```

## Regenerating

```bash
python main.py                                   # build the warehouse first
streamlit run dashboard/app.py --server.port 8512 &
python output/capture_screenshots.py
```

Images are written at 2× device scale (3200 × 2400) for legibility when zoomed.

The script drives headless Chrome over the DevTools Protocol. Two details are
load-bearing and explain why it is not a one-line `chrome --screenshot`:

- **It waits for real content.** Streamlit paints grey skeleton placeholders
  before its websocket delivers data, and Chrome's `--screenshot` flag fires
  well before that. The script polls until metrics and charts actually exist.
- **It grows the viewport instead of passing a clip rectangle.** Streamlit's
  sidebar is a fixed-position overlay, and a clip is resolved against the
  scrolling layer — a clipped capture sliced the sidebar off at the left edge.

Views are addressed by URL (`?view=Targeting&drug=Eliquis`), which is also a
feature of the dashboard itself: any filtered view is shareable as a link.

## The screenshots

| File | View | What it shows |
|---|---|---|
| `01-overview.png` | Overview | National KPIs, claims by year with the one-year forecast, top drugs, regional and specialty breakdowns |
| `02-overview-filtered.png` | Overview | The same view filtered to a single brand, demonstrating that filters apply to every figure |
| `03-demand-forecast.png` | Demand forecast | Model vs three baselines, feature importance, holdout actual-vs-forecast, next-year projection |
| `04-prescriber-segments.png` | Prescriber segments | Share of prescribers vs share of claims, segment positioning on log ratio axes, full profile table |
| `05-targeting.png` | Targeting | Peer-benchmark opportunity for one drug, cohort eligibility, ranked prescriber list |
| `06-adaptive-monitoring.png` | Adaptive monitoring | Release check, PSI drift per feature, fastest-growing and declining drugs |
| `07-ai-assistant.png` | AI assistant | The grounded local assistant, with its filter scope and audit disclosure |

## Notes on the visual design

Charts follow a few rules that are worth knowing when reading them:

- **Colour is assigned by job.** One hue for single-series magnitude;
  two opposed hues with a neutral midpoint for polarity (growth/decline);
  reserved status colours only where something needs attention. The categorical
  palette was checked with a validator against this dashboard's actual dark
  surface rather than chosen by eye — the previous one failed, with a slate grey
  below the chroma floor (it read as grey, so it could not carry identity).
- **No dual-axis charts.** The k-selection view previously plotted silhouette
  and Davies-Bouldin on two y-scales; their alignment is arbitrary, so it
  implied a relationship the data does not contain. It is now two charts.
- **The segment scatter uses one hue plus direct labels.** A scatter puts every
  pair of colours side by side, where eight hues cannot stay distinguishable
  under colour-vision deficiency. Labels carry identity instead.
- **Both scatter axes are log.** They are ratio indices against peers, so 0.5×
  and 2× are equal and opposite deviations and should sit equidistant from the
  1.0 crosshair.
- **Charts size to their row count.** A fixed height makes bar thickness a
  function of category count — two rows in a 300px plot become 90px slabs.

The CMS scope limits (Part D only, claims rather than patients, suppressed
small cells, ~18-month publication lag) are stated on the Overview page and
carried into the assistant's context, not left to this file.
