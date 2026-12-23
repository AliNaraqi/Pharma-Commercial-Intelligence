# Pharmaceutical Commercial Intelligence Platform

An end-to-end commercial analytics platform built on **real Medicare Part D prescription
claims** published by the U.S. Centers for Medicare & Medicaid Services: annual demand
forecasting, prescriber segmentation, peer-benchmark targeting, adaptive drift monitoring,
interactive dashboards, and a locally-hosted LLM assistant grounded in the pipeline's own
computed results.



> **Scope.** This platform supports *commercial* decision-making. It does not address
> diagnosis, treatment selection, dosing, or prescribing for any individual patient, and
> the assistant refuses clinical questions by design.

---

## Data

| | |
|---|---|
| **Source** | U.S. Centers for Medicare & Medicaid Services (CMS) |
| **Dataset** | [Medicare Part D Prescribers — by Provider and Drug](https://data.cms.gov/provider-summary-by-type-of-service/medicare-part-d-prescribers/medicare-part-d-prescribers-by-provider-and-drug) |
| **Type** | Real-world prescription claims |
| **Scale** | 28.0M rows in 2024 alone; 5-year window ingested by default |
| **Cost** | Free, public |
| **Updates** | Annually (CMS publishes with roughly an 18-month lag) |

Dataset URLs are resolved from the CMS data catalog **at runtime**, never hard-coded —
CMS republishes every file under a new path at each annual release, so a pinned URL rots
within a year. New years are discovered automatically, which is what lets the adaptive
layer notice a release without a code change.

### Scope limits that apply to every figure

- **Medicare Part D only.** Excludes commercial insurance, Medicaid, cash-pay, and Part B
  drugs. This is *not* total US prescribing.
- **Counts are claims (fills)**, not patients and not units dispensed.
- **CMS suppresses beneficiary counts of 1–10**, so beneficiary totals are understated.
  Suppression is recorded per row, never imputed away.
- **Annual grain with a publication lag** — the newest data is already ~18 months old.

These caveats are attached to the data in the warehouse, the dashboard, and the
assistant's context — not just stated here.

### Privacy

These are aggregate provider-level claim counts; no patient-level data exists in the
source. **Prescriber names are dropped at ingest** and never stored. The NPI — a public
provider identifier published by CMS — is retained as a join key. The assistant is
instructed never to profile an individual named prescriber.

---

## Results from a reference run (2020–2024)

| Module | Result |
|---|---|
| Acquisition | 5 CMS years, ~19 GB CSV → **494 MB Parquet** (CSVs deleted after conversion) |
| Data validation | **21/21 checks passed** on real published data |
| National totals (2024) | **1.48B claims**, **$226.7B** drug cost, **1,139,455** prescribers, 76.1% generic |
| Demand forecasting | **WAPE 5.18%** vs 5.60% best baseline, holding out 2024 entirely |
| Segmentation | **8 segments** over 883,987 prescribers, silhouette 0.247 |
| Targeting | 5,000 prescribers ranked; 61% of cohorts excluded as unbenchmarkable |
| Adaptive | All 6 features stable (PSI < 0.08); model healthy; no retraining indicated |
| Assistant | Grounded answers in 17–70s on llama3.2, with an automated grounding audit |

Pipeline (excluding download) runs in ~80–100 seconds. Test suite: **218 tests**.

---

## Screenshots

Rendered output lives in [`output/screenshots/`](output/screenshots), regenerated
by [`output/capture_screenshots.py`](output/capture_screenshots.py):

| View | File |
|---|---|
| Overview | [`01-overview.png`](output/screenshots/01-overview.png) |
| Overview, filtered to one brand | [`02-overview-filtered.png`](output/screenshots/02-overview-filtered.png) |
| Demand forecast | [`03-demand-forecast.png`](output/screenshots/03-demand-forecast.png) |
| Prescriber segments | [`04-prescriber-segments.png`](output/screenshots/04-prescriber-segments.png) |
| Targeting | [`05-targeting.png`](output/screenshots/05-targeting.png) |
| Adaptive monitoring | [`06-adaptive-monitoring.png`](output/screenshots/06-adaptive-monitoring.png) |
| AI assistant | [`07-ai-assistant.png`](output/screenshots/07-ai-assistant.png) |

## Architecture

```mermaid
flowchart TD
    A[CMS data catalog<br/>resolved at runtime] --> B[Stream CSV ~4 GB/year]
    B --> C[Prune to 11 columns<br/>→ Parquet, delete CSV]
    C --> D[(Tiered Parquet store<br/>rollups all years<br/>detail recent years)]
    D --> E[DuckDB views<br/>+ 21 validation checks]
    E --> F[Annual demand forecasting<br/>XGBoost panel vs 3 baselines]
    E --> G[Prescriber segmentation<br/>MiniBatchKMeans, peer-indexed]
    E --> H[Peer-benchmark targeting<br/>cohort whitespace]
    E --> I[Adaptive monitoring<br/>PSI drift + retrain policy]
    F --> I
    F --> J[Streamlit dashboard<br/>drug / specialty / region / year]
    G --> J
    H --> J
    I --> J
    F --> K[MLflow<br/>local SQLite]
    G --> K
    E --> L[Ollama assistant<br/>grounded + audited]
    J --> L
```

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2        
```

## What each module does

### 1. Acquisition (`src/data_acquisition/`)

Resolves the CMS catalog, streams each year's ~4 GB CSV to disk, converts it to a pruned
and typed Parquet file, builds the rollups downstream modules query, then deletes the CSV.

Storage is **tiered**: provider × drug detail (28M rows/year) is kept only for recent
years, while the three rollups — provider × year, drug × state × year, drug × specialty ×
year — span every ingested year at a fraction of the size.

Numeric columns are read with `TRY_CAST`, because suppressed cells arrive blank or flagged
and a hard cast would abort a 28-million-row load.

### 2. ETL and validation (`src/etl/`)

DuckDB views read the Parquet files **in place** via `read_parquet`, so column and
row-group pruning happen on every query and the `.duckdb` file stays a few megabytes
against ~500 MB of data. Adding a CMS year costs one Parquet drop and a view rebuild.

Validating real government data differs from validating data you generated yourself: real
files legitimately contain nulls, suppressed cells, and odd geographies. Checks therefore
carry two severities — **errors** block the run (duplicate keys, a partially loaded year,
negative claims), while **warnings** quantify real-world imperfections (suppression rate,
null specialty rate). `check_null_rate` passes within a tolerance and records the actual
rate either way.

One check is worth singling out: provider and drug rollups are aggregated independently
from the same source rows, so **they must reconcile**. A mismatch means one rollup was
built from partial data — exactly the failure that would quietly skew every number
downstream.

### 3. Demand forecasting (`src/forecasting/`)

Predicts **annual claim volume** per drug × state. CMS publishes once a year, so a 5-year
window gives five points per series — far too few for a per-series time-series model. The
forecaster is a **pooled panel**: one global XGBoost across ~62,000 series, so "few points
per series" still amounts to ~180,000 training rows.

The model predicts **log growth**, not level, and the forecast is recovered as
`lag_1 × exp(prediction)`. See [Engineering notes](#engineering-notes) — this single change
is what turned a model that *lost* to a naive baseline into one that beats it.

Evaluation holds out the most recent published year entirely, against three baselines that
are genuinely strong on annual data: naive carry-forward, own-growth drift, and
national-growth scaling.

### 4. Prescriber segmentation (`src/segmentation/`)

MiniBatchKMeans over ~884,000 prescribers on two feature families: **absolute** behaviour
(volume, breadth, generic share, cost per claim, momentum) and **peer-relative** indices
comparing each prescriber to the median of their *own specialty*.

The peer block is what stops the model simply rediscovering specialty. A cardiologist and a
family physician have very different absolute volumes; without normalisation k-means mostly
recovers "which specialty is this", which the data already tells us. Indexing against peers
surfaces the commercially interesting signal: who is unusual *for their field*.

Segment names are **composed from the axes each segment is most extreme on**, not from a
fixed rubric — so labels like "High-Cost Branded-Leaning Prescribers" describe what actually
makes a segment distinctive, and adapt automatically as k changes.

Silhouette is computed on a bounded random subsample: it is O(n²) and would never finish
on 884,000 points.

### 5. Prescriber targeting (`src/recommendations/`)

> **This is opportunity sizing, not response prediction.**

CMS Part D contains **no campaign, engagement, or outreach data**, so no probability that a
prescriber would respond to contact can be estimated from it. The earlier synthetic version
of this project ranked actions by a learned P(response); carrying that over would have meant
fabricating the single number the ranking most depends on.

Instead this answers a narrower question the data genuinely supports: *which prescribers
write materially less of a drug than statistically comparable peers, and how much volume
does that gap represent?*

Each prescriber is placed in a cohort — same specialty, same volume decile. The cohort's
observed adoption rate and typical adopter volume set a benchmark; the shortfall is
headroom. Eligibility gates are real data constraints (cohorts too small to benchmark,
prescribers too small to be worth engaging), not invented compliance rules.

A large gap may reflect legitimate clinical differences in patient mix rather than an
addressable opportunity. That caveat appears on the dashboard and in the assistant's context.

### 6. Adaptive analytics (`src/adaptive/`)

CMS republishes annually, which makes the models quietly perishable. Every run answers four
questions:

1. **Has CMS published a year we have not ingested?** (catalog vs local Parquet)
2. **Have the input distributions shifted?** — Population Stability Index per feature, with
   decile bins fixed from the **baseline** year. Scoring the current year against bins
   derived from itself would hide the very shift being looked for.
3. **Have prescribing patterns changed?** — fastest-growing and declining drugs, specialty
   mix shifts.
4. **Is retraining indicated?** — deliberately conservative: a new CMS year is the only
   unconditional trigger, because retraining on unchanged data cannot improve anything and
   merely churns the registry.

### 7. Grounded LLM assistant (`src/llm_assistant/`)

Local Ollama, with four mechanisms enforcing grounding rather than merely requesting it:

1. **Retrieval** — only relevant computed sections enter the prompt.
2. **Filter awareness** — figures are pre-filtered to the drug, specialty, region and year
   selected in the dashboard, so the answer describes the data actually on screen.
3. **Pre-resolved comparisons** — every "best / largest / fastest" question is answered in
   SQL first, so the model paraphrases a stated conclusion rather than ranking rows itself.
4. **A post-hoc numeric audit** catching two distinct failures: *unsupported* figures that
   appear nowhere in the context, and *mis-bound* figures that exist but are attached to the
   wrong entity.

**On model choice:** `llama3.2` (3B) answers the reference questions correctly at 100%
grounding in 17–70s on a 2021 MacBook Pro. `llama3.1:8b` exceeded the 180s timeout on the
same hardware — so the smaller model is the practical default here, and the audit is what
makes either trustworthy. When Ollama is unreachable or times out, the assistant degrades to
returning the computed figures rather than erroring.

---

## Engineering notes

Places where the obvious implementation was wrong. The fix is the interesting part.

**A leak that flattered everything.** The forecaster's `train` set contained 2020 rows —
impossible, since 2020 has no prior year to lag from. The cause: one brand maps to several
generic formulations in CMS, so `fact_drug_geo_year` carries multiple rows per
(brand, state, year). Grouping by (brand, state) and shifting by one row pulled a
**same-year sibling** in as `lag_1`. Collapsing to the true series grain first fixed it —
and improved *every* number, baselines included, because they were reading leaked lags too
(best baseline WAPE 9.6% → 5.6%).

**Predicting the level wasted the model's capacity.** Annual claim volumes are
overwhelmingly persistent, which is why naive baselines are hard to beat. Asked to predict
the *level*, XGBoost spent its capacity relearning "output ≈ input" and **lost outright**
(WAPE 9.2% vs 5.6%). Reformulating the target as log **growth**, anchored on `lag_1`, gave
the model only the deviation from persistence — the part baselines cannot do — and turned
the same features into a win (5.1%). Training rows are weighted by `sqrt(prior volume)` so
the optimiser's loss points the same direction as the volume-weighted WAPE it is scored on.

**The right transform depends on the data, not on habit.** The synthetic predecessor of this
project used `sqrt` for count features, because its data was only mildly skewed (+1.1) and
`log1p` over-corrected to −2.0. Real CMS data is far heavier-tailed — raw skew **+30** for
claims and **+185** for beneficiaries — where `sqrt` leaves +2 to +3 residual skew and a
handful of institutional prescribers still dominate distance. Switched to `log1p`; the test
now asserts the *principle* (residual |skew| must be small, in either direction) rather than
a specific function.

**A percentage rule that did not survive a change of scale.** Segment viability required
each cluster to hold ≥2% of the panel — sensible for 900 synthetic prescribers (18 people),
nonsense for 884,000 (17,000 people, perfectly actionable). The rule rejected the best-scoring
k=8 and fell back to a coarse k=3. Replaced with an absolute headcount floor plus a token
share floor.

**Relative salience inverted an absolute fact.** Data-driven segment naming z-scored each
segment across the others — and labelled a segment growing at **1.15×** as "Declining",
purely because another segment grew 4.55× and dragged the cross-segment mean above it. Now
z-scores decide which axes are most *distinctive* while an absolute anchor (1.0 = no change)
decides the *direction*. Relative salience may never invert an absolute fact.

**A context that lies will mislead any model reading it.** Asked "which specialties prescribe
Eliquis the most?", the assistant confidently answered "Family Practice, 371.1M claims" —
Family Practice's total across *every* drug. The cause was mine, not the model's:
`vw_specialty_year` has no drug dimension, so the drug filter was silently ignored, and the
table was labelled with the drug anyway. It appeared in two places, including the DIRECT
ANSWERS block the model is explicitly told to trust above all. Both now use the drug-scoped
rollup, and a systemic test asserts the invariant for the whole class: under a drug filter,
no figure in the rendered context may exceed that drug's own total.

**Grounding by number-presence is not enough.** An answer once named the lowest-ROI channel
as the highest while every individual figure in it was technically "supported". Context
tables are now rendered one labelled line per row (`- Email: roi=27.30x, ...`) so a value
cannot be read off the wrong column, and the audit verifies entity *binding*. Two
refinements followed from false positives and false negatives: DIRECT ANSWERS lines are
excluded from the entity map (their descriptive labels collided with real names and silently
disabled the check), and purely numeric labels are excluded (prose says "up 5.6% compared to
2024" constantly).

**A chart's colours are computable, so they were computed.** The dashboard
palette was run through a colour-vision validator against its actual dark
surface rather than chosen by eye — and failed: the slate grey sat below the
chroma floor, so it read as grey and could not carry series identity. Three
form errors went with it. The k-selection view was a **dual-axis chart**,
plotting silhouette against Davies-Bouldin on two y-scales whose alignment is
arbitrary, implying a relationship the data does not contain; it is now two
charts. The segment scatter used eight categorical hues, where a scatter puts
every pair side by side and eight cannot stay distinguishable under CVD; it now
uses one hue plus direct labels. And an eight-slice pie became a ranked bar.

**A fixed chart height makes bar thickness accidental.** Plotly sizes bars as a
fraction of their category slot, so a two-row chart in a 300px plot rendered
90px slabs while a ten-row chart rendered thin bars — the same code, opposite
weights. Charts now size to their row count at a constant ~40px per row.

**Small models invert error metrics.** The assistant reported that a 7.74% WAPE was "lower
performance" than an 8.14% baseline. The context stated both numbers but never that lower is
better. It now states metric direction explicitly and pre-computes the verdict.

---

## Repository layout

```text
.
├── data/
│   ├── cms_raw/                # transient CSV downloads (deleted after conversion)
│   └── parquet/                # durable columnar store + provenance manifest
├── src/
│   ├── config.py               # paths, CMS wiring, geography, thresholds
│   ├── kpis.py                 # filter-aware KPI layer (one source of truth)
│   ├── tracking.py             # MLflow helper (degrades to no-op)
│   ├── data_acquisition/       # CMS catalog, download, Parquet conversion
│   ├── etl/                    # validation framework + DuckDB views
│   ├── forecasting/            # panel features, baselines, XGBoost
│   ├── segmentation/           # MiniBatchKMeans + data-driven naming
│   ├── recommendations/        # peer-benchmark targeting
│   ├── adaptive/               # PSI drift, release detection, retrain policy
│   └── llm_assistant/          # grounded context + Ollama client + audit
├── dashboard/
│   ├── app.py                  # Streamlit, 6 views, 4 filters
│   └── theme.py                # validated palette + chart primitives
├── output/
│   └── screenshots/            # one PNG per view
├── tests/                      # 218 tests
├── main.py                     # pipeline orchestrator
└── requirements.txt
```

---

## Testing

```bash
pytest                      # everything (~4 min)
pytest -m "not slow"        # 215 fast tests (~45s)
pytest tests/test_adaptive.py -v
```

Tests cannot regenerate their inputs — they are 19 GB of real CMS files — so warehouse
tests attach **read-only** to whatever has been ingested and **skip gracefully** when
nothing has. Pure-function tests (PSI arithmetic, forecast metrics, the grounding audit,
the naming rubric) never touch the warehouse and always run.

The suite asserts the project's actual claims rather than merely exercising code paths:
XGBoost beats its best baseline; lag features never leak the target year; rollups
reconcile; segment names never invert an absolute fact; the grounding audit catches both
invented and mis-bound figures; and no unfiltered figure leaks into a filtered context.

---

## Known limitations

- **Part D is not the whole market.** Conclusions describe Medicare Part D prescribing, not
  US prescribing.
- **Five annual points per series is thin.** The panel design compensates by pooling across
  62,000 series, but only one year ahead is forecast — beyond that is extrapolation.
- **2020–2024 spans COVID disruption**, which distorts year-over-year trend in the early
  window.
- **Forecast cost is an assumption, not a price forecast** — it carries the most recent cost
  per claim forward.
- **Targeting gaps are not validated opportunities.** No outcome data exists to score them
  against, which is why no precision metric is reported.
- **Silhouette ~0.25 is modest.** Real prescribing behaviour overlaps heavily; segments are
  useful for prioritisation, not hard boundaries.
- **A 3B local model has real limits.** The grounding audit exists because of them.

---

## Possible extensions

Widen the window to all 12 published years (one config change) · drug-class rollups via an
external ATC/therapeutic-class mapping · hierarchical forecast reconciliation across
drug/state/national · Part B and Medicaid spending datasets for a fuller market view ·
PySpark ingestion for multi-year scale.
