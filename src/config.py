"""Central configuration: paths, CMS dataset wiring, and modelling constants.

The platform runs on real Medicare Part D prescribing claims published by the
U.S. Centers for Medicare & Medicaid Services (CMS). Nothing here is synthetic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- paths -----
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CMS_RAW_DIR = DATA_DIR / "cms_raw"        # transient CSV downloads
PARQUET_DIR = DATA_DIR / "parquet"        # durable columnar store
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
DUCKDB_PATH = DATA_DIR / "pharma_ci.duckdb"
CATALOG_CACHE = DATA_DIR / "cms_catalog.json"

MLFLOW_DB_PATH = ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
MLFLOW_ARTIFACT_ROOT = (ROOT / "mlruns").as_posix()

for _d in (CMS_RAW_DIR, PARQUET_DIR, PROCESSED_DIR, ARTIFACT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# ------------------------------------------------------------------ CMS -----
# "Medicare Part D Prescribers - by Provider and Drug", one dataset per year.
# Dataset IDs are resolved at runtime from the CMS data catalog rather than
# hard-coded, because CMS re-publishes files under new URLs at each release.
CMS_CATALOG_URL = "https://data.cms.gov/data.json"
CMS_DATASET_TITLE = "Medicare Part D Prescribers - by Provider and Drug"
CMS_LANDING_PAGE = (
    "https://data.cms.gov/provider-summary-by-type-of-service/"
    "medicare-part-d-prescribers/medicare-part-d-prescribers-by-provider-and-drug"
)

# CMS publishes 2013 onward, but this platform ingests a rolling recent window.
# Five years is enough for a panel forecaster (which pools thousands of series
# rather than relying on one long one) while keeping the download to ~20 GB.
# `discover_years` still finds every published year, so widening the window is
# a config change, not a code change.
CMS_FIRST_YEAR = 2013
CMS_LAST_KNOWN_YEAR = 2024
INGEST_YEARS = 5               # rolling window: the most recent N published years

# Tiered storage. Provider x drug detail is ~28M rows/year; keeping every year
# at that grain costs tens of GB for little analytical gain, so full detail is
# retained only for recent years while the rollups span all history.
DETAIL_YEARS_RETAINED = 3

# Source columns kept on ingest. The GE65_* age-band columns and prescriber
# name fields are dropped: names add no analytical value and are the only
# directly identifying fields in the file.
CMS_COLUMNS: dict[str, str] = {
    "Prscrbr_NPI": "npi",
    "Prscrbr_City": "city",
    "Prscrbr_State_Abrvtn": "state",
    "Prscrbr_Type": "specialty",
    "Brnd_Name": "brand_name",
    "Gnrc_Name": "generic_name",
    "Tot_Clms": "total_claims",
    "Tot_30day_Fills": "total_30day_fills",
    "Tot_Day_Suply": "total_day_supply",
    "Tot_Drug_Cst": "total_drug_cost",
    "Tot_Benes": "total_beneficiaries",
}

# CMS suppresses small counts to protect beneficiary privacy:
#   Tot_Benes is blank when the true count is 1-10
#   '#' / '*' flag suppressed GE65 cells
# Suppression is informative, not missing-at-random, so it is tracked
# explicitly rather than imputed away.
SUPPRESSION_FLAGS = ("#", "*")

# ------------------------------------------------------------- geography ----
# Census divisions, used as the "region" dimension throughout.
STATE_TO_REGION: dict[str, str] = {
    # Northeast
    "CT": "Northeast", "ME": "Northeast", "MA": "Northeast", "NH": "Northeast",
    "RI": "Northeast", "VT": "Northeast", "NJ": "Northeast", "NY": "Northeast",
    "PA": "Northeast",
    # Midwest
    "IL": "Midwest", "IN": "Midwest", "MI": "Midwest", "OH": "Midwest",
    "WI": "Midwest", "IA": "Midwest", "KS": "Midwest", "MN": "Midwest",
    "MO": "Midwest", "NE": "Midwest", "ND": "Midwest", "SD": "Midwest",
    # South
    "DE": "South", "DC": "South", "FL": "South", "GA": "South", "MD": "South",
    "NC": "South", "SC": "South", "VA": "South", "WV": "South", "AL": "South",
    "KY": "South", "MS": "South", "TN": "South", "AR": "South", "LA": "South",
    "OK": "South", "TX": "South",
    # West
    "AZ": "West", "CO": "West", "ID": "West", "MT": "West", "NV": "West",
    "NM": "West", "UT": "West", "WY": "West", "AK": "West", "CA": "West",
    "HI": "West", "OR": "West", "WA": "West",
    # Territories and military posts, kept separate so they never silently
    # inflate a mainland region.
    "PR": "Territories", "VI": "Territories", "GU": "Territories",
    "AS": "Territories", "MP": "Territories",
    # Freely Associated States, which CMS reports alongside the territories.
    "PW": "Territories", "FM": "Territories", "MH": "Territories",
    "AA": "Military", "AE": "Military", "AP": "Military",
    # CMS's own placeholders for foreign and unknown addresses. These are
    # mapped to Unknown deliberately - they are not gaps in this table.
    "XX": "Unknown", "ZZ": "Unknown",
}

# Codes whose region is legitimately "Unknown", so the ETL's region-coverage
# check can tell a deliberate mapping apart from a genuinely missing one.
DELIBERATELY_UNKNOWN_STATES = frozenset({"XX", "ZZ"})

# ------------------------------------------------------------- modelling ----
# Annual data is short by nature: a 5-year window gives 5 points per series.
# The forecaster is therefore a PANEL model - it pools thousands of
# drug x geography series so that "few points per series" still amounts to
# hundreds of thousands of training rows. These constants are sized for that.
FORECAST_HORIZON_YEARS = 1     # one year ahead; beyond that is extrapolation
HOLDOUT_YEARS = 1              # the most recent year is held out entirely
MIN_YEARS_FOR_FORECAST = 3     # need lag_1 plus a target, with history to spare

SEGMENT_COUNT_RANGE = (3, 8)
MIN_CLAIMS_FOR_SEGMENTATION = 50   # exclude incidental prescribers

# Drift thresholds for the adaptive layer.
DRIFT_PSI_WARN = 0.10          # population stability index: moderate shift
DRIFT_PSI_ALERT = 0.25         # material shift - retraining indicated
DRIFT_WAPE_DEGRADE = 1.25      # live WAPE this multiple above training WAPE

# ------------------------------------------------------------------ LLM -----
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2"
OLLAMA_TIMEOUT_S = 180


@dataclass
class RunConfig:
    """Options for a single end-to-end pipeline run."""
    seed: int = RANDOM_SEED
    years: tuple[int, ...] = ()
    track_mlflow: bool = True
    tags: dict[str, str] = field(default_factory=dict)


def region_for_state(state: str | None) -> str:
    if not state:
        return "Unknown"
    return STATE_TO_REGION.get(str(state).strip().upper(), "Unknown")
