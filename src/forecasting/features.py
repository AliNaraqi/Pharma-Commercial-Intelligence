"""Feature engineering for annual prescription-volume forecasting.

Why a panel, not a time series
------------------------------
CMS publishes once a year, so a 5-year window gives five points per series -
far too few to fit a per-series time-series model. The forecaster is therefore
a POOLED PANEL model: one global XGBoost across every drug x geography series,
learning how a series' own recent level, growth, breadth of prescribers and
price position predict next year's volume. Few points per series times tens of
thousands of series still yields hundreds of thousands of training rows.

All features are strictly backward-looking: every lag and ratio for target year
Y is computed from years <= Y-1, so nothing about Y leaks into predicting it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as cfg

TARGET = "total_claims"
SERIES_KEYS = ["brand_name", "state"]

# A series must clear this in its most recent observed year to be modelled.
# Below it, year-to-year movement is dominated by CMS small-cell suppression
# rather than by prescribing behaviour.
MIN_SERIES_CLAIMS = 100


def load_panel(con, min_claims: int = MIN_SERIES_CLAIMS) -> pd.DataFrame:
    """Drug x state x year claim volumes, restricted to analysable series.

    CRITICAL - the aggregation to one row per (brand, state, year) is not
    cosmetic. A single brand maps to several generic formulations in CMS (for
    example "Advocate Syringes" appears under three needle sizes), so the source
    view carries multiple rows per series-year. Grouping by (brand, state) and
    shifting by one row would then pull a SAME-YEAR sibling in as `lag_1`,
    leaking the target year into its own features. Collapsing to the true series
    grain first is what makes the lags honest.
    """
    df = con.execute(
        f"""
        WITH collapsed AS (
            SELECT brand_name, state, year,
                   ANY_VALUE(region)        AS region,
                   SUM(total_claims)        AS total_claims,
                   SUM(total_drug_cost)     AS total_drug_cost,
                   SUM(total_beneficiaries) AS total_beneficiaries,
                   SUM(prescribers)         AS prescribers,
                   -- The modal generic label, kept only to flag generics.
                   MODE(generic_name)       AS generic_name
            FROM fact_drug_geo_year
            GROUP BY brand_name, state, year
        ),
        series AS (
            SELECT brand_name, state, MAX(total_claims) AS peak_claims,
                   COUNT(DISTINCT year) AS years_present
            FROM collapsed
            GROUP BY 1, 2
        )
        SELECT c.brand_name, c.generic_name, c.state, c.region, c.year,
               c.total_claims, c.total_drug_cost, c.total_beneficiaries,
               c.prescribers,
               c.total_drug_cost / NULLIF(c.total_claims, 0) AS cost_per_claim
        FROM collapsed c
        JOIN series s USING (brand_name, state)
        WHERE s.peak_claims >= {int(min_claims)}
          AND s.years_present >= {cfg.MIN_YEARS_FOR_FORECAST}
        ORDER BY brand_name, state, year
        """
    ).df()

    # Belt and braces: the grain must be unique or every lag is suspect.
    dupes = df.duplicated(subset=SERIES_KEYS + ["year"]).sum()
    if dupes:
        raise ValueError(
            f"Panel grain is not unique: {dupes} duplicate (brand, state, year) "
            "rows would corrupt lag features."
        )
    return df


def add_panel_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-series lags, growth, and share features, plus cross-sectional context."""
    out = df.sort_values(SERIES_KEYS + ["year"]).copy()
    g = out.groupby(SERIES_KEYS, sort=False)

    # --- own-series history ---------------------------------------------
    for lag in (1, 2):
        out[f"lag_{lag}"] = g[TARGET].shift(lag)
        out[f"cost_lag_{lag}"] = g["total_drug_cost"].shift(lag)
    out["prescribers_lag_1"] = g["prescribers"].shift(1)
    out["benes_lag_1"] = g["total_beneficiaries"].shift(1)
    out["cost_per_claim_lag_1"] = g["cost_per_claim"].shift(1)

    # Growth between the two most recent observed years. The single strongest
    # signal in annual data: a drug growing 40% last year rarely flatlines.
    out["growth_1"] = out["lag_1"] / out["lag_2"].replace(0, np.nan)
    out["delta_1"] = out["lag_1"] - out["lag_2"]
    out["log_lag_1"] = np.log1p(out["lag_1"])

    # Claims per prescriber: depth of adoption, distinct from breadth.
    out["claims_per_prescriber_lag_1"] = (
        out["lag_1"] / out["prescribers_lag_1"].replace(0, np.nan)
    )
    out["claims_per_bene_lag_1"] = (
        out["lag_1"] / out["benes_lag_1"].replace(0, np.nan)
    )

    # --- cross-sectional context ----------------------------------------
    # How the drug is doing nationally, and how this state compares. A state
    # series often follows its national parent more closely than its own noise.
    national = (
        out.groupby(["brand_name", "year"], as_index=False)[TARGET]
        .sum().rename(columns={TARGET: "national_claims"})
    )
    national["national_lag_1"] = national.groupby("brand_name")["national_claims"].shift(1)
    national["national_lag_2"] = national.groupby("brand_name")["national_claims"].shift(2)
    national["national_growth_1"] = (
        national["national_lag_1"] / national["national_lag_2"].replace(0, np.nan)
    )
    out = out.merge(
        national[["brand_name", "year", "national_lag_1", "national_growth_1"]],
        on=["brand_name", "year"], how="left",
    )
    out["state_share_lag_1"] = out["lag_1"] / out["national_lag_1"].replace(0, np.nan)

    # Market-wide drift for the year being predicted is unknown at prediction
    # time, so only prior-year totals are used.
    market = (
        out.groupby("year", as_index=False)[TARGET].sum()
        .rename(columns={TARGET: "market_claims"})
    )
    market["market_lag_1"] = market["market_claims"].shift(1)
    market["market_lag_2"] = market["market_claims"].shift(2)
    market["market_growth_1"] = (
        market["market_lag_1"] / market["market_lag_2"].replace(0, np.nan)
    )
    out = out.merge(market[["year", "market_growth_1"]], on="year", how="left")

    out["is_generic"] = (
        out["brand_name"].str.lower() == out["generic_name"].str.lower()
    ).astype(int)
    out["years_since_first"] = out["year"] - g["year"].transform("min")
    out["series_id"] = out["brand_name"] + "|" + out["state"]
    return out


def build_feature_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline; rows without the mandatory lag_1 cannot be modelled."""
    feat = add_panel_features(panel)
    return feat.dropna(subset=["lag_1"]).reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric model inputs.

    Current-year outcome columns are excluded: `prescribers`, `cost_per_claim`,
    `total_drug_cost` and `total_beneficiaries` for year Y are not known when
    forecasting Y, so only their lagged forms may be used.
    """
    leak = {
        TARGET, "total_drug_cost", "total_beneficiaries", "prescribers",
        "cost_per_claim", "national_claims", "market_claims",
    }
    exclude = leak | {
        "brand_name", "generic_name", "state", "region", "series_id", "year",
    }
    return [
        c for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]


def encode_entities(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode region only.

    Brand is deliberately NOT one-hot encoded: 3,000+ brand dummies would
    overwhelm a model trained on five years and let it memorise individual
    drugs instead of learning transferable growth dynamics. Brand identity
    enters through its own lagged behaviour instead.
    """
    dummies = pd.get_dummies(df[["region"]], prefix="reg", dtype=int)
    return pd.concat([df, dummies], axis=1)


def chronological_split(
    df: pd.DataFrame, holdout_years: int = cfg.HOLDOUT_YEARS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the most recent N years entirely."""
    years = sorted(df["year"].unique())
    if len(years) <= holdout_years:
        raise ValueError(
            f"Need more than {holdout_years} modelled years, found {years}"
        )
    cutoff = years[-holdout_years]
    return df[df["year"] < cutoff].copy(), df[df["year"] >= cutoff].copy()
