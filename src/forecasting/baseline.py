"""Baselines an annual forecast must beat.

Annual series are short and heavily autocorrelated, which makes naive methods
genuinely hard to beat - last year's volume is an excellent predictor of this
year's. Reporting XGBoost without these numbers would make any accuracy claim
unfalsifiable.

1. Naive        last observed year, carried forward.
2. Drift        last year extrapolated by its own recent growth rate.
3. National     last year scaled by the drug's national growth, which borrows
                strength from the parent series when a state series is noisy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def naive(test: pd.DataFrame) -> np.ndarray:
    """Last year's volume, unchanged."""
    return np.nan_to_num(test["lag_1"].to_numpy(dtype=float), nan=0.0)


def drift(test: pd.DataFrame, clip: tuple[float, float] = (0.5, 2.0)) -> np.ndarray:
    """Last year scaled by its own year-over-year growth.

    Growth is clipped: an unclipped ratio from a series that jumped 20x on a
    tiny base would otherwise produce a wild forecast.
    """
    base = test["lag_1"].to_numpy(dtype=float)
    growth = np.nan_to_num(test["growth_1"].to_numpy(dtype=float), nan=1.0)
    growth = np.clip(growth, *clip)
    return np.clip(np.nan_to_num(base * growth, nan=0.0), 0, None)


def national_scaled(test: pd.DataFrame, clip: tuple[float, float] = (0.5, 2.0)) -> np.ndarray:
    """Last year scaled by the drug's NATIONAL growth rate."""
    base = test["lag_1"].to_numpy(dtype=float)
    growth = np.nan_to_num(test["national_growth_1"].to_numpy(dtype=float), nan=1.0)
    growth = np.clip(growth, *clip)
    return np.clip(np.nan_to_num(base * growth, nan=0.0), 0, None)


def all_baselines(test: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "naive_last_year": naive(test),
        "drift": drift(test),
        "national_scaled": national_scaled(test),
    }
