"""Forecast accuracy metrics for annual prescription volumes.

WAPE is the headline: claim volumes span six orders of magnitude across drugs
and states, so a plain MAPE would be dominated by small series where a handful
of claims is a large percentage error. WAPE weights every series by its actual
volume, which is also how a commercial team weighs it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom else float("nan")


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE - bounded at 200%, so single tiny series cannot blow it up."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom > 0
    return float(np.mean(np.abs(y_true - y_pred)[mask] / denom[mask])) if mask.any() \
        else float("nan")


def bias(y_true, y_pred) -> float:
    """Mean signed error: positive means the forecast runs high."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(y_pred - y_true))


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {"mae": mae(y_true, y_pred), "rmse": rmse(y_true, y_pred),
            "wape": wape(y_true, y_pred), "smape": smape(y_true, y_pred),
            "bias": bias(y_true, y_pred)}


def evaluate_by_group(df: pd.DataFrame, group: str | list[str],
                      y_true: str = "actual", y_pred: str = "forecast") -> pd.DataFrame:
    """Per-segment accuracy, so a good global score cannot hide a bad slice."""
    rows = []
    cols = group if isinstance(group, list) else [group]
    for key, part in df.groupby(group, sort=True):
        m = evaluate(part[y_true], part[y_pred])
        label = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(cols, label)), **m, "n": len(part),
                     "actual_total": float(part[y_true].sum())})
    return pd.DataFrame(rows).sort_values("actual_total", ascending=False)
