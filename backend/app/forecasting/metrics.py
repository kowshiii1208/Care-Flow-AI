"""Forecast accuracy and prediction interval evaluation metrics."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0:
        raise ValueError("Cannot compute MAE on empty arrays.")
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0:
        raise ValueError("Cannot compute RMSE on empty arrays.")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_mape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_actual: float = 1e-9,
) -> Optional[float]:
    """Mean Absolute Percentage Error (percentage, 0-100 scale), zero-safe.

    Returns None when no observations satisfy `abs(y_true) > min_actual`, avoiding
    division-by-zero distortion.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0:
        raise ValueError("Cannot compute MAPE on empty arrays.")
    mask = np.abs(yt) > min_actual
    if not np.any(mask):
        return None
    return float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0)


def compute_interval_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Fraction of actual values falling inside `[lower, upper]`."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if yt.size == 0:
        raise ValueError("Cannot compute coverage on empty arrays.")
    return float(np.mean((yt >= lo) & (yt <= hi)))


def evaluate_forecast_metrics(
    actuals_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
) -> Dict[str, Optional[float]]:
    """Join actuals and forecasts on `(date, department)` and compute all metrics."""
    merged = pd.merge(
        actuals_df[["date", "department", "patient_count"]],
        forecast_df[
            [
                "date",
                "department",
                "predicted_demand",
                "lower_80",
                "upper_80",
                "lower_95",
                "upper_95",
            ]
        ],
        on=["date", "department"],
        how="inner",
    )
    if merged.empty:
        raise ValueError("No overlapping (date, department) records between actuals and forecast.")

    yt = merged["patient_count"].to_numpy(dtype=float)
    yp = merged["predicted_demand"].to_numpy(dtype=float)
    zero_count = int(np.sum(np.abs(yt) <= 1e-9))

    return {
        "n_obs": int(len(merged)),
        "mae": round(compute_mae(yt, yp), 4),
        "rmse": round(compute_rmse(yt, yp), 4),
        "mape_pct": (
            round(mape_val, 4)
            if (mape_val := compute_mape(yt, yp)) is not None
            else None
        ),
        "mape_excluded_zeros": zero_count,
        "coverage_80": round(
            compute_interval_coverage(
                yt,
                merged["lower_80"].to_numpy(dtype=float),
                merged["upper_80"].to_numpy(dtype=float),
            ),
            4,
        ),
        "coverage_95": round(
            compute_interval_coverage(
                yt,
                merged["lower_95"].to_numpy(dtype=float),
                merged["upper_95"].to_numpy(dtype=float),
            ),
            4,
        ),
        "mean_width_95": round(
            float(
                np.mean(
                    merged["upper_95"].to_numpy(dtype=float)
                    - merged["lower_95"].to_numpy(dtype=float)
                )
            ),
            4,
        ),
    }
