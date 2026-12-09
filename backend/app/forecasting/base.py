"""Shared forecasting interface, validation helpers, and prediction interval builders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import timedelta
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

Z_80 = 1.2815515655446004
Z_95 = 1.959963984540054


def prepare_department_series(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and chronologically sort a single-department daily DataFrame."""
    required = {"date", "department", "patient_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    departments = df["department"].unique()
    if len(departments) != 1:
        raise ValueError(
            f"Forecaster expects a single department series, got {list(departments)}."
        )

    work = df.copy()
    work["date_dt"] = pd.to_datetime(work["date"])
    if work["date_dt"].duplicated().any():
        raise ValueError("Duplicate dates detected in department daily series.")
    if (work["patient_count"] < 0).any():
        raise ValueError("patient_count contains negative values.")

    work = work.sort_values("date_dt").reset_index(drop=True)
    return work


def infer_future_dates(
    last_train_date: pd.Timestamp,
    horizon: int,
    future_df: Optional[pd.DataFrame] = None,
) -> List[str]:
    """Resolve target forecast dates and guard against ordering errors."""
    if horizon < 1:
        raise ValueError(f"Forecast horizon must be >= 1, got {horizon}.")

    if future_df is not None:
        if len(future_df) < horizon:
            raise ValueError(
                f"future_df has {len(future_df)} rows, fewer than horizon={horizon}."
            )
        dates = pd.to_datetime(future_df["date"].iloc[:horizon])
        if (dates <= last_train_date).any():
            raise ValueError(
                "Leakage check failed: future_df contains dates <= last training date."
            )
        return [d.date().isoformat() for d in dates]

    return [
        (last_train_date + timedelta(days=step)).date().isoformat()
        for step in range(1, horizon + 1)
    ]


def build_forecast_dataframe(
    dates: Sequence[str],
    department: str,
    model_name: str,
    point_preds: Sequence[float],
    lower_80: Sequence[float],
    upper_80: Sequence[float],
    lower_95: Sequence[float],
    upper_95: Sequence[float],
    is_simulated: bool = True,
) -> pd.DataFrame:
    """Construct a validated, non-negative forecast DataFrame with ordered intervals."""
    point_arr = np.maximum(0.0, np.asarray(point_preds, dtype=float))
    l80_arr = np.maximum(0.0, np.asarray(lower_80, dtype=float))
    u80_arr = np.maximum(0.0, np.asarray(upper_80, dtype=float))
    l95_arr = np.maximum(0.0, np.asarray(lower_95, dtype=float))
    u95_arr = np.maximum(0.0, np.asarray(upper_95, dtype=float))

    # Guarantee nested interval consistency after clamping
    l80_arr = np.minimum(l80_arr, point_arr)
    l95_arr = np.minimum(l95_arr, l80_arr)
    u80_arr = np.maximum(u80_arr, point_arr)
    u95_arr = np.maximum(u95_arr, u80_arr)

    return pd.DataFrame(
        {
            "date": list(dates),
            "department": department,
            "model_name": model_name,
            "horizon_step": np.arange(1, len(dates) + 1, dtype=int),
            "predicted_demand": np.round(point_arr, 3),
            "lower_80": np.round(l80_arr, 3),
            "upper_80": np.round(u80_arr, 3),
            "lower_95": np.round(l95_arr, 3),
            "upper_95": np.round(u95_arr, 3),
            "is_simulated": bool(is_simulated),
        }
    )


def build_normal_interval_forecast(
    dates: Sequence[str],
    department: str,
    model_name: str,
    point_preds: Sequence[float],
    sigmas: Sequence[float],
    is_simulated: bool = True,
) -> pd.DataFrame:
    """Build 80% and 95% normal-approximation intervals from point forecasts & stds."""
    pts = np.asarray(point_preds, dtype=float)
    std = np.maximum(0.0, np.asarray(sigmas, dtype=float))
    return build_forecast_dataframe(
        dates=dates,
        department=department,
        model_name=model_name,
        point_preds=pts,
        lower_80=pts - Z_80 * std,
        upper_80=pts + Z_80 * std,
        lower_95=pts - Z_95 * std,
        upper_95=pts + Z_95 * std,
        is_simulated=is_simulated,
    )


class BaseForecaster(ABC):
    """Abstract base class for CareFlow AI demand forecasting models."""

    name: str = "base_forecaster"

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseForecaster":
        """Fit forecasting parameters strictly on training data."""

    @abstractmethod
    def predict(
        self,
        horizon: int,
        future_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Generate `horizon` daily predictions strictly after the training period."""
