"""Baseline statistical forecasting models for CareFlow AI.

Implements:
1. HistoricalAverageForecaster (overall mean or weekday-stratified mean)
2. MovingAverageForecaster (trailing N-day rolling mean)
"""

from __future__ import annotations

from typing import Dict, Literal, Optional

import numpy as np
import pandas as pd

from .base import (
    BaseForecaster,
    build_normal_interval_forecast,
    infer_future_dates,
    prepare_department_series,
)


class HistoricalAverageForecaster(BaseForecaster):
    """Historical mean baseline, optionally stratified by day of week."""

    def __init__(self, mode: Literal["weekday", "global"] = "weekday") -> None:
        if mode not in ("weekday", "global"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'weekday' or 'global'.")
        self.mode = mode
        self.name = f"historical_average_{mode}"
        self._department: Optional[str] = None
        self._last_train_date: Optional[pd.Timestamp] = None
        self._is_simulated: bool = True
        self._global_mean: float = 0.0
        self._global_std: float = 1.0
        self._weekday_means: Dict[int, float] = {}
        self._weekday_stds: Dict[int, float] = {}
        self._weekday_counts: Dict[int, int] = {}
        self._n_train: int = 0

    def fit(self, train_df: pd.DataFrame) -> "HistoricalAverageForecaster":
        work = prepare_department_series(train_df)
        self._department = str(work["department"].iloc[0])
        self._last_train_date = work["date_dt"].iloc[-1]
        self._is_simulated = bool(work["is_simulated"].all()) if "is_simulated" in work.columns else True
        self._n_train = len(work)

        y = work["patient_count"].to_numpy(dtype=float)
        self._global_mean = float(np.mean(y))
        self._global_std = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0

        self._weekday_means = {}
        self._weekday_stds = {}
        self._weekday_counts = {}

        if self.mode == "weekday":
            work["dow"] = work["date_dt"].dt.day_of_week
            for dow, grp in work.groupby("dow"):
                vals = grp["patient_count"].to_numpy(dtype=float)
                self._weekday_means[int(dow)] = float(np.mean(vals))
                self._weekday_counts[int(dow)] = len(vals)
                self._weekday_stds[int(dow)] = (
                    float(np.std(vals, ddof=1)) if len(vals) > 1 else self._global_std
                )

        return self

    def predict(
        self,
        horizon: int,
        future_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        if self._last_train_date is None or self._department is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        dates = infer_future_dates(self._last_train_date, horizon, future_df)
        preds = []
        sigmas = []

        for date_str in dates:
            if self.mode == "global":
                mean_val = self._global_mean
                std_val = self._global_std * np.sqrt(1.0 + 1.0 / max(1, self._n_train))
            else:
                dow = pd.Timestamp(date_str).day_of_week
                mean_val = self._weekday_means.get(dow, self._global_mean)
                n_grp = max(1, self._weekday_counts.get(dow, self._n_train))
                base_std = self._weekday_stds.get(dow, self._global_std)
                std_val = base_std * np.sqrt(1.0 + 1.0 / n_grp)

            preds.append(mean_val)
            sigmas.append(std_val)

        return build_normal_interval_forecast(
            dates=dates,
            department=self._department,
            model_name=self.name,
            point_preds=preds,
            sigmas=sigmas,
            is_simulated=self._is_simulated,
        )


class MovingAverageForecaster(BaseForecaster):
    """Trailing window moving-average baseline with residual-derived intervals."""

    def __init__(self, window: int = 7, recursive: bool = True) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}.")
        self.window = window
        self.recursive = recursive
        self.name = f"moving_average_{window}d"
        self._department: Optional[str] = None
        self._last_train_date: Optional[pd.Timestamp] = None
        self._is_simulated: bool = True
        self._history_tail: np.ndarray = np.array([], dtype=float)
        self._residual_std: float = 0.0

    def fit(self, train_df: pd.DataFrame) -> "MovingAverageForecaster":
        work = prepare_department_series(train_df)
        self._department = str(work["department"].iloc[0])
        self._last_train_date = work["date_dt"].iloc[-1]
        self._is_simulated = bool(work["is_simulated"].all()) if "is_simulated" in work.columns else True

        y = work["patient_count"].to_numpy(dtype=float)
        effective_window = min(self.window, len(y))
        self._history_tail = y[-effective_window:].copy()

        # Estimate one-step-ahead trailing error strictly causally on training data
        if len(y) > self.window:
            residuals = []
            for idx in range(self.window, len(y)):
                pred_t = float(np.mean(y[idx - self.window : idx]))
                residuals.append(y[idx] - pred_t)
            self._residual_std = (
                float(np.std(residuals, ddof=1)) if len(residuals) > 1 else float(np.std(y, ddof=1))
            )
        else:
            self._residual_std = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0

        return self

    def predict(
        self,
        horizon: int,
        future_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        if self._last_train_date is None or self._department is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        dates = infer_future_dates(self._last_train_date, horizon, future_df)
        buffer = list(self._history_tail)
        preds = []
        sigmas = []

        for step in range(1, horizon + 1):
            next_pred = float(np.mean(buffer[-self.window :]))
            preds.append(next_pred)
            # Uncertainty grows sub-linearly across multi-step horizon
            sigmas.append(self._residual_std * np.sqrt(step))
            if self.recursive:
                buffer.append(next_pred)

        return build_normal_interval_forecast(
            dates=dates,
            department=self._department,
            model_name=self.name,
            point_preds=preds,
            sigmas=sigmas,
            is_simulated=self._is_simulated,
        )
