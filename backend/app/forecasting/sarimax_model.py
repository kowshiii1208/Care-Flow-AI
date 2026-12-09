"""SARIMAX forecasting pipeline with weekly seasonality and exogenous signals."""

from __future__ import annotations

import warnings
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .base import (
    BaseForecaster,
    build_forecast_dataframe,
    build_normal_interval_forecast,
    infer_future_dates,
    prepare_department_series,
)

DEFAULT_CALENDAR_EXOG: Tuple[str, ...] = (
    "is_weekend",
    "is_holiday",
    "sin_annual",
    "cos_annual",
)


class SarimaxForecaster(BaseForecaster):
    """Seasonal ARIMA with Exogenous Regressors (weekly period s=7)."""

    def __init__(
        self,
        order: Tuple[int, int, int] = (1, 1, 1),
        seasonal_order: Tuple[int, int, int, int] = (1, 0, 1, 7),
        exog_cols: Optional[Sequence[str]] = DEFAULT_CALENDAR_EXOG,
        maxiter: int = 100,
    ) -> None:
        self.order = order
        self.seasonal_order = seasonal_order
        self.exog_cols: Tuple[str, ...] = tuple(exog_cols) if exog_cols else ()
        self.maxiter = maxiter
        self.name = "sarimax"

        self._department: Optional[str] = None
        self._last_train_date: Optional[pd.Timestamp] = None
        self._is_simulated: bool = True
        self._fitted_result = None
        self._constant_fallback: Optional[float] = None
        self.fallback_used: bool = False
        self._active_exog_cols: Tuple[str, ...] = ()

    @staticmethod
    def _extract_exog(df: pd.DataFrame, cols: Tuple[str, ...]) -> Optional[np.ndarray]:
        if not cols:
            return None
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing exogenous columns: {missing}")
        return df[list(cols)].astype(float).to_numpy()

    @staticmethod
    def _build_calendar_exog_from_dates(dates: Sequence[str], cols: Tuple[str, ...]) -> np.ndarray:
        """Synthesize deterministic calendar exogenous columns if future_df is omitted."""
        rows = []
        for date_str in dates:
            ts = pd.Timestamp(date_str)
            day_of_year = ts.day_of_year
            angle = 2.0 * np.pi * (day_of_year / 365.25)
            row_map = {
                "is_weekend": float(ts.day_of_week >= 5),
                "is_holiday": 0.0,
                "sin_annual": float(np.sin(angle)),
                "cos_annual": float(np.cos(angle)),
            }
            unknown = [c for c in cols if c not in row_map]
            if unknown:
                raise ValueError(
                    f"future_df must be supplied when using non-calendar exogenous columns: {unknown}"
                )
            rows.append([row_map[c] for c in cols])
        return np.asarray(rows, dtype=float)

    def fit(self, train_df: pd.DataFrame) -> "SarimaxForecaster":
        work = prepare_department_series(train_df)
        self._department = str(work["department"].iloc[0])
        self._last_train_date = work["date_dt"].iloc[-1]
        self._is_simulated = (
            bool(work["is_simulated"].all()) if "is_simulated" in work.columns else True
        )
        self._fitted_result = None
        self._constant_fallback = None
        self.fallback_used = False

        y = work["patient_count"].to_numpy(dtype=float)
        if np.allclose(y, y[0]):
            self._constant_fallback = float(y[0])
            self.fallback_used = True
            return self

        # Only keep exogenous columns present in train_df if using defaults
        available_exog = tuple(c for c in self.exog_cols if c in work.columns)
        if len(available_exog) != len(self.exog_cols) and self.exog_cols != DEFAULT_CALENDAR_EXOG:
            missing = set(self.exog_cols) - set(available_exog)
            raise ValueError(f"Missing requested exogenous columns in train_df: {sorted(missing)}")
        self._active_exog_cols = available_exog

        # Drop constant exogenous columns in training to avoid rank deficiency
        non_const_exog = tuple(
            c for c in self._active_exog_cols if work[c].astype(float).nunique() > 1
        )
        self._active_exog_cols = non_const_exog
        exog_arr = self._extract_exog(work, self._active_exog_cols)

        # Require sufficient history for seasonal period; simplify if training window is short
        seasonal_period = self.seasonal_order[3] if len(self.seasonal_order) == 4 else 0
        candidate_specs = [(self.order, self.seasonal_order)]
        if len(y) < max(21, seasonal_period * 3):
            candidate_specs = [((1, 0, 1), (0, 0, 0, 0)), ((1, 0, 0), (0, 0, 0, 0))]
            self.fallback_used = True
        else:
            candidate_specs.append(((1, 0, 1), (0, 0, 0, 0)))

        last_err: Optional[Exception] = None
        for idx, (ord_spec, seas_spec) in enumerate(candidate_specs):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = SARIMAX(
                        endog=y,
                        exog=exog_arr,
                        order=ord_spec,
                        seasonal_order=seas_spec,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    res = model.fit(disp=False, maxiter=self.maxiter)
                self._fitted_result = res
                if idx > 0:
                    self.fallback_used = True
                return self
            except Exception as exc:  # pragma: no cover - defensive convergence guard
                last_err = exc

        # Final graceful fallback to historical mean if optimizer fails completely
        self._constant_fallback = float(np.mean(y))
        self.fallback_used = True
        if last_err is not None:
            self._fitted_result = None
        return self

    def predict(
        self,
        horizon: int,
        future_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        if self._last_train_date is None or self._department is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        dates = infer_future_dates(self._last_train_date, horizon, future_df)

        if self._constant_fallback is not None or self._fitted_result is None:
            preds = [self._constant_fallback or 0.0] * horizon
            sigmas = [0.0] * horizon
            return build_normal_interval_forecast(
                dates=dates,
                department=self._department,
                model_name=self.name,
                point_preds=preds,
                sigmas=sigmas,
                is_simulated=self._is_simulated,
            )

        future_exog: Optional[np.ndarray] = None
        if self._active_exog_cols:
            if future_df is not None:
                future_slice = future_df.iloc[:horizon]
                future_exog = self._extract_exog(future_slice, self._active_exog_cols)
            else:
                future_exog = self._build_calendar_exog_from_dates(
                    dates, self._active_exog_cols
                )

        forecast_obj = self._fitted_result.get_forecast(steps=horizon, exog=future_exog)
        point_preds = np.asarray(forecast_obj.predicted_mean, dtype=float)
        ci_80 = np.asarray(forecast_obj.conf_int(alpha=0.20), dtype=float)
        ci_95 = np.asarray(forecast_obj.conf_int(alpha=0.05), dtype=float)

        return build_forecast_dataframe(
            dates=dates,
            department=self._department,
            model_name=self.name,
            point_preds=point_preds,
            lower_80=ci_80[:, 0],
            upper_80=ci_80[:, 1],
            lower_95=ci_95[:, 0],
            upper_95=ci_95[:, 1],
            is_simulated=self._is_simulated,
        )
