"""XGBoost multi-horizon forecasting pipeline with validation-tuned hyperparameters
and out-of-sample residual-calibrated uncertainty intervals.

Forecasting Strategy:
- Uses **recursive 1-step-ahead forecasting**: a single-step `XGBRegressor` is trained on
  strictly causal historical features (`lag_1`, `lag_2`, `lag_7`, `lag_14`, `lag_28`,
  shifted rolling means/stds, calendar/seasonal features, department encoding, and
  lagged environmental signals).
- At prediction time (`h = 1..horizon`), each predicted step `y_hat_{t+h}` is appended to
  the rolling history buffer to compute causal lag features for step `h + 1`, never
  touching future ground truth.
- Hyperparameters are tuned strictly on an internal chronological validation slice of the
  training data (`inner_train` -> `inner_val`), keeping the held-out test split untouched.
- Prediction intervals (80% and 95%) are calibrated from empirical multi-step recursive
  residuals collected on `inner_val` rather than in-sample training errors.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .base import (
    BaseForecaster,
    build_normal_interval_forecast,
    infer_future_dates,
    prepare_department_series,
)
from .features import FEATURE_COLUMNS, build_single_step_feature_row, build_training_features
from .metrics import compute_mae
from .synthetic_data import _default_holidays

DEFAULT_PARAM_GRID: Tuple[Dict[str, Any], ...] = (
    {
        "max_depth": 3,
        "learning_rate": 0.05,
        "n_estimators": 120,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "min_child_weight": 3,
    },
    {
        "max_depth": 3,
        "learning_rate": 0.08,
        "n_estimators": 180,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "min_child_weight": 3,
    },
    {
        "max_depth": 4,
        "learning_rate": 0.05,
        "n_estimators": 150,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 3.0,
        "min_child_weight": 4,
    },
    {
        "max_depth": 2,
        "learning_rate": 0.08,
        "n_estimators": 140,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_lambda": 2.0,
        "min_child_weight": 3,
    },
)


class XGBoostForecaster(BaseForecaster):
    """Recursive multi-step XGBoost demand forecaster with calibrated intervals."""

    strategy: str = "recursive"

    def __init__(
        self,
        random_state: int = 42,
        tune_hyperparams: bool = True,
        val_fraction: float = 0.20,
        calibration_horizon: int = 14,
        param_grid: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        self.random_state = random_state
        self.tune_hyperparams = tune_hyperparams
        self.val_fraction = val_fraction
        self.calibration_horizon = calibration_horizon
        self.param_grid = tuple(param_grid) if param_grid else DEFAULT_PARAM_GRID
        self.name = "xgboost_recursive"

        self._department: Optional[str] = None
        self._last_train_date: Optional[pd.Timestamp] = None
        self._is_simulated: bool = True
        self._model: Optional[XGBRegressor] = None
        self._history_tail: np.ndarray = np.array([], dtype=float)
        self._last_temp_c: Optional[float] = None
        self._last_aqi: Optional[float] = None
        self._step_sigmas: Dict[int, float] = {}
        self._pooled_sigma: float = 0.0
        self._constant_fallback: Optional[float] = None
        self.fallback_used: bool = False
        self.best_params_: Dict[str, Any] = dict(self.param_grid[0])
        self.val_mae_: Optional[float] = None

    def _make_regressor(self, params: Dict[str, Any]) -> XGBRegressor:
        return XGBRegressor(
            objective="reg:squarederror",
            random_state=self.random_state,
            n_jobs=1,
            verbosity=0,
            **params,
        )

    @staticmethod
    def _rollout_recursive(
        model: XGBRegressor,
        department: str,
        history_values: Sequence[float],
        dates: Sequence[str],
        holidays_flags: Sequence[bool],
        last_temp_c: Optional[float],
        last_aqi: Optional[float],
    ) -> List[float]:
        buffer = list(float(v) for v in history_values)
        preds: List[float] = []
        for idx, d_str in enumerate(dates):
            # Only pass lagged environmental signal on step 1 (from observed origin t-1);
            # avoid leaking future weather at steps >= 2
            temp_val = last_temp_c if idx == 0 else None
            aqi_val = last_aqi if idx == 0 else None
            feat_dict = build_single_step_feature_row(
                target_date=d_str,
                department=department,
                history_values=buffer,
                is_holiday=bool(holidays_flags[idx]),
                last_temp_c=temp_val,
                last_aqi=aqi_val,
            )
            X_step = np.asarray(
                [[feat_dict[col] for col in FEATURE_COLUMNS]],
                dtype=float,
            )
            pred_val = max(0.0, float(model.predict(X_step)[0]))
            preds.append(pred_val)
            buffer.append(pred_val)
        return preds

    def _calibrate_and_tune(self, work: pd.DataFrame) -> None:
        """Tune hyperparameters and collect multi-step recursive residuals on inner_val."""
        n = len(work)
        split_idx = max(40, int(np.floor(n * (1.0 - self.val_fraction))))
        inner_train = work.iloc[:split_idx].copy()
        inner_val = work.iloc[split_idx:].copy()

        X_tr, y_tr, _ = build_training_features(inner_train, min_history_rows=28)
        if len(X_tr) < 12 or len(inner_val) < 3:
            self.best_params_ = dict(self.param_grid[0])
            self._pooled_sigma = float(np.std(work["patient_count"].to_numpy(dtype=float), ddof=1))
            return

        # Select up to 4 evenly spaced rolling origins inside inner_val
        val_len = len(inner_val)
        max_cal_h = min(self.calibration_horizon, val_len)
        max_origins = min(4, max(1, val_len - max_cal_h + 1))
        origin_offsets = np.linspace(
            0, max(0, val_len - max_cal_h), num=max_origins, dtype=int
        )

        candidates = self.param_grid if self.tune_hyperparams else (self.param_grid[0],)
        best_mae = float("inf")
        best_params = dict(candidates[0])
        best_step_errors: Dict[int, List[float]] = {}

        for params in candidates:
            model = self._make_regressor(params)
            model.fit(X_tr.to_numpy(dtype=float), y_tr.to_numpy(dtype=float))

            step_errors: Dict[int, List[float]] = {s: [] for s in range(1, max_cal_h + 1)}
            all_true: List[float] = []
            all_pred: List[float] = []

            for offset in origin_offsets:
                hist_slice = work.iloc[: split_idx + offset]
                fut_slice = work.iloc[split_idx + offset : split_idx + offset + max_cal_h]
                hist_vals = hist_slice["patient_count"].ffill().bfill().to_numpy(dtype=float)
                last_temp = (
                    float(hist_slice["avg_temp_c"].iloc[-1])
                    if "avg_temp_c" in hist_slice.columns and pd.notna(hist_slice["avg_temp_c"].iloc[-1])
                    else None
                )
                last_aqi = (
                    float(hist_slice["aqi"].iloc[-1])
                    if "aqi" in hist_slice.columns and pd.notna(hist_slice["aqi"].iloc[-1])
                    else None
                )
                fut_dates = [str(d) for d in fut_slice["date"].tolist()]
                fut_hols = (
                    [bool(h) for h in fut_slice["is_holiday"].tolist()]
                    if "is_holiday" in fut_slice.columns
                    else [False] * len(fut_dates)
                )

                preds = self._rollout_recursive(
                    model=model,
                    department=self._department or str(work["department"].iloc[0]),
                    history_values=hist_vals[-28:],
                    dates=fut_dates,
                    holidays_flags=fut_hols,
                    last_temp_c=last_temp,
                    last_aqi=last_aqi,
                )
                actuals = fut_slice["patient_count"].to_numpy(dtype=float)
                for step_idx, (yt, yp) in enumerate(zip(actuals, preds), start=1):
                    if not np.isnan(yt):
                        all_true.append(float(yt))
                        all_pred.append(float(yp))
                        step_errors[step_idx].append(float(yt - yp))

            if all_true:
                val_mae = compute_mae(np.asarray(all_true), np.asarray(all_pred))
                if val_mae < best_mae:
                    best_mae = val_mae
                    best_params = dict(params)
                    best_step_errors = step_errors

        self.best_params_ = best_params
        self.val_mae_ = round(best_mae, 4) if best_mae < float("inf") else None

        # Compute empirical validation residual std per horizon step
        pooled_errs = [e for errs in best_step_errors.values() for e in errs]
        if len(pooled_errs) > 1:
            self._pooled_sigma = float(np.std(pooled_errs, ddof=1))
        else:
            self._pooled_sigma = float(np.std(work["patient_count"].to_numpy(dtype=float), ddof=1))

        self._step_sigmas = {}
        for step_idx, errs in best_step_errors.items():
            if len(errs) >= 3:
                step_std = float(np.std(errs, ddof=1))
                # Blend step-specific and pooled std for stability with small origin counts
                self._step_sigmas[step_idx] = 0.5 * step_std + 0.5 * self._pooled_sigma
            else:
                self._step_sigmas[step_idx] = self._pooled_sigma

    def fit(self, train_df: pd.DataFrame) -> "XGBoostForecaster":
        # Allow NaN patient_count in input while checking negative values safely
        if train_df.empty:
            raise ValueError("Input DataFrame cannot be empty.")
        non_na = train_df["patient_count"].dropna()
        if not non_na.empty and (non_na < 0).any():
            raise ValueError("patient_count contains negative values.")

        clean_input = train_df.copy()
        clean_input["patient_count"] = pd.to_numeric(clean_input["patient_count"], errors="coerce")
        # prepare_department_series requires non-negative; fill temporarily only after checking negatives
        filled_check = clean_input.copy()
        filled_check["patient_count"] = filled_check["patient_count"].ffill().bfill().fillna(0.0)
        work = prepare_department_series(filled_check)
        # Restore true NaNs on work["patient_count"] so build_training_features excludes imputed y targets
        orig_sorted = clean_input.assign(date_dt=pd.to_datetime(clean_input["date"])).sort_values("date_dt").reset_index(drop=True)
        work["patient_count"] = orig_sorted["patient_count"]

        self._department = str(work["department"].iloc[0])
        self._last_train_date = work["date_dt"].iloc[-1]
        self._is_simulated = (
            bool(work["is_simulated"].all()) if "is_simulated" in work.columns else True
        )
        self._model = None
        self._constant_fallback = None
        self.fallback_used = False
        self._step_sigmas = {}

        y_raw = work["patient_count"].to_numpy(dtype=float)
        valid_y = y_raw[~np.isnan(y_raw)]
        if len(valid_y) == 0:
            self._constant_fallback = 0.0
            self.fallback_used = True
            return self
        if np.allclose(valid_y, valid_y[0]):
            self._constant_fallback = float(valid_y[0])
            self.fallback_used = True
            return self

        history_clean = work["patient_count"].ffill().bfill().to_numpy(dtype=float)
        self._history_tail = history_clean[-28:].copy()

        self._last_temp_c = (
            float(work["avg_temp_c"].dropna().iloc[-1])
            if "avg_temp_c" in work.columns and not work["avg_temp_c"].dropna().empty
            else None
        )
        self._last_aqi = (
            float(work["aqi"].dropna().iloc[-1])
            if "aqi" in work.columns and not work["aqi"].dropna().empty
            else None
        )

        # Insufficient history fallback (< 35 rows cannot populate lag_28 + train)
        if len(work) < 35 or len(valid_y) < 25:
            self.fallback_used = True
            X_full, y_full, _ = build_training_features(work, min_history_rows=1)
            if len(X_full) < 8:
                self._constant_fallback = float(np.mean(valid_y))
                return self
            self.best_params_ = dict(self.param_grid[0])
            model = self._make_regressor(self.best_params_)
            model.fit(X_full.to_numpy(dtype=float), y_full.to_numpy(dtype=float))
            self._model = model
            self._pooled_sigma = float(np.std(valid_y, ddof=1)) if len(valid_y) > 1 else 0.0
            return self

        # Tune hyperparameters & calibrate intervals on internal chronological validation split
        self._calibrate_and_tune(work)

        # Refit final model on full training data with validation-selected hyperparameters
        X_full, y_full, _ = build_training_features(work, min_history_rows=28)
        if len(X_full) < 10:
            X_full, y_full, _ = build_training_features(work, min_history_rows=1)
            self.fallback_used = True

        model = self._make_regressor(self.best_params_)
        model.fit(X_full.to_numpy(dtype=float), y_full.to_numpy(dtype=float))
        self._model = model
        return self

    def predict(
        self,
        horizon: int,
        future_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        if self._last_train_date is None or self._department is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        dates = infer_future_dates(self._last_train_date, horizon, future_df)

        if self._constant_fallback is not None or self._model is None:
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

        if future_df is not None and "is_holiday" in future_df.columns:
            holidays_flags = [bool(h) for h in future_df["is_holiday"].iloc[:horizon].tolist()]
        else:
            start_d = pd.Timestamp(dates[0]).date()
            hol_set = _default_holidays(start_d, horizon)
            holidays_flags = [pd.Timestamp(d).date() in hol_set for d in dates]

        preds = self._rollout_recursive(
            model=self._model,
            department=self._department,
            history_values=self._history_tail,
            dates=dates,
            holidays_flags=holidays_flags,
            last_temp_c=self._last_temp_c,
            last_aqi=self._last_aqi,
        )

        sigmas: List[float] = []
        for step in range(1, horizon + 1):
            if step in self._step_sigmas:
                sigmas.append(self._step_sigmas[step])
            else:
                # Modest horizon scaling beyond calibrated horizon
                sigmas.append(self._pooled_sigma * np.sqrt(step / max(1, min(step, self.calibration_horizon))))

        return build_normal_interval_forecast(
            dates=dates,
            department=self._department,
            model_name=self.name,
            point_preds=preds,
            sigmas=sigmas,
            is_simulated=self._is_simulated,
        )
