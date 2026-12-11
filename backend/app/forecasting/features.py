"""Causal time-series feature engineering for hospital demand forecasting.

Strictly prevents data leakage:
- All autoregressive lags (`lag_1..lag_28`) and rolling statistics (`rolling_mean_*`,
  `rolling_std_*`) are computed exclusively from shifted historical observations (`t - 1`
  and earlier), never incorporating the target observation `y_t`.
- Calendar and annual cyclical features are deterministic functions of the target date.
- Environmental signals (`avg_temp_c`, `aqi`), when present, are strictly lagged (`t - 1`)
  so future unobservable weather is never leaked at prediction time.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .synthetic_data import _default_holidays, default_department_configs

LAG_STEPS: Tuple[int, ...] = (1, 2, 7, 14, 28)

FEATURE_COLUMNS: Tuple[str, ...] = (
    "lag_1",
    "lag_2",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7",
    "rolling_std_14",
    "day_of_week",
    "day_of_year",
    "month",
    "week_of_year",
    "is_weekend",
    "is_holiday",
    "sin_annual",
    "cos_annual",
    "department_code",
    "avg_temp_c_lag_1",
    "aqi_lag_1",
)


def default_department_encoding() -> Dict[str, int]:
    """Deterministic integer encoding for the configured hospital departments."""
    names = sorted(d.name for d in default_department_configs())
    return {name: idx for idx, name in enumerate(names)}


def encode_department(
    department: str,
    department_map: Optional[Dict[str, int]] = None,
) -> int:
    mapping = department_map if department_map is not None else default_department_encoding()
    return int(mapping.get(department, -1))


def _calendar_features_for_timestamp(
    ts: pd.Timestamp,
    is_holiday: bool = False,
) -> Dict[str, float]:
    day_of_year = int(ts.day_of_year)
    angle = 2.0 * np.pi * (day_of_year / 365.25)
    dow = int(ts.day_of_week)
    return {
        "day_of_week": float(dow),
        "day_of_year": float(day_of_year),
        "month": float(ts.month),
        "week_of_year": float(int(ts.isocalendar().week)),
        "is_weekend": float(dow >= 5),
        "is_holiday": float(bool(is_holiday)),
        "sin_annual": float(np.sin(angle)),
        "cos_annual": float(np.cos(angle)),
    }


def build_training_features(
    df: pd.DataFrame,
    min_history_rows: int = 28,
    department_map: Optional[Dict[str, int]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build strictly causal tabular feature matrix `X`, target `y`, and metadata rows.

    Handles missing `patient_count` observations safely:
    - Computes lag/rolling features over a forward-filled continuity series so missing
      days do not collapse rolling windows, while dropping rows whose true `patient_count`
      was missing from regression targets `y`.
    """
    required = {"date", "department", "patient_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for feature generation: {sorted(missing)}")
    if df.empty:
        raise ValueError("Cannot build features from an empty DataFrame.")

    work = df.copy()
    work["date_dt"] = pd.to_datetime(work["date"])
    work = work.sort_values(["department", "date_dt"]).reset_index(drop=True)

    # Infer default holidays if column missing
    if "is_holiday" not in work.columns:
        start_d = work["date_dt"].min().date()
        end_d = work["date_dt"].max().date()
        span_days = max(1, (end_d - start_d).days + 1)
        hol_set = _default_holidays(start_d, span_days)
        work["is_holiday"] = work["date_dt"].dt.date.isin(hol_set)

    frames: List[pd.DataFrame] = []
    for dept, grp in work.groupby("department", sort=False):
        g = grp.sort_values("date_dt").reset_index(drop=True)
        raw_y = pd.to_numeric(g["patient_count"], errors="coerce")
        # Continuity series for lag construction only; original NaN targets stay excluded from y
        y_for_lags = raw_y.ffill().bfill()

        shifted_1 = y_for_lags.shift(1)
        for lag in LAG_STEPS:
            g[f"lag_{lag}"] = y_for_lags.shift(lag)

        g["rolling_mean_7"] = shifted_1.rolling(window=7, min_periods=1).mean()
        g["rolling_mean_14"] = shifted_1.rolling(window=14, min_periods=1).mean()
        g["rolling_std_7"] = shifted_1.rolling(window=7, min_periods=2).std(ddof=0)
        g["rolling_std_14"] = shifted_1.rolling(window=14, min_periods=2).std(ddof=0)

        g["day_of_week"] = g["date_dt"].dt.day_of_week.astype(float)
        g["day_of_year"] = g["date_dt"].dt.day_of_year.astype(float)
        g["month"] = g["date_dt"].dt.month.astype(float)
        g["week_of_year"] = g["date_dt"].dt.isocalendar().week.astype(float)
        g["is_weekend"] = (g["date_dt"].dt.day_of_week >= 5).astype(float)
        g["is_holiday"] = g["is_holiday"].astype(float)

        angles = 2.0 * np.pi * (g["day_of_year"] / 365.25)
        g["sin_annual"] = np.sin(angles)
        g["cos_annual"] = np.cos(angles)
        g["department_code"] = float(encode_department(str(dept), department_map))

        if "avg_temp_c" in g.columns:
            g["avg_temp_c_lag_1"] = pd.to_numeric(g["avg_temp_c"], errors="coerce").shift(1)
        else:
            g["avg_temp_c_lag_1"] = np.nan

        if "aqi" in g.columns:
            g["aqi_lag_1"] = pd.to_numeric(g["aqi"], errors="coerce").shift(1)
        else:
            g["aqi_lag_1"] = np.nan

        g["_raw_target"] = raw_y

        # Trim warm-up rows when history is ample so lag_28 is populated
        if min_history_rows > 0 and len(g) > min_history_rows + 15:
            g = g.iloc[min_history_rows:].copy()
        else:
            # At minimum, lag_1 must exist
            g = g.iloc[1:].copy()

        frames.append(g)

    combined = pd.concat(frames, ignore_index=True)
    # Exclude rows where the ground-truth target itself was missing
    valid_mask = combined["_raw_target"].notna()
    combined = combined.loc[valid_mask].reset_index(drop=True)

    X = combined[list(FEATURE_COLUMNS)].astype(float)
    y = combined["_raw_target"].astype(float)
    meta = combined[["date", "department"]].copy()
    return X, y, meta


def build_single_step_feature_row(
    target_date: str,
    department: str,
    history_values: Sequence[float],
    is_holiday: bool = False,
    last_temp_c: Optional[float] = None,
    last_aqi: Optional[float] = None,
    department_map: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    """Construct one causal feature dict for `target_date` using past `history_values`."""
    hist = np.asarray(history_values, dtype=float)
    n = len(hist)
    ts = pd.Timestamp(target_date)

    row: Dict[str, float] = {}
    for lag in LAG_STEPS:
        row[f"lag_{lag}"] = float(hist[-lag]) if n >= lag else np.nan

    win7 = hist[-7:] if n >= 1 else np.array([], dtype=float)
    win14 = hist[-14:] if n >= 1 else np.array([], dtype=float)

    row["rolling_mean_7"] = float(np.nanmean(win7)) if win7.size >= 1 else np.nan
    row["rolling_mean_14"] = float(np.nanmean(win14)) if win14.size >= 1 else np.nan
    row["rolling_std_7"] = float(np.nanstd(win7, ddof=0)) if win7.size >= 2 else np.nan
    row["rolling_std_14"] = float(np.nanstd(win14, ddof=0)) if win14.size >= 2 else np.nan

    row.update(_calendar_features_for_timestamp(ts, is_holiday=is_holiday))
    row["department_code"] = float(encode_department(department, department_map))
    row["avg_temp_c_lag_1"] = float(last_temp_c) if (last_temp_c is not None and not np.isnan(last_temp_c)) else np.nan
    row["aqi_lag_1"] = float(last_aqi) if (last_aqi is not None and not np.isnan(last_aqi)) else np.nan
    return row
