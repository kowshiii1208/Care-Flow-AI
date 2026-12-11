"""Chronological train/validation/test splitting and rolling-origin evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Literal, Sequence

import numpy as np
import pandas as pd

from .base import BaseForecaster
from .metrics import (
    compute_interval_coverage,
    compute_mae,
    compute_mape,
    compute_rmse,
)

ModelFactory = Callable[[], BaseForecaster]


@dataclass(frozen=True)
class ChronologicalSplit:
    """Strictly time-ordered dataset partitions with zero temporal overlap."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> ChronologicalSplit:
    """Split DataFrame chronologically by unique sorted dates.

    Ensures `max(train.date) < min(val.date)` and `max(val.date) < min(test.date)`.
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must lie strictly in (0, 1).")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0 to leave room for test.")
    if "date" not in df.columns:
        raise ValueError("DataFrame must contain a 'date' column.")

    unique_dates = sorted(df["date"].unique())
    n_dates = len(unique_dates)
    if n_dates < 10:
        raise ValueError(f"Need at least 10 unique dates to split, got {n_dates}.")

    train_end_idx = max(1, int(np.floor(n_dates * train_ratio)))
    val_end_idx = max(train_end_idx + 1, int(np.floor(n_dates * (train_ratio + val_ratio))))
    if val_end_idx >= n_dates:
        val_end_idx = n_dates - 1

    train_dates = set(unique_dates[:train_end_idx])
    val_dates = set(unique_dates[train_end_idx:val_end_idx])
    test_dates = set(unique_dates[val_end_idx:])

    train_df = df[df["date"].isin(train_dates)].sort_values("date").reset_index(drop=True)
    val_df = df[df["date"].isin(val_dates)].sort_values("date").reset_index(drop=True)
    test_df = df[df["date"].isin(test_dates)].sort_values("date").reset_index(drop=True)

    assert train_df["date"].max() < val_df["date"].min()
    assert val_df["date"].max() < test_df["date"].min()

    return ChronologicalSplit(train=train_df, val=val_df, test=test_df)


def evaluate_models_across_horizons(
    dept_df: pd.DataFrame,
    model_factories: Dict[str, ModelFactory],
    horizons: Sequence[int] = (1, 7, 14),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    eval_split: Literal["val", "test"] = "test",
    max_origins: int = 6,
) -> pd.DataFrame:
    """Benchmark candidate models across multiple horizons using rolling origins.

    For each origin `t` inside the target split (`val` or `test`), each model is
    fitted strictly on observations before `t`, then forecasts `max(horizons)`
    days ahead. Errors are aggregated separately for each requested horizon `h`
    across steps `1..h`, preventing any future data leakage.
    """
    if not horizons or any(h < 1 for h in horizons):
        raise ValueError("horizons must contain positive integers >= 1.")

    sorted_df = dept_df.sort_values("date").reset_index(drop=True)
    department = str(sorted_df["department"].iloc[0])
    split = chronological_split(sorted_df, train_ratio=train_ratio, val_ratio=val_ratio)

    if eval_split == "val":
        eval_start_date = split.val["date"].min()
        eval_end_date = split.val["date"].max()
    elif eval_split == "test":
        eval_start_date = split.test["date"].min()
        eval_end_date = split.test["date"].max()
    else:
        raise ValueError(f"Unsupported eval_split={eval_split!r}; expected 'val' or 'test'.")

    eval_mask = (sorted_df["date"] >= eval_start_date) & (sorted_df["date"] <= eval_end_date)
    eval_indices = sorted_df.index[eval_mask].tolist()
    max_h = max(horizons)

    # Valid origins need at least max_h future days available in sorted_df
    valid_origins = [idx for idx in eval_indices if idx + max_h <= len(sorted_df)]
    if not valid_origins:
        # Fall back to single origin at start of eval split truncated to available days
        first_idx = eval_indices[0]
        available_h = len(sorted_df) - first_idx
        if available_h < 1:
            raise ValueError("Insufficient observations in evaluation split.")
        valid_origins = [first_idx]
        effective_horizons = tuple(h for h in sorted(horizons) if h <= available_h) or (available_h,)
        max_h = max(effective_horizons)
    else:
        effective_horizons = tuple(sorted(horizons))

    if len(valid_origins) > max_origins:
        pick = np.linspace(0, len(valid_origins) - 1, num=max_origins, dtype=int)
        selected_origins = [valid_origins[i] for i in pick]
    else:
        selected_origins = valid_origins

    # Store per-(model, horizon) predictions aligned with actuals
    collected: Dict[tuple[str, int], List[pd.DataFrame]] = {
        (model_key, h): []
        for model_key in model_factories
        for h in effective_horizons
    }

    for origin_idx in selected_origins:
        train_slice = sorted_df.iloc[:origin_idx].copy()
        future_slice = sorted_df.iloc[origin_idx : origin_idx + max_h].copy()
        assert train_slice["date"].max() < future_slice["date"].min()

        for model_key, factory in model_factories.items():
            forecaster = factory()
            forecaster.fit(train_slice)
            full_pred = forecaster.predict(horizon=max_h, future_df=future_slice)
            merged = pd.merge(
                future_slice[["date", "department", "patient_count"]],
                full_pred,
                on=["date", "department"],
                how="inner",
            )
            for h in effective_horizons:
                collected[(model_key, h)].append(merged.iloc[:h].copy())

    rows: List[dict] = []
    for model_key in model_factories:
        for h in effective_horizons:
            df_h = pd.concat(collected[(model_key, h)], ignore_index=True)
            yt = df_h["patient_count"].to_numpy(dtype=float)
            yp = df_h["predicted_demand"].to_numpy(dtype=float)
            mape_val = compute_mape(yt, yp)
            rows.append(
                {
                    "department": department,
                    "eval_split": eval_split,
                    "model_name": model_key,
                    "horizon_days": int(h),
                    "n_origins": len(selected_origins),
                    "n_predictions": int(len(df_h)),
                    "mae": round(compute_mae(yt, yp), 4),
                    "rmse": round(compute_rmse(yt, yp), 4),
                    "mape_pct": round(mape_val, 4) if mape_val is not None else None,
                    "coverage_80": round(
                        compute_interval_coverage(
                            yt,
                            df_h["lower_80"].to_numpy(dtype=float),
                            df_h["upper_80"].to_numpy(dtype=float),
                        ),
                        4,
                    ),
                    "coverage_95": round(
                        compute_interval_coverage(
                            yt,
                            df_h["lower_95"].to_numpy(dtype=float),
                            df_h["upper_95"].to_numpy(dtype=float),
                        ),
                        4,
                    ),
                    "is_simulated": bool(sorted_df["is_simulated"].all())
                    if "is_simulated" in sorted_df.columns
                    else True,
                }
            )

    return (
        pd.DataFrame.from_records(rows)
        .sort_values(["department", "horizon_days", "mae"])
        .reset_index(drop=True)
    )


def select_best_models(val_results: pd.DataFrame) -> Dict[str, object]:
    """Select best forecasting model transparently using chronological validation metrics.

    Selection criterion: lowest validation MAE (tie-breaker: lowest RMSE).
    Never assumes any model family is superior a priori.
    """
    if val_results.empty:
        raise ValueError("Cannot select models from an empty validation benchmark DataFrame.")

    per_dept_horizon: List[dict] = []
    for (dept, horizon), grp in val_results.groupby(["department", "horizon_days"]):
        ranked = grp.sort_values(["mae", "rmse", "model_name"]).reset_index(drop=True)
        winner = ranked.iloc[0]
        runner_up = ranked.iloc[1] if len(ranked) > 1 else None
        margin_mae = (
            round(float(runner_up["mae"] - winner["mae"]), 4)
            if runner_up is not None
            else 0.0
        )
        per_dept_horizon.append(
            {
                "department": str(dept),
                "horizon_days": int(horizon),
                "selected_model": str(winner["model_name"]),
                "val_mae": float(winner["mae"]),
                "val_rmse": float(winner["rmse"]),
                "val_mape_pct": (
                    float(winner["mape_pct"]) if pd.notna(winner["mape_pct"]) else None
                ),
                "runner_up_model": str(runner_up["model_name"]) if runner_up is not None else None,
                "mae_margin_over_runner_up": margin_mae,
                "reason": (
                    f"Lowest chronological validation MAE ({float(winner['mae']):.3f}) "
                    f"at {int(horizon)}d horizon"
                    + (
                        f", beating {runner_up['model_name']} ({float(runner_up['mae']):.3f}) by {margin_mae:.3f}"
                        if runner_up is not None
                        else ""
                    )
                ),
            }
        )

    # Overall mean validation performance across departments & horizons
    overall_ranked = (
        val_results.groupby("model_name", as_index=False)[
            ["mae", "rmse", "mape_pct", "coverage_80", "coverage_95"]
        ]
        .mean()
        .sort_values(["mae", "rmse", "model_name"])
        .reset_index(drop=True)
    )
    overall_winner = overall_ranked.iloc[0]
    overall_runner = overall_ranked.iloc[1] if len(overall_ranked) > 1 else None

    # Per-department overall (averaged across evaluated horizons)
    dept_overall: List[dict] = []
    for dept, grp in val_results.groupby("department"):
        ranked_dept = (
            grp.groupby("model_name", as_index=False)[["mae", "rmse", "mape_pct"]]
            .mean()
            .sort_values(["mae", "rmse", "model_name"])
            .reset_index(drop=True)
        )
        w = ranked_dept.iloc[0]
        r = ranked_dept.iloc[1] if len(ranked_dept) > 1 else None
        dept_overall.append(
            {
                "department": str(dept),
                "selected_model": str(w["model_name"]),
                "mean_val_mae": round(float(w["mae"]), 4),
                "mean_val_rmse": round(float(w["rmse"]), 4),
                "runner_up_model": str(r["model_name"]) if r is not None else None,
                "runner_up_mae": round(float(r["mae"]), 4) if r is not None else None,
            }
        )

    return {
        "selection_criterion": "Chronological validation MAE (tie-breaker: validation RMSE)",
        "overall_selected_model": str(overall_winner["model_name"]),
        "overall_mean_val_mae": round(float(overall_winner["mae"]), 4),
        "overall_mean_val_rmse": round(float(overall_winner["rmse"]), 4),
        "overall_runner_up": (
            str(overall_runner["model_name"]) if overall_runner is not None else None
        ),
        "overall_ranking": overall_ranked.round(4).where(overall_ranked.notna(), None).to_dict("records"),
        "per_department": dept_overall,
        "per_department_horizon": per_dept_horizon,
    }
