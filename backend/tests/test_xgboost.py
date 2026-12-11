"""Automated tests for causal feature engineering, XGBoostForecaster, and model selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.forecasting.evaluation import chronological_split, select_best_models
from app.forecasting.features import (
    FEATURE_COLUMNS,
    build_single_step_feature_row,
    build_training_features,
    encode_department,
)
from app.forecasting.synthetic_data import (
    SyntheticDataConfig,
    aggregate_department_demand,
    generate_synthetic_demand,
)
from app.forecasting.xgboost_model import XGBoostForecaster


@pytest.fixture(scope="module")
def all_depts_agg_df() -> pd.DataFrame:
    raw = generate_synthetic_demand(SyntheticDataConfig(num_days=160, seed=42, spikes=[]))
    return aggregate_department_demand(raw)


def test_feature_generation_lags_and_rolling_exactness() -> None:
    dates = pd.date_range("2026-01-01", periods=45, freq="D")
    vals = np.arange(10.0, 55.0)
    df = pd.DataFrame(
        {
            "date": [d.date().isoformat() for d in dates],
            "department": "Cardiology",
            "patient_count": vals,
            "is_holiday": False,
            "avg_temp_c": 22.0 + np.arange(45) * 0.1,
            "aqi": 80.0 + np.arange(45),
        }
    )

    X, y, meta = build_training_features(df, min_history_rows=28)
    assert list(X.columns) == list(FEATURE_COLUMNS)
    assert len(X) == 45 - 28
    assert len(y) == len(X)
    assert len(meta) == len(X)

    # First row after trim corresponds to index 28 (patient_count = 38.0)
    first_row = X.iloc[0]
    assert y.iloc[0] == pytest.approx(38.0)
    assert first_row["lag_1"] == pytest.approx(37.0)
    assert first_row["lag_2"] == pytest.approx(36.0)
    assert first_row["lag_7"] == pytest.approx(31.0)
    assert first_row["lag_14"] == pytest.approx(24.0)
    assert first_row["lag_28"] == pytest.approx(10.0)

    # Shifted rolling mean/std over [31..37] (excluding target 38.0)
    win7 = vals[21:28]
    win14 = vals[14:28]
    assert first_row["rolling_mean_7"] == pytest.approx(np.mean(win7))
    assert first_row["rolling_mean_14"] == pytest.approx(np.mean(win14))
    assert first_row["rolling_std_7"] == pytest.approx(np.std(win7, ddof=0))
    assert first_row["rolling_std_14"] == pytest.approx(np.std(win14, ddof=0))
    assert first_row["department_code"] == float(encode_department("Cardiology"))


def test_causal_leakage_prevention() -> None:
    dates = pd.date_range("2026-01-01", periods=50, freq="D")
    base_vals = np.linspace(40.0, 90.0, num=50)
    df_orig = pd.DataFrame(
        {
            "date": [d.date().isoformat() for d in dates],
            "department": "Pulmonology",
            "patient_count": base_vals.copy(),
            "avg_temp_c": np.full(50, 20.0),
            "aqi": np.full(50, 95.0),
        }
    )
    df_perturbed = df_orig.copy()
    # Perturb the final row's target and weather; strictly earlier rows' features must stay identical
    df_perturbed.loc[49, "patient_count"] = 9999.0
    df_perturbed.loc[49, "avg_temp_c"] = -50.0
    df_perturbed.loc[49, "aqi"] = 500.0

    X_orig, _, _ = build_training_features(df_orig, min_history_rows=28)
    X_pert, _, _ = build_training_features(df_perturbed, min_history_rows=28)

    # Row index -2 (date index 48) and all earlier rows cannot see row 49
    pd.testing.assert_frame_equal(X_orig.iloc[:-1], X_pert.iloc[:-1])
    # Even at row 49 itself, features X.iloc[-1] cannot see target y[49] or weather[49]
    pd.testing.assert_series_equal(X_orig.iloc[-1], X_pert.iloc[-1])

    # Single-step feature helper matches training row at same index
    step_row = build_single_step_feature_row(
        target_date=df_orig["date"].iloc[40],
        department="Pulmonology",
        history_values=base_vals[:40],
        is_holiday=False,
        last_temp_c=20.0,
        last_aqi=95.0,
    )
    train_row_idx = 40 - 28
    for col in ("lag_1", "lag_7", "lag_28", "rolling_mean_7", "rolling_std_7"):
        assert step_row[col] == pytest.approx(float(X_orig.iloc[train_row_idx][col]))


def test_xgboost_fit_predict_all_horizons_and_reproducibility(
    all_depts_agg_df: pd.DataFrame,
) -> None:
    dept_df = all_depts_agg_df[all_depts_agg_df["department"] == "General Medicine"].copy()
    split = chronological_split(dept_df, train_ratio=0.70, val_ratio=0.15)

    m1 = XGBoostForecaster(random_state=42).fit(split.train)
    m2 = XGBoostForecaster(random_state=42).fit(split.train)

    assert m1.strategy == "recursive"
    assert m1.val_mae_ is not None

    for horizon in (1, 7, 14):
        p1 = m1.predict(horizon=horizon, future_df=split.val.iloc[:horizon])
        p2 = m2.predict(horizon=horizon, future_df=split.val.iloc[:horizon])
        pd.testing.assert_frame_equal(p1, p2)

        assert len(p1) == horizon
        assert list(p1["horizon_step"]) == list(range(1, horizon + 1))
        assert bool(p1["is_simulated"].all()) is True
        assert (p1["lower_95"] >= 0.0).all()
        assert (p1["lower_95"] <= p1["lower_80"] + 1e-9).all()
        assert (p1["lower_80"] <= p1["predicted_demand"] + 1e-9).all()
        assert (p1["predicted_demand"] <= p1["upper_80"] + 1e-9).all()
        assert (p1["upper_80"] <= p1["upper_95"] + 1e-9).all()

    with pytest.raises(ValueError, match="Leakage check failed"):
        m1.predict(horizon=3, future_df=split.train.iloc[-3:])


def test_xgboost_all_six_departments(all_depts_agg_df: pd.DataFrame) -> None:
    depts = sorted(all_depts_agg_df["department"].unique())
    assert len(depts) == 6
    for dept in depts:
        d = all_depts_agg_df[all_depts_agg_df["department"] == dept].copy()
        split = chronological_split(d)
        model = XGBoostForecaster(random_state=42, tune_hyperparams=False).fit(split.train)
        pred = model.predict(7, future_df=split.val.iloc[:7])
        assert len(pred) == 7
        assert (pred["department"] == dept).all()


def test_xgboost_missing_observations_and_insufficient_history(
    all_depts_agg_df: pd.DataFrame,
) -> None:
    d = all_depts_agg_df[all_depts_agg_df["department"] == "Cardiology"].copy()

    # Missing observations (NaN targets in training)
    with_nans = d.iloc[:90].copy()
    with_nans.loc[with_nans.index[[10, 35, 52]], "patient_count"] = np.nan
    model_nan = XGBoostForecaster(random_state=42, tune_hyperparams=False).fit(with_nans)
    pred_nan = model_nan.predict(7)
    assert len(pred_nan) == 7
    assert pred_nan["predicted_demand"].notna().all()

    # Insufficient historical observations (< 35 rows)
    short_df = d.iloc[:20].copy()
    model_short = XGBoostForecaster(random_state=42).fit(short_df)
    assert model_short.fallback_used is True
    pred_short = model_short.predict(7)
    assert len(pred_short) == 7
    assert (pred_short["predicted_demand"] >= 0.0).all()


def test_model_selection_prefers_lowest_validation_mae() -> None:
    # Construct synthetic validation results where SARIMAX beats XGBoost
    val_df = pd.DataFrame(
        [
            {"department": "Cardiology", "horizon_days": 7, "model_name": "sarimax_weekly_exog", "mae": 9.8, "rmse": 12.1, "mape_pct": 14.0, "coverage_80": 0.80, "coverage_95": 0.94},
            {"department": "Cardiology", "horizon_days": 7, "model_name": "xgboost_recursive", "mae": 11.4, "rmse": 14.0, "mape_pct": 16.0, "coverage_80": 0.78, "coverage_95": 0.92},
            {"department": "Pulmonology", "horizon_days": 7, "model_name": "sarimax_weekly_exog", "mae": 10.5, "rmse": 13.0, "mape_pct": 15.0, "coverage_80": 0.80, "coverage_95": 0.93},
            {"department": "Pulmonology", "horizon_days": 7, "model_name": "xgboost_recursive", "mae": 9.9, "rmse": 12.5, "mape_pct": 14.5, "coverage_80": 0.80, "coverage_95": 0.94},
        ]
    )
    sel = select_best_models(val_df)
    # Mean val MAE: SARIMAX = (9.8+10.5)/2 = 10.15 < XGBoost = (11.4+9.9)/2 = 10.65
    assert sel["overall_selected_model"] == "sarimax_weekly_exog"
    dept_map = {item["department"]: item["selected_model"] for item in sel["per_department"]}
    assert dept_map["Cardiology"] == "sarimax_weekly_exog"
    assert dept_map["Pulmonology"] == "xgboost_recursive"
