"""Tests for chronological splitting, metrics, baselines, and SARIMAX forecasting."""

import numpy as np
import pandas as pd
import pytest

from app.forecasting.baselines import (
    HistoricalAverageForecaster,
    MovingAverageForecaster,
)
from app.forecasting.evaluation import (
    chronological_split,
    evaluate_models_across_horizons,
)
from app.forecasting.metrics import (
    compute_interval_coverage,
    compute_mae,
    compute_mape,
    compute_rmse,
    evaluate_forecast_metrics,
)
from app.forecasting.sarimax_model import SarimaxForecaster
from app.forecasting.synthetic_data import (
    SyntheticDataConfig,
    aggregate_department_demand,
    generate_synthetic_demand,
)


@pytest.fixture(scope="module")
def sample_dept_df() -> pd.DataFrame:
    raw = generate_synthetic_demand(SyntheticDataConfig(num_days=140, seed=42, spikes=[]))
    return aggregate_department_demand(raw, department="General Medicine")


def _assert_valid_forecast_contract(pred_df: pd.DataFrame, horizon: int) -> None:
    expected_cols = {
        "date",
        "department",
        "model_name",
        "horizon_step",
        "predicted_demand",
        "lower_80",
        "upper_80",
        "lower_95",
        "upper_95",
        "is_simulated",
    }
    assert expected_cols.issubset(set(pred_df.columns))
    assert len(pred_df) == horizon
    assert list(pred_df["horizon_step"]) == list(range(1, horizon + 1))
    assert bool(pred_df["is_simulated"].all()) is True

    # Non-negative & properly nested intervals
    assert (pred_df["lower_95"] >= 0.0).all()
    assert (pred_df["lower_95"] <= pred_df["lower_80"] + 1e-9).all()
    assert (pred_df["lower_80"] <= pred_df["predicted_demand"] + 1e-9).all()
    assert (pred_df["predicted_demand"] <= pred_df["upper_80"] + 1e-9).all()
    assert (pred_df["upper_80"] <= pred_df["upper_95"] + 1e-9).all()


def test_chronological_split_has_no_overlap_or_leakage(sample_dept_df: pd.DataFrame) -> None:
    split = chronological_split(sample_dept_df, train_ratio=0.70, val_ratio=0.15)
    assert len(split.train) + len(split.val) + len(split.test) == len(sample_dept_df)
    assert split.train["date"].max() < split.val["date"].min()
    assert split.val["date"].max() < split.test["date"].min()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: HistoricalAverageForecaster(mode="weekday"),
        lambda: HistoricalAverageForecaster(mode="global"),
        lambda: MovingAverageForecaster(window=7, recursive=True),
        lambda: MovingAverageForecaster(window=14, recursive=False),
    ],
)
def test_baselines_fit_predict_and_interval_ordering(
    sample_dept_df: pd.DataFrame, factory
) -> None:
    split = chronological_split(sample_dept_df)
    model = factory()
    model.fit(split.train)
    pred = model.predict(horizon=7, future_df=split.val.iloc[:7])
    _assert_valid_forecast_contract(pred, horizon=7)


def test_future_df_leakage_guard(sample_dept_df: pd.DataFrame) -> None:
    split = chronological_split(sample_dept_df)
    model = HistoricalAverageForecaster(mode="weekday").fit(split.train)

    with pytest.raises(ValueError, match="Leakage check failed"):
        model.predict(horizon=3, future_df=split.train.iloc[-3:])


def test_sarimax_fit_predict_with_exog(sample_dept_df: pd.DataFrame) -> None:
    split = chronological_split(sample_dept_df)
    model = SarimaxForecaster(order=(1, 1, 1), seasonal_order=(1, 0, 1, 7))
    model.fit(split.train)
    pred = model.predict(horizon=14, future_df=split.val.iloc[:14])
    _assert_valid_forecast_contract(pred, horizon=14)


def test_sarimax_constant_series_graceful_fallback(sample_dept_df: pd.DataFrame) -> None:
    flat_df = sample_dept_df.iloc[:30].copy()
    flat_df["patient_count"] = 50
    model = SarimaxForecaster().fit(flat_df)
    assert model.fallback_used is True
    pred = model.predict(horizon=5)
    _assert_valid_forecast_contract(pred, horizon=5)
    assert np.allclose(pred["predicted_demand"].to_numpy(), 50.0)


def test_mape_zero_guard_and_metrics() -> None:
    y_true = np.array([10.0, 0.0, 20.0])
    y_pred = np.array([12.0, 5.0, 18.0])

    assert compute_mae(y_true, y_pred) == pytest.approx((2.0 + 5.0 + 2.0) / 3.0)
    assert compute_rmse(y_true, y_pred) == pytest.approx(np.sqrt((4.0 + 25.0 + 4.0) / 3.0))
    # Only indices 0 and 2 are non-zero: |10-12|/10 = 0.2, |20-18|/20 = 0.1 -> mean = 15%
    assert compute_mape(y_true, y_pred) == pytest.approx(15.0)
    assert compute_mape(np.array([0.0, 0.0]), np.array([1.0, 2.0])) is None
    assert compute_interval_coverage(
        y_true, np.array([9.0, 1.0, 19.0]), np.array([13.0, 6.0, 21.0])
    ) == pytest.approx(2.0 / 3.0)


def test_evaluate_forecast_metrics_alignment(sample_dept_df: pd.DataFrame) -> None:
    split = chronological_split(sample_dept_df)
    model = MovingAverageForecaster(window=7).fit(split.train)
    future = split.val.iloc[:7]
    pred = model.predict(horizon=7, future_df=future)
    metrics = evaluate_forecast_metrics(future, pred)

    assert metrics["n_obs"] == 7
    assert metrics["mae"] >= 0.0
    assert metrics["rmse"] >= metrics["mae"]
    assert 0.0 <= metrics["coverage_80"] <= 1.0
    assert 0.0 <= metrics["coverage_95"] <= 1.0


def test_evaluate_models_across_horizons_runs_chronologically(
    sample_dept_df: pd.DataFrame,
) -> None:
    factories = {
        "historical_average_weekday": lambda: HistoricalAverageForecaster(mode="weekday"),
        "moving_average_7d": lambda: MovingAverageForecaster(window=7),
        "sarimax": lambda: SarimaxForecaster(order=(1, 1, 1), seasonal_order=(1, 0, 1, 7)),
    }
    report = evaluate_models_across_horizons(
        dept_df=sample_dept_df,
        model_factories=factories,
        horizons=(1, 7),
        eval_split="test",
        max_origins=3,
    )

    assert len(report) == 6
    assert set(report["horizon_days"]) == {1, 7}
    assert set(report["model_name"]) == set(factories.keys())
    assert (report["mae"] >= 0.0).all()
    assert (report["rmse"] >= 0.0).all()
    assert ((report["coverage_95"] >= 0.0) & (report["coverage_95"] <= 1.0)).all()
    assert bool(report["is_simulated"].all()) is True
