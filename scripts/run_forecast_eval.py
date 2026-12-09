"""CLI script to run chronological multi-model forecasting evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.forecasting.baselines import (  # noqa: E402
    HistoricalAverageForecaster,
    MovingAverageForecaster,
)
from app.forecasting.evaluation import evaluate_models_across_horizons  # noqa: E402
from app.forecasting.sarimax_model import SarimaxForecaster  # noqa: E402
from app.forecasting.synthetic_data import (  # noqa: E402
    SyntheticDataConfig,
    aggregate_department_demand,
    generate_synthetic_demand,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Historical Average, Moving Average, and SARIMAX chronologically."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic" / "hospital_demand_synthetic.csv",
        help="Path to synthetic CSV (generates in-memory if missing).",
    )
    parser.add_argument(
        "--eval-split",
        choices=["val", "test"],
        default="test",
        help="Chronological split to evaluate.",
    )
    parser.add_argument(
        "--max-origins",
        type=int,
        default=5,
        help="Max rolling origins in evaluation split.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic" / "forecast_benchmark_results.csv",
        help="Optional CSV path to write benchmark table.",
    )
    args = parser.parse_args()

    if args.input.exists():
        raw_df = pd.read_csv(args.input)
        print(f"Loaded dataset: {args.input} ({len(raw_df)} rows)")
    else:
        print("Input CSV not found; generating default 365-day synthetic dataset...")
        raw_df = generate_synthetic_demand(SyntheticDataConfig(num_days=365, seed=42))

    if not bool(raw_df["is_simulated"].all()):
        print("Warning: dataset contains non-simulated records.")
    else:
        print("NOTICE: Evaluating strictly on SYNTHETIC data (is_simulated=True).")

    agg_df = aggregate_department_demand(raw_df)
    model_factories = {
        "historical_average_global": lambda: HistoricalAverageForecaster(mode="global"),
        "historical_average_weekday": lambda: HistoricalAverageForecaster(mode="weekday"),
        "moving_average_7d": lambda: MovingAverageForecaster(window=7, recursive=True),
        "sarimax_weekly_exog": lambda: SarimaxForecaster(
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, 7),
        ),
    }

    dept_tables = []
    for dept in sorted(agg_df["department"].unique()):
        dept_df = agg_df[agg_df["department"] == dept].copy()
        res = evaluate_models_across_horizons(
            dept_df=dept_df,
            model_factories=model_factories,
            horizons=(1, 7, 14),
            eval_split=args.eval_split,
            max_origins=args.max_origins,
        )
        dept_tables.append(res)

    results = pd.concat(dept_tables, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)

    print("\n=== Chronological Model Benchmark Summary (Mean across Departments) ===")
    summary = (
        results.groupby(["horizon_days", "model_name"], as_index=False)[
            ["mae", "rmse", "mape_pct", "coverage_80", "coverage_95"]
        ]
        .mean()
        .round(3)
        .sort_values(["horizon_days", "mae"])
    )
    print(summary.to_string(index=False))
    print(f"\nDetailed per-department benchmark saved to: {args.output}")


if __name__ == "__main__":
    main()
