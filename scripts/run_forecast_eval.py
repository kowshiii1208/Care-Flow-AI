"""CLI script to run chronological multi-model forecasting evaluation and model selection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.forecasting.baselines import (  # noqa: E402
    HistoricalAverageForecaster,
    MovingAverageForecaster,
)
from app.forecasting.evaluation import (  # noqa: E402
    evaluate_models_across_horizons,
    select_best_models,
)
from app.forecasting.sarimax_model import SarimaxForecaster  # noqa: E402
from app.forecasting.synthetic_data import (  # noqa: E402
    SyntheticDataConfig,
    aggregate_department_demand,
    generate_synthetic_demand,
)
from app.forecasting.xgboost_model import XGBoostForecaster  # noqa: E402


def _build_model_factories() -> dict:
    return {
        "historical_average_global": lambda: HistoricalAverageForecaster(mode="global"),
        "historical_average_weekday": lambda: HistoricalAverageForecaster(mode="weekday"),
        "moving_average_7d": lambda: MovingAverageForecaster(window=7, recursive=True),
        "sarimax_weekly_exog": lambda: SarimaxForecaster(
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, 7),
        ),
        "xgboost_recursive": lambda: XGBoostForecaster(random_state=42),
    }


def _evaluate_split(agg_df: pd.DataFrame, split_name: str, max_origins: int) -> pd.DataFrame:
    factories = _build_model_factories()
    dept_tables = []
    for dept in sorted(agg_df["department"].unique()):
        dept_df = agg_df[agg_df["department"] == dept].copy()
        res = evaluate_models_across_horizons(
            dept_df=dept_df,
            model_factories=factories,
            horizons=(1, 7, 14),
            eval_split=split_name,  # type: ignore[arg-type]
            max_origins=max_origins,
        )
        dept_tables.append(res)
    return pd.concat(dept_tables, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Historical Average, Moving Average, SARIMAX, and XGBoost chronologically."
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
        help="Held-out chronological split for final benchmark table.",
    )
    parser.add_argument(
        "--max-origins",
        type=int,
        default=5,
        help="Max rolling origins per evaluation split.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic" / "forecast_benchmark_results.csv",
        help="CSV path to write held-out benchmark table.",
    )
    parser.add_argument(
        "--selection-output",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic" / "model_selection_summary.json",
        help="JSON path to write validation-based model selection summary.",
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

    # 1. Validation split evaluation for transparent model selection (zero test leakage)
    val_results = _evaluate_split(agg_df, split_name="val", max_origins=args.max_origins)
    selection = select_best_models(val_results)

    # 2. Target split (default: held-out test) evaluation across all candidate models
    results = _evaluate_split(agg_df, split_name=args.eval_split, max_origins=args.max_origins)

    selected_pairs = {
        (item["department"], item["horizon_days"]): item["selected_model"]
        for item in selection["per_department_horizon"]
    }
    results["selected_on_val"] = [
        selected_pairs.get((row.department, row.horizon_days)) == row.model_name
        for row in results.itertuples(index=False)
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)

    selection_payload = {
        "is_simulated": True,
        "eval_split_for_selection": "val",
        "held_out_eval_split": args.eval_split,
        **selection,
    }
    args.selection_output.write_text(json.dumps(selection_payload, indent=2), encoding="utf-8")

    print("\n=== Validation Model Selection Summary ===")
    print(f"Criterion:        {selection['selection_criterion']}")
    print(f"Overall Winner:   {selection['overall_selected_model']} (Mean Val MAE={selection['overall_mean_val_mae']})")
    print(f"Runner-up:        {selection['overall_runner_up']}")

    print(f"\n=== Held-Out ({args.eval_split}) Benchmark Summary (Mean across Departments) ===")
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
    print(f"Model selection summary saved to:         {args.selection_output}")


if __name__ == "__main__":
    main()
