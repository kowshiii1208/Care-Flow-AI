"""CLI script to generate reproducible synthetic hospital demand & capacity data."""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.forecasting.synthetic_data import (  # noqa: E402
    SyntheticDataConfig,
    default_reference_start_date,
    generate_synthetic_demand,
    save_synthetic_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic hospital demand & capacity dataset (is_simulated=True)."
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Start date YYYY-MM-DD (defaults to ending yesterday based on --days).",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="End date YYYY-MM-DD (overrides --start-date; defaults to yesterday).",
    )
    parser.add_argument("--days", type=int, default=365, help="Number of days to simulate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic" / "hospital_demand_synthetic.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    if args.end_date is not None:
        start_dt = date.fromisoformat(args.end_date) - timedelta(days=args.days - 1)
    elif args.start_date is not None:
        start_dt = date.fromisoformat(args.start_date)
    else:
        start_dt = default_reference_start_date(args.days)

    config = SyntheticDataConfig(
        start_date=start_dt,
        num_days=args.days,
        seed=args.seed,
    )
    df = generate_synthetic_demand(config)
    csv_path, meta_path = save_synthetic_dataset(df, args.output, config=config)

    print(f"[SYNTHETIC DATA] Generated {len(df)} rows across {df['department'].nunique()} departments.")
    print(f"CSV saved to:      {csv_path}")
    print(f"Metadata saved to: {meta_path}")
    print(f"Date range:        {df['date'].min()} -> {df['date'].max()}")
    print(f"is_simulated all?: {bool(df['is_simulated'].all())}")


if __name__ == "__main__":
    main()
