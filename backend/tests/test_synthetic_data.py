"""Tests for the CareFlow AI synthetic hospital demand generator."""

from datetime import date

import pandas as pd
import pytest

from app.forecasting.synthetic_data import (
    DATA_SOURCE_TAG,
    SpikeEvent,
    SyntheticDataConfig,
    aggregate_department_demand,
    generate_synthetic_demand,
    save_synthetic_dataset,
)


def test_schema_and_provenance_flags() -> None:
    cfg = SyntheticDataConfig(start_date=date(2025, 1, 1), num_days=45, seed=42)
    df = generate_synthetic_demand(cfg)

    expected_cols = {
        "date",
        "department",
        "ailment_category",
        "patient_count",
        "opd_capacity",
        "available_beds",
        "staff_availability",
        "weekday",
        "day_of_week",
        "is_weekend",
        "is_holiday",
        "month",
        "season",
        "sin_annual",
        "cos_annual",
        "avg_temp_c",
        "aqi",
        "active_spike_event",
        "is_simulated",
        "data_source",
    }
    assert expected_cols.issubset(set(df.columns))
    assert not df.empty
    assert bool(df["is_simulated"].all()) is True
    assert (df["data_source"] == DATA_SOURCE_TAG).all()
    assert (df["patient_count"] >= 0).all()
    assert (df["opd_capacity"] > 0).all()
    assert (df["available_beds"] >= 0).all()
    assert (df["staff_availability"] > 0).all()


def test_reproducibility_with_seed() -> None:
    cfg_a = SyntheticDataConfig(num_days=30, seed=101, spikes=[])
    cfg_b = SyntheticDataConfig(num_days=30, seed=101, spikes=[])
    cfg_c = SyntheticDataConfig(num_days=30, seed=202, spikes=[])

    df_a = generate_synthetic_demand(cfg_a)
    df_b = generate_synthetic_demand(cfg_b)
    df_c = generate_synthetic_demand(cfg_c)

    pd.testing.assert_frame_equal(df_a, df_b)
    assert not df_a["patient_count"].equals(df_c["patient_count"])


def test_configurable_spike_increases_demand() -> None:
    base_cfg = SyntheticDataConfig(
        start_date=date(2025, 3, 1),
        num_days=40,
        seed=7,
        spikes=[],
    )
    spike_cfg = SyntheticDataConfig(
        start_date=date(2025, 3, 1),
        num_days=40,
        seed=7,
        spikes=[
            SpikeEvent(
                name="test_respiratory_spike",
                start_date=date(2025, 3, 15),
                end_date=date(2025, 3, 25),
                department="Pulmonology",
                ailment_category="respiratory_infection",
                multiplier=2.5,
            )
        ],
    )

    df_base = generate_synthetic_demand(base_cfg)
    df_spike = generate_synthetic_demand(spike_cfg)

    mask = (
        (df_spike["department"] == "Pulmonology")
        & (df_spike["ailment_category"] == "respiratory_infection")
        & (df_spike["date"] >= "2025-03-15")
        & (df_spike["date"] <= "2025-03-25")
    )
    assert (df_spike.loc[mask, "active_spike_event"] == "test_respiratory_spike").all()
    assert df_spike.loc[mask, "patient_count"].sum() > df_base.loc[mask, "patient_count"].sum() * 1.5


def test_capacity_consistency_and_weekend_reduction() -> None:
    df = generate_synthetic_demand(SyntheticDataConfig(num_days=28, seed=12, spikes=[]))

    # Every ailment row for the same (date, department) must share exact capacity values
    nunique_caps = df.groupby(["date", "department"])[
        ["opd_capacity", "available_beds", "staff_availability"]
    ].nunique()
    assert (nunique_caps == 1).all().all()

    # Elective General Medicine OPD capacity should be lower on weekends than weekdays
    gm = df[df["department"] == "General Medicine"].drop_duplicates(subset=["date"])
    weekday_opd = gm[~gm["is_weekend"]]["opd_capacity"].mean()
    weekend_opd = gm[gm["is_weekend"]]["opd_capacity"].mean()
    assert weekend_opd < weekday_opd


def test_department_aggregation_preserves_capacity() -> None:
    df = generate_synthetic_demand(SyntheticDataConfig(num_days=21, seed=5, spikes=[]))
    agg = aggregate_department_demand(df, department="General Medicine")

    assert len(agg) == 21
    assert (agg["department"] == "General Medicine").all()
    assert bool(agg["is_simulated"].all()) is True

    sample_date = agg["date"].iloc[0]
    raw_day = df[(df["department"] == "General Medicine") & (df["date"] == sample_date)]
    assert agg.loc[agg["date"] == sample_date, "patient_count"].iloc[0] == raw_day["patient_count"].sum()
    assert agg.loc[agg["date"] == sample_date, "opd_capacity"].iloc[0] == raw_day["opd_capacity"].iloc[0]


def test_save_synthetic_dataset_writes_csv_and_metadata(tmp_path) -> None:
    cfg = SyntheticDataConfig(num_days=20, seed=9, spikes=[])
    df = generate_synthetic_demand(cfg)
    out_csv = tmp_path / "synthetic_test.csv"
    csv_path, meta_path = save_synthetic_dataset(df, out_csv, config=cfg)

    assert csv_path.exists()
    assert meta_path.exists()
    meta_text = meta_path.read_text(encoding="utf-8")
    assert '"is_simulated": true' in meta_text


def test_invalid_spike_dates_rejected() -> None:
    with pytest.raises(ValueError, match="end_date must be >= start_date"):
        SpikeEvent(
            name="bad_spike",
            start_date=date(2025, 5, 10),
            end_date=date(2025, 5, 1),
            multiplier=1.4,
        )
