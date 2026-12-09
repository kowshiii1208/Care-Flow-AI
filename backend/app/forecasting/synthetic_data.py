"""Configurable synthetic hospital demand and capacity data generator.

IMPORTANT: All outputs produced by this module are synthetic (`is_simulated=True`)
and designed strictly for operational planning, forecasting research, and
capacity simulation. They do not represent real clinical or hospital records.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

DATA_SOURCE_TAG = "synthetic_generator_v1"

WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


class SpikeEvent(BaseModel):
    """Configurable demand surge event for stress-testing forecasts and capacity."""

    name: str = Field(..., min_length=1)
    start_date: date
    end_date: date
    department: Optional[str] = Field(
        default=None,
        description="Target department name, or None to affect all departments.",
    )
    ailment_category: Optional[str] = Field(
        default=None,
        description="Target ailment category, or None to affect all categories.",
    )
    multiplier: float = Field(..., gt=0.0, le=10.0)

    @model_validator(mode="after")
    def validate_date_order(self) -> "SpikeEvent":
        if self.end_date < self.start_date:
            raise ValueError("SpikeEvent end_date must be >= start_date.")
        return self


class DepartmentConfig(BaseModel):
    """Operational profile for a simulated hospital department."""

    name: str
    base_daily_demand: float = Field(..., gt=0.0)
    opd_capacity: int = Field(..., gt=0)
    base_beds: int = Field(..., ge=0)
    base_staff: int = Field(..., gt=0)
    weekday_multipliers: List[float] = Field(
        default_factory=lambda: [1.15, 1.12, 1.08, 1.05, 1.00, 0.78, 0.58],
        min_length=7,
        max_length=7,
    )
    weekend_opd_factor: float = Field(default=0.60, gt=0.0, le=1.5)
    weekend_staff_factor: float = Field(default=0.72, gt=0.0, le=1.5)
    annual_growth_rate: float = Field(default=0.04, ge=-0.5, le=1.0)
    ailment_shares: Dict[str, float]

    @model_validator(mode="after")
    def validate_ailment_shares(self) -> "DepartmentConfig":
        if not self.ailment_shares:
            raise ValueError("DepartmentConfig must define at least one ailment share.")
        total = sum(self.ailment_shares.values())
        if not np.isclose(total, 1.0, atol=1e-3):
            raise ValueError(
                f"Ailment shares for {self.name} must sum to 1.0 (got {total:.4f})."
            )
        return self


def default_reference_start_date(num_days: int = 365) -> date:
    """Return a start date such that `num_days` ends on yesterday (`date.today() - 1 day`)."""
    return date.today() - timedelta(days=num_days)


class SyntheticDataConfig(BaseModel):
    """Top-level configuration for synthetic hospital demand generation."""

    start_date: date = Field(default_factory=lambda: default_reference_start_date(365))
    num_days: int = Field(default=365, ge=14, le=3650)
    seed: int = Field(default=42, ge=0)
    departments: Optional[List[DepartmentConfig]] = None
    spikes: Optional[List[SpikeEvent]] = None
    holidays: Optional[List[date]] = None
    overdispersion: float = Field(
        default=18.0,
        gt=1.0,
        description="Gamma shape parameter controlling count overdispersion (higher = closer to Poisson).",
    )


def default_department_configs() -> List[DepartmentConfig]:
    """Return realistic default department operational profiles."""
    return [
        DepartmentConfig(
            name="General Medicine",
            base_daily_demand=135.0,
            opd_capacity=155,
            base_beds=70,
            base_staff=42,
            weekday_multipliers=[1.18, 1.14, 1.10, 1.06, 1.02, 0.80, 0.55],
            weekend_opd_factor=0.62,
            weekend_staff_factor=0.72,
            ailment_shares={
                "seasonal_viral": 0.34,
                "gastrointestinal": 0.22,
                "routine_checkup": 0.28,
                "respiratory_infection": 0.16,
            },
        ),
        DepartmentConfig(
            name="Pediatrics",
            base_daily_demand=78.0,
            opd_capacity=92,
            base_beds=36,
            base_staff=26,
            weekday_multipliers=[1.15, 1.12, 1.06, 1.04, 1.00, 0.85, 0.65],
            weekend_opd_factor=0.68,
            weekend_staff_factor=0.76,
            ailment_shares={
                "seasonal_viral": 0.40,
                "respiratory_infection": 0.32,
                "routine_checkup": 0.18,
                "gastrointestinal": 0.10,
            },
        ),
        DepartmentConfig(
            name="Pulmonology",
            base_daily_demand=58.0,
            opd_capacity=68,
            base_beds=32,
            base_staff=20,
            weekday_multipliers=[1.16, 1.12, 1.08, 1.04, 0.98, 0.78, 0.60],
            weekend_opd_factor=0.62,
            weekend_staff_factor=0.74,
            ailment_shares={
                "respiratory_infection": 0.58,
                "seasonal_viral": 0.22,
                "routine_checkup": 0.20,
            },
        ),
        DepartmentConfig(
            name="Cardiology",
            base_daily_demand=52.0,
            opd_capacity=64,
            base_beds=38,
            base_staff=22,
            weekday_multipliers=[1.16, 1.15, 1.10, 1.06, 1.00, 0.72, 0.48],
            weekend_opd_factor=0.55,
            weekend_staff_factor=0.70,
            ailment_shares={
                "cardiovascular_followup": 0.65,
                "routine_checkup": 0.35,
            },
        ),
        DepartmentConfig(
            name="Orthopedics",
            base_daily_demand=48.0,
            opd_capacity=60,
            base_beds=30,
            base_staff=19,
            weekday_multipliers=[1.14, 1.10, 1.08, 1.04, 1.02, 0.84, 0.58],
            weekend_opd_factor=0.65,
            weekend_staff_factor=0.72,
            ailment_shares={
                "musculoskeletal_injury": 0.68,
                "routine_checkup": 0.32,
            },
        ),
        DepartmentConfig(
            name="Emergency & Trauma",
            base_daily_demand=84.0,
            opd_capacity=95,
            base_beds=48,
            base_staff=34,
            weekday_multipliers=[0.98, 0.94, 0.94, 0.96, 1.04, 1.16, 1.12],
            weekend_opd_factor=0.95,
            weekend_staff_factor=0.92,
            ailment_shares={
                "musculoskeletal_injury": 0.30,
                "respiratory_infection": 0.26,
                "gastrointestinal": 0.24,
                "cardiovascular_followup": 0.20,
            },
        ),
    ]


def default_spike_events(start_date: date, num_days: int) -> List[SpikeEvent]:
    """Create realistic default surge scenarios within the requested window."""
    end_bound = start_date + timedelta(days=num_days - 1)
    events: List[SpikeEvent] = []

    if num_days >= 120:
        s1_start = start_date + timedelta(days=int(num_days * 0.45))
        s1_end = min(end_bound, s1_start + timedelta(days=13))
        events.append(
            SpikeEvent(
                name="monsoon_viral_surge",
                start_date=s1_start,
                end_date=s1_end,
                department=None,
                ailment_category="seasonal_viral",
                multiplier=1.42,
            )
        )

    if num_days >= 200:
        s2_start = start_date + timedelta(days=int(num_days * 0.78))
        s2_end = min(end_bound, s2_start + timedelta(days=11))
        events.append(
            SpikeEvent(
                name="winter_respiratory_wave",
                start_date=s2_start,
                end_date=s2_end,
                department="Pulmonology",
                ailment_category="respiratory_infection",
                multiplier=1.48,
            )
        )

    return events


def _classify_season(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "summer"
    if month in (6, 7, 8, 9):
        return "monsoon"
    return "post_monsoon"


def _default_holidays(start_date: date, num_days: int) -> set[date]:
    """Generate deterministic fixed-date holidays within the simulation span."""
    years = {
        (start_date + timedelta(days=i)).year for i in range(0, num_days, 28)
    } | {start_date.year, (start_date + timedelta(days=num_days - 1)).year}
    fixed_md = [(1, 1), (1, 26), (5, 1), (8, 15), (10, 2), (12, 25)]
    holidays = set()
    for y in years:
        for m, d in fixed_md:
            holidays.add(date(y, m, d))
    return holidays


def _sample_overdispersed_count(
    rng: np.random.Generator, mean_rate: float, shape: float
) -> int:
    """Sample non-negative integer arrivals from a Gamma-Poisson mixture."""
    if mean_rate <= 0.0:
        return 0
    lam = rng.gamma(shape=shape, scale=mean_rate / shape)
    return int(rng.poisson(lam))


def _ailment_seasonal_multiplier(
    ailment: str,
    sin_annual: float,
    cos_annual: float,
    aqi: float,
    season: str,
) -> float:
    """Apply smooth seasonal & environmental correlation factors per ailment group."""
    if ailment == "respiratory_infection":
        aqi_boost = max(0.0, (aqi - 90.0) / 350.0)
        winter_boost = 0.22 * cos_annual
        return max(0.65, 1.0 + winter_boost + aqi_boost)
    if ailment == "seasonal_viral":
        monsoon_boost = 0.25 if season == "monsoon" else (0.10 if season == "post_monsoon" else -0.05)
        return max(0.65, 1.0 + monsoon_boost - 0.08 * sin_annual)
    if ailment == "gastrointestinal":
        summer_monsoon = 0.14 if season in ("summer", "monsoon") else -0.06
        return max(0.75, 1.0 + summer_monsoon)
    if ailment == "cardiovascular_followup":
        return max(0.85, 1.0 + 0.08 * cos_annual)
    if ailment == "musculoskeletal_injury":
        return max(0.85, 1.0 + 0.05 * sin_annual)
    return 1.0


def generate_synthetic_demand(
    config: Optional[SyntheticDataConfig] = None,
) -> pd.DataFrame:
    """Generate a reproducible synthetic hospital demand & capacity DataFrame.

    Returns rows at `(date, department, ailment_category)` grain with explicit
    `is_simulated=True` and `data_source` provenance columns.
    """
    cfg = config or SyntheticDataConfig()
    rng = np.random.default_rng(cfg.seed)
    departments = cfg.departments or default_department_configs()
    spikes = (
        cfg.spikes
        if cfg.spikes is not None
        else default_spike_events(cfg.start_date, cfg.num_days)
    )
    holidays = (
        set(cfg.holidays)
        if cfg.holidays is not None
        else _default_holidays(cfg.start_date, cfg.num_days)
    )

    records: List[dict] = []

    # Simulate autocorrelated daily environmental signals (synthetic correlation only)
    temp_noise = 0.0
    aqi_noise = 0.0

    for day_idx in range(cfg.num_days):
        current_date = cfg.start_date + timedelta(days=day_idx)
        day_of_week = current_date.weekday()
        weekday_name = WEEKDAY_NAMES[day_of_week]
        is_weekend = day_of_week >= 5
        is_holiday = current_date in holidays
        month = current_date.month
        season = _classify_season(month)

        day_of_year = current_date.timetuple().tm_yday
        angle = 2.0 * np.pi * (day_of_year / 365.25)
        sin_annual = float(np.sin(angle))
        cos_annual = float(np.cos(angle))

        temp_noise = 0.65 * temp_noise + float(rng.normal(0.0, 1.4))
        avg_temp_c = round(25.0 - 7.5 * cos_annual + 2.5 * sin_annual + temp_noise, 2)

        aqi_noise = 0.70 * aqi_noise + float(rng.normal(0.0, 12.0))
        aqi = round(max(25.0, 88.0 + 48.0 * cos_annual + aqi_noise), 1)

        for dept in departments:
            growth_factor = 1.0 + dept.annual_growth_rate * (day_idx / 365.0)
            wk_mult = dept.weekday_multipliers[day_of_week]
            holiday_demand_mult = 0.72 if (is_holiday and dept.name != "Emergency & Trauma") else 1.0

            # Department-level daily capacity (shared identically across ailment rows)
            opd_cap = float(dept.opd_capacity)
            staff_cap = float(dept.base_staff)
            bed_cap = float(dept.base_beds)

            if is_weekend:
                opd_cap *= dept.weekend_opd_factor
                staff_cap *= dept.weekend_staff_factor
            if is_holiday:
                opd_cap *= 0.65 if dept.name != "Emergency & Trauma" else 0.92
                staff_cap *= 0.75 if dept.name != "Emergency & Trauma" else 0.90

            staff_jitter = int(rng.integers(-1, 2))
            bed_jitter = int(rng.integers(-2, 3))
            opd_capacity = max(1, int(round(opd_cap)))
            staff_availability = max(1, int(round(staff_cap)) + staff_jitter)
            available_beds = max(0, int(round(bed_cap)) + bed_jitter)

            for ailment, share in dept.ailment_shares.items():
                seasonal_mult = _ailment_seasonal_multiplier(
                    ailment=ailment,
                    sin_annual=sin_annual,
                    cos_annual=cos_annual,
                    aqi=aqi,
                    season=season,
                )

                spike_mult = 1.0
                active_spikes: List[str] = []
                for spike in spikes:
                    if not (spike.start_date <= current_date <= spike.end_date):
                        continue
                    if spike.department is not None and spike.department != dept.name:
                        continue
                    if (
                        spike.ailment_category is not None
                        and spike.ailment_category != ailment
                    ):
                        continue
                    spike_mult *= spike.multiplier
                    active_spikes.append(spike.name)

                expected_rate = (
                    dept.base_daily_demand
                    * share
                    * growth_factor
                    * wk_mult
                    * holiday_demand_mult
                    * seasonal_mult
                    * spike_mult
                )
                patient_count = _sample_overdispersed_count(
                    rng=rng,
                    mean_rate=expected_rate,
                    shape=cfg.overdispersion,
                )

                records.append(
                    {
                        "date": current_date.isoformat(),
                        "department": dept.name,
                        "ailment_category": ailment,
                        "patient_count": patient_count,
                        "opd_capacity": opd_capacity,
                        "available_beds": available_beds,
                        "staff_availability": staff_availability,
                        "weekday": weekday_name,
                        "day_of_week": day_of_week,
                        "is_weekend": is_weekend,
                        "is_holiday": is_holiday,
                        "month": month,
                        "season": season,
                        "sin_annual": round(sin_annual, 6),
                        "cos_annual": round(cos_annual, 6),
                        "avg_temp_c": avg_temp_c,
                        "aqi": aqi,
                        "active_spike_event": (
                            ",".join(active_spikes) if active_spikes else "none"
                        ),
                        "is_simulated": True,
                        "data_source": DATA_SOURCE_TAG,
                    }
                )

    df = pd.DataFrame.from_records(records)
    df = df.sort_values(["date", "department", "ailment_category"]).reset_index(drop=True)
    return df


def aggregate_department_demand(
    df: pd.DataFrame,
    department: Optional[str] = None,
) -> pd.DataFrame:
    """Aggregate ailment-level records to daily `(date, department)` totals.

    Sums `patient_count` while preserving per-department daily capacities
    (`opd_capacity`, `available_beds`, `staff_availability`) without double-counting.
    """
    required_cols = {
        "date",
        "department",
        "patient_count",
        "opd_capacity",
        "available_beds",
        "staff_availability",
        "is_simulated",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for aggregation: {sorted(missing)}")

    work = df if department is None else df[df["department"] == department]
    if work.empty:
        raise ValueError(f"No demand records found for department={department!r}.")

    # Validate capacity consistency within each (date, department)
    cap_nunique = work.groupby(["date", "department"])[
        ["opd_capacity", "available_beds", "staff_availability"]
    ].nunique()
    if (cap_nunique > 1).any().any():
        raise ValueError(
            "Inconsistent department capacity values across ailment rows on the same date."
        )

    agg_spec: Dict[str, str] = {
        "patient_count": "sum",
        "opd_capacity": "first",
        "available_beds": "first",
        "staff_availability": "first",
        "is_simulated": "all",
    }
    optional_first_cols = [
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
        "data_source",
    ]
    for col in optional_first_cols:
        if col in work.columns:
            agg_spec[col] = "first"

    grouped = (
        work.groupby(["date", "department"], as_index=False)
        .agg(agg_spec)
        .sort_values(["department", "date"])
        .reset_index(drop=True)
    )
    return grouped


def save_synthetic_dataset(
    df: pd.DataFrame,
    output_csv: Path,
    config: Optional[SyntheticDataConfig] = None,
) -> Tuple[Path, Path]:
    """Persist synthetic dataset CSV alongside a provenance metadata JSON file."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    metadata_path = output_csv.with_suffix(".metadata.json")
    metadata = {
        "is_simulated": True,
        "data_source": DATA_SOURCE_TAG,
        "notice": (
            "SYNTHETIC DATA ONLY: Generated for hospital operational forecasting "
            "and capacity simulation. Not real patient or hospital telemetry."
        ),
        "row_count": int(len(df)),
        "date_range": {
            "start": str(df["date"].min()) if not df.empty else None,
            "end": str(df["date"].max()) if not df.empty else None,
        },
        "departments": sorted(df["department"].unique().tolist()) if not df.empty else [],
        "ailment_categories": (
            sorted(df["ailment_category"].unique().tolist()) if "ailment_category" in df.columns else []
        ),
        "config": config.model_dump(mode="json") if config is not None else None,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output_csv, metadata_path
