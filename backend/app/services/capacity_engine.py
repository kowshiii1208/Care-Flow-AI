"""Capacity Gap Analyzer and Early Warning System (heuristic operational logic).

IMPORTANT: Warning severity tiers and heuristic pressure scores are deterministic
operational thresholds, NOT calibrated statistical probabilities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import pandas as pd

from app.forecasting.synthetic_data import default_department_configs

SeverityLevel = Literal["NORMAL", "WATCH", "WARNING", "CRITICAL"]
BottleneckResource = Literal["NONE", "OPD", "BEDS", "STAFF", "MULTI", "CONFIG_MISSING"]

_SEVERITY_RANK: Dict[SeverityLevel, int] = {
    "NORMAL": 0,
    "WATCH": 1,
    "WARNING": 2,
    "CRITICAL": 3,
}


def default_slots_per_staff_map() -> Dict[str, float]:
    """Derive baseline OPD-slots-per-staff-shift directly from configured department baselines."""
    return {
        d.name: round(d.opd_capacity / d.base_staff, 4)
        for d in default_department_configs()
        if d.base_staff > 0
    }


def classify_warning_severity(
    utilization_pct: Optional[float],
    capacity_gap: Optional[float],
) -> SeverityLevel:
    """Deterministic heuristic severity classification based on utilization & gap."""
    if utilization_pct is None or capacity_gap is None:
        return "NORMAL"
    if utilization_pct >= 110.0 or capacity_gap <= -15.0:
        return "CRITICAL"
    if utilization_pct >= 98.0 or capacity_gap < 0.0:
        return "WARNING"
    if utilization_pct >= 85.0:
        return "WATCH"
    return "NORMAL"


def _safe_int(value: object) -> Optional[int]:
    if value is None or pd.isna(value):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _safe_float(value: object) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    try:
        f = float(value)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class CapacityGapResult:
    date: str
    department: str
    expected_demand: float
    upper_95_demand: float
    opd_capacity: Optional[int]
    available_beds: Optional[int]
    staff_availability: Optional[int]
    configured_slots_per_staff: Optional[float]
    workforce_supported_opd_capacity: Optional[int]
    workforce_headroom_slots: int
    opd_gap: Optional[float]
    upper_95_opd_gap: Optional[float]
    opd_utilization_pct: Optional[float]
    estimated_bed_demand: float
    bed_gap: Optional[float]
    bed_utilization_pct: Optional[float]
    staff_demand_equivalent: Optional[float]
    staff_gap: Optional[float]
    staff_utilization_pct: Optional[float]
    bed_admission_rate: float
    bottleneck_resource: BottleneckResource
    resource_info_sufficient: bool
    missing_resource_fields: Tuple[str, ...]
    severity: SeverityLevel
    is_simulated: bool = True


def analyze_capacity_gaps(
    forecast_df: pd.DataFrame,
    capacity_df: pd.DataFrame,
    bed_admission_rate: float = 0.28,
    slots_per_staff_map: Optional[Dict[str, float]] = None,
) -> List[CapacityGapResult]:
    """Compare predicted demand against department OPD, bed, and staff capacities.

    Uses a left join so forecast rows with missing capacity data are preserved and
    explicitly flagged (`resource_info_sufficient=False`) rather than silently dropped.
    """
    if forecast_df.empty:
        return []

    ratio_map = (
        slots_per_staff_map
        if slots_per_staff_map is not None
        else default_slots_per_staff_map()
    )

    cap_cols = ["date", "department", "opd_capacity", "available_beds", "staff_availability"]
    if "slots_per_staff" in capacity_df.columns:
        cap_cols.append("slots_per_staff")

    if capacity_df.empty:
        merged = forecast_df.copy()
        for c in ("opd_capacity", "available_beds", "staff_availability"):
            merged[c] = None
    else:
        avail_cap_cols = [c for c in cap_cols if c in capacity_df.columns]
        dedup_cap = capacity_df[avail_cap_cols].drop_duplicates(subset=["date", "department"])
        merged = pd.merge(
            forecast_df,
            dedup_cap,
            on=["date", "department"],
            how="left",
        )

    results: List[CapacityGapResult] = []

    for row in merged.itertuples(index=False):
        dept = str(row.department)
        expected = round(max(0.0, float(row.predicted_demand)), 2)
        upper_95 = round(max(expected, float(row.upper_95)), 2)

        opd_cap = _safe_int(getattr(row, "opd_capacity", None))
        beds = _safe_int(getattr(row, "available_beds", None))
        staff = _safe_int(getattr(row, "staff_availability", None))

        row_ratio = _safe_float(getattr(row, "slots_per_staff", None))
        slots_per_staff = row_ratio if (row_ratio is not None and row_ratio > 0.0) else ratio_map.get(dept)

        missing_fields: List[str] = []
        if opd_cap is None or opd_cap <= 0:
            missing_fields.append("opd_capacity")
        if beds is None or beds < 0:
            missing_fields.append("available_beds")
        if staff is None or staff <= 0:
            missing_fields.append("staff_availability")
        if slots_per_staff is None or slots_per_staff <= 0.0:
            missing_fields.append("configured_slots_per_staff")

        resource_info_sufficient = len(missing_fields) == 0

        # OPD metrics
        if opd_cap is not None and opd_cap > 0:
            opd_gap: Optional[float] = round(opd_cap - expected, 2)
            upper_95_opd_gap: Optional[float] = round(opd_cap - upper_95, 2)
            opd_util: Optional[float] = round((expected / opd_cap) * 100.0, 2)
            opd_sev = classify_warning_severity(opd_util, opd_gap)
        else:
            opd_gap = None
            upper_95_opd_gap = None
            opd_util = None
            opd_sev = "NORMAL"

        # Bed metrics
        est_bed_demand = round(expected * bed_admission_rate, 2)
        if beds is not None and beds >= 0:
            bed_gap: Optional[float] = round(beds - est_bed_demand, 2)
            if beds > 0:
                bed_util: Optional[float] = round((est_bed_demand / beds) * 100.0, 2)
                bed_sev = classify_warning_severity(bed_util, bed_gap)
            else:
                bed_util = 0.0 if est_bed_demand == 0.0 else None
                bed_sev = "CRITICAL" if est_bed_demand > 0.0 else "NORMAL"
        else:
            bed_gap = None
            bed_util = None
            bed_sev = "NORMAL"

        # Staff metrics (derived strictly from configured department slots-per-staff baseline)
        if staff is not None and staff > 0 and slots_per_staff is not None and slots_per_staff > 0.0:
            workforce_supported = int(math.floor(staff * slots_per_staff))
            workforce_headroom = (
                max(0, workforce_supported - opd_cap)
                if (opd_cap is not None and opd_cap > 0)
                else 0
            )
            staff_demand_eq: Optional[float] = round(expected / slots_per_staff, 2)
            staff_gap: Optional[float] = round(staff - staff_demand_eq, 2)
            staff_util: Optional[float] = round((staff_demand_eq / staff) * 100.0, 2)
            staff_sev = classify_warning_severity(staff_util, staff_gap)
        else:
            workforce_supported = None
            workforce_headroom = 0
            staff_demand_eq = None
            staff_gap = None
            staff_util = None
            staff_sev = "NORMAL"

        # Aggregate severity & bottleneck attribution
        triggered: List[Tuple[str, SeverityLevel]] = []
        if opd_sev != "NORMAL":
            triggered.append(("OPD", opd_sev))
        if bed_sev != "NORMAL":
            triggered.append(("BEDS", bed_sev))
        if staff_sev != "NORMAL":
            triggered.append(("STAFF", staff_sev))

        max_rank = max([_SEVERITY_RANK[s] for _, s in triggered], default=0)
        if not resource_info_sufficient and max_rank < _SEVERITY_RANK["WARNING"]:
            max_rank = _SEVERITY_RANK["WARNING"]

        overall_severity: SeverityLevel = next(
            k for k, v in _SEVERITY_RANK.items() if v == max_rank
        )

        if len(triggered) > 1:
            bottleneck: BottleneckResource = "MULTI"
        elif len(triggered) == 1:
            bottleneck = triggered[0][0]  # type: ignore[assignment]
        elif not resource_info_sufficient:
            bottleneck = "CONFIG_MISSING"
        else:
            bottleneck = "NONE"

        results.append(
            CapacityGapResult(
                date=str(row.date),
                department=dept,
                expected_demand=expected,
                upper_95_demand=upper_95,
                opd_capacity=opd_cap,
                available_beds=beds,
                staff_availability=staff,
                configured_slots_per_staff=slots_per_staff,
                workforce_supported_opd_capacity=workforce_supported,
                workforce_headroom_slots=workforce_headroom,
                opd_gap=opd_gap,
                upper_95_opd_gap=upper_95_opd_gap,
                opd_utilization_pct=opd_util,
                estimated_bed_demand=est_bed_demand,
                bed_gap=bed_gap,
                bed_utilization_pct=bed_util,
                staff_demand_equivalent=staff_demand_eq,
                staff_gap=staff_gap,
                staff_utilization_pct=staff_util,
                bed_admission_rate=bed_admission_rate,
                bottleneck_resource=bottleneck,
                resource_info_sufficient=resource_info_sufficient,
                missing_resource_fields=tuple(missing_fields),
                severity=overall_severity,
                is_simulated=bool(getattr(row, "is_simulated", True)),
            )
        )
    return results


def _peak_utilization(g: CapacityGapResult) -> float:
    utils = [
        u
        for u in (g.opd_utilization_pct, g.bed_utilization_pct, g.staff_utilization_pct)
        if u is not None
    ]
    return round(max(utils), 2) if utils else 0.0


def build_operational_warnings(gaps: List[CapacityGapResult]) -> List[dict]:
    """Canonical warning builder shared identically across Dashboard, Capacity, and Alerts.

    Guarantees at most one warning per `(department, date)` with consistent identifiers,
    dates, capacities, predictions, and heuristic severity levels.
    """
    seen: set[tuple[str, str]] = set()
    warnings: List[dict] = []

    ordered = sorted(
        (g for g in gaps if g.severity != "NORMAL"),
        key=lambda x: (-_SEVERITY_RANK[x.severity], -_peak_utilization(x), x.date, x.department),
    )

    for g in ordered:
        key = (g.department, g.date)
        if key in seen:
            continue
        seen.add(key)

        dept_slug = g.department.lower().replace(" ", "_").replace("&", "and")
        warnings.append(
            {
                "id": f"warn_{dept_slug}_{g.date}",
                "date": g.date,
                "department": g.department,
                "expected_demand": g.expected_demand,
                "upper_95_demand": g.upper_95_demand,
                "opd_capacity": g.opd_capacity,
                "opd_gap": g.opd_gap,
                "available_beds": g.available_beds,
                "bed_gap": g.bed_gap,
                "staff_availability": g.staff_availability,
                "staff_gap": g.staff_gap,
                "utilization_pct": _peak_utilization(g),
                "opd_utilization_pct": g.opd_utilization_pct,
                "bed_utilization_pct": g.bed_utilization_pct,
                "staff_utilization_pct": g.staff_utilization_pct,
                "bottleneck_resource": g.bottleneck_resource,
                "resource_info_sufficient": g.resource_info_sufficient,
                "severity": g.severity,
                "actual_demand": None,
                "is_false_alarm": False,
                "is_heuristic_score": True,
                "is_calibrated_probability": False,
                "is_simulated": g.is_simulated,
            }
        )

    return warnings


def evaluate_false_alarms(
    gaps: List[CapacityGapResult],
    actuals_df: pd.DataFrame,
) -> Dict[str, object]:
    """Compare triggered WARNING/CRITICAL alerts against realized actuals across all bottlenecks."""
    actual_map = {
        (str(r.date), str(r.department)): float(r.patient_count)
        for r in actuals_df.itertuples(index=False)
    }
    warnings = build_operational_warnings(gaps)
    gap_map = {(g.department, g.date): g for g in gaps}

    triggered_count = 0
    false_alarm_count = 0

    for w in warnings:
        g = gap_map[(w["department"], w["date"])]
        actual = actual_map.get((g.date, g.department))
        w["actual_demand"] = actual

        if not g.resource_info_sufficient:
            continue

        exceeded_opd = (
            actual is not None and g.opd_capacity is not None and actual > g.opd_capacity
        )
        exceeded_beds = (
            actual is not None
            and g.available_beds is not None
            and (actual * g.bed_admission_rate) > g.available_beds
        )
        exceeded_staff = (
            actual is not None
            and g.staff_availability is not None
            and g.configured_slots_per_staff is not None
            and (actual / g.configured_slots_per_staff) > g.staff_availability
        )
        any_exceeded = exceeded_opd or exceeded_beds or exceeded_staff

        is_false_alarm = (
            g.severity in ("WARNING", "CRITICAL")
            and actual is not None
            and not any_exceeded
        )
        w["is_false_alarm"] = is_false_alarm
        if g.severity in ("WARNING", "CRITICAL"):
            triggered_count += 1
            if is_false_alarm:
                false_alarm_count += 1

    false_alarm_rate = (
        round((false_alarm_count / triggered_count) * 100.0, 2)
        if triggered_count > 0
        else 0.0
    )
    return {
        "alerts": warnings,
        "triggered_warning_count": triggered_count,
        "false_alarm_count": false_alarm_count,
        "false_alarm_rate_pct": false_alarm_rate,
    }
