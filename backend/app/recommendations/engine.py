"""Transparent, constraint-aware operational recommendation engine.

Formulas (OPD & Bed Capacity):
- expected_demand_gap    = available_capacity - expected_demand  (negative => expected shortfall)
- upper_bound_demand_gap = available_capacity - upper_95_demand  (negative => conservative shortfall)
- safety_buffer          = min(0.20 * max(0, upper_shortfall - expected_shortfall), 0.15 * available_capacity)
- uncapped_target        = ceil(expected_shortfall + safety_buffer)
- recommended_additional = min(uncapped_target, workforce_headroom_slots)

All recommendations require explicit administrator approval (`PENDING` -> `APPROVED`
or `REJECTED`) and never automatically alter hospital staffing, beds, or schedules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

from app.services.capacity_engine import CapacityGapResult, classify_warning_severity


@dataclass(frozen=True)
class OperationalRecommendation:
    id: str
    department: str
    target_date: str
    title: str
    action_type: str
    trigger_rule: str
    rationale: str
    severity: str
    expected_demand_gap: Optional[float]
    upper_bound_demand_gap: Optional[float]
    safety_buffer: float
    uncapped_additional_capacity: int
    workforce_supported_additional_capacity: int
    recommended_additional_capacity: int
    insufficient_resource_info: bool
    requires_admin_review: bool
    requires_admin_approval: bool = True
    is_simulated: bool = True


def _compute_safety_buffer(
    expected_shortfall: float,
    upper_shortfall: float,
    base_capacity: int,
) -> float:
    """Bounded uncertainty buffer: 20% of upper-bound excess above expected, capped at 15% capacity."""
    if upper_shortfall <= 0.0 or base_capacity <= 0:
        return 0.0
    excess_uncertainty = max(0.0, upper_shortfall - expected_shortfall)
    return round(min(0.20 * excess_uncertainty, 0.15 * base_capacity), 2)


def generate_recommendations(
    gaps: List[CapacityGapResult],
    max_items: int = 24,
) -> List[OperationalRecommendation]:
    """Generate explainable, workforce-constrained recommendations from capacity gaps."""
    recommendations: List[OperationalRecommendation] = []
    seen_ids: set[str] = set()

    def _add(rec: OperationalRecommendation) -> None:
        if rec.id not in seen_ids and len(recommendations) < max_items:
            seen_ids.add(rec.id)
            recommendations.append(rec)

    ordered = sorted(
        gaps,
        key=lambda item: (
            item.resource_info_sufficient,
            -(item.opd_utilization_pct or 0.0),
            -(item.bed_utilization_pct or 0.0),
            item.date,
        ),
    )

    for g in ordered:
        if g.severity == "NORMAL" and g.resource_info_sufficient:
            continue

        dept_slug = g.department.lower().replace(" ", "_").replace("&", "and")

        # 0. Missing / incomplete capacity configuration => explicit administrator review
        if not g.resource_info_sufficient:
            missing_str = ", ".join(g.missing_resource_fields)
            _add(
                OperationalRecommendation(
                    id=f"rec_missing_info_{dept_slug}_{g.date}",
                    department=g.department,
                    target_date=g.date,
                    title=f"Administrator review required: incomplete capacity data for {g.department}",
                    action_type="INSUFFICIENT_RESOURCE_INFO",
                    trigger_rule="MISSING_OR_INVALID_CAPACITY_CONFIGURATION",
                    rationale=(
                        f"Predicted demand is {g.expected_demand:.1f} visits (95% upper bound {g.upper_95_demand:.1f}), "
                        f"but operational configuration is missing or invalid for: {missing_str}. "
                        f"No slot or staffing expansion can be computed until administrators verify resource inputs."
                    ),
                    severity=g.severity,
                    expected_demand_gap=g.opd_gap,
                    upper_bound_demand_gap=g.upper_95_opd_gap,
                    safety_buffer=0.0,
                    uncapped_additional_capacity=0,
                    workforce_supported_additional_capacity=0,
                    recommended_additional_capacity=0,
                    insufficient_resource_info=True,
                    requires_admin_review=True,
                    is_simulated=g.is_simulated,
                )
            )
            continue

        assert g.opd_capacity is not None
        assert g.available_beds is not None
        assert g.staff_availability is not None
        assert g.configured_slots_per_staff is not None
        assert g.opd_gap is not None
        assert g.upper_95_opd_gap is not None
        assert g.opd_utilization_pct is not None
        assert g.bed_gap is not None
        assert g.staff_gap is not None
        assert g.staff_utilization_pct is not None

        opd_sev = classify_warning_severity(g.opd_utilization_pct, g.opd_gap)
        bed_sev = (
            "CRITICAL"
            if (g.available_beds == 0 and g.estimated_bed_demand > 0)
            else classify_warning_severity(g.bed_utilization_pct, g.bed_gap)
        )
        staff_sev = classify_warning_severity(g.staff_utilization_pct, g.staff_gap)

        workforce_review_added = False

        # 1. OPD Capacity Rule (triggered strictly by OPD utilization/gap)
        if opd_sev != "NORMAL":
            expected_shortfall = max(0.0, -g.opd_gap)
            upper_shortfall = max(0.0, -g.upper_95_opd_gap)
            safety_buffer = _compute_safety_buffer(
                expected_shortfall=expected_shortfall,
                upper_shortfall=upper_shortfall,
                base_capacity=g.opd_capacity,
            )
            uncapped_slots = (
                int(math.ceil(expected_shortfall + safety_buffer))
                if (expected_shortfall > 0.0 or safety_buffer > 0.0)
                else 0
            )
            workforce_headroom = g.workforce_headroom_slots
            feasible_slots = min(uncapped_slots, workforce_headroom)

            calc_trace = (
                f"Expected gap = {g.opd_capacity} - {g.expected_demand:.1f} = {g.opd_gap:+.1f} "
                f"(shortfall {expected_shortfall:.1f}); 95% upper-bound gap = {g.opd_capacity} - {g.upper_95_demand:.1f} = {g.upper_95_opd_gap:+.1f}; "
                f"safety buffer = {safety_buffer:.1f} slots (20% of upper-bound excess above expected, capped at 15% of capacity); "
                f"uncapped target = {uncapped_slots} slots; workforce-supported headroom = {workforce_headroom} slots "
                f"({g.staff_availability} scheduled shifts x {g.configured_slots_per_staff:.2f} slots/shift = "
                f"{g.workforce_supported_opd_capacity} max slots)."
            )

            if feasible_slots > 0:
                _add(
                    OperationalRecommendation(
                        id=f"rec_opd_surge_{dept_slug}_{g.date}",
                        department=g.department,
                        target_date=g.date,
                        title=f"Stage +{feasible_slots} OPD slots within scheduled staff capacity in {g.department}",
                        action_type="OPD_SLOT_EXTENSION",
                        trigger_rule=f"OPD_{opd_sev}_UTIL_{g.opd_utilization_pct:.1f}%",
                        rationale=f"{calc_trace} Recommended additional slots = min({uncapped_slots}, {workforce_headroom}) = {feasible_slots}.",
                        severity=opd_sev,
                        expected_demand_gap=g.opd_gap,
                        upper_bound_demand_gap=g.upper_95_opd_gap,
                        safety_buffer=safety_buffer,
                        uncapped_additional_capacity=uncapped_slots,
                        workforce_supported_additional_capacity=workforce_headroom,
                        recommended_additional_capacity=feasible_slots,
                        insufficient_resource_info=False,
                        requires_admin_review=uncapped_slots > workforce_headroom,
                        is_simulated=g.is_simulated,
                    )
                )
            else:
                workforce_review_added = True
                _add(
                    OperationalRecommendation(
                        id=f"rec_workforce_cap_{dept_slug}_{g.date}",
                        department=g.department,
                        target_date=g.date,
                        title=f"Admin review: {g.department} OPD demand exceeds capacity with 0 unallocated staff headroom",
                        action_type="ADMIN_WORKFORCE_REVIEW",
                        trigger_rule=f"OPD_{opd_sev}_WORKFORCE_AT_CAPACITY",
                        rationale=(
                            f"{calc_trace} Recommended additional slots = 0 because configured scheduled staff "
                            f"({g.staff_availability} shifts) is fully allocated to {g.opd_capacity} slots. "
                            f"Administrator review is required to authorize extra staffing or appointment deferral."
                        ),
                        severity=opd_sev,
                        expected_demand_gap=g.opd_gap,
                        upper_bound_demand_gap=g.upper_95_opd_gap,
                        safety_buffer=safety_buffer,
                        uncapped_additional_capacity=uncapped_slots,
                        workforce_supported_additional_capacity=0,
                        recommended_additional_capacity=0,
                        insufficient_resource_info=False,
                        requires_admin_review=True,
                        is_simulated=g.is_simulated,
                    )
                )

        # 2. Staff Shortage Rule (triggered when reduced staff_availability creates a staff gap)
        if staff_sev != "NORMAL" and not workforce_review_added:
            upper_staff_eq = round(g.upper_95_demand / g.configured_slots_per_staff, 2)
            upper_staff_gap = round(g.staff_availability - upper_staff_eq, 2)
            _add(
                OperationalRecommendation(
                    id=f"rec_staff_shortage_{dept_slug}_{g.date}",
                    department=g.department,
                    target_date=g.date,
                    title=f"Admin review: scheduled staff shortfall in {g.department} ({g.staff_availability} shifts)",
                    action_type="STAFF_ALLOCATION_REVIEW",
                    trigger_rule=f"STAFF_{staff_sev}_UTIL_{g.staff_utilization_pct:.1f}%",
                    rationale=(
                        f"Expected staff demand equivalent = {g.expected_demand:.1f} / {g.configured_slots_per_staff:.2f} = "
                        f"{g.staff_demand_equivalent:.1f} shifts vs. {g.staff_availability} scheduled shifts "
                        f"(expected staff gap = {g.staff_gap:+.1f}; 95% upper-bound staff gap = {upper_staff_gap:+.1f}). "
                        f"Additional OPD slots cannot be supported without administrator staffing reallocation."
                    ),
                    severity=staff_sev,
                    expected_demand_gap=g.staff_gap,
                    upper_bound_demand_gap=upper_staff_gap,
                    safety_buffer=0.0,
                    uncapped_additional_capacity=0,
                    workforce_supported_additional_capacity=0,
                    recommended_additional_capacity=0,
                    insufficient_resource_info=False,
                    requires_admin_review=True,
                    is_simulated=g.is_simulated,
                )
            )

        # 3. Bed Capacity Rule (triggered strictly by bed utilization/gap)
        if bed_sev != "NORMAL":
            upper_bed_demand = round(g.upper_95_demand * g.bed_admission_rate, 2)
            upper_bed_gap = round(g.available_beds - upper_bed_demand, 2)
            bed_shortfall = max(0.0, -g.bed_gap)
            upper_bed_shortfall = max(0.0, -upper_bed_gap)
            bed_buffer = _compute_safety_buffer(
                expected_shortfall=bed_shortfall,
                upper_shortfall=upper_bed_shortfall,
                base_capacity=max(1, g.available_beds),
            )
            target_beds = int(math.ceil(bed_shortfall + bed_buffer)) if (bed_shortfall > 0.0 or bed_buffer > 0.0) else 0
            _add(
                OperationalRecommendation(
                    id=f"rec_bed_buffer_{dept_slug}_{g.date}",
                    department=g.department,
                    target_date=g.date,
                    title=f"Coordinate {target_beds} flex/discharge beds for {g.department}",
                    action_type="BED_TURNOVER_BUFFER",
                    trigger_rule=f"BED_{bed_sev}_GAP_{g.bed_gap:+.1f}",
                    rationale=(
                        f"Estimated aggregate bed demand ({g.estimated_bed_demand:.1f} at {g.bed_admission_rate:.0%} rate) vs. "
                        f"{g.available_beds} available beds gives expected bed gap = {g.bed_gap:+.1f} "
                        f"(95% upper-bound bed gap = {upper_bed_gap:+.1f}; safety buffer = {bed_buffer:.1f} beds; "
                        f"target flex beds = {target_beds}). Requires unit administrator sign-off."
                    ),
                    severity=bed_sev,
                    expected_demand_gap=g.bed_gap,
                    upper_bound_demand_gap=upper_bed_gap,
                    safety_buffer=bed_buffer,
                    uncapped_additional_capacity=target_beds,
                    workforce_supported_additional_capacity=target_beds,
                    recommended_additional_capacity=target_beds,
                    insufficient_resource_info=False,
                    requires_admin_review=True,
                    is_simulated=g.is_simulated,
                )
            )

        if len(recommendations) >= max_items:
            break

    return recommendations[:max_items]
