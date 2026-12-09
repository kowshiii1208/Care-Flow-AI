"""Pydantic schemas for CareFlow AI REST API validation."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ProvenanceNotice(BaseModel):
    is_simulated: bool = True
    data_source: str = "synthetic_generator_v1"
    scope_notice: str = (
        "Operational planning only. No medical diagnosis, clinical triage, "
        "treatment advice, or individual patient disease prediction."
    )


class RecommendationDecisionRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    reviewed_by: str = Field(default="Hospital Operations Admin", min_length=2, max_length=100)
    reviewer_note: str = Field(default="", max_length=500)


class RecommendationItem(BaseModel):
    id: str
    department: str
    target_date: str
    title: str
    action_type: str
    trigger_rule: str
    rationale: str
    severity: str
    expected_demand_gap: Optional[float] = None
    upper_bound_demand_gap: Optional[float] = None
    safety_buffer: float = 0.0
    uncapped_additional_capacity: int = 0
    workforce_supported_additional_capacity: int = 0
    recommended_additional_capacity: int = 0
    insufficient_resource_info: bool = False
    requires_admin_review: bool = True
    status: str
    reviewer_note: str
    reviewed_by: str
    updated_at: Optional[str] = None
    requires_admin_approval: bool = True
    is_simulated: bool = True


class CapacitySnapshot(BaseModel):
    date: str
    department: str
    expected_demand: float
    upper_95_demand: float
    opd_capacity: Optional[int] = None
    available_beds: Optional[int] = None
    staff_availability: Optional[int] = None
    configured_slots_per_staff: Optional[float] = None
    workforce_supported_opd_capacity: Optional[int] = None
    workforce_headroom_slots: int = 0
    opd_gap: Optional[float] = None
    upper_95_opd_gap: Optional[float] = None
    opd_utilization_pct: Optional[float] = None
    estimated_bed_demand: float
    bed_gap: Optional[float] = None
    bed_utilization_pct: Optional[float] = None
    staff_demand_equivalent: Optional[float] = None
    staff_gap: Optional[float] = None
    staff_utilization_pct: Optional[float] = None
    bottleneck_resource: str = "NONE"
    resource_info_sufficient: bool = True
    missing_resource_fields: List[str] = []
    severity: str
    is_simulated: bool = True


class AlertItem(BaseModel):
    id: str
    date: str
    department: str
    expected_demand: float
    upper_95_demand: float
    opd_capacity: Optional[int] = None
    opd_gap: Optional[float] = None
    available_beds: Optional[int] = None
    bed_gap: Optional[float] = None
    staff_availability: Optional[int] = None
    staff_gap: Optional[float] = None
    utilization_pct: float
    opd_utilization_pct: Optional[float] = None
    bed_utilization_pct: Optional[float] = None
    staff_utilization_pct: Optional[float] = None
    bottleneck_resource: str = "NONE"
    resource_info_sufficient: bool = True
    severity: str
    actual_demand: Optional[float] = None
    is_false_alarm: bool = False
    is_heuristic_score: bool = True
    is_calibrated_probability: bool = False
    is_simulated: bool = True


class DashboardSummaryResponse(BaseModel):
    provenance: ProvenanceNotice
    total_departments: int
    latest_date: str
    forecast_start_date: str
    forecast_end_date: str
    latest_total_demand: int
    forecast_7d_total_demand: float
    avg_opd_utilization_pct: float
    active_warnings_count: int
    pending_recommendations_count: int
    department_snapshots: List[CapacitySnapshot]
    upcoming_warnings: List[AlertItem]
    recent_recommendations: List[RecommendationItem]
