"""Modular FastAPI routes for CareFlow AI."""

from __future__ import annotations

import csv
import io
from typing import Literal, Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models.orm import RecommendationDecision
from app.schemas.api_schemas import (
    DashboardSummaryResponse,
    ProvenanceNotice,
    RecommendationDecisionRequest,
    RecommendationItem,
)
from app.services.capacity_engine import (
    CapacityGapResult,
    analyze_capacity_gaps,
    build_operational_warnings,
    default_slots_per_staff_map,
)
from app.services.data_service import careflow_state

router = APIRouter(prefix="/api/v1", tags=["CareFlow AI"])


def _ensure_ready() -> None:
    if not careflow_state.initialized:
        careflow_state.initialize()


def _gap_to_dict(g: CapacityGapResult) -> dict:
    return {
        "date": g.date,
        "department": g.department,
        "expected_demand": g.expected_demand,
        "upper_95_demand": g.upper_95_demand,
        "opd_capacity": g.opd_capacity,
        "available_beds": g.available_beds,
        "staff_availability": g.staff_availability,
        "configured_slots_per_staff": g.configured_slots_per_staff,
        "workforce_supported_opd_capacity": g.workforce_supported_opd_capacity,
        "workforce_headroom_slots": g.workforce_headroom_slots,
        "opd_gap": g.opd_gap,
        "upper_95_opd_gap": g.upper_95_opd_gap,
        "opd_utilization_pct": g.opd_utilization_pct,
        "estimated_bed_demand": g.estimated_bed_demand,
        "bed_gap": g.bed_gap,
        "bed_utilization_pct": g.bed_utilization_pct,
        "staff_demand_equivalent": g.staff_demand_equivalent,
        "staff_gap": g.staff_gap,
        "staff_utilization_pct": g.staff_utilization_pct,
        "bottleneck_resource": g.bottleneck_resource,
        "resource_info_sufficient": g.resource_info_sufficient,
        "missing_resource_fields": list(g.missing_resource_fields),
        "severity": g.severity,
        "is_simulated": g.is_simulated,
    }


def _rec_to_schema(rec: RecommendationDecision) -> RecommendationItem:
    return RecommendationItem(
        id=rec.id,
        department=rec.department,
        target_date=rec.target_date,
        title=rec.title,
        action_type=rec.action_type,
        trigger_rule=rec.trigger_rule,
        rationale=rec.rationale,
        severity=rec.severity,
        expected_demand_gap=rec.expected_demand_gap,
        upper_bound_demand_gap=rec.upper_bound_demand_gap,
        safety_buffer=rec.safety_buffer,
        uncapped_additional_capacity=rec.uncapped_additional_capacity,
        workforce_supported_additional_capacity=rec.workforce_supported_additional_capacity,
        recommended_additional_capacity=rec.recommended_additional_capacity,
        insufficient_resource_info=rec.insufficient_resource_info,
        requires_admin_review=rec.requires_admin_review,
        status=rec.status,
        reviewer_note=rec.reviewer_note,
        reviewed_by=rec.reviewed_by,
        updated_at=rec.updated_at.isoformat() if rec.updated_at else None,
        requires_admin_approval=True,
        is_simulated=rec.is_simulated,
    )


@router.get("/health")
def health_check() -> dict:
    _ensure_ready()
    return {
        "status": "ok",
        "is_simulated": True,
        "latest_history_date": str(careflow_state.agg_df["date"].max()),
        "forecast_start_date": careflow_state.forecast_start_date,
        "forecast_end_date": careflow_state.forecast_end_date,
        "departments": sorted(careflow_state.agg_df["department"].unique().tolist()),
    }


@router.get("/dashboard", response_model=DashboardSummaryResponse)
def get_dashboard(db: Session = Depends(get_db)) -> DashboardSummaryResponse:
    _ensure_ready()
    agg = careflow_state.agg_df
    latest_date = str(agg["date"].max())
    latest_rows = agg[agg["date"] == latest_date]
    latest_total = int(latest_rows["patient_count"].sum())

    next_7_dates = sorted({g.date for g in careflow_state.forward_gaps})[:7]
    gaps_7d = [g for g in careflow_state.forward_gaps if g.date in next_7_dates]
    forecast_7d_total = round(sum(g.expected_demand for g in gaps_7d), 1)

    next_day = next_7_dates[0] if next_7_dates else ""
    dept_snapshots = [
        _gap_to_dict(g)
        for g in careflow_state.forward_gaps
        if g.date == next_day
    ]

    valid_utils = [
        s["opd_utilization_pct"]
        for s in dept_snapshots
        if s["opd_utilization_pct"] is not None
    ]
    avg_util = round(sum(valid_utils) / len(valid_utils), 1) if valid_utils else 0.0

    # Canonical shared warning builder guarantees consistency with /alerts and /capacity
    upcoming_warnings = build_operational_warnings(careflow_state.forward_gaps)

    all_recs = (
        db.query(RecommendationDecision)
        .order_by(RecommendationDecision.target_date, RecommendationDecision.department)
        .all()
    )
    pending_count = sum(1 for r in all_recs if r.status == "PENDING")

    return DashboardSummaryResponse(
        provenance=ProvenanceNotice(),
        total_departments=len(dept_snapshots),
        latest_date=latest_date,
        forecast_start_date=careflow_state.forecast_start_date,
        forecast_end_date=careflow_state.forecast_end_date,
        latest_total_demand=latest_total,
        forecast_7d_total_demand=forecast_7d_total,
        avg_opd_utilization_pct=avg_util,
        active_warnings_count=len(upcoming_warnings),
        pending_recommendations_count=pending_count,
        department_snapshots=dept_snapshots,
        upcoming_warnings=upcoming_warnings[:8],
        recent_recommendations=[_rec_to_schema(r) for r in all_recs[:6]],
    )


@router.get("/demand")
def get_historical_demand(
    department: Optional[str] = Query(default=None),
    days: int = Query(default=90, ge=7, le=365),
) -> dict:
    _ensure_ready()
    raw = careflow_state.raw_df
    agg = careflow_state.agg_df

    if department:
        if department not in set(agg["department"].unique()):
            raise HTTPException(status_code=404, detail=f"Unknown department: {department}")
        agg = agg[agg["department"] == department]
        raw = raw[raw["department"] == department]

    dates = sorted(agg["date"].unique())[-days:]
    agg_slice = agg[agg["date"].isin(dates)].copy()
    raw_slice = raw[raw["date"].isin(dates)].copy()

    daily_series = (
        agg_slice.groupby("date", as_index=False)
        .agg(
            {
                "patient_count": "sum",
                "opd_capacity": "sum",
                "available_beds": "sum",
                "staff_availability": "sum",
                "avg_temp_c": "mean",
                "aqi": "mean",
                "is_weekend": "first",
            }
        )
        .sort_values("date")
        .round(2)
        .to_dict("records")
    )

    ailment_breakdown = (
        raw_slice.groupby("ailment_category", as_index=False)["patient_count"]
        .sum()
        .sort_values("patient_count", ascending=False)
        .to_dict("records")
    )

    weekday_profile = (
        agg.groupby(["day_of_week", "weekday"], as_index=False)["patient_count"]
        .mean()
        .sort_values("day_of_week")
        .round(1)
        .to_dict("records")
    )

    monthly_profile = (
        agg.groupby("month", as_index=False)["patient_count"]
        .mean()
        .sort_values("month")
        .round(1)
        .to_dict("records")
    )

    return {
        "provenance": ProvenanceNotice().model_dump(),
        "correlation_notice": (
            "Environmental signals (temperature, AQI) and seasonal trends show simulated "
            "statistical correlations only; they do not establish clinical causation."
        ),
        "daily_series": daily_series,
        "ailment_breakdown": ailment_breakdown,
        "weekday_profile": weekday_profile,
        "monthly_profile": monthly_profile,
    }


@router.get("/forecasts")
def get_forecasts(
    department: str = Query(default="General Medicine"),
    model: str = Query(default="sarimax"),
    horizon: int = Query(default=14, ge=1, le=14),
) -> dict:
    _ensure_ready()
    valid_depts = set(careflow_state.agg_df["department"].unique())
    if department not in valid_depts:
        raise HTTPException(status_code=404, detail=f"Unknown department: {department}")

    key = (department, model)
    if key not in careflow_state.forward_forecasts:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported model {model!r}. Choose sarimax, xgboost, "
                "historical_average_weekday, or moving_average_7d."
            ),
        )

    dept_hist = careflow_state.agg_df[careflow_state.agg_df["department"] == department].tail(45)
    fwd = careflow_state.forward_forecasts[key].iloc[:horizon].copy()

    dept_future_cap = careflow_state.future_capacity_df[
        careflow_state.future_capacity_df["department"] == department
    ][["date", "opd_capacity"]]
    fwd = pd.merge(fwd, dept_future_cap, on="date", how="left")

    test_pred = careflow_state.test_forecasts.get(key)
    selected_overall = careflow_state.model_selection_summary.get(
        "overall_selected_model", "sarimax_weekly_exog"
    )

    return {
        "provenance": ProvenanceNotice().model_dump(),
        "department": department,
        "model_name": model,
        "horizon": horizon,
        "overall_selected_model": selected_overall,
        "model_metadata": careflow_state.model_metadata.get(key, {}),
        "limitation_notice": (
            "Forecast uncertainty intervals widen with horizon and are derived from "
            "synthetic data; unmodeled external shocks are not captured."
        ),
        "history": dept_hist[["date", "patient_count", "opd_capacity"]].to_dict("records"),
        "forward_forecast": fwd.to_dict("records"),
        "test_window_forecast": test_pred.to_dict("records") if test_pred is not None else [],
    }


@router.get("/capacity")
def get_capacity_analysis(
    department: Optional[str] = Query(default=None),
    opd_multiplier: float = Query(default=1.0, ge=0.5, le=2.0),
    bed_admission_rate: float = Query(default=0.28, ge=0.05, le=0.80),
    model: str = Query(default="sarimax"),
) -> dict:
    _ensure_ready()
    cap_df = careflow_state.future_capacity_df.copy()
    if opd_multiplier != 1.0:
        cap_df["opd_capacity"] = (cap_df["opd_capacity"] * opd_multiplier).round().astype(int).clip(lower=1)

    depts = [department] if department else sorted(careflow_state.agg_df["department"].unique())
    for d in depts:
        if d not in set(careflow_state.agg_df["department"].unique()):
            raise HTTPException(status_code=404, detail=f"Unknown department: {d}")
        if (d, model) not in careflow_state.forward_forecasts:
            raise HTTPException(status_code=400, detail=f"Unsupported model: {model}")

    fwd_df = pd.concat(
        [careflow_state.forward_forecasts[(d, model)] for d in depts],
        ignore_index=True,
    )
    gaps = analyze_capacity_gaps(
        fwd_df,
        cap_df,
        bed_admission_rate=bed_admission_rate,
        slots_per_staff_map=default_slots_per_staff_map(),
    )
    return {
        "provenance": ProvenanceNotice().model_dump(),
        "is_heuristic_score": True,
        "is_calibrated_probability": False,
        "items": [_gap_to_dict(g) for g in gaps],
    }


@router.get("/alerts")
def get_alerts() -> dict:
    _ensure_ready()
    forward_alerts = build_operational_warnings(careflow_state.forward_gaps)
    return {
        "provenance": ProvenanceNotice().model_dump(),
        "heuristic_notice": (
            "Severity tiers (WATCH/WARNING/CRITICAL) are heuristic utilization thresholds, "
            "not calibrated statistical probabilities."
        ),
        "forward_alerts": forward_alerts,
        "historical_false_alarm_audit": careflow_state.test_false_alarm_summary,
    }


@router.get("/recommendations")
def list_recommendations(
    status: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    _ensure_ready()
    query = db.query(RecommendationDecision)
    if status:
        query = query.filter(RecommendationDecision.status == status.upper())
    recs = query.order_by(RecommendationDecision.target_date, RecommendationDecision.department).all()
    return {
        "provenance": ProvenanceNotice().model_dump(),
        "items": [_rec_to_schema(r).model_dump() for r in recs],
    }


@router.post("/recommendations/{rec_id}/decision", response_model=RecommendationItem)
def decide_recommendation(
    rec_id: str,
    payload: RecommendationDecisionRequest,
    db: Session = Depends(get_db),
) -> RecommendationItem:
    _ensure_ready()
    rec = db.query(RecommendationDecision).filter_by(id=rec_id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Recommendation {rec_id!r} not found.")

    rec.status = payload.decision
    rec.reviewed_by = payload.reviewed_by
    rec.reviewer_note = payload.reviewer_note
    db.commit()
    db.refresh(rec)
    return _rec_to_schema(rec)


@router.get("/models/benchmarks")
def get_model_benchmarks() -> dict:
    _ensure_ready()
    df = careflow_state.benchmarks_df
    if df.empty:
        return {"provenance": ProvenanceNotice().model_dump(), "rows": [], "summary": []}

    summary = (
        df.groupby(["horizon_days", "model_name"], as_index=False)[
            ["mae", "rmse", "mape_pct", "coverage_80", "coverage_95"]
        ]
        .mean()
        .round(3)
        .sort_values(["horizon_days", "mae"])
    )
    return {
        "provenance": ProvenanceNotice().model_dump(),
        "summary": summary.where(summary.notna(), None).to_dict("records"),
        "rows": df.where(df.notna(), None).to_dict("records"),
        "selection": careflow_state.model_selection_summary,
    }


@router.get("/reports/export")
def export_operational_report(
    fmt: Literal["csv", "json"] = Query(default="csv", alias="format"),
    db: Session = Depends(get_db),
):
    _ensure_ready()
    recs = db.query(RecommendationDecision).all()
    rec_rows = [_rec_to_schema(r).model_dump() for r in recs]
    gap_rows = [_gap_to_dict(g) for g in careflow_state.forward_gaps]

    if fmt == "json":
        return JSONResponse(
            content={
                "provenance": ProvenanceNotice().model_dump(),
                "forward_capacity_gaps": gap_rows,
                "recommendations": rec_rows,
            },
            headers={"Content-Disposition": 'attachment; filename="careflow_operational_report.json"'},
        )

    buf = io.StringIO()
    fieldnames = [
        "date",
        "department",
        "expected_demand",
        "upper_95_demand",
        "opd_capacity",
        "opd_gap",
        "opd_utilization_pct",
        "available_beds",
        "bed_gap",
        "staff_availability",
        "staff_gap",
        "bottleneck_resource",
        "severity",
        "is_simulated",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in gap_rows:
        writer.writerow({k: row[k] for k in fieldnames})

    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="careflow_operational_report.csv"'},
    )
