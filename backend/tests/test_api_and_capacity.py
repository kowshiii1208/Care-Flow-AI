"""Automated tests for Phase 4A data consistency, capacity, warnings, and persistence."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.recommendations.engine import _compute_safety_buffer, generate_recommendations
from app.services.capacity_engine import (
    analyze_capacity_gaps,
    build_operational_warnings,
    classify_warning_severity,
    evaluate_false_alarms,
)
from app.services.data_service import careflow_state


def test_severity_classification_thresholds() -> None:
    assert classify_warning_severity(75.0, 20.0) == "NORMAL"
    assert classify_warning_severity(86.0, 10.0) == "WATCH"
    assert classify_warning_severity(99.0, -2.0) == "WARNING"
    assert classify_warning_severity(112.0, -18.0) == "CRITICAL"


def test_capacity_gap_upper_bound_and_safety_buffer() -> None:
    # Exact Pulmonology-style scenario: demand=77.0, upper_95=103.4, opd_cap=68, weekend staff=15 (headroom)
    pred_df = pd.DataFrame(
        [
            {
                "date": "2026-12-12",
                "department": "Pulmonology",
                "predicted_demand": 77.0,
                "upper_95": 103.4,
                "is_simulated": True,
            }
        ]
    )
    cap_df = pd.DataFrame(
        [
            {
                "date": "2026-12-12",
                "department": "Pulmonology",
                "opd_capacity": 68,
                "available_beds": 32,
                "staff_availability": 24,  # 24 * 3.4 = 81 max slots => headroom = 13
                "slots_per_staff": 3.4,
            }
        ]
    )

    gaps = analyze_capacity_gaps(pred_df, cap_df)
    assert len(gaps) == 1
    g = gaps[0]
    assert g.opd_gap == -9.0
    assert g.upper_95_opd_gap == -35.4
    assert g.opd_utilization_pct == 113.24
    assert g.severity == "CRITICAL"

    expected_buf = _compute_safety_buffer(expected_shortfall=9.0, upper_shortfall=35.4, base_capacity=68)
    # 0.20 * (35.4 - 9.0) = 5.28 <= 0.15 * 68 = 10.2
    assert expected_buf == 5.28

    recs = generate_recommendations(gaps)
    opd_rec = next(r for r in recs if r.action_type == "OPD_SLOT_EXTENSION")
    assert opd_rec.expected_demand_gap == -9.0
    assert opd_rec.upper_bound_demand_gap == -35.4
    assert opd_rec.safety_buffer == 5.28
    assert opd_rec.uncapped_additional_capacity == 15
    assert opd_rec.workforce_supported_additional_capacity == 13
    assert opd_rec.recommended_additional_capacity == 13
    assert opd_rec.recommended_additional_capacity <= opd_rec.workforce_supported_additional_capacity


def test_staff_constrained_recommendation_and_staff_shortfall() -> None:
    # Case 1: Scheduled staff (20 * 3.4 = 68) supports 0 extra slots beyond opd_capacity=68
    pred_df = pd.DataFrame(
        [
            {
                "date": "2026-12-10",
                "department": "Pulmonology",
                "predicted_demand": 77.0,
                "upper_95": 103.4,
                "is_simulated": True,
            },
            {
                "date": "2026-12-11",
                "department": "General Medicine",
                "predicted_demand": 130.0,
                "upper_95": 150.0,
                "is_simulated": True,
            },
        ]
    )
    cap_df = pd.DataFrame(
        [
            {
                "date": "2026-12-10",
                "department": "Pulmonology",
                "opd_capacity": 68,
                "available_beds": 32,
                "staff_availability": 20,
                "slots_per_staff": 3.4,
            },
            {
                "date": "2026-12-11",
                "department": "General Medicine",
                "opd_capacity": 155,
                "available_beds": 70,
                "staff_availability": 2,  # Severe staff shortage!
                "slots_per_staff": 3.69,
            },
        ]
    )

    gaps = analyze_capacity_gaps(pred_df, cap_df)
    assert gaps[0].workforce_headroom_slots == 0
    assert gaps[1].severity == "CRITICAL"
    assert gaps[1].bottleneck_resource == "STAFF"

    recs = generate_recommendations(gaps)
    pulm_rec = next(r for r in recs if r.department == "Pulmonology")
    assert pulm_rec.action_type == "ADMIN_WORKFORCE_REVIEW"
    assert pulm_rec.recommended_additional_capacity == 0
    assert pulm_rec.requires_admin_review is True

    gm_rec = next(r for r in recs if r.department == "General Medicine")
    assert gm_rec.action_type == "STAFF_ALLOCATION_REVIEW"
    assert gm_rec.recommended_additional_capacity == 0
    assert gm_rec.requires_admin_review is True


def test_bed_shortage_does_not_emit_false_opd_slot_extension() -> None:
    pred_df = pd.DataFrame(
        [
            {
                "date": "2026-12-10",
                "department": "Cardiology",
                "predicted_demand": 45.0,
                "upper_95": 58.0,
                "is_simulated": True,
            }
        ]
    )
    cap_df = pd.DataFrame(
        [
            {
                "date": "2026-12-10",
                "department": "Cardiology",
                "opd_capacity": 64,
                "available_beds": 6,
                "staff_availability": 22,
            }
        ]
    )

    gaps = analyze_capacity_gaps(pred_df, cap_df)
    assert gaps[0].severity == "CRITICAL"
    assert gaps[0].bottleneck_resource == "BEDS"
    recs = generate_recommendations(gaps)
    assert [r.action_type for r in recs] == ["BED_TURNOVER_BUFFER"]


def test_insufficient_resource_information_handling() -> None:
    pred_df = pd.DataFrame(
        [
            {
                "date": "2026-12-10",
                "department": "Cardiology",
                "predicted_demand": 55.0,
                "upper_95": 70.0,
                "is_simulated": True,
            },
            {
                "date": "2026-12-11",
                "department": "Unknown Dept",
                "predicted_demand": 40.0,
                "upper_95": 52.0,
                "is_simulated": True,
            },
        ]
    )
    cap_df = pd.DataFrame(
        [
            {
                "date": "2026-12-10",
                "department": "Cardiology",
                "opd_capacity": np.nan,
                "available_beds": 30,
                "staff_availability": 0,
            }
        ]
    )

    gaps = analyze_capacity_gaps(pred_df, cap_df)
    assert len(gaps) == 2  # Never silently dropped
    assert gaps[0].resource_info_sufficient is False
    assert "opd_capacity" in gaps[0].missing_resource_fields
    assert "staff_availability" in gaps[0].missing_resource_fields
    assert gaps[1].resource_info_sufficient is False

    recs = generate_recommendations(gaps)
    assert len(recs) == 2
    assert all(r.action_type == "INSUFFICIENT_RESOURCE_INFO" for r in recs)
    assert all(r.insufficient_resource_info is True for r in recs)
    assert all(r.requires_admin_review is True for r in recs)
    assert all(r.recommended_additional_capacity == 0 for r in recs)


def test_false_alarm_evaluation_respects_all_bottlenecks() -> None:
    pred_df = pd.DataFrame(
        [
            {
                "date": "2026-12-01",
                "department": "Cardiology",
                "predicted_demand": 50.0,
                "upper_95": 65.0,
                "is_simulated": True,
            }
        ]
    )
    cap_df = pd.DataFrame(
        [
            {
                "date": "2026-12-01",
                "department": "Cardiology",
                "opd_capacity": 64,
                "available_beds": 10,
                "staff_availability": 22,
                "patient_count": 48,  # 48 * 0.28 = 13.44 > 10 beds => true bed alert!
            }
        ]
    )
    gaps = analyze_capacity_gaps(pred_df, cap_df)
    audit = evaluate_false_alarms(gaps, cap_df)
    assert audit["triggered_warning_count"] == 1
    assert audit["false_alarm_count"] == 0


def test_api_date_warning_consistency_and_persistence() -> None:
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "text/html" in root.headers.get("content-type", "")
        assert '<div id="root"></div>' in root.text

        health = client.get("/api/v1/health").json()
        dash = client.get("/api/v1/dashboard").json()
        alerts = client.get("/api/v1/alerts").json()
        cap = client.get("/api/v1/capacity").json()
        fc = client.get("/api/v1/forecasts?department=General%20Medicine&model=sarimax&horizon=14").json()
        fc_xgb = client.get("/api/v1/forecasts?department=General%20Medicine&model=xgboost&horizon=14")
        assert fc_xgb.status_code == 200
        assert len(fc_xgb.json()["forward_forecast"]) == 14

        cap_xgb = client.get("/api/v1/capacity?model=xgboost")
        assert cap_xgb.status_code == 200
        assert len(cap_xgb.json()["items"]) == 84

        bench = client.get("/api/v1/models/benchmarks")
        assert bench.status_code == 200
        assert "selection" in bench.json()
        assert bench.json()["selection"].get("overall_selected_model") in {
            "sarimax_weekly_exog",
            "historical_average_weekday",
            "xgboost_recursive",
            "moving_average_7d",
            "historical_average_global",
        }

        # 1. Global date consistency across all modules
        latest_hist = date.fromisoformat(dash["latest_date"])
        fwd_start = date.fromisoformat(dash["forecast_start_date"])
        fwd_end = date.fromisoformat(dash["forecast_end_date"])
        assert health["latest_history_date"] == dash["latest_date"]
        assert fwd_start == latest_hist + timedelta(days=1)
        assert fwd_end == fwd_start + timedelta(days=13)
        assert latest_hist >= date(2026, 12, 1)

        snap_dates = {s["date"] for s in dash["department_snapshots"]}
        assert snap_dates == {dash["forecast_start_date"]}
        assert fc["forward_forecast"][0]["date"] == dash["forecast_start_date"]
        assert fc["forward_forecast"][-1]["date"] == dash["forecast_end_date"]
        assert fc["forward_forecast"][0]["opd_capacity"] is not None

        cap_dates = {item["date"] for item in cap["items"]}
        assert min(cap_dates) == dash["forecast_start_date"]
        assert max(cap_dates) == dash["forecast_end_date"]

        # 2. Warning consistency across Dashboard & Alerts (zero duplicates)
        dash_warn_ids = [w["id"] for w in dash["upcoming_warnings"]]
        alert_ids = [w["id"] for w in alerts["forward_alerts"]]
        assert len(alert_ids) == len(set(alert_ids))
        assert dash_warn_ids == alert_ids[: len(dash_warn_ids)]
        for w in alerts["forward_alerts"]:
            assert dash["forecast_start_date"] <= w["date"] <= dash["forecast_end_date"]

        # 3. Recommendation persistence across state re-initialization
        recs = client.get("/api/v1/recommendations").json()["items"]
        if recs:
            target_rec = recs[0]
            assert dash["forecast_start_date"] <= target_rec["target_date"] <= dash["forecast_end_date"]
            dec = client.post(
                f"/api/v1/recommendations/{target_rec['id']}/decision",
                json={
                    "decision": "APPROVED",
                    "reviewed_by": "Audit Admin",
                    "reviewer_note": "Persisted across reload",
                },
            )
            assert dec.status_code == 200
            assert dec.json()["status"] == "APPROVED"

            # Re-initialize state and verify approval persisted
            careflow_state.initialize(force=True)
            reloaded = client.get("/api/v1/recommendations").json()["items"]
            matched = next(r for r in reloaded if r["id"] == target_rec["id"])
            assert matched["status"] == "APPROVED"
            assert matched["reviewed_by"] == "Audit Admin"

            # Restore PENDING for clean live demo state
            client.post(
                f"/api/v1/recommendations/{target_rec['id']}/decision",
                json={"decision": "REJECTED", "reviewed_by": "Audit Reset", "reviewer_note": ""},
            )

        csv_resp = client.get("/api/v1/reports/export?format=csv")
        assert csv_resp.status_code == 200
        assert "staff_gap" in csv_resp.text
        assert "bottleneck_resource" in csv_resp.text
