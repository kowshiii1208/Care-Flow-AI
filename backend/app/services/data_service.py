"""In-memory cached analytics, forecasting, and DB synchronization service."""

from __future__ import annotations

import json
import threading
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.database.session import SessionLocal, init_db
from app.forecasting.baselines import (
    HistoricalAverageForecaster,
    MovingAverageForecaster,
)
from app.forecasting.evaluation import chronological_split
from app.forecasting.sarimax_model import SarimaxForecaster
from app.forecasting.xgboost_model import XGBoostForecaster
from app.forecasting.synthetic_data import (
    SyntheticDataConfig,
    _default_holidays,
    aggregate_department_demand,
    default_department_configs,
    generate_synthetic_demand,
    save_synthetic_dataset,
)
from app.models.orm import DepartmentModel, RecommendationDecision
from app.recommendations.engine import generate_recommendations
from app.services.capacity_engine import (
    CapacityGapResult,
    analyze_capacity_gaps,
    default_slots_per_staff_map,
    evaluate_false_alarms,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_CSV = PROJECT_ROOT / "data" / "synthetic" / "hospital_demand_synthetic.csv"
DEFAULT_BENCH_CSV = PROJECT_ROOT / "data" / "synthetic" / "forecast_benchmark_results.csv"
DEFAULT_SELECTION_JSON = PROJECT_ROOT / "data" / "synthetic" / "model_selection_summary.json"


def _build_future_exog_frame(start_date: date, horizon: int) -> pd.DataFrame:
    """Build deterministic calendar exogenous features matching synthetic_data.py."""
    holidays = _default_holidays(start_date, horizon)
    rows = []
    for i in range(horizon):
        d = start_date + timedelta(days=i)
        day_of_year = d.timetuple().tm_yday
        angle = 2.0 * np.pi * (day_of_year / 365.25)
        rows.append(
            {
                "date": d.isoformat(),
                "is_weekend": d.weekday() >= 5,
                "is_holiday": d in holidays,
                "sin_annual": float(np.sin(angle)),
                "cos_annual": float(np.cos(angle)),
            }
        )
    return pd.DataFrame.from_records(rows)


class CareFlowState:
    """Holds loaded synthetic dataset, fitted forecasts, capacity gaps, and benchmarks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.raw_df: pd.DataFrame = pd.DataFrame()
        self.agg_df: pd.DataFrame = pd.DataFrame()
        self.benchmarks_df: pd.DataFrame = pd.DataFrame()
        self.model_selection_summary: Dict[str, object] = {}
        self.forward_forecasts: Dict[tuple[str, str], pd.DataFrame] = {}
        self.test_forecasts: Dict[tuple[str, str], pd.DataFrame] = {}
        self.model_metadata: Dict[tuple[str, str], Dict[str, object]] = {}
        self.future_capacity_df: pd.DataFrame = pd.DataFrame()
        self.forward_gaps: List[CapacityGapResult] = []
        self.test_false_alarm_summary: Dict[str, object] = {}
        self.forecast_start_date: str = ""
        self.forecast_end_date: str = ""
        self.initialized: bool = False

    def initialize(
        self,
        data_csv: Path = DEFAULT_DATA_CSV,
        force: bool = False,
    ) -> None:
        with self._lock:
            if self.initialized and not force:
                return

            init_db()

            if data_csv.exists():
                self.raw_df = pd.read_csv(data_csv)
            else:
                cfg = SyntheticDataConfig(num_days=365, seed=42)
                self.raw_df = generate_synthetic_demand(cfg)
                save_synthetic_dataset(self.raw_df, data_csv, config=cfg)

            self.agg_df = aggregate_department_demand(self.raw_df)
            self.forward_forecasts = {}
            self.test_forecasts = {}
            self.model_metadata = {}

            if DEFAULT_BENCH_CSV.exists():
                self.benchmarks_df = pd.read_csv(DEFAULT_BENCH_CSV)
            else:
                self.benchmarks_df = pd.DataFrame()

            if DEFAULT_SELECTION_JSON.exists():
                self.model_selection_summary = json.loads(
                    DEFAULT_SELECTION_JSON.read_text(encoding="utf-8")
                )
            else:
                self.model_selection_summary = {}

            dept_cfgs = {d.name: d for d in default_department_configs()}
            slots_map = default_slots_per_staff_map()
            last_date = date.fromisoformat(str(self.agg_df["date"].max()))
            fwd_start = last_date + timedelta(days=1)
            future_exog_df = _build_future_exog_frame(fwd_start, horizon=14)
            future_dates = future_exog_df["date"].tolist()
            self.forecast_start_date = future_dates[0]
            self.forecast_end_date = future_dates[-1]

            future_cap_rows = []
            all_forward_sarimax = []
            all_test_sarimax = []
            test_actuals_list = []

            for dept in sorted(self.agg_df["department"].unique()):
                dept_df = self.agg_df[self.agg_df["department"] == dept].copy()
                d_cfg = dept_cfgs.get(dept)

                for exog_row in future_exog_df.itertuples(index=False):
                    d_str = str(exog_row.date)
                    is_wknd = bool(exog_row.is_weekend)
                    is_hol = bool(exog_row.is_holiday)

                    opd_cap = float(d_cfg.opd_capacity) if d_cfg else float(dept_df["opd_capacity"].median())
                    staff_cap = float(d_cfg.base_staff) if d_cfg else float(dept_df["staff_availability"].median())
                    beds_c = d_cfg.base_beds if d_cfg else int(dept_df["available_beds"].median())

                    if is_wknd and d_cfg:
                        opd_cap *= d_cfg.weekend_opd_factor
                        staff_cap *= d_cfg.weekend_staff_factor
                    if is_hol:
                        opd_cap *= 0.65 if dept != "Emergency & Trauma" else 0.92
                        staff_cap *= 0.75 if dept != "Emergency & Trauma" else 0.90

                    future_cap_rows.append(
                        {
                            "date": d_str,
                            "department": dept,
                            "opd_capacity": max(1, int(round(opd_cap))),
                            "available_beds": max(0, int(beds_c)),
                            "staff_availability": max(1, int(round(staff_cap))),
                            "slots_per_staff": slots_map.get(dept),
                            "is_simulated": True,
                        }
                    )

                # Fit all 4 model families on full history for forward 14-day planning forecasts
                sarimax = SarimaxForecaster(order=(1, 1, 1), seasonal_order=(1, 0, 1, 7)).fit(dept_df)
                wk_avg = HistoricalAverageForecaster(mode="weekday").fit(dept_df)
                ma_7 = MovingAverageForecaster(window=7).fit(dept_df)
                xgb = XGBoostForecaster(random_state=42).fit(dept_df)

                f_sarimax = sarimax.predict(14, future_df=future_exog_df)
                self.forward_forecasts[(dept, "sarimax")] = f_sarimax
                self.forward_forecasts[(dept, "historical_average_weekday")] = wk_avg.predict(
                    14, future_df=future_exog_df
                )
                self.forward_forecasts[(dept, "moving_average_7d")] = ma_7.predict(
                    14, future_df=future_exog_df
                )
                self.forward_forecasts[(dept, "xgboost")] = xgb.predict(
                    14, future_df=future_exog_df
                )
                self.model_metadata[(dept, "sarimax")] = {
                    "strategy": "state_space_sarimax",
                    "order": list(sarimax.order),
                    "seasonal_order": list(sarimax.seasonal_order),
                }
                self.model_metadata[(dept, "xgboost")] = {
                    "strategy": xgb.strategy,
                    "best_params": xgb.best_params_,
                    "internal_val_mae": xgb.val_mae_,
                }
                all_forward_sarimax.append(f_sarimax)

                # Out-of-sample 14-day test window for historical-vs-predicted & false-alarm tracking
                split = chronological_split(dept_df)
                train_val = pd.concat([split.train, split.val], ignore_index=True)
                test_slice = split.test.iloc[:14].copy()
                if not test_slice.empty:
                    h_len = len(test_slice)
                    t_sarimax = (
                        SarimaxForecaster(order=(1, 1, 1), seasonal_order=(1, 0, 1, 7))
                        .fit(train_val)
                        .predict(h_len, future_df=test_slice)
                    )
                    t_wk = (
                        HistoricalAverageForecaster(mode="weekday")
                        .fit(train_val)
                        .predict(h_len, future_df=test_slice)
                    )
                    t_ma = (
                        MovingAverageForecaster(window=7)
                        .fit(train_val)
                        .predict(h_len, future_df=test_slice)
                    )
                    t_xgb = (
                        XGBoostForecaster(random_state=42)
                        .fit(train_val)
                        .predict(h_len, future_df=test_slice)
                    )
                    self.test_forecasts[(dept, "sarimax")] = t_sarimax
                    self.test_forecasts[(dept, "historical_average_weekday")] = t_wk
                    self.test_forecasts[(dept, "moving_average_7d")] = t_ma
                    self.test_forecasts[(dept, "xgboost")] = t_xgb
                    all_test_sarimax.append(t_sarimax)
                    test_actuals_list.append(test_slice)

            self.future_capacity_df = pd.DataFrame.from_records(future_cap_rows)
            forward_sarimax_df = pd.concat(all_forward_sarimax, ignore_index=True)
            self.forward_gaps = analyze_capacity_gaps(
                forward_sarimax_df,
                self.future_capacity_df,
                slots_per_staff_map=slots_map,
            )

            if all_test_sarimax and test_actuals_list:
                test_pred_df = pd.concat(all_test_sarimax, ignore_index=True)
                test_act_df = pd.concat(test_actuals_list, ignore_index=True)
                test_gaps = analyze_capacity_gaps(
                    test_pred_df,
                    test_act_df,
                    slots_per_staff_map=slots_map,
                )
                self.test_false_alarm_summary = evaluate_false_alarms(test_gaps, test_act_df)
            else:
                self.test_false_alarm_summary = {
                    "alerts": [],
                    "triggered_warning_count": 0,
                    "false_alarm_count": 0,
                    "false_alarm_rate_pct": 0.0,
                }

            self._seed_database()
            self.initialized = True

    def _seed_database(self) -> None:
        db: Session = SessionLocal()
        try:
            for d_cfg in default_department_configs():
                existing_dept = db.query(DepartmentModel).filter_by(name=d_cfg.name).first()
                if existing_dept is None:
                    db.add(
                        DepartmentModel(
                            name=d_cfg.name,
                            default_opd_capacity=d_cfg.opd_capacity,
                            default_beds=d_cfg.base_beds,
                            default_staff=d_cfg.base_staff,
                            is_simulated=True,
                        )
                    )

            recs = generate_recommendations(self.forward_gaps, max_items=24)
            active_ids = [rec.id for rec in recs]

            # Prune stale recommendations outside the current reference window
            if active_ids:
                db.query(RecommendationDecision).filter(
                    ~RecommendationDecision.id.in_(active_ids)
                ).delete(synchronize_session=False)
            else:
                db.query(RecommendationDecision).delete(synchronize_session=False)

            for rec in recs:
                existing_rec = db.query(RecommendationDecision).filter_by(id=rec.id).first()
                if existing_rec is None:
                    db.add(
                        RecommendationDecision(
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
                            status="PENDING",
                            reviewer_note="",
                            reviewed_by="",
                            is_simulated=rec.is_simulated,
                        )
                    )
                else:
                    # Keep admin decision status/notes intact; sync computed metrics
                    existing_rec.title = rec.title
                    existing_rec.trigger_rule = rec.trigger_rule
                    existing_rec.rationale = rec.rationale
                    existing_rec.severity = rec.severity
                    existing_rec.expected_demand_gap = rec.expected_demand_gap
                    existing_rec.upper_bound_demand_gap = rec.upper_bound_demand_gap
                    existing_rec.safety_buffer = rec.safety_buffer
                    existing_rec.uncapped_additional_capacity = rec.uncapped_additional_capacity
                    existing_rec.workforce_supported_additional_capacity = (
                        rec.workforce_supported_additional_capacity
                    )
                    existing_rec.recommended_additional_capacity = rec.recommended_additional_capacity
                    existing_rec.insufficient_resource_info = rec.insufficient_resource_info
                    existing_rec.requires_admin_review = rec.requires_admin_review

            db.commit()
        finally:
            db.close()


careflow_state = CareFlowState()
