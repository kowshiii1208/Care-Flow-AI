# CareFlow AI — Phase 4 Technical Audit Report

**Audit Scope:** Full-stack technical verification of the CareFlow AI repository prior to MediQuest AI 2027 Gate 2 development.  
**Audit Posture:** Audit-first inspection (no source code rewrites). All findings below are grounded in direct source inspection, reproduced benchmarks, `pytest` runs, and non-destructive diagnostic probes run during this session.

---

## Executive Readiness Verdict

**Status:** **Conditionally Ready for Hackathon Demo / Requires Targeted Fixes Before Gate 2 Production Progression.**

The forecasting foundation (synthetic data provenance, chronological splitting, leakage guards, SARIMAX + baselines, and automated tests) and end-to-end API/UI integration are **genuinely functional**—no fake hardcoded predictions exist, and the React dashboard renders live FastAPI responses. However, **five High/Critical operational logic gaps** in the Capacity Analyzer, Recommendation Engine, DB schema completeness, and API authorization must be resolved before Gate 2.

---

## 1. Verified Working Functionality

- **Synthetic Hospital Demand Generator** ([synthetic_data.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/synthetic_data.py)):
  - Reproducibly generates `(date, department, ailment_category)` rows with Gamma-Poisson overdispersion, weekday patterns, holidays, annual seasonality, synthetic weather (`avg_temp_c`, `aqi`), configurable `SpikeEvent` windows, and mandatory `is_simulated=True` / `data_source="synthetic_generator_v1"` provenance flags.
  - `aggregate_department_demand()` validates that `opd_capacity`, `available_beds`, and `staff_availability` are identical across ailment rows on the same `(date, department)` before summing `patient_count`.
- **Chronological Splitting & Leakage Prevention** ([evaluation.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/evaluation.py), [base.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/base.py)):
  - `chronological_split()` partitions strictly on sorted unique dates (`max(train.date) < min(val.date) < min(test.date)`).
  - `infer_future_dates()` raises `ValueError` if `future_df` overlaps training dates.
  - `evaluate_models_across_horizons()` performs expanding-window rolling-origin evaluation fitting strictly on `[:origin_idx]` before predicting `[origin_idx : origin_idx + max_h]`.
- **Forecasting Models & Metrics** ([baselines.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/baselines.py), [sarimax_model.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/sarimax_model.py), [metrics.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/metrics.py)):
  - `HistoricalAverageForecaster` (`weekday` and `global`), `MovingAverageForecaster`, and `SarimaxForecaster` share a unified contract (`predicted_demand >= 0`, nested `lower_95 <= lower_80 <= predicted_demand <= upper_80 <= upper_95`).
  - `compute_mape()` cleanly filters `abs(y_true) > 1e-9` and returns `None` when all actuals are zero.
- **FastAPI Backend & Database Persistence** ([routes.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/api/routes.py), [main.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/main.py), [orm.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/models/orm.py)):
  - All `/api/v1/*` endpoints (`health`, `dashboard`, `demand`, `forecasts`, `capacity`, `alerts`, `recommendations`, `recommendations/{id}/decision`, `models/benchmarks`, `reports/export`) respond with Pydantic-validated data and explicit `is_simulated: true` provenance.
  - Approval/rejection decisions persist in SQLite (`careflow_local.db`) via SQLAlchemy.
- **React + TypeScript + Tailwind Frontend** ([App.tsx](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/App.tsx), [ForecastChart.tsx](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/components/ForecastChart.tsx)):
  - Type-checks (`tsc`) and bundles cleanly (`vite build`), and serves from FastAPI at `/`.

---

## 2. Incomplete Functionality

| Item | Severity | Details & Code Reference |
| :--- | :---: | :--- |
| **XGBoost Forecaster Not Implemented** | **High** | `xgboost` is not in [requirements.txt](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/requirements.txt) or `backend/.venv`, and no XGBoost module exists in `backend/app/forecasting/`. |
| **Staff Capacity Not Modeled in Gap/Warning Logic** | **Critical** | `staff_availability` is copied into `CapacityGapResult` ([capacity_engine.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/services/capacity_engine.py#L86)) but never evaluated in utilization, gap, or severity rules. |
| **PostgreSQL Full Schema & Docker Setup Missing** | **High** | Only `departments`, `recommendations`, and `alerts` ORM tables exist ([orm.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/models/orm.py)); `AlertRecord` is unused at runtime, and `historical_demand_aggregates`, `hospital_capacity`, `forecasts`, and `model_evaluation_records` from [DATA_DICTIONARY.md](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/docs/DATA_DICTIONARY.md) are not persisted to DB. No `docker-compose.yml` exists. |
| **API Authentication & RBAC Absent** | **High** | `POST /api/v1/recommendations/{rec_id}/decision` ([routes.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/api/routes.py#L339-L355)) accepts any `reviewed_by` string with no auth/session check. |
| **Test-Window Forecast Overlay & Per-Dept Benchmark Table Unused in UI** | **Medium** | `/api/v1/forecasts` returns `test_window_forecast` and `/api/v1/models/benchmarks` returns per-department `rows`, neither of which is rendered in [App.tsx](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/App.tsx). |

---

## 3. Bugs & Reliability Issues

| Issue | Severity | Observed Evidence & Impact |
| :--- | :---: | :--- |
| **Contradictory `OPD_SLOT_EXTENSION` Generated for Bed-Only Shortages** | **High** | In [engine.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/recommendations/engine.py#L43-L63), when `bed_utilization_pct >= 110%` triggers `severity == "CRITICAL"` while OPD has surplus (`opd_gap = +19.0`), `deficit = max(1, int(round(-g.opd_gap)))` clamps `-19.0` to `1` and recommends *"Add 5 extended-hour OPD slots ... Predicted demand (45.0) exceeds configured OPD capacity (64 slots) by 1 slots"*—factually false. |
| **`NaN` Capacity Crashes `analyze_capacity_gaps` & Missing Dates Drop Silently** | **High** | `how="inner"` in [capacity_engine.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/services/capacity_engine.py#L56-L63) silently drops forecast rows lacking matching `capacity_df` dates (2 input rows -> 1 output row). `NaN` `opd_capacity` raises `ValueError: cannot convert float NaN to integer`. `0` capacity is coerced via `max(1, ...)` (`bed_util = 2800.0%` on `available_beds=0`). |
| **Forward Forecast Ignores Holidays (`2026-01-01`)** | **Medium** | [data_service.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/services/data_service.py#L116) calls `sarimax.predict(14)` without `future_df`, causing `_build_calendar_exog_from_dates` ([sarimax_model.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/sarimax_model.py#L71)) to hardcode `is_holiday = 0.0` even on `2026-01-01` (New Year's Day), and `future_cap_rows` also omits holiday capacity reductions. |
| **Missing Historical Date Gaps Shift Seasonal Lags Silently** | **Medium** | `prepare_department_series()` ([base.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/base.py#L18-L40)) checks duplicate dates but not contiguous daily spacing. Dropping 3 historical dates in probe testing caused `SARIMAX(..., s=7)` to fit across shifted row indices without warning. |
| **False-Alarm Evaluator Ignores Bed Shortages** | **Medium** | `evaluate_false_alarms()` ([capacity_engine.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/services/capacity_engine.py#L115)) only checks `actual > g.opd_capacity`. An alert triggered solely by bed shortage is misclassified as a false alarm. |
| **Frontend Chart Freezes OPD Capacity Line Across Forecast Horizon** | **Medium** | [ForecastChart.tsx](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/components/ForecastChart.tsx#L25) repeats `history[history.length - 1].opd_capacity` across all 14 forecast days, hiding weekend OPD capacity reductions. |
| **Concurrency Lock & Stale Recommendation Seeding** | **Low** | `CareFlowState.initialize()` ([data_service.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/services/data_service.py#L53)) has no thread lock on lazy initialization, and `_seed_database()` does not prune expired target-date records. |

---

## 4. Forecasting Benchmark Findings

### A. Automated Suite & Benchmark Reproduction

- **`pytest backend\tests -v` (Full Suite):** **21 passed, 1 warning (`StarletteDeprecationWarning`) in 32.83s**.
- **Benchmark Reproduction (`scripts/run_forecast_eval.py --eval-split test --max-origins 5`):**

| Horizon | Model | Mean MAE | Mean RMSE | Mean MAPE (%) | 80% Cov | 95% Cov |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1d | `sarimax_weekly_exog` | **12.780** | **15.346** | 17.223 | 0.800 | 0.900 |
| 1d | `historical_average_weekday` | 13.074 | 16.918 | **15.603** | 0.767 | 0.867 |
| 1d | `moving_average_7d` | 19.633 | 23.152 | 29.232 | 0.733 | 0.900 |
| 1d | `historical_average_global` | 20.009 | 24.207 | 27.286 | 0.700 | 0.900 |
| 7d | `sarimax_weekly_exog` | **11.303** | **14.310** | 15.352 | 0.833 | 0.924 |
| 7d | `historical_average_weekday` | 11.803 | 15.385 | **15.134** | 0.800 | 0.919 |
| 7d | `moving_average_7d` | 17.258 | 21.201 | 25.327 | 0.952 | 0.986 |
| 7d | `historical_average_global` | 17.971 | 22.116 | 24.447 | 0.767 | 0.938 |
| 14d | `sarimax_weekly_exog` | **11.344** | **14.446** | **15.154** | 0.833 | 0.926 |
| 14d | `historical_average_weekday` | 12.298 | 16.005 | 15.723 | 0.781 | 0.914 |
| 14d | `moving_average_7d` | 17.640 | 21.756 | 25.814 | 0.976 | 0.993 |
| 14d | `historical_average_global` | 18.067 | 22.204 | 24.489 | 0.762 | 0.938 |

### B. Root Cause of ~15–17% MAPE & SARIMAX vs. Weekday-Average Divergence

Probe decomposition on the chronological `test` split (`audit_probe.py`) identified two mathematical causes:

1. **Irreducible Gamma-Poisson Overdispersion Floor:**
   In [synthetic_data.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/synthetic_data.py#L94-L98), arrivals are sampled per ailment with `overdispersion = 18.0`. Monte Carlo oracle simulation of a Gamma-Poisson(`shape = 18`) variable shows an **irreducible Bayes-optimal MAPE floor of 21.77%–27.33%** for a single series at means 30–150 (lowered to ~12–21% at department level when summing 2–4 independent ailments). Thus, ~12–17% MAPE is largely intrinsic count variance rather than underfitting.
2. **Sunday Denominator Amplification + Single `is_weekend` Exogenous Dummy:**
   `SarimaxForecaster` uses a single binary `is_weekend` indicator (`Sat` = `Sun` = `1`), whereas the synthetic generator assigns substantially lower Sunday multipliers (`0.48–0.65`) than Saturday multipliers (`0.72–0.85`). Conversely, `HistoricalAverageForecaster(mode="weekday")` fits separate Saturday and Sunday parameters. Probe output by weekday shows SARIMAX outperforms `historical_average_weekday` on Mon–Fri in Cardiology (`18.05%` vs `19.90%`) and Pulmonology (`16.37%` vs `22.20%`), **but loses sharply on Sunday** (Cardiology Sun MAPE `20.87%` vs `12.96%`; Pulmonology Sun MAPE `25.28%` vs `14.51%`), where small actual counts (`~22–40`) magnify percentage error.

### C. Sound XGBoost Design Specification (Not Yet Implemented)

Before adding XGBoost in Gate 2, the implementation must enforce:
- **Leakage-Free Features:** Causal lags (`lag_1`, `lag_7`, `lag_14`, `lag_28`), strictly past rolling means/stds (`roll_mean_7`, `roll_std_7` shifted by `>= 1`), explicit `day_of_week` (integer/one-hot `0..6` so Saturday/Sunday are separated), `is_holiday`, `sin_annual`, `cos_annual`, and **lagged** environmental signals (`aqi_lag_1`, `temp_lag_1`—never future actual weather).
- **Training & Validation:** Tune hyperparameters (`max_depth`, `learning_rate`, `n_estimators`, `reg_lambda`) strictly on `split.val` using `chronological_split()`, then evaluate frozen hyperparameters via `evaluate_models_across_horizons(..., eval_split="test")` under identical rolling origins.
- **Horizon Handling:** Recursive 1-step-ahead rollout updating `lag_1..lag_14` with prior predictions (never actuals) OR direct horizon models `h=1..14`, paired with empirical validation-residual conformal quantiles for 80%/95% prediction intervals.

---

## 5. Capacity & Recommendation Probe Findings (Scenarios A–F)

Observed results from `audit_probe.py`:

| Scenario | Input Condition | Observed Output | Assessment |
| :--- | :--- | :--- | :--- |
| **A. Normal Demand** | Cardiology `45.0` vs `64` OPD, `38` beds | `severity=NORMAL`, `opd_gap=+19.0`, `0` recs | **Pass** |
| **B. Single Surge** | Pulmonology `88.0` vs `68` OPD, `32` beds | `severity=CRITICAL`, `opd_gap=-20.0`, `OPD_SLOT_EXTENSION` | **Pass** |
| **C. Multi-Dept Surge** | GenMed `195`, Peds `118`, Pulm `92` | All 3 `CRITICAL`, 3 distinct surge recs | **Pass** |
| **D. Reduced Beds** | Cardiology `45.0` vs `64` OPD, **`6` beds** | `severity=CRITICAL`, `bed_gap=-6.6`, emits `BED_TURNOVER_BUFFER` **AND erroneous `OPD_SLOT_EXTENSION` ("exceeds by 1 slots")** | **Fail (High Bug)** |
| **E. Reduced Staff** | GenMed `130.0` vs `155` OPD, **`staff_availability=2`** | `severity=NORMAL`, `0` recs (staff ignored) | **Fail (Critical Gap)** |
| **F. Missing / Zero / NaN Capacity** | Missing date row; `NaN` OPD cap; `0` beds | Missing row silently dropped (`2 -> 1`); `NaN` raises `ValueError`; `0` coerced to `1` (`2800%`) | **Fail (High Bug)** |

**Recommendation Governance Verification:**
- Plain-language `rationale` and `trigger_rule` exist on every item, `requires_admin_approval=True` is enforced, `APPROVED`/`REJECTED` transitions persist in SQLite, and **zero** clinical triage/diagnosis or automatic schedule mutation exists.
- However, feasibility checks against `staff_availability` (e.g., verifying staff exist to cover extended OPD hours or float shifts) are not implemented.

---

## 6. Frontend Integration Findings

Inspected [App.tsx](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/App.tsx), [client.ts](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/api/client.ts), [ForecastChart.tsx](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/components/ForecastChart.tsx), and [BarChartCard.tsx](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/components/BarChartCard.tsx):

- **Verified Real Data Flow:** All KPIs, charts, capacity stress-test sliders, alerts, recommendations, and CSV/JSON exports consume live FastAPI endpoints with zero hardcoded mock predictions.
- **Simulated Data Distinction:** Persistent header badge (`SIMULATED DATA · is_simulated = true`) and operational-only scope notice remain visible across all tabs.
- **Identified Gaps:**
  1. **Medium:** `ForecastChart.tsx` freezes the OPD capacity line during the forecast window at the last historical day's capacity rather than overlaying per-date capacities from `/api/v1/capacity`.
  2. **Low:** Initial fetch lacks a loading indicator while `/api/v1/dashboard` loads, and failed recommendation mutations leave the UI silent unless `errorMsg` renders at the top of `<main>`.
  3. **Low:** Approval/rejection buttons hardcode `reviewedBy = 'Operations Director'` and generic `reviewerNote` text in `App.tsx` instead of providing an editable reviewer input/modal.
  4. **Low:** `benchmarks.rows` (per-department accuracy) and `test_window_forecast` (historical out-of-sample overlay) are fetched from the API but not displayed.

---

## 7. Security & Reliability Findings

- **Input Validation:** FastAPI + Pydantic enforce query bounds (`days: 7..365`, `horizon: 1..14`, `opd_multiplier: 0.5..2.0`, `bed_admission_rate: 0.05..0.80`, `decision: Literal["APPROVED","REJECTED"]`, `format: Literal["csv","json"]`). Bad inputs return clean `400`/`404`/`422` HTTP codes.
- **Privacy & Secrets:** Only aggregate department counts are stored or exposed (zero PII/PHI). No secrets or credentials exist in the repo.
- **CORS ([main.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/main.py#L35-L46)):** Origins are restricted to `localhost`/`127.0.0.1` (`5173`, `8000`), **Medium** recommendation: tighten `allow_methods=["GET", "POST"]` and explicit headers instead of `"*"` when `allow_credentials=True`.
- **Auth & Audit Integrity:** **High** gap for Gate 2—add role-based admin authentication before exposing recommendation approval endpoints beyond localhost.
- **Production Serving:** Static assets mount cleanly from `frontend/dist/assets` and `GET /` serves `index.html`; deep-linked subpaths return `404` (safe today since tab state is local React state, but requires an SPA catch-all if client-side routing is added).

---

## 8. Performance & Stress Test Findings

Measured directly via `audit_probe.py`:

| Stress Test | Measured Result | Bottleneck / Observation |
| :--- | :---: | :--- |
| **Large Dataset Generation (1,095 days / 20,805 rows)** | `0.232s` | Very fast; Python loop scales linearly. |
| **Department Aggregation (20,805 -> 6,570 rows)** | `0.028s` | Negligible overhead. |
| **SARIMAX Fit + 14d Predict (1,095 days, 1 dept)** | `2.265s` | State-space MLE dominates startup (`~12–15s` across 6 depts × 2 fits at FastAPI startup). |
| **Full `run_forecast_eval.py` (6 depts × 5 origins × 4 models)** | `~25–30s` | Driven by `6 × 5 = 30` sequential SARIMAX optimizations; parallelizing across departments would cut ~4–5×. |
| **Empty DataFrames** | Raises `ValueError` cleanly | Handled in `aggregate_department_demand` and `SarimaxForecaster.fit`. |
| **Missing History Dates (3-day gap)** | Silent wrong lag alignment | Needs contiguous-date check or calendar reindexing before `SARIMAX` / `MovingAverage`. |

---

## 9. Prioritized Corrections

1. **[Critical] Model `staff_availability` in `CapacityAnalyzer` & `RecommendationEngine`:** Define department target patients-per-staff-shift ratios (or configurable shift capacity), compute `staff_gap` and `staff_utilization_pct`, include staffing in `classify_warning_severity`, and validate staff feasibility before recommending extended OPD hours.
2. **[High] Decouple OPD vs. Bed Triggers in `recommendations/engine.py`:** Only emit `OPD_SLOT_EXTENSION` / `FLOAT_STAFF_STANDBY` when `opd_utilization_pct` or `opd_gap` breaches thresholds; emit `BED_TURNOVER_BUFFER` independently for bed gaps without triggering false OPD recommendations.
3. **[High] Harden `analyze_capacity_gaps` for Missing / `NaN` / Zero Capacity:** Switch to a `left` merge flagging missing capacity records explicitly (`CAP_UNCONFIGURED` / validation error), reject or safely handle `NaN` values before `int()` casts, and handle `0` beds/OPD without `max(1, ...)` distortion.
4. **[High] Implement & Benchmark `XGBoost` Forecaster:** Follow the leakage-free lag + weekday `0..6` + holiday design in Section 4C under identical `evaluate_models_across_horizons` conditions.
5. **[High] Complete PostgreSQL Schema & Docker Compose + Admin Auth:** Persist all 7 tables in `orm.py`, add `docker-compose.yml` for PostgreSQL, and protect `POST /decision` with token/role auth.
6. **[Medium] Fix SARIMAX Weekend Differentiation & Forward Holiday Awareness:** Replace or supplement `is_weekend` with weekday-specific or Sat/Sun dummies in `SarimaxForecaster` (to fix the Sunday MAPE penalty), validate contiguous daily dates in `prepare_department_series()`, pass holiday-aware `future_df` in `data_service.py`, and include bed-shortage checks in `evaluate_false_alarms()`.
7. **[Medium] Frontend Chart & Benchmark Enhancements:** Plot per-date forecast `opd_capacity` from `/api/v1/capacity` on `ForecastChart.tsx`, render `test_window_forecast` toggle and per-department `benchmarks.rows`, and add reviewer name/note inputs + loading states in `App.tsx`.
8. **[Low] Startup Concurrency & CORS Hardening:** Add `threading.Lock` around `CareFlowState.initialize()`, prune stale seeded recommendations, and narrow CORS `allow_methods` / `allow_headers`.

---

## 10. Recommended Next Development Phase (Gate 2 Entry Plan)

Execute in three focused sprints before Gate 2 review:

1. **Sprint A (Reliability & Logic Fixes — Days 1–2):** Fix `staff_availability` gap/severity modeling, decouple OPD vs. bed rules in `recommendations/engine.py`, harden missing/`NaN`/`0` capacity handling, add contiguous-date checks + forward holiday `future_df`, and add unit tests for all 6 scenarios (A–F).
2. **Sprint B (XGBoost & SARIMAX Refinement — Days 3–4):** Add `Sat`/`Sun` separation in `SarimaxForecaster`, implement leakage-free `XGBoostForecaster` with conformal/residual intervals, and re-run `run_forecast_eval.py` across all 4 model families.
3. **Sprint C (PostgreSQL, Auth & UI Polish — Days 5–6):** Finalize PostgreSQL `docker-compose.yml` + complete ORM persistence, add FastAPI admin auth for decision endpoints, update `ForecastChart.tsx` capacity overlay & per-department benchmark views, and run end-to-end load/integration tests.
