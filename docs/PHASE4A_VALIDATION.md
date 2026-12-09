# CareFlow AI — Phase 4A Validation Report
**Data Consistency & Decision Intelligence**

**Validation Date:** `2026-12-09`  
**Reference Period:** Historical `2025-12-09` to `2026-12-08` (365 days) · Forward Forecast `2026-12-09` to `2026-12-22` (14 days)  
**Provenance:** All datasets and outputs remain strictly synthetic (`is_simulated = true`, `data_source = "synthetic_generator_v1"`).

---

## 1. Problems Discovered & Root Causes

1. **Outdated Global Reference Dates (`2025-01-01` -> `2025-12-31` / `2026-01` forecasts):**
   - `SyntheticDataConfig` and `scripts/generate_synthetic_data.py` hardcoded `start_date = 2025-01-01`, leaving historical data ending `2025-12-31` and forecasts in January 2026.
   - `data_service.py` previously called `sarimax.predict(14)` without a holiday-aware `future_df`, causing `SarimaxForecaster` to assume `is_holiday = 0.0` on holidays while `future_capacity_df` also ignored holidays.
   - `data_service._seed_database()` did not prune outdated `RecommendationDecision` records when the dataset reference window changed.
   - `ForecastChart.tsx` repeated `history[history.length - 1].opd_capacity` across all 14 forecast days instead of plotting each forecast date's actual weekend/holiday OPD capacity.

2. **Opaque Pulmonology Recommendation Formula (`77` demand, `103.4` upper-95, `68` capacity, `9` gap -> `13` slots):**
   - Inspection of the prior `recommendations/engine.py` showed the exact formula was:
     $$\text{opd\_gap} = 68 - 77 = -9 \quad\Rightarrow\quad \text{deficit} = \max(1, \operatorname{round}(9)) = 9$$
     $$\text{recommended\_slots} = \min(\text{deficit} + 4,\; 24) = \min(9 + 4,\; 24) = 13$$
   - The `+ 4` was an arbitrary magic constant undocumented in the rationale, disconnected from `upper_95 = 103.4`, and unchecked against `staff_availability`.

3. **Missing Workforce, Bed-Only Isolation, and Incomplete-Resource Guardrails:**
   - `staff_availability` was copied onto `CapacityGapResult` but never evaluated in gaps, utilization, or severity tiers.
   - A bed-only shortfall with surplus OPD capacity triggered a contradictory `OPD_SLOT_EXTENSION` because `engine.py` branched on aggregate `severity` instead of per-resource severity.
   - Missing capacity dates were silently dropped by `how="inner"`, `NaN` capacity crashed with `ValueError`, and `0` capacity was coerced to `1`.

4. **Duplicated Warning Formatting Across Endpoints:**
   - `/api/v1/dashboard` and `/api/v1/alerts` previously built alert dicts independently, and `evaluate_false_alarms()` ignored bed and staff threshold exceedances.

---

## 2. Files Changed

- [synthetic_data.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/synthetic_data.py) — Added `default_reference_start_date(365)` so default 365-day generation ends yesterday (`date.today() - 1 day`).
- [generate_synthetic_data.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/scripts/generate_synthetic_data.py) — Added `--end-date` / `--start-date` dynamic defaults.
- [capacity_engine.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/services/capacity_engine.py) — Added `default_slots_per_staff_map()`, staff utilization/gap/headroom computation, `left`-join missing/NaN/zero resource handling (`resource_info_sufficient`, `missing_resource_fields`), canonical `build_operational_warnings()`, and multi-bottleneck `evaluate_false_alarms()`.
- [engine.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/recommendations/engine.py) — Replaced `+ 4` magic constant with explicit expected gap, 95% upper-bound gap, bounded uncertainty safety buffer, configured workforce headroom cap, decoupled OPD/Bed/Staff triggers, and `INSUFFICIENT_RESOURCE_INFO` / `ADMIN_WORKFORCE_REVIEW` admin-review flags.
- [orm.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/models/orm.py) & [session.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/database/session.py) — Added transparent calculation columns to `RecommendationDecision` and safe additive `ALTER TABLE` migration in `init_db()`.
- [api_schemas.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/schemas/api_schemas.py) — Extended `DashboardSummaryResponse`, `CapacitySnapshot`, `AlertItem`, and `RecommendationItem` with forecast window bounds and transparent calculation fields.
- [data_service.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/services/data_service.py) — Added `threading.Lock`, shared holiday-aware `future_exog_df` passed to all forward models and `future_capacity_df`, `slots_per_staff_map` wiring, and stale DB recommendation pruning that preserves active admin decisions.
- [routes.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/api/routes.py) — Unified `/dashboard`, `/alerts`, and `/capacity` around `_gap_to_dict()` and `build_operational_warnings()`; attached per-date `opd_capacity` to `/forecasts`; added `staff_gap` and `bottleneck_resource` to CSV exports.
- [careflow.ts](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/types/careflow.ts), [ForecastChart.tsx](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/components/ForecastChart.tsx), [App.tsx](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/frontend/src/App.tsx) — Wired per-date forecast `opd_capacity`, forecast window dates, nullable capacity safe rendering, and recommendation calculation breakdown badges.
- [test_api_and_capacity.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/tests/test_api_and_capacity.py) — Added 8 targeted tests covering all Phase 4A requirements.
- [DEVELOPMENT_ROADMAP.md](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/docs/DEVELOPMENT_ROADMAP.md) — Updated milestone status.

---

## 3. Actual Formulas Implemented

### A. Capacity & Workforce Baselines (`capacity_engine.py`)

Let baseline slots-per-staff-shift come strictly from the department's own configured baseline (`DepartmentConfig`, no invented ratios):

$$\text{slots\_per\_staff} = \frac{\text{baseline\_opd\_capacity}}{\text{baseline\_staff}}$$

For each `(date, department)`:
- **OPD Gap & Utilization:**
  $$\text{opd\_gap} = \text{opd\_capacity} - \text{expected\_demand}, \qquad \text{opd\_utilization\_pct} = \frac{\text{expected\_demand}}{\text{opd\_capacity}} \times 100$$
  $$\text{upper\_95\_opd\_gap} = \text{opd\_capacity} - \text{upper\_95\_demand}$$
- **Bed Gap & Utilization** (at configured aggregate `bed_admission_rate`, default `0.28`):
  $$\text{estimated\_bed\_demand} = \text{expected\_demand} \times \text{bed\_admission\_rate}, \qquad \text{bed\_gap} = \text{available\_beds} - \text{estimated\_bed\_demand}$$
- **Staff Gap, Utilization & Headroom:**
  $$\text{workforce\_supported\_opd\_capacity} = \lfloor \text{staff\_availability} \times \text{slots\_per\_staff} \rfloor$$
  $$\text{workforce\_headroom\_slots} = \max(0,\; \text{workforce\_supported\_opd\_capacity} - \text{opd\_capacity})$$
  $$\text{staff\_demand\_equivalent} = \frac{\text{expected\_demand}}{\text{slots\_per\_staff}}, \qquad \text{staff\_gap} = \text{staff\_availability} - \text{staff\_demand\_equivalent}$$

### B. Transparent Recommendation Formula (`recommendations/engine.py`)

For any resource gap where `resource_info_sufficient == True`:
1. $\text{expected\_shortfall} = \max(0.0,\; -\text{expected\_demand\_gap})$
2. $\text{upper\_shortfall} = \max(0.0,\; -\text{upper\_bound\_demand\_gap})$
3. $\text{safety\_buffer} = \min\!\big(0.20 \times \max(0.0,\; \text{upper\_shortfall} - \text{expected\_shortfall}),\; 0.15 \times \text{base\_capacity}\big)$ when $\text{upper\_shortfall} > 0$, else $0.0$
4. $\text{uncapped\_additional\_capacity} = \lceil \text{expected\_shortfall} + \text{safety\_buffer} \rceil$
5. $\text{recommended\_additional\_capacity} = \min(\text{uncapped\_additional\_capacity},\; \text{workforce\_headroom\_slots})$

When `workforce_headroom_slots == 0` (scheduled staff already 100% allocated) or `resource_info_sufficient == False`, `recommended_additional_capacity = 0` and `requires_admin_review = True`.

### C. Live Observed Examples (`2026-12-09 -> 2026-12-22`)

- **Pulmonology (`2026-12-11`, weekday):** `expected_demand_gap = -15.71`, `upper_bound_demand_gap = -38.74`, `safety_buffer = 4.61`, `workforce_supported_additional_capacity = 0` (20 staff already allocated to 68 slots) $\Rightarrow$ `ADMIN_WORKFORCE_REVIEW`, `recommended_additional_capacity = 0`, `requires_admin_review = True`.
- **Cardiology (`2026-12-12`, Saturday):** `expected_demand_gap = -5.70`, `upper_bound_demand_gap = -30.15`, `safety_buffer = 4.89`, `uncapped = ceil(5.7 + 4.89) = 11`, weekend `workforce_headroom = 8` $\Rightarrow$ `OPD_SLOT_EXTENSION`, `recommended_additional_capacity = min(11, 8) = 8`.

---

## 4. Test & Build Results

- **Frontend Production Build (`cd frontend; npm run build`):** `tsc && vite build` passed in `5.09s` (`1,580` modules transformed, `dist/index.html`, CSS `21.61 kB`, JS `183.05 kB`).
- **Full Backend Pytest Suite (`backend\.venv\Scripts\python.exe -m pytest backend\tests -v`):** **25 passed, 0 failed** (`1` `StarletteDeprecationWarning` on `httpx`/`testclient`) in `46.88s`:
  - `test_api_and_capacity.py`: **7/7 passed** (severity thresholds, exact gap/upper-bound/safety-buffer math, staff-constrained recommendations & staff shortfalls, bed-only isolation without false OPD extensions, insufficient/NaN/missing capacity handling, multi-bottleneck false-alarm tracking, global date/warning consistency, and SQLite approval persistence across state reload).
  - `test_forecasting.py`: **11/11 passed**.
  - `test_synthetic_data.py`: **7/7 passed**.

---

## 5. Before / After Chronological Benchmark Results

`scripts/run_forecast_eval.py --eval-split test --max-origins 5` (mean across all 6 simulated departments):

| Horizon | Model | Before (`2025-01-01`..`2025-12-31`) MAE / RMSE / MAPE | After (`2025-12-09`..`2026-12-08`) MAE / RMSE / MAPE | After 80% / 95% Cov |
| :---: | :--- | :---: | :---: | :---: |
| 1d | `sarimax_weekly_exog` | 12.780 / 15.346 / 17.223% | 14.289 / 17.293 / 21.237% | 0.800 / 0.900 |
| 1d | `historical_average_weekday` | 13.074 / 16.918 / 15.603% | 14.126 / 17.301 / 20.084% | 0.733 / 0.900 |
| 7d | `sarimax_weekly_exog` | 11.303 / 14.310 / 15.352% | 12.541 / 15.642 / 17.942% | 0.800 / 0.933 |
| 7d | `historical_average_weekday` | 11.803 / 15.385 / 15.134% | 12.644 / 16.280 / 16.826% | 0.781 / 0.914 |
| 14d | `sarimax_weekly_exog` | 11.344 / 14.446 / 15.154% | 12.486 / 15.760 / 17.533% | 0.817 / 0.936 |
| 14d | `historical_average_weekday` | 12.298 / 16.005 / 15.723% | 12.523 / 16.178 / 16.401% | 0.798 / 0.921 |

*(Note: Shifting the 365-day seed window to `2025-12-09..2026-12-08` moves the `winter_respiratory_wave` spike into the late-year test window, slightly raising raw test errors across all models while keeping SARIMAX 80%/95% interval coverage well-calibrated at `81.7%`/`93.6%` at 14d.)*

---

## 6. Known Limitations

1. **Simulated Data Only:** All demand, weather, and capacity series remain synthetic (`is_simulated = true`); real hospital deployment requires EHR/HIS ingestion and empirical recalibration.
2. **Workforce Ratio Derived from Department Baseline:** `slots_per_staff` is derived from `baseline_opd_capacity / baseline_staff`; hospitals with shift-type heterogeneity (physicians vs. nursing vs. triage) will need separate role-specific shift tables in Gate 2.
3. **XGBoost & PostgreSQL Docker Compose Deferred to Gate 2:** Intentionally outside Phase 4A scope per the non-redesign directive.
4. **No Authentication on Decision Endpoints Yet:** `POST /api/v1/recommendations/{id}/decision` requires admin auth before non-local deployment.
