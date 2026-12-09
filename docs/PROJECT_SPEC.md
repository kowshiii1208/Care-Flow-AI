# CareFlow AI — Project Specification

## 1. Product Vision & Objectives

- **Product Name:** CareFlow AI
- **Tagline:** *Predict. Prepare. Prevent Hospital Overload.*
- **Target Users:** Hospital Operations Directors, Chief Nursing/Staffing Officers, Bed Management Coordinators, Department Heads.
- **Core Questions Answered:**
  1. **Where** is patient demand expected to increase (department and aggregated ailment-category level)?
  2. **When** could available capacity (OPD slots, beds, staffing) become insufficient?
  3. **What** operationally feasible actions should administrators consider?

---

## 2. Strict Scope & Safety Boundaries

CareFlow AI is designed strictly for **aggregate hospital operations planning**:

| Allowed | Strictly Prohibited |
| :--- | :--- |
| Department-level & aggregate ailment volume forecasting | Individual patient disease prediction |
| OPD slot, bed, and staff utilization analysis | Medical diagnosis or clinical decision support |
| Early warning alerts for predicted capacity shortfalls | Clinical triage or patient prioritization |
| Transparent, rule-based operational suggestions | Automated treatment or prescription recommendations |
| Human-in-the-loop administrator approval workflows | Autonomous alteration of hospital schedules, staffing, or beds |

Every synthetic record, API payload derived from simulated data, and UI view must carry an explicit `is_simulated` indicator so simulated metrics are never mistaken for live hospital telemetry.

---

## 3. Core Functional Modules

### A. Executive Dashboard
- Hospital-wide daily/weekly operational summary
- Current vs. forecasted aggregate patient demand
- Department-level statistics and capacity utilization percentages
- Active capacity warnings and pending operational recommendations

### B. Predictive Demand Intelligence
- Daily (1–14 day) and weekly aggregated demand forecasting
- Department-wise forecasts and aggregated ailment-category demand breakdown
- Historical actuals vs. predicted demand comparisons
- Forecast uncertainty intervals (e.g., 80% and 95% prediction intervals)
- Clear communication of model limitations and uncertainty bounds

### C. Seasonal Intelligence
- Weekday vs. weekend volume distributions
- Monthly and seasonal demand profiles
- Historical trend decomposition
- Environmental/weather signal correlations (e.g., temperature, AQI) with explicit annotation distinguishing statistical correlation from causal proof

### D. Capacity Gap Analyzer
- Configurable operational capacities: `opd_capacity`, `available_beds`, `staff_availability`
- Predicted demand vs. capacity comparison
- Resource gap calculation (`available_capacity - predicted_demand`) and utilization percentage (`predicted_demand / available_capacity * 100`)

### E. Early Warning System
- Triggers alerts when predicted demand (or upper uncertainty bound) approaches or exceeds configurable capacity thresholds
- Severity classification (`NORMAL`, `WATCH`, `WARNING`, `CRITICAL`) based on transparent heuristic utilization/gap thresholds (explicitly not presented as calibrated probabilities)
- Expected shortage window display and advance warning lead time
- False alarm tracking against realized demand

### F. Recommendation Engine
- Transparent, deterministic rule engine evaluating capacity gaps and resource constraints
- Plain-language explanation for every recommendation (triggering rule, threshold, expected impact)
- Mandatory administrator approval workflow (`PENDING` -> `APPROVED` / `REJECTED`) with audit trail
- Never mutates hospital staffing, bed allocations, or schedules automatically

### G. Analytics & Reports
- Historical demand trends and department comparisons
- Multi-model forecast accuracy benchmarks (MAE, RMSE, MAPE across horizons)
- Warning and false-alarm history
- Recommendation approval/rejection history
- Exportable CSV/JSON operational reports

---

## 4. AI/ML Engineering Requirements

1. **Candidate Models Evaluated Empirically:**
   - Historical Average baseline (overall & day-of-week stratified)
   - Moving Average baseline (configurable trailing window)
   - SARIMAX (seasonal ARIMA with exogenous calendar/environmental signals)
   - XGBoost (gradient-boosted lag/calendar/exogenous regressor — Phase 2)
2. **Evaluation Protocol:**
   - Strict chronological `train / validation / test` splits (no random shuffling, no future target or future exogenous leakage)
   - Multi-horizon error evaluation (e.g., 1-day, 7-day, 14-day horizons)
   - Metrics: **MAE**, **RMSE**, **MAPE** (computed only where actuals > 0; skipped/flagged when zero denominators occur), plus **Prediction Interval Coverage**.
3. **Honesty & Explainability:**
   - Model superiority is determined strictly by measured out-of-sample metrics on validation/test splits.
   - Forecast limitations (synthetic assumptions, unmodeled shocks, widening multi-step uncertainty) are surfaced directly in reports and API responses.

---

## 5. Non-Functional Requirements

- **Modularity:** Forecasting, capacity analysis, recommendation rules, persistence, and API routing remain cleanly separated.
- **Validation:** Strict Pydantic validation on all schemas and API payloads.
- **Security & Privacy:** Aggregate operational counts only (no PII/PHI); no committed secrets or credentials.
- **Testability:** Automated `pytest` coverage for synthetic data integrity, leakage prevention, model fitting/prediction, metrics, and (in Phase 2) API/capacity/recommendation logic.
