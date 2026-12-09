# CareFlow AI — System Architecture

## 1. Architectural Principles

1. **Separation of Forecasting, Capacity, and Web Layers:**
   ML pipelines (`backend/app/forecasting/`), capacity analytics (`backend/app/services/`), and recommendation rules (`backend/app/recommendations/`) are pure Python modules independent of FastAPI HTTP handlers (`backend/app/api/`). This enables offline batch benchmarking, CLI execution, and deterministic unit testing without spinning up a web server.
2. **Chronological Integrity (Zero Leakage):**
   All splitting, feature engineering, exogenous feature alignment, and rolling-origin evaluation enforce strict temporal ordering (`train_end < val_start <= val_end < test_start`).
3. **Database Portability for Local Development:**
   Production targets **PostgreSQL** via SQLAlchemy 2.0 ORM. Because local developer environments (including this Windows workstation) may not always have Docker or PostgreSQL installed, the database configuration layer will support a `DATABASE_URL` environment variable defaulting to PostgreSQL in Docker Compose and seamlessly supporting local SQLite (`sqlite:///./careflow_local.db`) for offline development and isolated testing.
4. **Human-in-the-Loop Operational Safety:**
   The Recommendation Engine outputs immutable advisory records requiring explicit administrator status transitions (`APPROVED` or `REJECTED`). No automated write-back to external hospital scheduling/HR/bed systems exists.

---

## 2. High-Level Component Diagram

```mermaid
flowchart TD
    subgraph DataLayer["Data & Simulation Layer"]
        SYN["Synthetic Demand Generator\n(Configurable Spikes & Seasonality)"]
        DB[("PostgreSQL / Local SQLite\n(Aggregates, Forecasts, Alerts, Audit)")]
    end

    subgraph IntelligenceLayer["Core Intelligence Layer (Pure Python)"]
        FC["Forecasting Engine\n(HistAvg, MovingAvg, SARIMAX, XGBoost)"]
        EVAL["Chronological Evaluator\n(MAE, RMSE, MAPE, PI Coverage)"]
        CAP["Capacity Gap Analyzer\n(OPD, Beds, Staff Utilization)"]
        EWS["Early Warning System\n(Heuristic Severity & False-Alarm Tracking)"]
        REC["Recommendation Engine\n(Transparent Rules + Constraints)"]
    end

    subgraph APILayer["Backend API (FastAPI + Pydantic)"]
        REST["REST Endpoints\n/dashboard, /demand, /forecasts,\n/capacity, /alerts, /recommendations, /models"]
    end

    subgraph PresentationLayer["Frontend (React + TypeScript + Tailwind)"]
        UI["Hospital Operations UI\n(Simulated Data Banner, Charts, Approval Queue)"]
    end

    SYN --> DB
    SYN --> FC
    DB --> FC
    FC --> EVAL
    FC --> CAP
    EVAL --> DB
    CAP --> EWS
    EWS --> REC
    CAP --> DB
    EWS --> DB
    REC --> DB
    DB --> REST
    CAP --> REST
    REC --> REST
    REST --> UI
```

---

## 3. Forecasting Pipeline Architecture (Phase 1)

```mermaid
flowchart LR
    RAW["Ailment-Level Demand CSV\n(date, dept, ailment, count, capacity, exog)"] --> AGG["Department Daily Aggregator\n(Sums patient_count, preserves dept capacity)"]
    AGG --> SPLIT["Chronological Split\n(Train / Validation / Test)"]
    SPLIT --> M1["HistoricalAverageForecaster\n(Overall & Weekday Stratified)"]
    SPLIT --> M2["MovingAverageForecaster\n(Trailing N-Day Window)"]
    SPLIT --> M3["SarimaxForecaster\n(Seasonal Weekly Period=7 + Exog)"]
    M1 & M2 & M3 --> PRED["Point Forecast + 80%/95% Uncertainty Intervals\n(Non-negative Clamped)"]
    PRED --> METRICS["Horizon Evaluator\n(MAE, RMSE, MAPE zero-safe, Coverage)"]
```

### Modeling Design Choices

1. **Granularity Strategy:**
   - The synthetic generator produces daily `(date, department, ailment_category)` rows so ailment-category demand breakdowns are natively supported.
   - Because hospital capacity (`opd_capacity`, `available_beds`, `staff_availability`) is allocated per `(date, department)` rather than per ailment, the aggregator computes department-level daily series by summing `patient_count` while taking the single daily department capacity values (validating consistency across ailment rows).
2. **Baseline Models (`baselines.py`):**
   - **HistoricalAverageForecaster:** Computes mean demand per day-of-week (`mode="weekday"`) or overall (`mode="global"`). Uncertainty intervals are estimated from in-sample residual standard deviation (`± z * sigma * sqrt(1 + 1/n)`), floored at 0.
   - **MovingAverageForecaster:** Computes the trailing `window`-day mean (`window=7` or `14` default). For multi-step horizons, supports either constant trailing window projection or recursive step-by-step window updates, paired with residual-derived uncertainty intervals that widen modestly with horizon step `h` (`sigma * sqrt(h)`).
3. **SARIMAX (`sarimax_model.py`):**
   - Uses `statsmodels.tsa.statespace.sarimax.SARIMAX` with default weekly seasonal structure `order=(1, 1, 1)` and `seasonal_order=(1, 0, 1, 7)` (configurable, with graceful fallback to simpler orders if convergence/stationarity issues arise on short or flat series).
   - **Exogenous Features:** Uses strictly known-in-advance calendar signals (`is_weekend`, `is_holiday`, `sin_annual`, `cos_annual`) and simulated environmental signals (`avg_temp_c`, `aqi`). During evaluation, caller can restrict exogenous variables to deterministic calendar features only or provide simulated weather forecasts, preventing future target leakage.
   - Native `get_forecast(steps, exog=...).conf_int(alpha=...)` produces analytical forecast intervals whose variance naturally grows across the forecast horizon.
4. **XGBoost (Planned Phase 2):**
   - Will consume strictly lagged demand (`lag_1`, `lag_7`, `lag_14`, rolling trailing means), calendar features, and lagged/forecasted exogenous features using recursive or direct multi-horizon strategy.

---

## 4. Capacity Intelligence & Early Warning Separation (Phase 2)

- **Inputs:** Predicted demand (`point_forecast`, `upper_95`) + current/planned operational capacity (`opd_capacity`, `available_beds`, `staff_availability`).
- **Calculations:**
  - `capacity_gap = available_capacity - expected_demand` (negative indicates shortfall)
  - `utilization_pct = (expected_demand / available_capacity) * 100` (guarded against zero capacity)
  - `warning_severity`: Heuristic tiering (`NORMAL` < 80%, `WATCH` 80–94.9%, `WARNING` 95–109.9%, `CRITICAL` >= 110% utilization or negative bed/OPD gap).
- **Important Epistemic Boundary:** Heuristic severity scores and utilization thresholds are deterministic operational indicators—never represented as calibrated statistical probabilities.

---

## 5. Backend & Database Architecture (Phase 2)

- **FastAPI Modules:**
  - `/api/v1/dashboard` — Executive KPIs & simulated-data metadata banner
  - `/api/v1/demand` — Historical demand & seasonal/weekday breakdowns
  - `/api/v1/forecasts` — Department & ailment forecasts with uncertainty bounds
  - `/api/v1/capacity` — Capacity gap & utilization analysis
  - `/api/v1/alerts` — Early warning alerts & false-alarm tracking
  - `/api/v1/recommendations` — Rule explanations & approve/reject workflow
  - `/api/v1/models` — Chronological evaluation leaderboards & horizon metrics
- **Database Schema (PostgreSQL / SQLAlchemy):**
  `departments`, `historical_demand_aggregates`, `hospital_capacity`, `forecasts`, `alerts`, `recommendations`, `model_evaluation_records`.
