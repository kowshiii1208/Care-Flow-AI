# CareFlow AI — Development Roadmap

## Phase 1: Foundation, Synthetic Data & Core Forecasting (Completed)
- [x] Inspect workspace and toolchain (`Python 3.13.7`, `Node 24.15.0`)
- [x] Establish monorepo structure (`backend/`, `frontend/`, `data/synthetic/`, `docs/`, `scripts/`)
- [x] Author `PROJECT_SPEC.md`, `SYSTEM_ARCHITECTURE.md`, `DATA_DICTIONARY.md`, `DEVELOPMENT_ROADMAP.md`, `README.md`
- [x] Implement configurable synthetic hospital demand generator (`is_simulated = true`, weekly/seasonal patterns, configurable spikes)
- [x] Implement chronological train/val/test splitter (leakage-free) and evaluation metrics (`MAE`, `RMSE`, `MAPE`, interval coverage)
- [x] Implement baseline models (`HistoricalAverageForecaster`, `MovingAverageForecaster`) and `SARIMAX` forecaster with uncertainty intervals
- [x] Build CLI scripts for data generation and multi-model benchmarking
- [x] Write and run automated `pytest` tests verifying data integrity, zero leakage, and forecast outputs

---

## Phase 2: Capacity Intelligence, Recommendations & FastAPI Backend (In Progress)
- [ ] Add `XGBoost` forecaster with strictly lagged & calendar/exogenous features; benchmark fairly against Phase 1 baselines & SARIMAX
- [x] Implement `CapacityAnalyzer` (OPD, beds, staff gaps and utilization percentages)
- [x] Implement `EarlyWarningSystem` (heuristic severity classification, shortage periods, false-alarm tracking)
- [x] Implement transparent rule-based `RecommendationEngine` with administrator approval state machine (`PENDING` / `APPROVED` / `REJECTED`)
- [x] Implement SQLAlchemy models, additive schema initialization, and SQLite local fallback (`DATABASE_URL` ready for PostgreSQL)
- [ ] Add `docker-compose.yml` for PostgreSQL and complete remaining ORM persistence tables (`forecasts`, `model_evaluation_records`)
- [x] Implement FastAPI REST API endpoints with Pydantic validation and OpenAPI documentation
- [x] Add backend API, database, capacity, and recommendation unit/integration tests

---

## Phase 3: Enterprise React + TypeScript + Tailwind Frontend (Completed)
- [x] Scaffold Vite + React + TypeScript + Tailwind CSS application inside `frontend/`
- [x] Persistent simulated-data provenance banner and clinical boundary disclaimer
- [x] Build Core Modules UI:
  - Executive Dashboard
  - Predictive Demand Intelligence (historical vs. forecast + uncertainty bands)
  - Seasonal Intelligence (weekday/weekend, monthly, environmental correlation disclaimers)
  - Capacity Gap Analyzer (interactive capacity parameter simulation)
  - Early Warning System & False Alarm Tracker
  - Recommendation Approval Queue (human-in-the-loop approve/reject)
  - Analytics & Exportable Reports (CSV/JSON)
- [x] Build and integrate production bundle (`tsc && vite build` served via FastAPI)

---

## Phase 4 & 4A: Technical Audit, Data Consistency & Decision Intelligence (Completed)
- [x] Full technical audit & stress testing ([PHASE4_TECHNICAL_AUDIT.md](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/docs/PHASE4_TECHNICAL_AUDIT.md))
- [x] Phase 4A global date consistency (`2025-12-09 -> 2026-12-08` historical, `2026-12-09 -> 2026-12-22` forecast) & stale DB record pruning
- [x] Transparent recommendation math (expected gap, 95% upper-bound gap, bounded safety buffer, workforce headroom cap)
- [x] Staff-availability & missing-resource-info constraints + unified canonical warning builder
- [x] Phase 4A validation tests & report ([PHASE4A_VALIDATION.md](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/docs/PHASE4A_VALIDATION.md))

---

## Gate 2 / Next Phase: XGBoost, PostgreSQL & Production Hardening
- [ ] Implement leakage-free `XGBoostForecaster` and Sat/Sun separation in `SarimaxForecaster`
- [ ] Add PostgreSQL Docker Compose setup & admin auth for recommendation approvals
- [ ] Final hackathon demonstration script & scenario walkthrough
