# CareFlow AI

**Predict. Prepare. Prevent Hospital Overload.**

CareFlow AI is an operational hospital demand forecasting and capacity intelligence platform built for the **MediQuest AI 2027** hackathon. It helps hospital administrators anticipate upcoming department-level patient demand, identify potential OPD/bed/staffing shortfalls early, and evaluate human-approved operational actions.

> [!IMPORTANT]
> **Operational Scope & Simulation Notice:** CareFlow AI is strictly an **operational planning** tool. It does **not** perform medical diagnosis, clinical triage, treatment recommendations, or individual patient disease prediction. All current datasets are **synthetic (`is_simulated = true`)** and must never be presented as real clinical or hospital records.

---

## Live Deployment

- **Live Web App (Railway):** https://careflow-ai-production-04d8d7de.up.railway.app
- **Interactive API Docs (OpenAPI / Swagger):** https://careflow-ai-production-04d8d7de.up.railway.app/docs
- **Health Check:** https://careflow-ai-production-04d8d7de.up.railway.app/api/v1/health

---

## Key Capabilities (Current Status)

- **Phase 1 — Data & Forecasting (Implemented):**
  - Configurable synthetic hospital demand generator (`is_simulated = true` on every record)
  - Chronological `train/validation/test` evaluation framework (zero data leakage)
  - Forecasting baselines (`HistoricalAverageForecaster`, `MovingAverageForecaster`) & `SarimaxForecaster` with uncertainty intervals
- **Phase 2 & 3 — Capacity Intelligence, Backend & UI (Implemented):**
  - Workforce-constrained `CapacityAnalyzer`, canonical `EarlyWarningSystem` (heuristic severity + false-alarm tracking), and transparent rule-based `RecommendationEngine`
  - FastAPI REST API (`/api/v1/*`) + SQLAlchemy persistence (SQLite local fallback, `DATABASE_URL` ready for PostgreSQL)
  - React + TypeScript + Tailwind CSS dashboard (`Executive Dashboard`, `Demand Forecasting`, `Seasonal Intelligence`, `Capacity & Warnings`, `Recommendations`, `Benchmarks & Reports`)
- **Phase 4 & 4A — Technical Audit & Decision Intelligence (Implemented):**
  - Global date consistency, transparent expected/upper-95 gap & safety-buffer math, and workforce headroom constraints
- **Gate 2 (Planned):** Leakage-free `XGBoost` forecaster benchmark, managed PostgreSQL + Docker Compose setup, and admin authentication

---

## Repository Structure

```text
Care-Flow-AI/
├── backend/
│   ├── app/
│   │   ├── api/               # FastAPI route handlers
│   │   ├── database/          # SQLAlchemy & PostgreSQL/SQLite config
│   │   ├── forecasting/       # Synthetic generator, baselines, SARIMAX, evaluation
│   │   ├── models/            # ORM models
│   │   ├── recommendations/   # Transparent rule-based operational engine
│   │   ├── schemas/           # Pydantic schemas
│   │   └── services/          # Capacity analyzer, warnings & data caching
│   ├── tests/                 # Automated pytest suite (25 tests)
│   └── requirements.txt       # Python dependencies
├── data/
│   └── synthetic/             # Generated synthetic CSVs & metadata (gitignored outputs)
├── docs/
│   ├── PROJECT_SPEC.md        # Functional & non-functional requirements
│   ├── SYSTEM_ARCHITECTURE.md # Component, ML, API, and DB architecture
│   ├── DATA_DICTIONARY.md     # Synthetic schema, units, and DB tables
│   ├── DEVELOPMENT_ROADMAP.md # Phased delivery milestones
│   ├── PHASE4_TECHNICAL_AUDIT.md
│   └── PHASE4A_VALIDATION.md
├── frontend/                  # React + TypeScript + Tailwind app
├── scripts/                   # CLI utilities for data generation & model benchmarking
├── Dockerfile                 # Multi-stage production container (Vite + FastAPI)
├── railway.toml               # Railway deployment config
├── render.yaml                # Render Blueprint config
├── .gitignore
└── README.md
```

---

## Documentation

- [Project Specification](docs/PROJECT_SPEC.md)
- [System Architecture](docs/SYSTEM_ARCHITECTURE.md)
- [Data Dictionary](docs/DATA_DICTIONARY.md)
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md)
- [Phase 4 Technical Audit](docs/PHASE4_TECHNICAL_AUDIT.md)
- [Phase 4A Validation Report](docs/PHASE4A_VALIDATION.md)

---

## Quick Start (Phase 1: Data & Forecasting)

### 1. Python Environment

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Generate Synthetic Hospital Demand Data

```powershell
.\backend\.venv\Scripts\python.exe scripts\generate_synthetic_data.py --days 365 --seed 42
```

### 3. Run Multi-Model Forecasting Evaluation

```powershell
.\backend\.venv\Scripts\python.exe scripts\run_forecast_eval.py --input data\synthetic\hospital_demand_synthetic.csv
```

### 4. Run Automated Tests

```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```
