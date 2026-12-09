# CareFlow AI

**Predict. Prepare. Prevent Hospital Overload.**

CareFlow AI is an operational hospital demand forecasting and capacity intelligence platform built for the **MediQuest AI 2027** hackathon. It helps hospital administrators anticipate upcoming department-level patient demand, identify potential OPD/bed/staffing shortfalls early, and evaluate human-approved operational actions.

> [!IMPORTANT]
> **Operational Scope & Simulation Notice:** CareFlow AI is strictly an **operational planning** tool. It does **not** perform medical diagnosis, clinical triage, treatment recommendations, or individual patient disease prediction. All Phase 1 datasets are **synthetic (`is_simulated = true`)** and must never be presented as real clinical or hospital records.

---

## Key Capabilities (Roadmap & Current Status)

- **Phase 1 (Implemented):**
  - Monorepo architecture & technical specification
  - Configurable synthetic hospital demand generator (`is_simulated = true` on every record)
  - Chronological train/validation/test evaluation framework (zero data leakage)
  - Forecasting baselines (Historical Average, Moving Average) & SARIMAX with exogenous calendar/environmental signals and uncertainty intervals
  - Automated `pytest` suite verifying data integrity, leakage prevention, and model evaluation
- **Phase 2 (Planned):** XGBoost comparison, Capacity Gap Analyzer, Early Warning System, Transparent Rule-Based Recommendation Engine, FastAPI + PostgreSQL persistence
- **Phase 3 (Planned):** React + TypeScript + Tailwind CSS enterprise dashboard & interactive analytics/reporting

---

## Repository Structure

```text
mediQuest/ (CareFlow-AI root)
├── backend/
│   ├── app/
│   │   ├── api/               # FastAPI route handlers (Phase 2)
│   │   ├── database/          # SQLAlchemy & PostgreSQL/SQLite config (Phase 2)
│   │   ├── forecasting/       # Synthetic generator, baselines, SARIMAX, evaluation
│   │   ├── models/            # ORM models (Phase 2)
│   │   ├── recommendations/   # Rule-based operational engine (Phase 2)
│   │   ├── schemas/           # Pydantic schemas (Phase 2)
│   │   └── services/          # Capacity intelligence & business services (Phase 2)
│   ├── tests/                 # Automated pytest suite
│   └── requirements.txt       # Python dependencies
├── data/
│   └── synthetic/             # Generated synthetic CSVs & metadata (gitignored outputs)
├── docs/
│   ├── PROJECT_SPEC.md        # Functional & non-functional requirements
│   ├── SYSTEM_ARCHITECTURE.md # Component, ML, API, and DB architecture
│   ├── DATA_DICTIONARY.md     # Synthetic schema, units, and DB tables
│   └── DEVELOPMENT_ROADMAP.md # Phased delivery milestones
├── frontend/                  # React + TypeScript + Tailwind app (Phase 3)
├── scripts/                   # CLI utilities for data generation & model benchmarking
├── .gitignore
└── README.md
```

---

## Documentation

- [Project Specification](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/docs/PROJECT_SPEC.md)
- [System Architecture](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/docs/SYSTEM_ARCHITECTURE.md)
- [Data Dictionary](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/docs/DATA_DICTIONARY.md)
- [Development Roadmap](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/docs/DEVELOPMENT_ROADMAP.md)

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
