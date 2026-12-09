# CareFlow AI — Data Dictionary

> [!NOTE]
> All data produced in Phase 1 is **synthetic** (`is_simulated = True`). Environmental variables (`avg_temp_c`, `aqi`) are generated to exhibit realistic seasonal correlations with respiratory/viral demand; they represent **statistical correlations in a simulated environment**, not proven clinical causation.

---

## 1. Synthetic Ailment-Level Demand Dataset (`hospital_demand_synthetic.csv`)

**Grain:** One row per `(date, department, ailment_category)`.

| Column Name | Data Type | Unit / Format | Nullable | Description & Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `date` | `date` (string) | `YYYY-MM-DD` | No | Calendar date of observation. Monotonically ordered in exports. |
| `department` | `string` | Enum | No | Hospital department (`General Medicine`, `Pediatrics`, `Cardiology`, `Orthopedics`, `Pulmonology`, `Emergency & Trauma`). |
| `ailment_category` | `string` | Enum | No | Aggregated operational ailment group (e.g., `seasonal_viral`, `respiratory_infection`, `cardiovascular_followup`, `musculoskeletal_injury`, `gastrointestinal`, `routine_checkup`). Never individual diagnosis. |
| `patient_count` | `integer` | Patients / day | No | Simulated aggregate patient visits for `(date, department, ailment_category)`. Constraint: `>= 0`. |
| `opd_capacity` | `integer` | Slots / day | No | Daily OPD appointment slot capacity allocated to the **entire `department`** on `date`. Identical across ailment rows for the same `(date, department)`. Constraint: `> 0`. |
| `available_beds` | `integer` | Beds | No | Daily inpatient/observation bed capacity allocated to the **entire `department`** on `date`. Identical across ailment rows for the same `(date, department)`. Constraint: `>= 0`. |
| `staff_availability` | `integer` | Staff shifts | No | Available clinical & operational staff shifts for the **entire `department`** on `date`. Identical across ailment rows for the same `(date, department)`. Constraint: `> 0`. |
| `weekday` | `string` | Day name | No | Full weekday name (`Monday` through `Sunday`). |
| `day_of_week` | `integer` | `0`–`6` | No | ISO-aligned zero-indexed weekday (`0 = Monday`, `6 = Sunday`). |
| `is_weekend` | `boolean` | `true`/`false` | No | `true` when `day_of_week in {5, 6}` (Saturday/Sunday). |
| `is_holiday` | `boolean` | `true`/`false` | No | `true` for configured public/hospital holidays (reduces elective OPD capacity). |
| `month` | `integer` | `1`–`12` | No | Calendar month number. |
| `season` | `string` | Enum | No | Meteorological season (`winter`, `summer`, `monsoon`, `post_monsoon`). |
| `sin_annual` | `float` | `[-1.0, 1.0]` | No | $\sin(2\pi \cdot \text{day\_of\_year} / 365.25)$ cyclical seasonal encoding. |
| `cos_annual` | `float` | `[-1.0, 1.0]` | No | $\cos(2\pi \cdot \text{day\_of\_year} / 365.25)$ cyclical seasonal encoding. |
| `avg_temp_c` | `float` | °C | No | Simulated daily ambient temperature. |
| `aqi` | `float` | Index (`>= 0`) | No | Simulated daily Air Quality Index (correlated with respiratory surges). |
| `active_spike_event` | `string` | Label / `none` | No | Name of any injected configurable demand spike active on `(date, department, ailment_category)`, or `"none"`. |
| `is_simulated` | `boolean` | Always `true` | No | Mandatory provenance flag certifying the record is synthetic. |
| `data_source` | `string` | Identifier | No | Generator identifier & version (e.g., `"synthetic_generator_v1"`). |

---

## 2. Aggregated Department-Daily Dataset (Derived View)

**Grain:** One row per `(date, department)`. Used by forecasting models and capacity gap calculations.

| Column Name | Derivation | Description |
| :--- | :--- | :--- |
| `date` | Group key | Observation date. |
| `department` | Group key | Hospital department. |
| `patient_count` | `SUM(patient_count)` | Total daily simulated demand across all ailment categories in the department. |
| `opd_capacity` | `FIRST(opd_capacity)` (validated constant per dept-date) | Department daily OPD slots. |
| `available_beds` | `FIRST(available_beds)` (validated constant per dept-date) | Department daily available beds. |
| `staff_availability` | `FIRST(staff_availability)` (validated constant per dept-date) | Department daily staff shifts. |
| Calendar & Exogenous Columns | `FIRST(...)` | Shared date-level features (`weekday`, `day_of_week`, `is_weekend`, `is_holiday`, `month`, `season`, `sin_annual`, `cos_annual`, `avg_temp_c`, `aqi`, `is_simulated`, `data_source`). |

---

## 3. Forecast Output Contract

Every model prediction returned by `BaseForecaster.predict()` contains:

| Field | Type | Description |
| :--- | :--- | :--- |
| `date` | `date` | Target forecast date. |
| `department` | `string` | Target department. |
| `model_name` | `string` | Model identifier (e.g., `historical_average_weekday`, `moving_average_7d`, `sarimax`). |
| `horizon_step` | `integer` | Step ahead from forecast origin (`1, 2, ..., H`). |
| `predicted_demand` | `float` | Point forecast (`>= 0.0`). |
| `lower_80` / `upper_80` | `float` | 80% prediction interval bounds (`0.0 <= lower_80 <= predicted_demand <= upper_80`). |
| `lower_95` / `upper_95` | `float` | 95% prediction interval bounds (`0.0 <= lower_95 <= lower_80` and `upper_80 <= upper_95`). |
| `is_simulated` | `boolean` | Inherited provenance flag indicating whether source data was synthetic. |

---

## 4. Planned PostgreSQL Database Tables (Phase 2)

1. `departments` — Master list of hospital departments, default capacities, operational metadata.
2. `historical_demand_aggregates` — Daily `(date, department, ailment_category)` records with `is_simulated` flag.
3. `hospital_capacity` — Daily `(date, department)` OPD slots, beds, staff shifts, and override notes.
4. `forecasts` — Stored model forecast runs with horizon, intervals, model version, and run timestamp.
5. `alerts` — Early warning alerts with heuristic severity, shortage window, and false-alarm resolution status.
6. `recommendations` — Rule-generated operational suggestions, explanation payload, status (`PENDING`, `APPROVED`, `REJECTED`), and reviewer audit metadata.
7. `model_evaluation_records` — Chronological benchmark metrics (`MAE`, `RMSE`, `MAPE`, `coverage_80`, `coverage_95`) per model, department, and horizon.
