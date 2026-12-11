# CareFlow AI — XGBoost Forecasting Implementation

**Document Scope:** Technical specification, methodology, benchmark comparison, and transparent validation-based model selection for `XGBoostForecaster` (`xgboost==3.4.1`).  
**Dataset Provenance:** All benchmarks were executed strictly on the 365-day synthetic hospital demand dataset (`2025-12-09` to `2026-12-08`, 6,935 ailment rows across 6 departments, `is_simulated = true`).

---

## 1. Algorithm & Multi-Horizon Strategy

`XGBoostForecaster` ([xgboost_model.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/xgboost_model.py)) wraps `xgboost.XGBRegressor(objective="reg:squarederror", random_state=42)` behind the unified `BaseForecaster` contract ([base.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/base.py)).

- **Forecasting Strategy (`recursive`):**
  - A single 1-step-ahead gradient-boosted tree regressor is trained on strictly causal historical features to predict $y_t$.
  - At inference time (`h = 1, 2, ..., H`), step $h$ reads the rolling history buffer (`lag_1..lag_28`, `rolling_mean_*`, `rolling_std_*`), emits $\hat{y}_{t+h} = \max(0, f(x_{t+h}))$, and appends $\hat{y}_{t+h}$ to the buffer before constructing lag features for step $h + 1$.
  - Future ground-truth targets are never accessed; passing `future_df` containing dates $\le$ last training date raises `ValueError`.
- **Why Recursive vs. Direct:**
  - With ~200–255 effective training days per department after a 28-day lag warm-up, training 14 separate direct horizon models fragments limited data and increases variance. One recursive regressor maximizes shared sample efficiency across all daily transitions while keeping training fast enough for interactive benchmarking.

---

## 2. Causal Feature Engineering ([features.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/backend/app/forecasting/features.py))

All 20 features in `FEATURE_COLUMNS` are strictly causal (available prior to or deterministically on target date $t$):

| Feature Group | Columns | Leakage Prevention |
| :--- | :--- | :--- |
| **Autoregressive Lags** | `lag_1`, `lag_2`, `lag_7`, `lag_14`, `lag_28` | Strictly shifted `y.shift(k)` ($k \ge 1$). |
| **Rolling Statistics** | `rolling_mean_7`, `rolling_mean_14`, `rolling_std_7`, `rolling_std_14` | Computed strictly on `y.shift(1)` so $y_t$ is excluded. |
| **Calendar Signals** | `day_of_week` (`0..6`), `day_of_year`, `month`, `week_of_year`, `is_weekend`, `is_holiday` | Deterministic from target date (`day_of_week` separates Sat vs. Sun). |
| **Seasonal Encoding** | `sin_annual`, `cos_annual` | Trigonometric annual phase $\sin/\cos(2\pi \cdot \text{day\_of\_year}/365.25)$. |
| **Department Encoding** | `department_code` | Deterministic integer mapping across configured departments. |
| **Lagged Environment** | `avg_temp_c_lag_1`, `aqi_lag_1` | Lagged `t - 1` during training; during recursive prediction only step 1 uses origin `t - 1` reading, and steps $\ge 2$ use `NaN` so unobservable future weather is never leaked. |

**Missing & Short-Series Handling:**
- Missing `patient_count` values in training history are forward/back-filled on an auxiliary continuity series solely to keep rolling windows unbroken, while rows with missing ground-truth targets are excluded from the regression target `y`.
- Series with `< 35` rows or `< 25` non-null targets bypass lag-28 trimming and grid search (`fallback_used = True`), falling back to minimal-lag XGBoost or historical mean when `< 8` training rows remain.

---

## 3. Training, Hyperparameter Tuning & Uncertainty Intervals

1. **Zero Test-Leakage Tuning:**
   Inside `XGBoostForecaster.fit(train_df)`, when `len(train_df) >= 35`, `train_df` is chronologically split into `inner_train` (first 80%) and `inner_val` (last 20%).
   Each candidate configuration is evaluated on `inner_val` across up to 4 rolling origins using recursive multi-step MAE (up to 14 days). The outer held-out `test` split is **never** touched during hyperparameter selection.
2. **Regularized Candidate Grid (`random_state = 42`):**
   - `(max_depth=3, lr=0.05, n_estimators=120, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, min_child_weight=3)`
   - `(max_depth=3, lr=0.08, n_estimators=180, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, min_child_weight=3)`
   - `(max_depth=4, lr=0.05, n_estimators=150, subsample=0.85, colsample_bytree=0.85, reg_lambda=3.0, min_child_weight=4)`
   - `(max_depth=2, lr=0.08, n_estimators=140, subsample=0.90, colsample_bytree=0.90, reg_lambda=2.0, min_child_weight=3)`
   After selecting `best_params_` on `inner_val`, the final regressor is refitted on 100% of `train_df`.
3. **Out-of-Sample Residual-Calibrated Prediction Intervals:**
   Point predictions from `XGBRegressor` are never presented as confidence intervals. Instead, recursive validation errors $e_{o,h} = y_{o+h} - \hat{y}_{o+h}$ are collected on `inner_val` for each horizon step $h = 1..14$. Step-wise standard deviations $\sigma_h = 0.5 \cdot \text{std}(e_{\cdot,h}) + 0.5 \cdot \sigma_{\text{pooled}}$ yield calibrated 80% ($\pm 1.2816\,\sigma_h$) and 95% ($\pm 1.9600\,\sigma_h$) intervals, clamped at $\ge 0$.

---

## 4. Chronological Benchmark Results

Evaluated identically across all 6 departments (`70%` train / `15%` val / `15%` test, `5` rolling origins per split) via [run_forecast_eval.py](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/scripts/run_forecast_eval.py):

### A. Validation Split (Model Selection — Mean Across 6 Departments & Horizons 1d/7d/14d)

| Rank | Model | Mean Val MAE | Mean Val RMSE | Mean Val MAPE (%) | 80% Cov | 95% Cov |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1 (Selected)** | `sarimax_weekly_exog` | **11.562** | **14.275** | 15.851 | 0.797 | 0.942 |
| 2 | `historical_average_weekday` | 11.933 | 15.336 | **15.641** | 0.810 | 0.928 |
| 3 | `xgboost_recursive` | 12.405 | 15.463 | 17.325 | 0.733 | 0.937 |
| 4 | `moving_average_7d` | 15.490 | 19.522 | 21.824 | 0.955 | 0.987 |
| 5 | `historical_average_global` | 16.673 | 20.324 | 22.449 | 0.822 | 0.945 |

### B. Held-Out Test Split (Mean Across 6 Departments by Horizon)

| Horizon | Model | Mean MAE | Mean RMSE | Mean MAPE (%) | 80% Cov | 95% Cov |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1d** | `xgboost_recursive` | **13.899** | 17.371 | 21.266 | 0.733 | 0.900 |
| **1d** | `historical_average_weekday` | 14.126 | 17.301 | **20.084** | 0.733 | 0.900 |
| **1d** | `sarimax_weekly_exog` | 14.289 | **17.293** | 21.237 | **0.800** | 0.900 |
| **1d** | `historical_average_global` | 19.666 | 23.889 | 33.070 | 0.667 | 0.967 |
| **1d** | `moving_average_7d` | 22.381 | 26.024 | 37.199 | 0.633 | 0.900 |
| **7d** | `sarimax_weekly_exog` | **12.541** | **15.642** | 17.942 | **0.800** | 0.933 |
| **7d** | `xgboost_recursive` | 12.632 | 16.087 | 18.205 | 0.762 | 0.919 |
| **7d** | `historical_average_weekday` | 12.644 | 16.280 | **16.826** | 0.781 | 0.914 |
| **7d** | `moving_average_7d` | 16.914 | 21.776 | 26.667 | 0.933 | 0.986 |
| **7d** | `historical_average_global` | 16.984 | 21.771 | 25.754 | 0.748 | 0.952 |
| **14d** | `xgboost_recursive` | **12.382** | 15.905 | 17.483 | 0.769 | 0.931 |
| **14d** | `sarimax_weekly_exog` | 12.486 | **15.760** | 17.533 | **0.817** | 0.936 |
| **14d** | `historical_average_weekday` | 12.523 | 16.178 | **16.401** | 0.798 | 0.921 |
| **14d** | `historical_average_global` | 17.069 | 21.591 | 24.535 | 0.752 | 0.957 |
| **14d** | `moving_average_7d` | 17.107 | 21.757 | 25.843 | 0.967 | 0.993 |

---

## 5. Comparison with SARIMAX & Selected Model Justification

- **Validation-Selected Overall Model:** **`sarimax_weekly_exog`** (Mean Val MAE `11.562` vs. `12.405` for `xgboost_recursive`).
- **Per-Department Validation Winners** ([model_selection_summary.json](file:///c:/Users/kowsh/OneDrive/Desktop/mediQuest/data/synthetic/model_selection_summary.json)):
  - `Pulmonology`: **`xgboost_recursive`** (`9.355` mean Val MAE vs. `9.681` SARIMAX — strongest on 1d horizon `6.668` vs. `10.071`).
  - `Pediatrics`: **`sarimax_weekly_exog`** (`11.620` vs. `12.118` XGBoost).
  - `Cardiology`, `Emergency & Trauma`, `General Medicine`, `Orthopedics`: `historical_average_weekday` led overall validation MAE (with SARIMAX winning 7d/14d in General Medicine and 1d in Orthopedics).
- **Why SARIMAX Remains the Default Overall Selection:**
  1. On ~255–305 daily observations per department (~200 usable rows after lag-28 trimming), parametric linear state-space models (`SARIMAX`) generalize with lower variance across validation origins than gradient-boosted trees.
  2. SARIMAX achieved tighter 80% interval calibration (`0.797` val, `0.800–0.817` test) vs. XGBoost (`0.733` val, `0.733–0.769` test, slightly under-covering at 80% due to small internal validation origin counts).
  3. On the held-out test set, XGBoost was competitive and slightly edged out SARIMAX on 1d (`13.899` vs. `14.289`) and 14d (`12.382` vs. `12.486`) mean MAE while trailing on 7d MAE (`12.632` vs. `12.541`) and RMSE across all horizons. Per CareFlow AI's evidence-based selection policy, **SARIMAX remains the default overall operational model** while XGBoost is exposed in the API, benchmarks, and UI selector for department-level comparison (notably Pulmonology).

---

## 6. Known Limitations

1. **Sample Size per Department:** Training separate per-department models on 1 year of daily data (~200–300 effective rows) restricts tree-based non-linear interaction capacity; a pooled cross-department global XGBoost model with 2+ years of real telemetry may yield stronger gains.
2. **Tree Extrapolation Ceiling:** Decision trees cannot extrapolate monotonically beyond maximum observed training values—an unmodeled multi-year upward trend or unprecedented surge will be capped near historical leaves.
3. **Interval Calibration Sample Size:** `inner_val` (20% of `train_df`) yields a modest number of rolling origins for empirical residual std estimation, causing slight 80% under-coverage (`~0.73–0.77`) compared to nominal `0.80`.
4. **Simulated Data Only:** All findings reflect synthetic patterns (`is_simulated = true`) and must be re-evaluated on real hospital EHR telemetry before production clinical operations use.
