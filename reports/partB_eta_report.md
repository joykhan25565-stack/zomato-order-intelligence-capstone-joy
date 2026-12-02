# Part B (Stage 1) — Delivery Time (ETA) Regression Report

All preprocessing (`StandardScaler` + `OneHotEncoder`), feature engineering, and hyperparameter tuning were fitted strictly inside 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) on `data/train_imputed.csv` (`9,568` rows) and evaluated once on `data/test_imputed.csv` (`2,392` rows). Post-outcome columns (`cancelled`, `refund_issued`) were excluded to prevent target leakage.

## 1. Model Comparison (5-Fold CV & Held-Out Test Set)

| Model | CV RMSE (Mean ± SD) | CV MAE | Test RMSE | Test MAE | Test $R^2$ | Test MAPE | Within ±5 min |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Mean Baseline | 14.5551 ± 0.2913 | 11.4468 | 14.7496 | 11.3617 | -0.0001 | 22.88% | 27.97% |
| Linear Regression | 4.7936 ± 0.1460 | 3.5618 | 4.9159 | 3.5326 | 0.8889 | 6.83% | 76.80% |
| Ridge Regression (Default) | 4.7936 ± 0.1460 | 3.5618 | 4.9159 | 3.5326 | 0.8889 | 6.83% | 76.80% |
| Random Forest Regressor | 5.2690 ± 0.1173 | 3.9468 | 5.3475 | 3.8944 | 0.8685 | 7.51% | 72.28% |
| HistGradientBoosting (Default) | 5.0055 ± 0.1536 | 3.7456 | 5.0806 | 3.6725 | 0.8813 | 7.10% | 74.79% |
| Ridge Regression (Tuned) | 4.7936 ± 0.1460 | 3.5618 | 4.9159 | 3.5326 | 0.8889 | 6.83% | 76.80% |
| HistGradientBoosting (Tuned) | 4.9856 ± 0.1642 | 3.7199 | 5.0824 | 3.6570 | 0.8813 | 7.10% | 75.13% |

## 2. Hyperparameter Tuning & Model Selection Rationale

- **Selected Champion Model:** **`Ridge Regression (Default)`** (`{}`)
- **Ridge GridSearchCV Best Params:** `{'model__alpha': 1.0}`
- **HistGradientBoosting RandomizedSearchCV Best Params:** `{'model__min_samples_leaf': 60, 'model__max_leaf_nodes': 15, 'model__max_iter': 250, 'model__learning_rate': 0.03, 'model__l2_regularization': 5.0}`
- **Why Regularized Linear Regression Wins Here:** Delivery duration is governed primarily by additive physical components (travel distance, kitchen preparation time, rider load, and weather/peak-hour offsets). Regularized linear regression captures these continuous linear relationships directly without the step-function discretization error of tree splits, outperforming gradient boosting by ~0.19 min on 5-fold CV RMSE.

## 3. Top 10 Drivers of ETA (Test-Set Permutation Importance)

| Rank | Feature | Mean RMSE Increase when Shuffled (min) | Std Dev |
| :---: | :--- | :---: | :---: |
| 1 | `distance_km` | +12.0863 | ±0.2739 |
| 2 | `is_bad_weather` | +1.9153 | ±0.0437 |
| 3 | `prep_time_min` | +1.4916 | ±0.0485 |
| 4 | `is_peak_hour` | +1.1442 | ±0.0459 |
| 5 | `rider_load` | +1.0908 | ±0.0469 |
| 6 | `avg_prep_min` | +1.0517 | ±0.0439 |
| 7 | `weather` | +0.6631 | ±0.0309 |
| 8 | `prep_diff` | +0.4169 | ±0.0264 |
| 9 | `prep_ratio` | +0.0204 | ±0.0072 |
| 10 | `value_per_item` | +0.0076 | ±0.0023 |

## 4. Residual & Error Slice Diagnostics (Held-Out Test Set)

- **Residual Mean:** `-0.0554` min | **Residual SD:** `4.9166` min | **Skewness:** `1.5778`
- **Residual Percentiles (5th / 50th / 95th):** `[-7.34, -0.12, 7.06]` minutes
- **Heteroscedasticity Check (`distance_km` vs `|residual|`):** Pearson $r = 0.1451$ ($p = 9.9463e-13$) — prediction error dispersion grows proportionally with trip distance, supporting distance-scaled uncertainty bands in production.

### 4a. Error Breakdown by Weather Condition

| Weather | Orders | Actual Mean ETA (min) | Predicted Mean ETA (min) | MAE (min) | RMSE (min) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clear` | 1716 | 51.70 | 51.69 | 3.5027 | 4.9428 |
| `heavy_rain` | 184 | 65.55 | 66.14 | 3.6554 | 4.6155 |
| `rain` | 492 | 56.66 | 56.73 | 3.5907 | 4.9307 |

### 4b. Error Breakdown by Dinner Peak Hour (`19:00–21:59`)

| Peak Hour Flag | Orders | Actual Mean ETA (min) | Predicted Mean ETA (min) | MAE (min) | RMSE (min) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Off-Peak (`0`) | 1448 | 51.69 | 51.79 | 3.4878 | 4.8181 |
| Peak (`1`) | 944 | 57.00 | 56.99 | 3.6012 | 5.0623 |

## 5. Saved Artifacts

- Fitted Pipeline: `models/eta_regressor.joblib`

- Model Metadata & Residual Spread: `models/eta_metadata.json`
