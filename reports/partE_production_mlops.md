# Part E — Production Architecture, MLOps Quality Gates & Drift Monitoring

All seven trained artifacts across Parts B, C, and D are unified inside a stateless FastAPI service (`src/api.py`) with Pydantic schema validation, sub-200 ms single-order inference, automated quality gates, and Population Stability Index (PSI) covariate/prediction drift monitoring.

## 1. Production REST API Endpoints (`src/api.py`)

| Method | Endpoint | Underlying Models | Purpose |
| :---: | :--- | :--- | :--- |
| `GET` | `/health` | All 7 `.joblib` models | Liveness probe, loaded model inventory, and UTC timestamp |
| `POST` | `/predict/order` | ETA Regressor + Calibrated Cancel Classifier + Isolation Forest + K-Means Segmenter | Unified real-time ETA (with 90% PI), cancellation risk & ops action, anomaly flag, and customer persona |
| `GET` | `/recommend/{user_id}` | Adjusted-Cosine Item-Based CF | Top-$N$ personalized restaurant recommendations with Bayesian cold-start fallback |
| `POST` | `/support/triage` | Word+Char TF-IDF Logistic Regression | Automated support ticket routing across 6 categories with class probabilities |
| `POST` | `/support/ask` | Help-Center Hybrid RAG + Guardrails | Citation-grounded (`[ZPOL-*]`) policy answers with prompt-injection & out-of-scope protection |

## 2. MLOps Quality Gates & Single-Order Latency Benchmark

- **Promotion Decision:** **`APPROVED_FOR_PRODUCTION`** (`models/model_registry.json`)
- **End-to-End `/predict/order` Latency (100 sequential calls):** Mean = `81.48` ms | **P50 = `77.56` ms** | **P95 = `90.55` ms** (SLO Target: `<= 200.00 ms`)

| Quality Gate | Observed Value | Required Threshold | Status |
| :--- | :---: | :---: | :---: |
| ETA Regressor Test RMSE <= 5.50 min | `4.9159 min` | `<= 5.5000 min` | **PASS** |
| Cancellation Classifier Test PR-AUC >= 0.25 | `0.3195` | `>= 0.2500` | **PASS** |
| Cancellation Calibrated Brier Score <= 0.08 | `0.0526` | `<= 0.0800` | **PASS** |
| Unified /predict/order P95 Latency <= 200.0 ms | `90.55 ms` | `<= 200.00 ms` | **PASS** |
| All 7 Model Artifacts Present & Serializable | `7 / 7 loaded` | `7 / 7` | **PASS** |

## 3. Covariate & Prediction Drift Monitoring (PSI & Two-Sample KS Test)

Using `data/train_imputed.csv` (`9,568` orders) as the reference baseline, we evaluate Population Stability Index ($\text{PSI} < 0.10$: Stable, $0.10 \le \text{PSI} < 0.25$: Moderate Drift, $\text{PSI} \ge 0.25$: Severe Drift / Retrain) across both a **Normal Production Window** (`data/test_imputed.csv`) and a **Simulated Monsoon & Surge Window**.

| Monitored Signal | Normal Window PSI | Normal Status | Surge Window PSI | Surge Status |
| :--- | :---: | :---: | :---: | :---: |
| Feature: `distance_km` | `0.0033` | GREEN (No Drift) | `0.3607` | **RED (Severe Drift - Retrain)** |
| Feature: `rider_load` | `0.0011` | GREEN (No Drift) | `4.6535` | **RED (Severe Drift - Retrain)** |
| Feature: `prep_time_min` | `0.0038` | GREEN (No Drift) | `0.4757` | **RED (Severe Drift - Retrain)** |
| Feature: `order_value_inr` | `0.0017` | GREEN (No Drift) | `0.0017` | **GREEN (No Drift)** |
| Prediction: `eta_minutes` | `0.0036` | GREEN (No Drift) | `2.8559` | **RED (Severe Drift - Retrain)** |
| Prediction: `cancellation_prob` | `0.0051` | GREEN (No Drift) | `2.5402` | **RED (Severe Drift - Retrain)** |

## 4. Retraining & Rollback Runbook

1. **Automated Trigger:** Scheduled daily drift job computes PSI over the trailing 24-hour order window; if any core feature or prediction PSI exceeds `0.25` for two consecutive windows, an automated retraining pipeline is triggered.
2. **Shadow Gate Verification:** Newly trained candidate models must pass all five checks in `models/model_registry.json` before replacing production `.joblib` artifacts.
3. **Instant Rollback:** Because all model artifacts and metadata are immutable versioned files in `models/`, reverting to the prior git commit / model tag restores service within `< 15` seconds.
