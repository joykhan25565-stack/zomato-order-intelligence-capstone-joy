# Part E — Serving, MLOps, Monitoring and Responsible AI

## 1. Production FastAPI Service & Training-Serving Parity
- Implemented in `app/main.py` (`GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`).
- Both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib` embed `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as step 0, ensuring exact `1e-9` parity verified by `tests/api_checks.py`.

## 2. Release Gates (`mlops/pipeline_gates.py`)
- Enforces Data-Quality, Model (`RMSE <= 0.70 * baseline`, `PR-AUC >= 2 * positive_rate`, no NaNs), and Output gates with non-zero exit code (`1`) on failure. The 5% minority-share threshold is configurable so rare-event pipelines are not falsely halted.

## 3. Structured Telemetry (`mlops/monitoring.py`)
- Logs `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` to `logs/predictions.jsonl` with zero raw payloads or PII.
- 200-request benchmark: **P50 = 24.5931 ms**, **P95 = 33.9107 ms**, **P99 = 47.2737 ms** (P99 captures worst-case tail delays masked by the mean).

## 4. Drift Detection (`mlops/drift.py`)

### Table 4A: Unshifted Comparison (`data/train.csv` vs `data/test.csv`)
| Feature | Model Feature | Bins Used | KS Statistic | KS p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- | --- |
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.003 | no drift |
| rider_load | not a model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0 | no drift |
| weather (4 categories) | yes | 4 | N/A (categorical) | N/A (categorical) | 0.0007 | no drift |

### Table 4B: Shifted Comparison (`data/train.csv` vs Shifted `data/test.csv`: `distance_km + 4`, `25% heavy_rain`)
| Feature | Model Feature | Bins Used | KS Statistic | KS p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- | --- |
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 0.0000 | 4.894 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.003 | no drift |
| rider_load | not a model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0 | no drift |
| weather (4 categories) | yes | 4 | N/A (categorical) | N/A (categorical) | 0.2323 | significant drift |

**Retraining Rule:** If any active model feature exhibits significant drift (`PSI > 0.20`) alongside a KS-test `p-value < 0.01` over a rolling 24-hour window, the pipeline triggers automated retraining on the latest 30 days of verified outcomes. The newly trained candidate must pass all three `mlops/pipeline_gates.py` checks before replacing production models.

## 5. Responsible AI

### 5.1 Fairness Evaluation by City (`threshold = 0.12`)
| City | Positives (n) | Selection Rate | TPR (Recall) | FPR | Precision |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 33 | 0.1506 | 0.3333 | 0.1381 | 0.141 |
| Delhi | 25 | 0.1156 | 0.56 | 0.0894 | 0.2692 |
| Hyderabad | 29 | 0.1526 | 0.6207 | 0.1184 | 0.2769 |
| Mumbai | 29 | 0.2038 | 0.6207 | 0.1794 | 0.1682 |
| Pune | 41 | 0.129 | 0.3659 | 0.1065 | 0.2459 |

- **Demographic Parity Difference:** `0.0882`
- **Equal-Opportunity Difference:** `0.2874`
- **Selection Ratio (min / max selection rate):** `0.5672` (`FLAGGED (< 0.80)`)

**Honest Interpretation & Mitigation:** Because individual city slices in `data/test.csv` have modest positive cancellation counts, small sample noise shifts per-city TPR and selection ratios. Applying city-calibrated thresholds can raise the selection ratio above `0.80`, at the trade-off of slightly lower overall net savings and higher false-alarm intervention spend.

### 5.2 Privacy Classification & Logging Policy
| File | Field / Key | Classification |
| --- | --- | --- |
| data/anomaly_truth.csv | order_id | Quasi-Identifier |
| data/customers.csv | customer_id | Direct Identifier |
| data/customers.csv | city | Quasi-Identifier |
| data/customers.csv | monthly_orders | Non-Identifying |
| data/customers.csv | avg_order_value_inr | Non-Identifying |
| data/customers.csv | promo_share | Non-Identifying |
| data/customers.csv | late_night_share | Non-Identifying |
| data/interactions.csv | user_id | Non-Identifying |
| data/interactions.csv | restaurant_id | Quasi-Identifier |
| data/interactions.csv | rating | Non-Identifying |
| data/orders.csv | order_id | Quasi-Identifier |
| data/orders.csv | customer_id | Direct Identifier |
| data/orders.csv | restaurant_id | Quasi-Identifier |
| data/orders.csv | order_ts | Quasi-Identifier |
| data/orders.csv | city | Quasi-Identifier |
| data/orders.csv | items | Non-Identifying |
| data/orders.csv | order_value_inr | Non-Identifying |
| data/orders.csv | distance_km | Non-Identifying |
| data/orders.csv | prep_time_min | Non-Identifying |
| data/orders.csv | rider_load | Non-Identifying |
| data/orders.csv | weather | Non-Identifying |
| data/orders.csv | payment_mode | Non-Identifying |
| data/orders.csv | promo_used | Non-Identifying |
| data/orders.csv | delivery_time_min | Non-Identifying |
| data/orders.csv | cancelled | Non-Identifying |
| data/orders.csv | refund_issued | Non-Identifying |
| data/restaurants.csv | restaurant_id | Quasi-Identifier |
| data/restaurants.csv | cuisine | Non-Identifying |
| data/restaurants.csv | rating | Non-Identifying |
| data/restaurants.csv | avg_prep_min | Non-Identifying |
| data/restaurants.csv | price_tier | Non-Identifying |
| data/test.csv | order_id | Quasi-Identifier |
| data/test.csv | customer_id | Direct Identifier |
| data/test.csv | restaurant_id | Quasi-Identifier |
| data/test.csv | order_ts | Quasi-Identifier |
| data/test.csv | city | Quasi-Identifier |
| data/test.csv | items | Non-Identifying |
| data/test.csv | order_value_inr | Non-Identifying |
| data/test.csv | distance_km | Non-Identifying |
| data/test.csv | prep_time_min | Non-Identifying |
| data/test.csv | rider_load | Non-Identifying |
| data/test.csv | weather | Non-Identifying |
| data/test.csv | payment_mode | Non-Identifying |
| data/test.csv | promo_used | Non-Identifying |
| data/test.csv | delivery_time_min | Non-Identifying |
| data/test.csv | cancelled | Non-Identifying |
| data/test.csv | refund_issued | Non-Identifying |
| data/test.csv | is_value_outlier | Non-Identifying |
| data/test_imputed.csv | order_id | Quasi-Identifier |
| data/test_imputed.csv | customer_id | Direct Identifier |
| data/test_imputed.csv | restaurant_id | Quasi-Identifier |
| data/test_imputed.csv | order_ts | Quasi-Identifier |
| data/test_imputed.csv | city | Quasi-Identifier |
| data/test_imputed.csv | items | Non-Identifying |
| data/test_imputed.csv | order_value_inr | Non-Identifying |
| data/test_imputed.csv | distance_km | Non-Identifying |
| data/test_imputed.csv | prep_time_min | Non-Identifying |
| data/test_imputed.csv | rider_load | Non-Identifying |
| data/test_imputed.csv | weather | Non-Identifying |
| data/test_imputed.csv | payment_mode | Non-Identifying |
| data/test_imputed.csv | promo_used | Non-Identifying |
| data/test_imputed.csv | delivery_time_min | Non-Identifying |
| data/test_imputed.csv | cancelled | Non-Identifying |
| data/test_imputed.csv | refund_issued | Non-Identifying |
| data/test_imputed.csv | is_value_outlier | Non-Identifying |
| data/tickets.csv | ticket_id | Non-Identifying |
| data/tickets.csv | text | Non-Identifying |
| data/tickets.csv | category | Non-Identifying |
| data/train.csv | order_id | Quasi-Identifier |
| data/train.csv | customer_id | Direct Identifier |
| data/train.csv | restaurant_id | Quasi-Identifier |
| data/train.csv | order_ts | Quasi-Identifier |
| data/train.csv | city | Quasi-Identifier |
| data/train.csv | items | Non-Identifying |
| data/train.csv | order_value_inr | Non-Identifying |
| data/train.csv | distance_km | Non-Identifying |
| data/train.csv | prep_time_min | Non-Identifying |
| data/train.csv | rider_load | Non-Identifying |
| data/train.csv | weather | Non-Identifying |
| data/train.csv | payment_mode | Non-Identifying |
| data/train.csv | promo_used | Non-Identifying |
| data/train.csv | delivery_time_min | Non-Identifying |
| data/train.csv | cancelled | Non-Identifying |
| data/train.csv | refund_issued | Non-Identifying |
| data/train.csv | is_value_outlier | Non-Identifying |
| data/train_imputed.csv | order_id | Quasi-Identifier |
| data/train_imputed.csv | customer_id | Direct Identifier |
| data/train_imputed.csv | restaurant_id | Quasi-Identifier |
| data/train_imputed.csv | order_ts | Quasi-Identifier |
| data/train_imputed.csv | city | Quasi-Identifier |
| data/train_imputed.csv | items | Non-Identifying |
| data/train_imputed.csv | order_value_inr | Non-Identifying |
| data/train_imputed.csv | distance_km | Non-Identifying |
| data/train_imputed.csv | prep_time_min | Non-Identifying |
| data/train_imputed.csv | rider_load | Non-Identifying |
| data/train_imputed.csv | weather | Non-Identifying |
| data/train_imputed.csv | payment_mode | Non-Identifying |
| data/train_imputed.csv | promo_used | Non-Identifying |
| data/train_imputed.csv | delivery_time_min | Non-Identifying |
| data/train_imputed.csv | cancelled | Non-Identifying |
| data/train_imputed.csv | refund_issued | Non-Identifying |
| data/train_imputed.csv | is_value_outlier | Non-Identifying |
| data/golden_set.json | expected_doc_id | Non-Identifying |
| data/golden_set.json | question | Non-Identifying |
| data/help_center.json | doc_id | Non-Identifying |
| data/help_center.json | text | Non-Identifying |

- **Logging Policy Decision:** Prediction logs store **no identifiers at all** (neither raw nor pseudonymised), because latency, drift, and threshold monitoring require only aggregate timestamps, model versions, and predictions, eliminating re-identification risk.
- **Definitions:** **Pseudonymisation** replaces direct identifiers with a reversible keyed token so records can still be linked back using a secret table, whereas **anonymisation** irreversibly strips or aggregates identifying attributes so an individual can never be re-identified.

### 5.3 Human Oversight Policy Table (Per 1,000 Orders)
| Cancel-Risk Band | Probability Thresholds | Automated / Human Action | Expected Orders / 1,000 | Cost Implication (INR) |
| :--- | :--- | :--- | :---: | :--- |
| **Band 1: Low Risk** | `p < 0.12` | No action (standard dispatch) | 848 | INR 0 intervention spend |
| **Band 2: Moderate Risk** | `0.12 <= p < 0.30` | Proactive automated confirmation message | 130 | INR 15/order (~INR 1,950 per 1k orders) |
| **Band 3: High Risk** | `p >= 0.30` | Human support call + kitchen check | 22 | INR 45/order (~INR 990 per 1k orders; prevents INR 250 wastage) |
