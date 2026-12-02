# Part B (Stage 2) — Order Cancellation Risk Classification Report

All preprocessing (`StandardScaler` + `OneHotEncoder`), class-imbalance handling, hyperparameter tuning, probability calibration, and decision-threshold optimization were executed strictly inside 5-fold stratified cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) on `data/train_imputed.csv` (`9,568` orders; cancellation rate = `6.54%`). Post-outcome columns (`delivery_time_min`, `refund_issued`, `cancelled`) were excluded from the feature matrix to prevent target leakage.

## 1. Model Comparison (5-Fold Stratified CV & Held-Out Test Set)

| Model | CV PR-AUC (Mean ± SD) | CV ROC-AUC | CV F1 (@0.50) | Test PR-AUC | Test ROC-AUC | Test F1 (@0.50) | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Prior Baseline | 0.0654 ± 0.0002 | 0.5000 | 0.0000 | 0.0656 | 0.5000 | 0.0000 | 0.0613 |
| Logistic Regression (Balanced) | 0.2615 ± 0.0315 | 0.7858 | 0.2497 | 0.3185 | 0.8133 | 0.2789 | 0.1764 |
| Random Forest (Balanced) | 0.2558 ± 0.0191 | 0.7734 | 0.3009 | 0.3101 | 0.7959 | 0.3408 | 0.0815 |
| HistGradientBoosting (Default) | 0.2260 ± 0.0270 | 0.7542 | 0.0712 | 0.2870 | 0.7767 | 0.1848 | 0.0544 |
| HistGradientBoosting (Balanced) | 0.2318 ± 0.0246 | 0.7538 | 0.2882 | 0.3075 | 0.7644 | 0.3257 | 0.0914 |
| Logistic Regression (Tuned) | 0.2615 ± 0.0315 | 0.7858 | 0.2497 | 0.3185 | 0.8133 | 0.2789 | 0.1764 |
| HistGradientBoosting (Tuned) | 0.2579 ± 0.0263 | 0.7767 | 0.0654 | 0.3165 | 0.7975 | 0.0952 | 0.0529 |

## 2. Champion Selection & Probability Calibration

- **Selected Champion (Highest 5-Fold CV PR-AUC):** **`Logistic Regression (Balanced)`** (`{}`)
- **Logistic Regression GridSearchCV Best Params:** `{'model__C': 1.0}`
- **HistGradientBoosting RandomizedSearchCV Best Params:** `{'model__min_samples_leaf': 20, 'model__max_leaf_nodes': 23, 'model__max_iter': 120, 'model__learning_rate': 0.04, 'model__l2_regularization': 5.0, 'model__class_weight': None}`
- **Platt Scaling (`CalibratedClassifierCV(method='sigmoid', cv=5)`):**
  - Held-Out Test Brier Score **Before Calibration:** `0.1764`
  - Held-Out Test Brier Score **After Calibration:** `0.0526`
  - Probability calibration aligns predicted probabilities with true empirical cancellation rates, which is essential when computing expected monetary loss across decision thresholds.

## 3. Business Cost Matrix & OOF Threshold Optimization

To convert calibrated risk scores into operational interventions (such as automated COD order confirmation or proactive rider re-assignment), we minimize expected cost on leak-free out-of-fold (OOF) training predictions:
- **False Negative (`FN`, missed cancellation):** `INR 250` (wasted kitchen preparation & dispatch cost)
- **False Positive (`FP`, unnecessary alert):** `INR 30` (customer confirmation prompt / minor retention nudge)
- **True Positive (`TP`, caught cancellation):** `INR 30` (proactive intervention cost; saves `INR 220` per prevented loss)
- **True Negative (`TN`):** `INR 0`

### 3a. Out-of-Fold (Training Set) Threshold Sweep

| Threshold | Precision | Recall | F1 Score | FP | FN | TP | OOF Total Cost (INR) | OOF Savings vs No-Action (INR) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | 0.1267 | 0.7859 | 0.2182 | 3391 | 134 | 492 | 149,990 | 6,510 |
| `0.10` | 0.2026 | 0.5671 | 0.2986 | 1397 | 271 | 355 | 120,310 | 36,190 |
| `0.15` | 0.2656 | 0.3882 | 0.3154 | 672 | 383 | 243 | 123,200 | 33,300 |
| `0.20` | 0.3148 | 0.2716 | 0.2916 | 370 | 456 | 170 | 130,200 | 26,300 |
| `0.25` | 0.3881 | 0.2077 | 0.2706 | 205 | 496 | 130 | 134,050 | 22,450 |
| `0.30` | 0.4241 | 0.1518 | 0.2235 | 129 | 531 | 95 | 139,470 | 17,030 |
| `0.35` | 0.4331 | 0.1086 | 0.1737 | 89 | 558 | 68 | 144,210 | 12,290 |
| `0.40` | 0.4569 | 0.0847 | 0.1429 | 63 | 573 | 53 | 146,730 | 9,770 |
| `0.45` | 0.4625 | 0.0591 | 0.1048 | 43 | 589 | 37 | 149,650 | 6,850 |
| `0.50` | 0.4528 | 0.0383 | 0.0707 | 29 | 602 | 24 | 152,090 | 4,410 |
| `0.55` | 0.5769 | 0.0240 | 0.0460 | 11 | 611 | 15 | 153,530 | 2,970 |
| `0.60` | 0.5882 | 0.0160 | 0.0311 | 7 | 616 | 10 | 154,510 | 1,990 |
| `0.65` | 0.5455 | 0.0096 | 0.0188 | 5 | 620 | 6 | 155,330 | 1,170 |
| `0.70` | 0.6250 | 0.0080 | 0.0158 | 3 | 621 | 5 | 155,490 | 1,010 |
| `0.75` | 0.6667 | 0.0064 | 0.0127 | 2 | 622 | 4 | 155,680 | 820 |
| `0.80` | 0.5000 | 0.0016 | 0.0032 | 1 | 625 | 1 | 156,310 | 190 |
| `0.85` | 0.0000 | 0.0000 | 0.0000 | 0 | 626 | 0 | 156,500 | 0 |

### 3b. Held-Out Test Set Operating Point Comparison (`2,392` Orders)

| Operating Point | Threshold | Precision | Recall | F1 | Confusion Matrix (`TN / FP / FN / TP`) | Test Cost (INR) | Test Savings vs No-Action (INR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default Classifier Threshold | `0.50` | 0.6667 | 0.0510 | 0.0947 | `2231 / 4 / 149 / 8` | 37,610 | 1,640 |
| OOF F1-Optimal Threshold | `0.12` | 0.2500 | 0.5414 | 0.3421 | `1980 / 255 / 72 / 85` | 28,200 | 11,050 |
| OOF Cost-Optimal Threshold (Deployed) | `0.12` | 0.2500 | 0.5414 | 0.3421 | `1980 / 255 / 72 / 85` | 28,200 | 11,050 |

## 4. Top 10 Drivers of Cancellation Risk (Test-Set Permutation Importance)

| Rank | Feature | Mean PR-AUC Drop when Shuffled | Std Dev |
| :---: | :--- | :---: | :---: |
| 1 | `items` | -0.1314 | ±0.0120 |
| 2 | `distance_km` | -0.1102 | ±0.0142 |
| 3 | `rider_load` | -0.1073 | ±0.0191 |
| 4 | `payment_mode` | -0.0948 | ±0.0132 |
| 5 | `value_per_item` | -0.0939 | ±0.0129 |
| 6 | `order_value_inr` | -0.0930 | ±0.0046 |
| 7 | `weather` | -0.0290 | ±0.0103 |
| 8 | `promo_used` | -0.0264 | ±0.0067 |
| 9 | `is_weekend` | -0.0043 | ±0.0061 |
| 10 | `prep_diff` | -0.0037 | ±0.0054 |

## 5. Saved Artifacts

- Fitted Calibrated Pipeline: `models/cancellation_classifier.joblib`

- Threshold & Cost Metadata: `models/cancellation_metadata.json`
