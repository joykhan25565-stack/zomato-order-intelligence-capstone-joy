# Part B (Stage 3) — Neural Network Challenger Evaluation

To test whether multi-layer perceptrons (`MLPRegressor` and `MLPClassifier` with ReLU activations, Adam optimizer, L2 weight decay, and `early_stopping=True` on a 15% internal validation split) capture higher-order non-linear feature interactions beyond our Stage 1 and Stage 2 tabular champions, both architectures were trained using the exact same `StandardScaler + OneHotEncoder` preprocessing pipeline and 5-fold cross-validation splits on `data/train_imputed.csv` (`9,568` orders).

## 1. Task 1 Challenger: ETA Regression (`MLPRegressor` vs Stage 1 Champion)

| Model | CV RMSE (Mean ± SD) | Test RMSE (min) | Test MAE (min) | Test $R^2$ | Within ±5 min | Early-Stop Epochs | Latency (ms / 1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression (Default) (Stage 1 Champion)** | `4.7936 ± 0.1460` | `4.9159` | `3.5326` | `0.8889` | `76.80%` | N/A | `5.71` |
| MLP Regressor (64, 32) [alpha=0.1] | `4.9707 ± 0.1184` | `5.0601` | `3.6781` | `0.8823` | `73.49%` | `61` | `3.87` |
| MLP Regressor (128, 64, 32) [alpha=1.0] | `4.9948 ± 0.1536` | `5.0876` | `3.7317` | `0.8810` | `73.45%` | `59` | `6.57` |

## 2. Task 2 Challenger: Cancellation Risk (`MLPClassifier` vs Stage 2 Champion)

| Model | CV PR-AUC (Mean ± SD) | CV ROC-AUC | Test PR-AUC | Test ROC-AUC | Test Brier | Early-Stop Epochs | Latency (ms / 1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced) + Sigmoid Calibration (Stage 2 Champion)** | `0.2615 ± 0.0315` | `0.7858` | `0.3195` | `0.8128` | `0.0526` | N/A | `24.18` |
| MLP Classifier (64, 32) [alpha=0.5] | `0.1921 ± 0.1020` | `0.6788` | `0.3019` | `0.8021` | `0.0535` | `50` | `3.80` |
| MLP Classifier (128, 64, 32) [alpha=2.0] | `0.1242 ± 0.0076` | `0.6570` | `0.2373` | `0.7189` | `0.0590` | `17` | `6.17` |

## 3. Production Promotion Decision & Engineering Trade-Offs

- **ETA Model Decision:** Promote **`Ridge Regression (Default)`**. Because delivery duration follows an additive physical structure across distance, prep time, rider load, and weather offsets, regularized linear regression achieves lower RMSE than deep MLPs while executing in sub-millisecond latency without early-stopping variance.
- **Cancellation Model Decision:** Promote **`Logistic Regression (Balanced) + Sigmoid Calibration`**. On ~9,500 tabular rows with a 6.54% minority class rate, balanced logistic regression paired with 5-fold Platt scaling achieves higher PR-AUC and superior probability calibration (lower Brier score) than uncalibrated MLPs, directly preserving our `INR 0.12` cost-optimal decision threshold.
