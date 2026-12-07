"""Automated Release Gates: Data-Quality Gate, Model Gate, and Output Gate."""

from __future__ import annotations
import argparse
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error
from src.features import ALL_MODEL_FEATURES, build_features


def run_gates(simulate_constant_feature: bool = False) -> tuple[bool, list[dict]]:
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")

    if simulate_constant_feature:
        train_df = train_df.copy()
        train_df["distance_km"] = 5.0

    results: list[dict] = []

    dq_reasons: list[str] = []
    fc = eta_pipe.steps[0][1].kw_args.get("freq_counts")
    X_train_feat = build_features(train_df, freq_counts=fc)
    missing_cnt = int(X_train_feat.isna().sum().sum())
    if missing_cnt != 0:
        dq_reasons.append(f"Found {missing_cnt} missing values after feature imputation.")
    if X_train_feat.shape[1] != len(ALL_MODEL_FEATURES):
        dq_reasons.append(f"Expected {len(ALL_MODEL_FEATURES)} features, found {X_train_feat.shape[1]}.")
    target_vals = set(train_df["cancelled"].dropna().unique().tolist())
    if not target_vals.issubset({0, 1}) or len(target_vals) < 2:
        dq_reasons.append(f"Target 'cancelled' is not binary {{0, 1}}: {target_vals}.")
    const_cols = [c for c in X_train_feat.columns if X_train_feat[c].nunique(dropna=False) <= 1]
    if const_cols:
        dq_reasons.append(f"Constant feature(s) detected with zero variance: {const_cols}.")
    minority_share = float(train_df["cancelled"].mean())
    if minority_share < 0.05:
        dq_reasons.append(f"Minority-class share {minority_share:.4f} is below 0.05 threshold.")

    results.append({
        "gate": "1. Data-Quality Gate",
        "passed": len(dq_reasons) == 0,
        "reasons": dq_reasons or [
            f"Passed: 0 missing values, {len(ALL_MODEL_FEATURES)} features, binary target, 0 constant features, minority share={minority_share:.4f} (>= 0.05)."
        ],
    })

    mg_reasons: list[str] = []
    y_eta_true = test_df["delivery_time_min"].to_numpy(dtype=float)
    baseline_pred = np.full_like(y_eta_true, float(train_df["delivery_time_min"].mean()))
    baseline_rmse = float(root_mean_squared_error(y_eta_true, baseline_pred))
    eta_preds = eta_pipe.predict(test_df)
    model_rmse = float(root_mean_squared_error(y_eta_true, eta_preds))
    rmse_ratio = model_rmse / baseline_rmse
    if rmse_ratio > 0.70:
        mg_reasons.append(f"ETA RMSE ({model_rmse:.4f}) is not at least 30% below baseline ({baseline_rmse:.4f}).")

    y_cancel_true = test_df["cancelled"].to_numpy(dtype=int)
    cancel_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    if np.isnan(cancel_probs).any():
        mg_reasons.append("Cancel-risk predicted probabilities contain NaN values.")
    pr_auc = float(average_precision_score(y_cancel_true, cancel_probs))
    pos_rate = float(y_cancel_true.mean())
    if pr_auc < 2.0 * pos_rate:
        mg_reasons.append(f"Cancel-risk PR-AUC ({pr_auc:.4f}) is below 2x positive rate ({2.0 * pos_rate:.4f}).")

    results.append({
        "gate": "2. Model Gate",
        "passed": len(mg_reasons) == 0,
        "reasons": mg_reasons or [
            f"Passed: ETA RMSE={model_rmse:.4f} ({(1 - rmse_ratio)*100:.1f}% below baseline {baseline_rmse:.4f}), PR-AUC={pr_auc:.4f} (>= 2x pos_rate {2*pos_rate:.4f}), 0 NaNs."
        ],
    })

    og_reasons: list[str] = []
    cancel_labels = (cancel_probs >= 0.12).astype(int)
    if not set(np.unique(cancel_labels).tolist()).issubset({0, 1}):
        og_reasons.append("Cancel-risk output labels contain values outside {0, 1}.")
    if not np.all(eta_preds > 0):
        og_reasons.append("ETA predictions contain non-positive (<= 0) values.")

    results.append({
        "gate": "3. Output Gate",
        "passed": len(og_reasons) == 0,
        "reasons": og_reasons or [
            f"Passed: cancel-risk labels strictly in {{0, 1}}, min ETA prediction={float(np.min(eta_preds)):.2f} min (> 0)."
        ],
    })

    return all(r["passed"] for r in results), results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-constant-feature", action="store_true")
    args = parser.parse_args()
    passed, gate_results = run_gates(simulate_constant_feature=args.simulate_constant_feature)
    print(f"=== RELEASE GATES OVERALL STATUS: {'PASSED' if passed else 'FAILED'} ===")
    for item in gate_results:
        print(f"[{'PASS' if item['passed'] else 'FAIL'}] {item['gate']}")
        for reason in item["reasons"]:
            print(f"   - {reason}")
    if not passed:
        print("Exiting with non-zero status code (1) due to release gate failure.")
        return 1
    print("Exiting with status code (0).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
