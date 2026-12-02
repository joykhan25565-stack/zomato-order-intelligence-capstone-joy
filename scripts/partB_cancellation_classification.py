"""Part B (Stage 2): Cancellation Risk Classification, Calibration & Cost-Optimal Thresholding."""

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from src.features import ALL_FEATURES, build_preprocessor, load_enriched_splits

SEED = 42

# Business cost assumptions (INR per order)
COST_FN_MISSED_CANCEL = 250.0   # Kitchen prepares food & dispatches rider, then order cancels
COST_FP_FALSE_ALARM = 30.0      # Automated confirmation call / small retention nudge on healthy order
COST_TP_INTERVENTION = 30.0     # Proactive confirmation/re-routing intervention cost


def compute_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50
) -> dict[str, float]:
    """Compute threshold-free and threshold-dependent classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = float(fn * COST_FN_MISSED_CANCEL + fp * COST_FP_FALSE_ALARM + tp * COST_TP_INTERVENTION)
    baseline_no_action_cost = float(np.sum(y_true == 1) * COST_FN_MISSED_CANCEL)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost_inr": total_cost,
        "savings_vs_no_action_inr": baseline_no_action_cost - total_cost,
    }


def find_optimal_thresholds(y_true: np.ndarray, oof_probs: np.ndarray) -> tuple[float, float, list[dict]]:
    """Find cost-minimizing and F1-maximizing thresholds strictly on OOF training probabilities."""
    thresholds = np.round(np.arange(0.05, 0.86, 0.05), 2)
    sweep_rows: list[dict] = []
    for th in thresholds:
        m = compute_classification_metrics(y_true, oof_probs, threshold=float(th))
        sweep_rows.append({
            "threshold": float(th),
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "fp": m["fp"],
            "fn": m["fn"],
            "tp": m["tp"],
            "total_cost_inr": m["total_cost_inr"],
            "savings_vs_no_action_inr": m["savings_vs_no_action_inr"],
        })

    # Fine grid search for exact cost-optimal threshold on OOF predictions
    fine_ths = np.round(np.arange(0.05, 0.851, 0.01), 2)
    best_cost_th = 0.50
    best_cost = float("inf")
    best_f1_th = 0.50
    best_f1 = -1.0

    for th in fine_ths:
        m = compute_classification_metrics(y_true, oof_probs, threshold=float(th))
        if m["total_cost_inr"] < best_cost:
            best_cost = m["total_cost_inr"]
            best_cost_th = float(th)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_f1_th = float(th)

    return best_cost_th, best_f1_th, sweep_rows


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df, test_df = load_enriched_splits()
    # Strictly exclude post-outcome columns (delivery_time_min, refund_issued, cancelled)
    X_train = train_df[ALL_FEATURES]
    y_train = train_df["cancelled"].to_numpy().astype(int)
    X_test = test_df[ALL_FEATURES]
    y_test = test_df["cancelled"].to_numpy().astype(int)

    pos_rate = float(y_train.mean())
    print(f"Training Cancellation Rate: {pos_rate:.4%} ({int(y_train.sum())} / {len(y_train)})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    candidates = {
        "Dummy Prior Baseline": DummyClassifier(strategy="prior", random_state=SEED),
        "Logistic Regression (Balanced)": LogisticRegression(
            class_weight="balanced", max_iter=1000, C=1.0, random_state=SEED
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        ),
        "HistGradientBoosting (Default)": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=31, random_state=SEED
        ),
        "HistGradientBoosting (Balanced)": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            class_weight="balanced",
            random_state=SEED,
        ),
    }

    comparison_rows: list[dict] = []
    fitted_candidates: dict[str, tuple[Pipeline, dict]] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("prep", build_preprocessor()),
            ("model", estimator),
        ])
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "pr_auc": "average_precision",
                "roc_auc": "roc_auc",
                "f1": "f1",
            },
            n_jobs=-1,
        )
        pipe.fit(X_train, y_train)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        tm = compute_classification_metrics(y_test, test_probs, threshold=0.50)

        row = {
            "model": name,
            "cv_pr_auc_mean": float(cv_res["test_pr_auc"].mean()),
            "cv_pr_auc_std": float(cv_res["test_pr_auc"].std()),
            "cv_roc_auc_mean": float(cv_res["test_roc_auc"].mean()),
            "cv_f1_mean": float(cv_res["test_f1"].mean()),
            "test_pr_auc": tm["pr_auc"],
            "test_roc_auc": tm["roc_auc"],
            "test_f1_05": tm["f1"],
            "test_brier": tm["brier"],
        }
        comparison_rows.append(row)
        fitted_candidates[name] = (pipe, {})
        print(
            f"{name:33s} | CV PR-AUC: {row['cv_pr_auc_mean']:.4f} (+/- {row['cv_pr_auc_std']:.4f}) "
            f"| CV ROC-AUC: {row['cv_roc_auc_mean']:.4f} | Test PR-AUC: {row['test_pr_auc']:.4f} "
            f"| Test ROC-AUC: {row['test_roc_auc']:.4f}"
        )

    # 1. Tune Logistic Regression (Balanced) via GridSearchCV optimizing PR-AUC
    lr_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)),
    ])
    lr_grid = GridSearchCV(
        lr_pipe,
        param_grid={"model__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]},
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    best_lr: Pipeline = lr_grid.best_estimator_
    lr_cv = cross_validate(
        best_lr,
        X_train,
        y_train,
        cv=cv,
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"},
        n_jobs=-1,
    )
    lr_tm = compute_classification_metrics(y_test, best_lr.predict_proba(X_test)[:, 1], threshold=0.50)
    comparison_rows.append({
        "model": "Logistic Regression (Tuned)",
        "cv_pr_auc_mean": float(lr_cv["test_pr_auc"].mean()),
        "cv_pr_auc_std": float(lr_cv["test_pr_auc"].std()),
        "cv_roc_auc_mean": float(lr_cv["test_roc_auc"].mean()),
        "cv_f1_mean": float(lr_cv["test_f1"].mean()),
        "test_pr_auc": lr_tm["pr_auc"],
        "test_roc_auc": lr_tm["roc_auc"],
        "test_f1_05": lr_tm["f1"],
        "test_brier": lr_tm["brier"],
    })
    fitted_candidates["Logistic Regression (Tuned)"] = (best_lr, lr_grid.best_params_)

    # 2. Tune HistGradientBoostingClassifier via RandomizedSearchCV optimizing PR-AUC
    hgb_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", HistGradientBoostingClassifier(random_state=SEED)),
    ])
    hgb_dist = {
        "model__learning_rate": [0.02, 0.04, 0.06, 0.08],
        "model__max_iter": [120, 200, 300],
        "model__max_leaf_nodes": [15, 23, 31],
        "model__min_samples_leaf": [20, 40, 60, 80],
        "model__l2_regularization": [0.1, 1.0, 5.0, 10.0],
        "model__class_weight": [None, "balanced"],
    }
    hgb_search = RandomizedSearchCV(
        hgb_pipe,
        param_distributions=hgb_dist,
        n_iter=15,
        scoring="average_precision",
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
    )
    hgb_search.fit(X_train, y_train)
    best_hgb: Pipeline = hgb_search.best_estimator_
    hgb_cv = cross_validate(
        best_hgb,
        X_train,
        y_train,
        cv=cv,
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"},
        n_jobs=-1,
    )
    hgb_tm = compute_classification_metrics(y_test, best_hgb.predict_proba(X_test)[:, 1], threshold=0.50)
    comparison_rows.append({
        "model": "HistGradientBoosting (Tuned)",
        "cv_pr_auc_mean": float(hgb_cv["test_pr_auc"].mean()),
        "cv_pr_auc_std": float(hgb_cv["test_pr_auc"].std()),
        "cv_roc_auc_mean": float(hgb_cv["test_roc_auc"].mean()),
        "cv_f1_mean": float(hgb_cv["test_f1"].mean()),
        "test_pr_auc": hgb_tm["pr_auc"],
        "test_roc_auc": hgb_tm["roc_auc"],
        "test_f1_05": hgb_tm["f1"],
        "test_brier": hgb_tm["brier"],
    })
    fitted_candidates["HistGradientBoosting (Tuned)"] = (best_hgb, hgb_search.best_params_)

    # Select champion strictly by highest 5-fold CV PR-AUC
    best_row = max(comparison_rows, key=lambda r: r["cv_pr_auc_mean"])
    winner_name = best_row["model"]
    uncalibrated_winner, winner_params = fitted_candidates[winner_name]

    uncal_test_probs = uncalibrated_winner.predict_proba(X_test)[:, 1]
    brier_before_cal = float(brier_score_loss(y_test, uncal_test_probs))

    # Calibrate probabilities via 5-fold Platt scaling (sigmoid) on training split only
    calibrated_model = CalibratedClassifierCV(
        estimator=clone(uncalibrated_winner),
        method="sigmoid",
        cv=cv,
        n_jobs=-1,
    )
    calibrated_model.fit(X_train, y_train)

    # Obtain leak-free out-of-fold probabilities on X_train for threshold optimization
    oof_probs = cross_val_predict(
        clone(calibrated_model),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    cost_opt_th, f1_opt_th, sweep_rows = find_optimal_thresholds(y_train, oof_probs)

    # Evaluate calibrated champion on held-out test set at default (0.50), F1-optimal, and Cost-optimal thresholds
    cal_test_probs = calibrated_model.predict_proba(X_test)[:, 1]
    brier_after_cal = float(brier_score_loss(y_test, cal_test_probs))

    test_default = compute_classification_metrics(y_test, cal_test_probs, threshold=0.50)
    test_f1_opt = compute_classification_metrics(y_test, cal_test_probs, threshold=f1_opt_th)
    test_cost_opt = compute_classification_metrics(y_test, cal_test_probs, threshold=cost_opt_th)

    print(
        f"\nSelected Champion (by 5-Fold CV PR-AUC): {winner_name} | Params: {winner_params}\n"
        f"Brier Score (Test) -> Before Calibration: {brier_before_cal:.4f} | After Sigmoid Calibration: {brier_after_cal:.4f}\n"
        f"OOF-Selected Thresholds -> Cost-Optimal: {cost_opt_th:.2f} | F1-Optimal: {f1_opt_th:.2f}\n"
        f"Held-Out Test @ Cost-Optimal ({cost_opt_th:.2f}) -> PR-AUC: {test_cost_opt['pr_auc']:.4f} | "
        f"ROC-AUC: {test_cost_opt['roc_auc']:.4f} | Precision: {test_cost_opt['precision']:.4f} | "
        f"Recall: {test_cost_opt['recall']:.4f} | F1: {test_cost_opt['f1']:.4f} | "
        f"Net Savings vs No-Action: INR {test_cost_opt['savings_vs_no_action_inr']:,.0f}"
    )

    # Permutation importance on held-out test set using PR-AUC
    perm = permutation_importance(
        calibrated_model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=SEED,
        scoring="average_precision",
        n_jobs=-1,
    )
    imp_df = (
        pd.DataFrame({
            "feature": ALL_FEATURES,
            "pr_auc_drop_mean": perm.importances_mean,
            "pr_auc_drop_std": perm.importances_std,
        })
        .sort_values("pr_auc_drop_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Save calibrated classifier artifact and metadata
    model_path = "models/cancellation_classifier.joblib"
    joblib.dump(calibrated_model, model_path)

    metadata = {
        "model_name": f"{winner_name} + Sigmoid Calibration",
        "artifact_path": model_path,
        "target": "cancelled",
        "features": ALL_FEATURES,
        "best_params": winner_params,
        "optimal_threshold": cost_opt_th,
        "f1_optimal_threshold": f1_opt_th,
        "cost_matrix_inr": {
            "false_negative_missed_cancel": COST_FN_MISSED_CANCEL,
            "false_positive_false_alarm": COST_FP_FALSE_ALARM,
            "true_positive_intervention": COST_TP_INTERVENTION,
        },
        "test_metrics_at_optimal_threshold": test_cost_opt,
        "brier_before_calibration": brier_before_cal,
        "brier_after_calibration": brier_after_cal,
    }
    with open("models/cancellation_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Write Markdown report: reports/partB_cancellation_report.md
    lines: list[str] = []
    lines.append("# Part B (Stage 2) — Order Cancellation Risk Classification Report\n")
    lines.append(
        "All preprocessing (`StandardScaler` + `OneHotEncoder`), class-imbalance handling, hyperparameter tuning, "
        "probability calibration, and decision-threshold optimization were executed strictly inside 5-fold stratified "
        "cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) on `data/train_imputed.csv` "
        f"(`9,568` orders; cancellation rate = `{pos_rate:.2%}`). Post-outcome columns (`delivery_time_min`, "
        "`refund_issued`, `cancelled`) were excluded from the feature matrix to prevent target leakage.\n"
    )

    lines.append("## 1. Model Comparison (5-Fold Stratified CV & Held-Out Test Set)\n")
    lines.append("| Model | CV PR-AUC (Mean ± SD) | CV ROC-AUC | CV F1 (@0.50) | Test PR-AUC | Test ROC-AUC | Test F1 (@0.50) | Test Brier |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in comparison_rows:
        lines.append(
            f"| {r['model']} | {r['cv_pr_auc_mean']:.4f} ± {r['cv_pr_auc_std']:.4f} | "
            f"{r['cv_roc_auc_mean']:.4f} | {r['cv_f1_mean']:.4f} | "
            f"{r['test_pr_auc']:.4f} | {r['test_roc_auc']:.4f} | "
            f"{r['test_f1_05']:.4f} | {r['test_brier']:.4f} |"
        )
    lines.append("")

    lines.append("## 2. Champion Selection & Probability Calibration\n")
    lines.append(
        f"- **Selected Champion (Highest 5-Fold CV PR-AUC):** **`{winner_name}`** (`{winner_params}`)\n"
        f"- **Logistic Regression GridSearchCV Best Params:** `{lr_grid.best_params_}`\n"
        f"- **HistGradientBoosting RandomizedSearchCV Best Params:** `{hgb_search.best_params_}`\n"
        f"- **Platt Scaling (`CalibratedClassifierCV(method='sigmoid', cv=5)`):**\n"
        f"  - Held-Out Test Brier Score **Before Calibration:** `{brier_before_cal:.4f}`\n"
        f"  - Held-Out Test Brier Score **After Calibration:** `{brier_after_cal:.4f}`\n"
        "  - Probability calibration aligns predicted probabilities with true empirical cancellation rates, "
        "which is essential when computing expected monetary loss across decision thresholds.\n"
    )

    lines.append("## 3. Business Cost Matrix & OOF Threshold Optimization\n")
    lines.append(
        "To convert calibrated risk scores into operational interventions (such as automated COD order confirmation "
        "or proactive rider re-assignment), we minimize expected cost on leak-free out-of-fold (OOF) training predictions:\n"
        f"- **False Negative (`FN`, missed cancellation):** `INR {COST_FN_MISSED_CANCEL:.0f}` (wasted kitchen preparation & dispatch cost)\n"
        f"- **False Positive (`FP`, unnecessary alert):** `INR {COST_FP_FALSE_ALARM:.0f}` (customer confirmation prompt / minor retention nudge)\n"
        f"- **True Positive (`TP`, caught cancellation):** `INR {COST_TP_INTERVENTION:.0f}` (proactive intervention cost; saves `INR {COST_FN_MISSED_CANCEL - COST_TP_INTERVENTION:.0f}` per prevented loss)\n"
        f"- **True Negative (`TN`):** `INR 0`\n"
    )

    lines.append("### 3a. Out-of-Fold (Training Set) Threshold Sweep\n")
    lines.append("| Threshold | Precision | Recall | F1 Score | FP | FN | TP | OOF Total Cost (INR) | OOF Savings vs No-Action (INR) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s in sweep_rows:
        lines.append(
            f"| `{s['threshold']:.2f}` | {s['precision']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} | "
            f"{s['fp']} | {s['fn']} | {s['tp']} | {s['total_cost_inr']:,.0f} | {s['savings_vs_no_action_inr']:,.0f} |"
        )
    lines.append("")

    lines.append("### 3b. Held-Out Test Set Operating Point Comparison (`2,392` Orders)\n")
    lines.append("| Operating Point | Threshold | Precision | Recall | F1 | Confusion Matrix (`TN / FP / FN / TP`) | Test Cost (INR) | Test Savings vs No-Action (INR) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for label, th, m in [
        ("Default Classifier Threshold", 0.50, test_default),
        ("OOF F1-Optimal Threshold", f1_opt_th, test_f1_opt),
        ("OOF Cost-Optimal Threshold (Deployed)", cost_opt_th, test_cost_opt),
    ]:
        cm_str = f"{m['tn']} / {m['fp']} / {m['fn']} / {m['tp']}"
        lines.append(
            f"| {label} | `{th:.2f}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
            f"`{cm_str}` | {m['total_cost_inr']:,.0f} | {m['savings_vs_no_action_inr']:,.0f} |"
        )
    lines.append("")

    lines.append("## 4. Top 10 Drivers of Cancellation Risk (Test-Set Permutation Importance)\n")
    lines.append("| Rank | Feature | Mean PR-AUC Drop when Shuffled | Std Dev |")
    lines.append("| :---: | :--- | :---: | :---: |")
    for idx, r in imp_df.head(10).iterrows():
        lines.append(
            f"| {idx + 1} | `{r['feature']}` | -{r['pr_auc_drop_mean']:.4f} | ±{r['pr_auc_drop_std']:.4f} |"
        )
    lines.append("")

    lines.append("## 5. Saved Artifacts\n")
    lines.append("- Fitted Calibrated Pipeline: `models/cancellation_classifier.joblib`\n")
    lines.append("- Threshold & Cost Metadata: `models/cancellation_metadata.json`\n")

    with open("reports/partB_cancellation_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Saved models/cancellation_classifier.joblib and reports/partB_cancellation_report.md successfully.")


if __name__ == "__main__":
    main()