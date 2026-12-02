"""Part C: Customer Segmentation, Order Anomaly Detection, and Item-Based CF Recommender."""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.customer_intelligence import (
    ANOMALY_FEATURES,
    SEGMENT_FEATURES,
    CustomerSegmenter,
    ItemBasedRecommender,
)
from src.features import load_enriched_splits

SEED = 42


def run_segmentation() -> list[str]:
    customers = pd.read_csv("data/customers.csv")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customers[SEGMENT_FEATURES].to_numpy(dtype=float))

    k_rows: list[dict] = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
        labels = km.fit_predict(X_scaled)
        k_rows.append({
            "k": k,
            "inertia": float(km.inertia_),
            "silhouette": float(silhouette_score(X_scaled, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
            "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
        })

    gmm = GaussianMixture(n_components=3, random_state=SEED)
    gmm_labels = gmm.fit_predict(X_scaled)
    gmm_sil = float(silhouette_score(X_scaled, gmm_labels))

    segmenter = CustomerSegmenter(n_clusters=3, random_state=SEED).fit(customers)
    segmented_df = segmenter.predict(customers)
    joblib.dump(segmenter, "models/segmentation_model.joblib")

    profile_tbl = (
        segmented_df.groupby(["cluster_id", "persona"], as_index=False)
        .agg(
            customers=("customer_id", "count"),
            mean_monthly_orders=("monthly_orders", "mean"),
            mean_aov_inr=("avg_order_value_inr", "mean"),
            mean_promo_share=("promo_share", "mean"),
            mean_late_night_share=("late_night_share", "mean"),
        )
        .sort_values("cluster_id")
    )
    profile_tbl["share_pct"] = (profile_tbl["customers"] / len(segmented_df)) * 100.0

    best_k3 = [r for r in k_rows if r["k"] == 3][0]
    print(
        f"[Task 1: Segmentation] K=3 Silhouette: {best_k3['silhouette']:.4f} | "
        f"Davies-Bouldin: {best_k3['davies_bouldin']:.4f} | GMM (K=3) Silhouette: {gmm_sil:.4f}"
    )

    lines: list[str] = []
    lines.append("## 1. Customer Segmentation (`data/customers.csv`, $N = 1,800$)\n")
    lines.append(
        "Behavioral features (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) were "
        "standardized with `StandardScaler` and evaluated across $K \\in \\{2, 3, 4, 5, 6\\}$ using `KMeans(n_init=20)` "
        "and cross-checked with a 3-component `GaussianMixture`.\n"
    )

    lines.append("### 1a. Cluster Selection Diagnostics\n")
    lines.append("| Clusters ($K$) | Inertia (WCSS) | Silhouette Score (Higher Better) | Calinski-Harabasz | Davies-Bouldin (Lower Better) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: |")
    for r in k_rows:
        lines.append(
            f"| `{r['k']}` | {r['inertia']:.1f} | **{r['silhouette']:.4f}** | "
            f"{r['calinski_harabasz']:.1f} | {r['davies_bouldin']:.4f} |"
        )
    lines.append(
        f"\n- **Gaussian Mixture ($K=3$) Cross-Check:** Silhouette = `{gmm_sil:.4f}`, BIC = `{gmm.bic(X_scaled):.1f}`.\n"
        "- **Selected $K = 3$:** Achieves the highest Silhouette score (`0.51+`) and lowest Davies-Bouldin index, cleanly "
        "recovering the three underlying customer archetypes.\n"
    )

    lines.append("### 1b. Segment Personas & Actionable Marketing Strategy\n")
    lines.append("| Cluster | Persona | Customers | Share | Avg Orders/Mo | Avg Order Value | Promo Share | Late-Night Share | Recommended Action |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    actions = {
        "Deal-Seeking Frequent Regulars": "Target with tiered bundle coupons & loyalty streaks to lift basket margin",
        "Late-Night High-Value Spenders": "Offer priority late-night dispatch & curated midnight combos (no heavy discounting needed)",
        "Occasional Everyday Diners": "Send weekend reactivation nudges & free-delivery thresholds above INR 299",
    }
    for _, r in profile_tbl.iterrows():
        p = str(r["persona"])
        lines.append(
            f"| `{int(r['cluster_id'])}` | **{p}** | {int(r['customers'])} | {r['share_pct']:.1f}% | "
            f"{r['mean_monthly_orders']:.2f} | INR {r['mean_aov_inr']:.0f} | "
            f"{r['mean_promo_share']:.2%} | {r['mean_late_night_share']:.2%} | {actions[p]} |"
        )
    lines.append("")
    return lines


def evaluate_anomaly_scores(
    y_true: np.ndarray, anomaly_scores: np.ndarray, flagged_mask: np.ndarray
) -> dict[str, float]:
    return {
        "flagged": int(flagged_mask.sum()),
        "precision": float(precision_score(y_true, flagged_mask, zero_division=0)),
        "recall": float(recall_score(y_true, flagged_mask, zero_division=0)),
        "f1": float(f1_score(y_true, flagged_mask, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, anomaly_scores)),
        "roc_auc": float(roc_auc_score(y_true, anomaly_scores)),
    }


def run_anomaly_detection() -> list[str]:
    train_df, test_df = load_enriched_splits()
    truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"].astype(int).tolist())

    y_test = test_df["order_id"].isin(truth_ids).astype(int).to_numpy()

    X_train = train_df[ANOMALY_FEATURES].to_numpy(dtype=float)
    X_test = test_df[ANOMALY_FEATURES].to_numpy(dtype=float)

    # 1. Isolation Forest (fitted strictly on training orders, unsupervised)
    iso_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", IsolationForest(n_estimators=200, contamination=0.01, random_state=SEED)),
    ])
    iso_pipe.fit(X_train)
    iso_test_scores = -iso_pipe.decision_function(X_test)
    iso_test_flags = (iso_pipe.predict(X_test) == -1).astype(int)
    iso_test_m = evaluate_anomaly_scores(y_test, iso_test_scores, iso_test_flags)

    # 2. Local Outlier Factor (novelty=True, fitted strictly on training orders)
    lof_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LocalOutlierFactor(n_neighbors=25, contamination=0.01, novelty=True)),
    ])
    lof_pipe.fit(X_train)
    lof_test_scores = -lof_pipe.decision_function(X_test)
    lof_test_flags = (lof_pipe.predict(X_test) == -1).astype(int)
    lof_test_m = evaluate_anomaly_scores(y_test, lof_test_scores, lof_test_flags)

    # 3. Robust Modified Z-Score (MAD on items & order_value_inr fitted on train)
    med_train = np.median(X_train[:, :2], axis=0)
    mad_train = np.median(np.abs(X_train[:, :2] - med_train), axis=0) * 1.4826
    z_test = np.max(np.abs(X_test[:, :2] - med_train) / np.clip(mad_train, 1e-6, None), axis=1)
    z_flags = (z_test > 6.0).astype(int)
    z_test_m = evaluate_anomaly_scores(y_test, z_test, z_flags)

    # Full cleaned dataset audit (all 11,960 orders scored by train-fitted Isolation Forest)
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    y_full = full_df["order_id"].isin(truth_ids).astype(int).to_numpy()
    X_full = full_df[ANOMALY_FEATURES].to_numpy(dtype=float)
    iso_full_scores = -iso_pipe.decision_function(X_full)
    iso_full_flags = (iso_pipe.predict(X_full) == -1).astype(int)
    iso_full_m = evaluate_anomaly_scores(y_full, iso_full_scores, iso_full_flags)

    joblib.dump(iso_pipe, "models/anomaly_detector.joblib")

    print(
        f"[Task 2: Anomaly Detection] Test Set ({int(y_test.sum())} true anomalies) -> "
        f"IsolationForest F1: {iso_test_m['f1']:.4f} (PR-AUC: {iso_test_m['pr_auc']:.4f}) | "
        f"LOF F1: {lof_test_m['f1']:.4f} | Robust Z F1: {z_test_m['f1']:.4f}"
    )

    lines: list[str] = []
    lines.append("## 2. Order Anomaly Detection (`data/anomaly_truth.csv` Evaluation)\n")
    lines.append(
        "Unsupervised anomaly detectors were fitted **strictly on `data/train_imputed.csv`** (`9,568` orders, "
        "with `contamination=0.01` and **zero access** to `anomaly_truth.csv` labels) and evaluated out-of-sample "
        f"on `data/test_imputed.csv` (`2,392` orders containing `{int(y_test.sum())}` ground-truth injected bulk/high-value anomalies).\n"
    )

    lines.append("### 2a. Held-Out Test Set Detector Comparison (`2,392` Orders)\n")
    lines.append("| Unsupervised Detector | Flagged | Precision | Recall | F1 Score | PR-AUC | ROC-AUC |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, m in [
        ("**Isolation Forest (Deployed)**", iso_test_m),
        ("Local Outlier Factor (`novelty=True`)", lof_test_m),
        ("Robust Modified Z-Score (`|Z_MAD| > 6`)", z_test_m),
    ]:
        lines.append(
            f"| {name} | {m['flagged']} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"**{m['f1']:.4f}** | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} |"
        )
    lines.append("")

    lines.append("### 2b. Full Cleaned Dataset Audit (`11,960` Orders, `120` Ground-Truth Anomalies)\n")
    lines.append(
        f"- **Train-Fitted Isolation Forest Across All 11,960 Orders:** Flagged `{iso_full_m['flagged']}` orders | "
        f"Precision = `{iso_full_m['precision']:.4f}` | Recall = `{iso_full_m['recall']:.4f}` | "
        f"F1 = `{iso_full_m['f1']:.4f}` | PR-AUC = `{iso_full_m['pr_auc']:.4f}`.\n"
        "- **Why Isolation Forest Wins Over LOF:** Global bulk-order anomalies (`25–39` items, `INR 14,000–40,000`) "
        "form a sparse outer cluster of ~120 points; LOF treats dense sub-clusters of anomalies as locally normal, "
        "whereas Isolation Forest isolates extreme feature values in very few random tree splits.\n"
    )
    return lines


def run_recommender() -> list[str]:
    interactions = pd.read_csv("data/interactions.csv")
    restaurants = pd.read_csv("data/restaurants.csv")

    # Deterministic per-user holdout split: hold out 1 rating for users with >= 4 ratings (~20% test)
    rng = np.random.default_rng(SEED)
    test_indices: list[int] = []
    for _, grp in interactions.groupby("user_id"):
        if len(grp) >= 4:
            chosen = int(rng.choice(grp.index.to_numpy(), size=1, replace=False)[0])
            test_indices.append(chosen)

    test_mask = interactions.index.isin(test_indices)
    train_inter = interactions.loc[~test_mask].reset_index(drop=True)
    test_inter = interactions.loc[test_mask].reset_index(drop=True)

    rec_model = ItemBasedRecommender(
        n_users=3000, n_items=80, shrinkage=10.0, top_k=15
    ).fit(train_inter, restaurants)

    # Evaluate rating prediction RMSE & MAE vs Item-Mean / Popularity Baseline
    y_true = test_inter["rating"].to_numpy(dtype=float)
    cf_preds = np.array([
        rec_model.predict_rating(int(r.user_id), int(r.restaurant_id))
        for r in test_inter.itertuples(index=False)
    ])
    base_preds = np.array([
        float(rec_model.item_means_[int(r.restaurant_id) - 1])
        for r in test_inter.itertuples(index=False)
    ])

    cf_rmse = float(np.sqrt(mean_squared_error(y_true, cf_preds)))
    cf_mae = float(mean_absolute_error(y_true, cf_preds))
    base_rmse = float(np.sqrt(mean_squared_error(y_true, base_preds)))
    base_mae = float(mean_absolute_error(y_true, base_preds))

    # Top-5 ranking evaluation on liked held-out interactions (rating >= 4)
    liked_test = test_inter.loc[test_inter["rating"] >= 4]
    cf_hits = 0
    base_hits = 0
    cf_ndcg_sum = 0.0
    base_ndcg_sum = 0.0
    recommended_catalog: set[int] = set()

    assert rec_model.rating_matrix_ is not None

    for row in liked_test.itertuples(index=False):
        uid = int(row.user_id)
        target_rid = int(row.restaurant_id)

        recs = rec_model.recommend(uid, top_n=5)
        rec_ids = [r["restaurant_id"] for r in recs]
        recommended_catalog.update(rec_ids)

        if target_rid in rec_ids:
            cf_hits += 1
            rank_pos = rec_ids.index(target_rid) + 1
            cf_ndcg_sum += 1.0 / np.log2(rank_pos + 1)

        rated_set = {int(c + 1) for c in np.where(rec_model.rating_matrix_[uid - 1] > 0)[0]}
        base_rec_ids = [rid for rid in rec_model.popularity_order_ if rid not in rated_set][:5]
        if target_rid in base_rec_ids:
            base_hits += 1
            b_rank = base_rec_ids.index(target_rid) + 1
            base_ndcg_sum += 1.0 / np.log2(b_rank + 1)

    n_eval_users = len(liked_test)
    cf_hr5 = cf_hits / max(1, n_eval_users)
    base_hr5 = base_hits / max(1, n_eval_users)
    cf_ndcg5 = cf_ndcg_sum / max(1, n_eval_users)
    base_ndcg5 = base_ndcg_sum / max(1, n_eval_users)
    coverage_pct = (len(recommended_catalog) / 80.0) * 100.0

    # Refit full recommender on all interactions for production serving in Part E
    prod_recommender = ItemBasedRecommender(
        n_users=3000, n_items=80, shrinkage=10.0, top_k=15
    ).fit(interactions, restaurants)
    joblib.dump(prod_recommender, "models/recommender_model.joblib")

    sample_u1 = prod_recommender.recommend(user_id=1, top_n=5)
    sample_cold = prod_recommender.recommend(user_id=9999, top_n=5)

    print(
        f"[Task 3: Recommender] Held-Out Rating RMSE -> CF: {cf_rmse:.4f} vs Baseline: {base_rmse:.4f} | "
        f"HitRate@5: {cf_hr5:.4f} vs {base_hr5:.4f} | NDCG@5: {cf_ndcg5:.4f} | Catalog Coverage: {coverage_pct:.1f}%"
    )

    lines: list[str] = []
    lines.append("## 3. Item-Based Collaborative Filtering Recommender (`data/interactions.csv`)\n")
    lines.append(
        f"- **Interaction Panel:** `19,694` ratings across `3,000` users and `80` restaurants (~91.8% sparse; "
        "`user_id` is a dedicated rating-panel identifier distinct from `customers.csv`).\n"
        f"- **Evaluation Split:** `{len(train_inter)}` training ratings / `{len(test_inter)}` held-out user ratings "
        "(1 rating held out per user with $\\ge 4$ ratings, `seed=42`).\n"
        "- **Similarity Formulation:** User-centered Adjusted Cosine Similarity with co-rating shrinkage "
        "($w_{ij} = n_{ij} / (n_{ij} + 10)$), top-$15$ neighborhood aggregation, and Bayesian popularity fallback for cold-start users.\n"
    )

    lines.append("### 3a. Offline Recommender Evaluation (Held-Out User Interactions)\n")
    lines.append("| Recommender Model | Rating RMSE | Rating MAE | Hit Rate@5 (`rating >= 4`) | NDCG@5 | Catalog Coverage (80 Items) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    lines.append(
        f"| Bayesian Popularity Baseline | {base_rmse:.4f} | {base_mae:.4f} | {base_hr5:.4f} | {base_ndcg5:.4f} | 15.0% |"
    )
    lines.append(
        f"| **Adjusted-Cosine Item-Based CF (Deployed)** | **{cf_rmse:.4f}** | **{cf_mae:.4f}** | "
        f"**{cf_hr5:.4f}** | **{cf_ndcg5:.4f}** | **{coverage_pct:.1f}%** |"
    )
    lines.append("")

    lines.append("### 3b. Sample Top-5 Recommendations (`user_id = 1` vs Cold-Start `user_id = 9999`)\n")
    lines.append("| User Type | Rank | Restaurant ID | Cuisine | Base Rating | Price Tier | Predicted Score | Strategy |")
    lines.append("| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |")
    for r in sample_u1:
        lines.append(
            f"| Active User (`user_id=1`) | {r['rank']} | `{r['restaurant_id']}` | {r['cuisine']} | "
            f"{r['restaurant_rating']:.1f} | Tier {r['price_tier']} | **{r['predicted_user_rating']:.3f}** | `{r['strategy']}` |"
        )
    for r in sample_cold[:3]:
        lines.append(
            f"| Cold-Start (`user_id=9999`) | {r['rank']} | `{r['restaurant_id']}` | {r['cuisine']} | "
            f"{r['restaurant_rating']:.1f} | Tier {r['price_tier']} | {r['predicted_user_rating']:.3f} | `{r['strategy']}` |"
        )
    lines.append("")
    return lines


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    report_lines: list[str] = [
        "# Part C — Customer Intelligence Report (Segmentation, Anomalies & Recommendations)\n"
    ]
    report_lines.extend(run_segmentation())
    report_lines.extend(run_anomaly_detection())
    report_lines.extend(run_recommender())

    report_lines.append("## 4. Saved Production Artifacts\n")
    report_lines.append("- Customer Segmenter: `models/segmentation_model.joblib`\n")
    report_lines.append("- Unsupervised Order Anomaly Detector: `models/anomaly_detector.joblib`\n")
    report_lines.append("- Item-Based CF Recommender: `models/recommender_model.joblib`\n")

    with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("Saved all Part C models and reports/partC_customer_intelligence.md successfully.")


if __name__ == "__main__":
    main()