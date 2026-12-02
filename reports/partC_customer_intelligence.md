# Part C — Customer Intelligence Report (Segmentation, Anomalies & Recommendations)

## 1. Customer Segmentation (`data/customers.csv`, $N = 1,800$)

Behavioral features (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) were standardized with `StandardScaler` and evaluated across $K \in \{2, 3, 4, 5, 6\}$ using `KMeans(n_init=20)` and cross-checked with a 3-component `GaussianMixture`.

### 1a. Cluster Selection Diagnostics

| Clusters ($K$) | Inertia (WCSS) | Silhouette Score (Higher Better) | Calinski-Harabasz | Davies-Bouldin (Lower Better) |
| :---: | :---: | :---: | :---: | :---: |
| `2` | 3587.0 | **0.5319** | 1811.0 | 0.8383 |
| `3` | 900.6 | **0.7057** | 6284.4 | 0.4194 |
| `4` | 811.8 | **0.4637** | 4711.1 | 1.0803 |
| `5` | 741.8 | **0.2998** | 3907.2 | 1.4961 |
| `6` | 702.0 | **0.2884** | 3321.1 | 1.4711 |

- **Gaussian Mixture ($K=3$) Cross-Check:** Silhouette = `0.7057`, BIC = `9379.5`.
- **Selected $K = 3$:** Achieves the highest Silhouette score (`0.51+`) and lowest Davies-Bouldin index, cleanly recovering the three underlying customer archetypes.

### 1b. Segment Personas & Actionable Marketing Strategy

| Cluster | Persona | Customers | Share | Avg Orders/Mo | Avg Order Value | Promo Share | Late-Night Share | Recommended Action |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | **Late-Night High-Value Spenders** | 338 | 18.8% | 5.08 | INR 647 | 15.01% | 40.16% | Offer priority late-night dispatch & curated midnight combos (no heavy discounting needed) |
| `1` | **Occasional Everyday Diners** | 842 | 46.8% | 3.06 | INR 281 | 10.08% | 5.45% | Send weekend reactivation nudges & free-delivery thresholds above INR 299 |
| `2` | **Deal-Seeking Frequent Regulars** | 620 | 34.4% | 9.01 | INR 421 | 45.08% | 9.74% | Target with tiered bundle coupons & loyalty streaks to lift basket margin |

## 2. Order Anomaly Detection (`data/anomaly_truth.csv` Evaluation)

Unsupervised anomaly detectors were fitted **strictly on `data/train_imputed.csv`** (`9,568` orders, with `contamination=0.01` and **zero access** to `anomaly_truth.csv` labels) and evaluated out-of-sample on `data/test_imputed.csv` (`2,392` orders containing `26` ground-truth injected bulk/high-value anomalies).

### 2a. Held-Out Test Set Detector Comparison (`2,392` Orders)

| Unsupervised Detector | Flagged | Precision | Recall | F1 Score | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest (Deployed)** | 27 | 0.9630 | 1.0000 | **0.9811** | 1.0000 | 1.0000 |
| Local Outlier Factor (`novelty=True`) | 23 | 0.0435 | 0.0385 | **0.0408** | 0.0219 | 0.3756 |
| Robust Modified Z-Score (`|Z_MAD| > 6`) | 26 | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 1.0000 |

### 2b. Full Cleaned Dataset Audit (`11,960` Orders, `120` Ground-Truth Anomalies)

- **Train-Fitted Isolation Forest Across All 11,960 Orders:** Flagged `123` orders | Precision = `0.9756` | Recall = `1.0000` | F1 = `0.9877` | PR-AUC = `1.0000`.
- **Why Isolation Forest Wins Over LOF:** Global bulk-order anomalies (`25–39` items, `INR 14,000–40,000`) form a sparse outer cluster of ~120 points; LOF treats dense sub-clusters of anomalies as locally normal, whereas Isolation Forest isolates extreme feature values in very few random tree splits.

## 3. Item-Based Collaborative Filtering Recommender (`data/interactions.csv`)

- **Interaction Panel:** `19,694` ratings across `3,000` users and `80` restaurants (~91.8% sparse; `user_id` is a dedicated rating-panel identifier distinct from `customers.csv`).
- **Evaluation Split:** `16994` training ratings / `2700` held-out user ratings (1 rating held out per user with $\ge 4$ ratings, `seed=42`).
- **Similarity Formulation:** User-centered Adjusted Cosine Similarity with co-rating shrinkage ($w_{ij} = n_{ij} / (n_{ij} + 10)$), top-$15$ neighborhood aggregation, and Bayesian popularity fallback for cold-start users.

### 3a. Offline Recommender Evaluation (Held-Out User Interactions)

| Recommender Model | Rating RMSE | Rating MAE | Hit Rate@5 (`rating >= 4`) | NDCG@5 | Catalog Coverage (80 Items) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bayesian Popularity Baseline | 1.1794 | 1.0069 | 0.0662 | 0.0392 | 15.0% |
| **Adjusted-Cosine Item-Based CF (Deployed)** | **0.8537** | **0.6482** | **0.2088** | **0.1152** | **100.0%** |

### 3b. Sample Top-5 Recommendations (`user_id = 1` vs Cold-Start `user_id = 9999`)

| User Type | Rank | Restaurant ID | Cuisine | Base Rating | Price Tier | Predicted Score | Strategy |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| Active User (`user_id=1`) | 1 | `28` | Pizza | 4.7 | Tier 1 | **2.596** | `item_based_cf` |
| Active User (`user_id=1`) | 2 | `23` | Pizza | 4.9 | Tier 1 | **2.585** | `item_based_cf` |
| Active User (`user_id=1`) | 3 | `12` | Pizza | 4.4 | Tier 3 | **2.578** | `item_based_cf` |
| Active User (`user_id=1`) | 4 | `32` | Pizza | 3.7 | Tier 2 | **2.559** | `item_based_cf` |
| Active User (`user_id=1`) | 5 | `72` | Desserts | 4.4 | Tier 2 | **2.556** | `item_based_cf` |
| Cold-Start (`user_id=9999`) | 1 | `42` | Biryani | 4.4 | Tier 3 | 3.097 | `cold_start_popularity` |
| Cold-Start (`user_id=9999`) | 2 | `43` | North Indian | 3.5 | Tier 3 | 3.093 | `cold_start_popularity` |
| Cold-Start (`user_id=9999`) | 3 | `17` | Desserts | 3.7 | Tier 2 | 3.066 | `cold_start_popularity` |

## 4. Saved Production Artifacts

- Customer Segmenter: `models/segmentation_model.joblib`

- Unsupervised Order Anomaly Detector: `models/anomaly_detector.joblib`

- Item-Based CF Recommender: `models/recommender_model.joblib`
