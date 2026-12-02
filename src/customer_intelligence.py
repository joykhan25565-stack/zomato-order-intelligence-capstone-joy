"""Customer segmentation, anomaly detection, and item-based CF recommender utilities for Part C."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SEGMENT_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "value_per_item",
    "val_vs_cust_avg",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


class CustomerSegmenter:
    """Standardized K-Means customer segmenter with deterministic persona labels."""

    def __init__(self, n_clusters: int = 3, random_state: int = 42) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans = KMeans(
            n_clusters=n_clusters, n_init=20, random_state=random_state
        )
        self.persona_map_: dict[int, str] = {}

    def fit(self, customers_df: pd.DataFrame) -> "CustomerSegmenter":
        X = customers_df[SEGMENT_FEATURES].to_numpy(dtype=float)
        X_scaled = self.scaler.fit_transform(X)
        labels = self.kmeans.fit_predict(X_scaled)

        temp = customers_df[SEGMENT_FEATURES].copy()
        temp["cluster"] = labels
        means = temp.groupby("cluster")[SEGMENT_FEATURES].mean()

        # Deterministically name clusters by dominant behavioral signature
        promo_cluster = int(means["promo_share"].idxmax())
        remaining = [c for c in means.index if c != promo_cluster]
        latenight_cluster = int(means.loc[remaining, "late_night_share"].idxmax())
        regular_cluster = [c for c in remaining if c != latenight_cluster][0]

        self.persona_map_ = {
            promo_cluster: "Deal-Seeking Frequent Regulars",
            latenight_cluster: "Late-Night High-Value Spenders",
            int(regular_cluster): "Occasional Everyday Diners",
        }
        return self

    def predict(self, customers_df: pd.DataFrame) -> pd.DataFrame:
        X = customers_df[SEGMENT_FEATURES].to_numpy(dtype=float)
        X_scaled = self.scaler.transform(X)
        clusters = self.kmeans.predict(X_scaled)
        out = customers_df.copy()
        out["cluster_id"] = clusters
        out["persona"] = [self.persona_map_[int(c)] for c in clusters]
        return out


class ItemBasedRecommender:
    """Adjusted-cosine item-based collaborative filtering with shrinkage and cold-start fallback."""

    def __init__(
        self,
        n_users: int = 3000,
        n_items: int = 80,
        shrinkage: float = 10.0,
        top_k: int = 15,
    ) -> None:
        self.n_users = n_users
        self.n_items = n_items
        self.shrinkage = shrinkage
        self.top_k = top_k

        self.rating_matrix_: np.ndarray | None = None
        self.user_means_: np.ndarray | None = None
        self.item_means_: np.ndarray | None = None
        self.global_mean_: float = 3.5
        self.sim_matrix_: np.ndarray | None = None
        self.popularity_order_: list[int] = []
        self.restaurants_df_: pd.DataFrame | None = None

    def fit(
        self, interactions_df: pd.DataFrame, restaurants_df: pd.DataFrame
    ) -> "ItemBasedRecommender":
        self.restaurants_df_ = restaurants_df.copy()
        R = np.zeros((self.n_users, self.n_items), dtype=float)
        rated_mask = np.zeros((self.n_users, self.n_items), dtype=bool)

        for row in interactions_df.itertuples(index=False):
            u_idx = int(row.user_id) - 1
            i_idx = int(row.restaurant_id) - 1
            if 0 <= u_idx < self.n_users and 0 <= i_idx < self.n_items:
                R[u_idx, i_idx] = float(row.rating)
                rated_mask[u_idx, i_idx] = True

        self.rating_matrix_ = R
        self.global_mean_ = float(R[rated_mask].mean()) if rated_mask.any() else 3.5

        user_counts = rated_mask.sum(axis=1)
        user_sums = R.sum(axis=1)
        self.user_means_ = np.where(
            user_counts > 0,
            np.divide(user_sums, user_counts, out=np.zeros_like(user_sums), where=user_counts > 0),
            self.global_mean_,
        )

        item_counts = rated_mask.sum(axis=0)
        item_sums = R.sum(axis=0)
        self.item_means_ = np.where(
            item_counts > 0,
            np.divide(item_sums, item_counts, out=np.zeros_like(item_sums), where=item_counts > 0),
            self.global_mean_,
        )

        # Adjusted cosine similarity across item columns
        centered = np.where(rated_mask, R - self.user_means_[:, None], 0.0)
        norms = np.linalg.norm(centered, axis=0)
        denom = np.outer(norms, norms)
        raw_sim = np.divide(
            centered.T @ centered,
            denom,
            out=np.zeros((self.n_items, self.n_items), dtype=float),
            where=denom > 0,
        )

        # Shrinkage based on co-rating support to avoid noisy 1-user correlations
        mask_f = rated_mask.astype(float)
        co_counts = mask_f.T @ mask_f
        shrink_weight = co_counts / (co_counts + self.shrinkage)
        sim = raw_sim * shrink_weight
        np.fill_diagonal(sim, 0.0)
        self.sim_matrix_ = sim

        # Bayesian-smoothed popularity ranking for cold-start fallback
        bayes_scores = (item_sums + 5.0 * self.global_mean_) / (item_counts + 5.0)
        self.popularity_order_ = [int(i + 1) for i in np.argsort(-bayes_scores)]
        return self

    def predict_rating(self, user_id: int, restaurant_id: int) -> float:
        assert self.rating_matrix_ is not None and self.sim_matrix_ is not None
        assert self.user_means_ is not None and self.item_means_ is not None

        u_idx = int(user_id) - 1
        i_idx = int(restaurant_id) - 1

        if not (0 <= i_idx < self.n_items):
            return self.global_mean_
        if not (0 <= u_idx < self.n_users):
            return float(self.item_means_[i_idx])

        user_ratings = self.rating_matrix_[u_idx]
        rated_indices = np.where(user_ratings > 0)[0]
        if len(rated_indices) == 0:
            return float(self.item_means_[i_idx])

        sims = self.sim_matrix_[i_idx, rated_indices]
        pos_mask = sims > 0
        if not np.any(pos_mask):
            return float(np.clip(0.5 * self.user_means_[u_idx] + 0.5 * self.item_means_[i_idx], 1.0, 5.0))

        valid_items = rated_indices[pos_mask]
        valid_sims = sims[pos_mask]
        if len(valid_sims) > self.top_k:
            top_idx = np.argsort(-valid_sims)[: self.top_k]
            valid_items = valid_items[top_idx]
            valid_sims = valid_sims[top_idx]

        diffs = user_ratings[valid_items] - self.item_means_[valid_items]
        pred = float(self.item_means_[i_idx] + np.dot(valid_sims, diffs) / np.sum(np.abs(valid_sims)))
        return float(np.clip(pred, 1.0, 5.0))

    def recommend(self, user_id: int, top_n: int = 5) -> list[dict]:
        assert self.rating_matrix_ is not None and self.restaurants_df_ is not None
        u_idx = int(user_id) - 1
        already_rated: set[int] = set()
        cold_start = True

        if 0 <= u_idx < self.n_users:
            rated_cols = np.where(self.rating_matrix_[u_idx] > 0)[0]
            already_rated = {int(c + 1) for c in rated_cols}
            cold_start = len(already_rated) == 0

        candidates = [rid for rid in range(1, self.n_items + 1) if rid not in already_rated]
        if cold_start:
            ranked_ids = [rid for rid in self.popularity_order_ if rid not in already_rated][:top_n]
            scored = [(rid, self.predict_rating(user_id, rid)) for rid in ranked_ids]
        else:
            scored = [(rid, self.predict_rating(user_id, rid)) for rid in candidates]
            scored.sort(key=lambda x: (-x[1], x[0]))
            scored = scored[:top_n]

        rest_lookup = self.restaurants_df_.set_index("restaurant_id")
        recs: list[dict] = []
        for rank, (rid, score) in enumerate(scored, start=1):
            r_info = rest_lookup.loc[rid]
            recs.append({
                "rank": rank,
                "restaurant_id": int(rid),
                "cuisine": str(r_info["cuisine"]),
                "restaurant_rating": float(r_info["rating"]),
                "price_tier": int(r_info["price_tier"]),
                "predicted_user_rating": round(float(score), 3),
                "strategy": "cold_start_popularity" if cold_start else "item_based_cf",
            })
        return recs