"""Leak-free feature engineering and preprocessing utilities for Part B & Part E."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "is_value_outlier",
    "rating",
    "avg_prep_min",
    "price_tier",
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
    "order_hour",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
    "prep_diff",
    "prep_ratio",
    "dist_x_load",
    "is_bad_weather",
    "dist_x_weather",
    "value_per_item",
    "val_vs_cust_avg",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def engineer_order_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create pre-order temporal and operational interaction features without leakage."""
    out = df.copy()
    ts = pd.to_datetime(out["order_ts"])

    out["order_hour"] = ts.dt.hour.astype(int)
    out["day_of_week"] = ts.dt.dayofweek.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_peak_hour"] = ((out["order_hour"] >= 19) & (out["order_hour"] <= 21)).astype(int)

    out["prep_diff"] = out["prep_time_min"] - out["avg_prep_min"]
    out["prep_ratio"] = out["prep_time_min"] / out["avg_prep_min"].clip(lower=1.0)
    out["dist_x_load"] = out["distance_km"] * out["rider_load"]
    out["is_bad_weather"] = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["dist_x_weather"] = out["distance_km"] * out["is_bad_weather"]
    out["value_per_item"] = out["order_value_inr"] / out["items"].clip(lower=1)
    out["val_vs_cust_avg"] = out["order_value_inr"] / out["avg_order_value_inr"].clip(lower=1.0)

    return out


def load_enriched_splits(
    train_path: str = "data/train_imputed.csv",
    test_path: str = "data/test_imputed.csv",
    restaurants_path: str = "data/restaurants.csv",
    customers_path: str = "data/customers.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load imputed train/test splits, merge dimension tables, and engineer features."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    restaurants = pd.read_csv(restaurants_path)
    customers = pd.read_csv(customers_path).drop(columns=["city"])

    train_enriched = (
        train_df.merge(restaurants, on="restaurant_id", how="left")
        .merge(customers, on="customer_id", how="left")
    )
    test_enriched = (
        test_df.merge(restaurants, on="restaurant_id", how="left")
        .merge(customers, on="customer_id", how="left")
    )

    train_enriched = engineer_order_features(train_enriched)
    test_enriched = engineer_order_features(test_enriched)

    return train_enriched, test_enriched


def build_preprocessor() -> ColumnTransformer:
    """Build fit-on-train-only ColumnTransformer for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )