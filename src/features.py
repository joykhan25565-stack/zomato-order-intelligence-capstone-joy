"""Shared feature engineering function embedded inside saved sklearn pipelines."""

from __future__ import annotations
import numpy as np
import pandas as pd

LEAKY_EXCLUDED_FEATURES = ["prep_time_min", "rider_load"]

MODEL_NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "order_hour",
    "is_weekend",
    "is_peak_dinner",
    "value_per_item",
    "log_order_value",
    "restaurant_freq",
]

MODEL_CATEGORICAL_FEATURES = ["city", "weather", "payment_mode"]
ALL_MODEL_FEATURES = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES


def build_features(
    df: pd.DataFrame, freq_counts: dict[int, int] | None = None
) -> pd.DataFrame:
    """Deterministic feature builder shared identically between training and serving."""
    out = df.copy()
    if "order_ts" in out.columns:
        ts = pd.to_datetime(out["order_ts"], errors="coerce")
        out["order_hour"] = ts.dt.hour.fillna(20).astype(float)
        out["is_weekend"] = (ts.dt.dayofweek.fillna(0) >= 5).astype(float)
    else:
        out["order_hour"] = 20.0
        out["is_weekend"] = 0.0

    out["is_peak_dinner"] = (
        (out["order_hour"] >= 19.0) & (out["order_hour"] <= 22.0)
    ).astype(float)

    items = pd.to_numeric(out["items"], errors="coerce").fillna(1.0).clip(lower=1.0)
    val = pd.to_numeric(out["order_value_inr"], errors="coerce").fillna(0.0).clip(lower=0.0)
    dist = pd.to_numeric(out["distance_km"], errors="coerce").fillna(0.0).clip(lower=0.0)
    promo = pd.to_numeric(out["promo_used"], errors="coerce").fillna(0.0)

    out["items"] = items
    out["order_value_inr"] = val
    out["distance_km"] = dist
    out["promo_used"] = promo
    out["value_per_item"] = val / items
    out["log_order_value"] = np.log1p(val)

    fmap = freq_counts or {}
    if "restaurant_id" in out.columns:
        out["restaurant_freq"] = (
            pd.to_numeric(out["restaurant_id"], errors="coerce")
            .fillna(-1)
            .astype(int)
            .map(fmap)
            .fillna(1.0)
            .astype(float)
        )
    else:
        out["restaurant_freq"] = 1.0

    for col in MODEL_CATEGORICAL_FEATURES:
        if col not in out.columns:
            out[col] = "missing"
        else:
            out[col] = out[col].fillna("missing").replace({"": "missing"}).astype(str)

    return out[ALL_MODEL_FEATURES]
