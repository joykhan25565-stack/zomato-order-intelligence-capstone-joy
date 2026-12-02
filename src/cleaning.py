"""Data cleaning, outlier flagging, and imputation utilities for Part A."""

import numpy as np
import pandas as pd

TARGET_MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def count_missing_cells(df: pd.DataFrame) -> int:
    """Count total missing cells across the four tracked columns."""
    return int(df[TARGET_MISSING_COLS].isna().sum().sum())


def clean_orders(df: pd.DataFrame, audit_log: list[dict] | None = None) -> pd.DataFrame:
    """Apply the four sequential cleaning steps to raw orders data."""
    cleaned = df.copy()

    if audit_log is not None:
        audit_log.append({
            "step": "Raw loaded data",
            "rows": len(cleaned),
            "missing_cells": count_missing_cells(cleaned),
            "notes": "Loaded with keep_default_na=False, na_values=['']",
        })

    # Cleaning step 1: remove exact duplicate rows, keeping first occurrence
    cleaned = cleaned.drop_duplicates(keep="first").copy()
    if audit_log is not None:
        audit_log.append({
            "step": "Cleaning step 1: Remove exact duplicates",
            "rows": len(cleaned),
            "missing_cells": count_missing_cells(cleaned),
            "notes": "Dropped exact duplicate rows (keep='first')",
        })

    # Cleaning step 2: standardise strings and convert literal 'NA' in weather to NaN
    cleaned["city"] = (
        cleaned["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    cleaned["weather"] = cleaned["weather"].astype(str).str.strip().replace("NA", np.nan)
    cleaned["payment_mode"] = cleaned["payment_mode"].astype(str).str.strip()
    if audit_log is not None:
        audit_log.append({
            "step": "Cleaning step 2: Standardise strings & NA",
            "rows": len(cleaned),
            "missing_cells": count_missing_cells(cleaned),
            "notes": "Stripped spaces, title-cased city, mapped Bangalore->Bengaluru, 'NA'->NaN",
        })

    # Cleaning step 3: parse numeric order_value_inr and dual-format order_ts
    cleaned["order_value_inr"] = (
        cleaned["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    ts_str = cleaned["order_ts"].astype(str).str.strip()
    is_day_first = ts_str.str.contains("/", regex=False)
    parsed_ts = pd.Series(pd.NaT, index=cleaned.index, dtype="datetime64[ns]")
    parsed_ts.loc[~is_day_first] = pd.to_datetime(
        ts_str.loc[~is_day_first], format="%Y-%m-%d %H:%M"
    )
    parsed_ts.loc[is_day_first] = pd.to_datetime(
        ts_str.loc[is_day_first], format="%d/%m/%Y %H:%M"
    )
    cleaned["order_ts"] = parsed_ts

    if audit_log is not None:
        audit_log.append({
            "step": "Cleaning step 3: Correct column types",
            "rows": len(cleaned),
            "missing_cells": count_missing_cells(cleaned),
            "notes": "Parsed INR strings to float; parsed %Y-%m-%d and %d/%m/%Y timestamps explicitly",
        })

    # Cleaning step 4: remove impossible values (items == 0 and negative distance_km)
    valid_mask = (cleaned["items"] >= 1) & (
        cleaned["distance_km"].isna() | (cleaned["distance_km"] > 0)
    )
    cleaned = cleaned.loc[valid_mask].copy()

    if audit_log is not None:
        audit_log.append({
            "step": "Cleaning step 4: Remove impossible values",
            "rows": len(cleaned),
            "missing_cells": count_missing_cells(cleaned),
            "notes": "Removed rows with items == 0 (25) and distance_km < 0 (15)",
        })

    return cleaned


def validate_cleaned_orders(df: pd.DataFrame) -> None:
    """Run strict post-cleaning assertions required by Part A Task 3."""
    assert df.duplicated().sum() == 0, "Duplicate rows remain after cleaning!"
    assert set(df["city"].unique()) == VALID_CITIES, f"Unexpected cities: {df['city'].unique()}"
    assert (df["items"] >= 1).all(), "Found orders with items < 1!"
    assert (df["distance_km"].dropna() > 0).all(), "Found non-positive distance_km!"
    assert df["order_ts"].notna().all(), "Unparsed NaT timestamps found!"
    min_ts = pd.Timestamp("2026-01-01 00:00")
    max_ts = pd.Timestamp("2026-04-30 23:59")
    assert ((df["order_ts"] >= min_ts) & (df["order_ts"] <= max_ts)).all(), (
        "Timestamps outside [2026-01-01 00:00, 2026-04-30 23:59]!"
    )
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric!"
    assert df["order_value_inr"].notna().all(), "Missing values found in order_value_inr!"


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag IQR outliers on order_value_inr using training-set fences only."""
    train_out = train.copy()
    test_out = test.copy()

    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower_fence)
        | (train_out["order_value_inr"] > upper_fence)
    ).astype(int)
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower_fence)
        | (test_out["order_value_inr"] > upper_fence)
    ).astype(int)

    return train_out, test_out


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute missing numeric values with train medians and weather with train mode."""
    train_imp = train.copy()
    test_imp = test.copy()

    numeric_cols = [
        c for c in train_imp.select_dtypes(include=[np.number]).columns
        if train_imp[c].isna().any() or test_imp[c].isna().any()
    ]
    for col in numeric_cols:
        median_val = float(train_imp[col].median())
        train_imp[col] = train_imp[col].fillna(median_val)
        test_imp[col] = test_imp[col].fillna(median_val)

    weather_mode = str(train_imp["weather"].mode(dropna=True).iloc[0])
    train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
    test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Missing values remain in train_imputed!"
    assert int(test_imp.isna().sum().sum()) == 0, "Missing values remain in test_imputed!"

    return train_imp, test_imp