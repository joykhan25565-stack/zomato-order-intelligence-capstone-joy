"""Data and Prediction Drift Monitor (KS-Test and Population Stability Index)."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_DRIFT_FEATURES = [
    ("items", True),
    ("order_value_inr", True),
    ("distance_km", True),
    ("prep_time_min", False),
    ("rider_load", False),
    ("promo_used", True),
]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def classify_psi(psi_val: float) -> str:
    if psi_val < 0.10:
        return "no drift"
    if psi_val <= 0.20:
        return "monitor"
    return "significant drift"


def compute_numeric_psi_and_ks(ref_s: pd.Series, cur_s: pd.Series) -> dict:
    ref = pd.to_numeric(ref_s, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(cur_s, errors="coerce").dropna().to_numpy(dtype=float)
    ks_res = ks_2samp(ref, cur)
    unique_edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, 11)))
    if len(unique_edges) <= 2:
        return {
            "bins_used": 1,
            "ks_stat": round(float(ks_res.statistic), 4),
            "ks_pvalue": round(float(ks_res.pvalue), 4),
            "psi": 0.0,
            "status": "no drift",
        }
    edges = unique_edges.copy()
    edges[0], edges[-1] = -np.inf, np.inf
    exp_counts, _ = np.histogram(ref, bins=edges)
    act_counts, _ = np.histogram(cur, bins=edges)
    exp_share = (exp_counts / len(ref)) + 1e-4
    act_share = (act_counts / len(cur)) + 1e-4
    exp_share /= np.sum(exp_share)
    act_share /= np.sum(act_share)
    psi = float(np.sum((act_share - exp_share) * np.log(act_share / exp_share)))
    return {
        "bins_used": int(len(edges) - 1),
        "ks_stat": round(float(ks_res.statistic), 4),
        "ks_pvalue": round(float(ks_res.pvalue), 4),
        "psi": round(psi, 4),
        "status": classify_psi(psi),
    }


def compute_weather_psi(ref_w: pd.Series, cur_w: pd.Series) -> dict:
    r_clean = ref_w.fillna("missing").replace({"": "missing"}).astype(str)
    c_clean = cur_w.fillna("missing").replace({"": "missing"}).astype(str)
    exp_s = np.array([float((r_clean == c).mean()) + 1e-4 for c in WEATHER_CATEGORIES])
    act_s = np.array([float((c_clean == c).mean()) + 1e-4 for c in WEATHER_CATEGORIES])
    exp_s /= np.sum(exp_s)
    act_s /= np.sum(act_s)
    psi = float(np.sum((act_s - exp_s) * np.log(act_s / exp_s)))
    return {"bins_used": 4, "psi": round(psi, 4), "status": classify_psi(psi)}


def build_shifted_test(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0
    w_norm = shifted["weather"].fillna("missing").replace({"": "missing"}).astype(str)
    target_heavy = int(round(0.25 * len(shifted)))
    n_to_relabel = max(0, target_heavy - int((w_norm == "heavy_rain").sum()))
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(np.where(w_norm != "heavy_rain")[0], size=n_to_relabel, replace=False)
    w_new = w_norm.to_numpy(dtype=object)
    w_new[chosen_idx] = "heavy_rain"
    shifted["weather"] = [np.nan if v == "missing" else v for v in w_new]
    return shifted


def evaluate_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, is_feat in NUMERIC_DRIFT_FEATURES:
        res = compute_numeric_psi_and_ks(ref_df[col], cur_df[col])
        rows.append({
            "Feature": col,
            "Model Feature": "yes" if is_feat else "not a model feature",
            "Bins Used": res["bins_used"],
            "KS Statistic": f"{res['ks_stat']:.4f}",
            "KS p-value": f"{res['ks_pvalue']:.4f}",
            "PSI": res["psi"],
            "Status": res["status"],
        })
    w_res = compute_weather_psi(ref_df["weather"], cur_df["weather"])
    rows.append({
        "Feature": "weather (4 categories)",
        "Model Feature": "yes",
        "Bins Used": 4,
        "KS Statistic": "N/A (categorical)",
        "KS p-value": "N/A (categorical)",
        "PSI": w_res["psi"],
        "Status": w_res["status"],
    })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tr = pd.read_csv("data/train.csv")
    te = pd.read_csv("data/test.csv")
    sh = build_shifted_test(te, seed=42)
    print("=== (a) Unshifted Reference Train vs Test Drift ===")
    print(evaluate_drift(tr, te).to_string(index=False))
    print("\n=== (b) Shifted Reference Train vs Shifted Test Drift ===")
    print(evaluate_drift(tr, sh).to_string(index=False))
