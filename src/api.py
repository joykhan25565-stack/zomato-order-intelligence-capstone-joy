"""Unified FastAPI serving layer for the Zomato Order Intelligence Platform (Part E)."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.customer_intelligence import ANOMALY_FEATURES, SEGMENT_FEATURES
from src.features import ALL_FEATURES, engineer_order_features

STATE: dict = {}


class OrderRequest(BaseModel):
    customer_id: int = Field(default=1001, examples=[1001])
    restaurant_id: int = Field(default=1, examples=[1])
    order_ts: str = Field(default="2026-04-15 20:15", examples=["2026-04-15 20:15"])
    city: str = Field(default="Bengaluru", examples=["Bengaluru"])
    items: int = Field(default=3, ge=1, examples=[3])
    order_value_inr: float = Field(default=540.0, gt=0, examples=[540.0])
    distance_km: float = Field(default=4.2, gt=0, examples=[4.2])
    prep_time_min: float = Field(default=18.0, ge=0, examples=[18.0])
    rider_load: float = Field(default=2.0, ge=0, examples=[2.0])
    weather: str = Field(default="clear", examples=["clear"])
    payment_mode: str = Field(default="upi", examples=["upi"])
    promo_used: int = Field(default=1, ge=0, le=1, examples=[1])


class TicketRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=2,
        examples=["My order was delivered cold and items were missing."],
    )


class SupportAskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=2,
        examples=[
            "Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away?"
        ],
    )
    top_k: int = Field(default=3, ge=1, le=5)


def load_artifacts() -> dict:
    """Load all trained Part B, Part C, and Part D models plus reference lookup tables."""
    eta_model = joblib.load("models/eta_regressor.joblib")
    with open("models/eta_metadata.json", "r", encoding="utf-8") as f:
        eta_meta = json.load(f)

    cancel_model = joblib.load("models/cancellation_classifier.joblib")
    with open("models/cancellation_metadata.json", "r", encoding="utf-8") as f:
        cancel_meta = json.load(f)

    segmenter = joblib.load("models/segmentation_model.joblib")
    anomaly_detector = joblib.load("models/anomaly_detector.joblib")
    recommender = joblib.load("models/recommender_model.joblib")
    ticket_clf = joblib.load("models/ticket_classifier.joblib")
    rag_assistant = joblib.load("models/help_center_rag.joblib")

    restaurants_df = pd.read_csv("data/restaurants.csv").set_index("restaurant_id")
    customers_df = pd.read_csv("data/customers.csv").set_index("customer_id")

    train_imp = pd.read_csv("data/train_imputed.csv")
    q1 = float(train_imp["order_value_inr"].quantile(0.25))
    q3 = float(train_imp["order_value_inr"].quantile(0.75))
    iqr = q3 - q1

    return {
        "eta_model": eta_model,
        "eta_meta": eta_meta,
        "cancel_model": cancel_model,
        "cancel_meta": cancel_meta,
        "segmenter": segmenter,
        "anomaly_detector": anomaly_detector,
        "recommender": recommender,
        "ticket_clf": ticket_clf,
        "rag_assistant": rag_assistant,
        "restaurants": restaurants_df,
        "customers": customers_df,
        "lower_fence": q1 - 1.5 * iqr,
        "upper_fence": q3 + 1.5 * iqr,
    }


def score_single_order(req: OrderRequest, bundle: dict) -> dict:
    """Run unified ETA, cancellation-risk, anomaly, and customer-segment inference."""
    restaurants: pd.DataFrame = bundle["restaurants"]
    customers: pd.DataFrame = bundle["customers"]

    if req.restaurant_id in restaurants.index:
        r_row = restaurants.loc[req.restaurant_id]
        r_meta = {
            "cuisine": str(r_row["cuisine"]),
            "rating": float(r_row["rating"]),
            "avg_prep_min": float(r_row["avg_prep_min"]),
            "price_tier": int(r_row["price_tier"]),
        }
    else:
        r_meta = {
            "cuisine": "North Indian",
            "rating": 4.1,
            "avg_prep_min": 18.0,
            "price_tier": 2,
        }

    if req.customer_id in customers.index:
        c_row = customers.loc[req.customer_id]
        c_meta = {
            "monthly_orders": float(c_row["monthly_orders"]),
            "avg_order_value_inr": float(c_row["avg_order_value_inr"]),
            "promo_share": float(c_row["promo_share"]),
            "late_night_share": float(c_row["late_night_share"]),
        }
    else:
        c_meta = {
            "monthly_orders": 6.0,
            "avg_order_value_inr": 450.0,
            "promo_share": 0.35,
            "late_night_share": 0.15,
        }

    is_outlier = int(
        (req.order_value_inr < bundle["lower_fence"])
        or (req.order_value_inr > bundle["upper_fence"])
    )

    row_dict = {
        "order_ts": req.order_ts,
        "city": req.city.strip().title().replace("Bangalore", "Bengaluru"),
        "items": req.items,
        "order_value_inr": req.order_value_inr,
        "distance_km": req.distance_km,
        "prep_time_min": req.prep_time_min,
        "rider_load": req.rider_load,
        "weather": req.weather.strip().lower(),
        "payment_mode": req.payment_mode.strip().lower(),
        "promo_used": req.promo_used,
        "is_value_outlier": is_outlier,
        **r_meta,
        **c_meta,
    }

    feat_df = engineer_order_features(pd.DataFrame([row_dict]))
    X_pred = feat_df[ALL_FEATURES]

    # 1. ETA Prediction + 90% prediction interval
    eta_pred = float(bundle["eta_model"].predict(X_pred)[0])
    res_std = float(bundle["eta_meta"]["residual_std_min"])
    eta_low = max(5.0, eta_pred - 1.645 * res_std)
    eta_high = eta_pred + 1.645 * res_std

    # 2. Calibrated Cancellation Probability & Cost-Optimal Decision
    cancel_prob = float(bundle["cancel_model"].predict_proba(X_pred)[0, 1])
    opt_th = float(bundle["cancel_meta"]["optimal_threshold"])
    high_risk = bool(cancel_prob >= opt_th)

    # 3. Unsupervised Order Anomaly Detection (single forward pass)
    X_anom = feat_df[ANOMALY_FEATURES].to_numpy(dtype=float)
    raw_anom = float(bundle["anomaly_detector"].decision_function(X_anom)[0])
    anom_score = -raw_anom
    is_anomaly = bool(raw_anom < 0.0)

    # 4. Customer Persona Segmentation
    seg_out = bundle["segmenter"].predict(pd.DataFrame([c_meta])[SEGMENT_FEATURES])
    persona = str(seg_out["persona"].iloc[0])

    return {
        "eta_minutes": round(eta_pred, 2),
        "eta_interval_90_min": [round(eta_low, 1), round(eta_high, 1)],
        "cancellation_probability": round(cancel_prob, 4),
        "cancellation_threshold": opt_th,
        "high_cancellation_risk": high_risk,
        "recommended_ops_action": (
            "Trigger automated COD/order confirmation & priority rider lock"
            if high_risk
            else "Standard automated dispatch"
        ),
        "is_anomalous_order": is_anomaly,
        "anomaly_score": round(anom_score, 4),
        "customer_persona": persona,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE.clear()
    STATE.update(load_artifacts())
    yield
    STATE.clear()


app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    description="Unified real-time inference for ETA, Cancellation Risk, Anomaly Detection, Recommendations, and Grounded Support RAG.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_bundle() -> dict:
    if not STATE:
        STATE.update(load_artifacts())
    return STATE


@app.get("/health")
def health_check() -> dict:
    _get_bundle()
    loaded_models = [
        "eta_regressor",
        "cancellation_classifier",
        "segmentation_model",
        "anomaly_detector",
        "recommender_model",
        "ticket_classifier",
        "help_center_rag",
    ]
    return {
        "status": "healthy",
        "loaded_models_count": len(loaded_models),
        "loaded_models": loaded_models,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/predict/order")
def predict_order(request: OrderRequest) -> dict:
    bundle = _get_bundle()
    try:
        return score_single_order(request, bundle)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction error: {exc}") from exc


@app.get("/recommend/{user_id}")
def recommend_restaurants(user_id: int, top_n: int = 5) -> dict:
    if top_n < 1 or top_n > 20:
        raise HTTPException(status_code=422, detail="top_n must be between 1 and 20")
    bundle = _get_bundle()
    recs = bundle["recommender"].recommend(user_id=user_id, top_n=top_n)
    return {
        "user_id": user_id,
        "top_n": top_n,
        "recommendations": recs,
    }


@app.post("/support/triage")
def triage_ticket(request: TicketRequest) -> dict:
    bundle = _get_bundle()
    clf = bundle["ticket_clf"]
    pred_cat = str(clf.predict([request.text])[0])
    probs = clf.predict_proba([request.text])[0]
    classes = [str(c) for c in clf.classes_]
    prob_map = {cls_name: round(float(p), 4) for cls_name, p in zip(classes, probs)}
    return {
        "predicted_category": pred_cat,
        "confidence": round(float(np.max(probs)), 4),
        "class_probabilities": prob_map,
    }


@app.post("/support/ask")
def ask_help_center(request: SupportAskRequest) -> dict:
    bundle = _get_bundle()
    res = bundle["rag_assistant"].answer(request.question, top_k=request.top_k)
    return {
        "status": res["status"],
        "answer": res["answer"],
        "citations": res["citations"],
        "top_similarity_score": res["top_score"],
    }