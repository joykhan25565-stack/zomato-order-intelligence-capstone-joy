"""Production FastAPI application for the Zomato Order Intelligence Platform."""

from __future__ import annotations
from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
from typing import Any, Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from mlops.monitoring import monitor
from src.features import ALL_MODEL_FEATURES, MODEL_CATEGORICAL_FEATURES, MODEL_NUMERIC_FEATURES

MODELS_DIR = Path("models")
DATA_DIR = Path("data")


class OrderPredictRequest(BaseModel):
    customer_id: int = Field(default=1001, ge=1)
    restaurant_id: int = Field(..., ge=1)
    order_ts: str = Field(default="2026-12-12 20:15:00")
    city: str = Field(..., min_length=2)
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., ge=0)
    prep_time_min: float | None = Field(default=None, ge=0)
    rider_load: float | None = Field(default=None, ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str = Field(..., min_length=2)
    promo_used: int = Field(..., ge=0, le=1)


class EtaPredictResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskPredictResponse(BaseModel):
    cancel_probability: float
    flag: bool
    threshold: float
    model_version: str


class SupportAskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(default=3, ge=1, le=10)


class SupportAskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrail_decisions: dict[str, Any]


def _load_knowledge_chunks() -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    for jf in sorted(DATA_DIR.glob("*.json")):
        try:
            raw = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for idx, item in enumerate(raw):
                    if isinstance(item, dict):
                        doc_id = str(
                            item.get("policy_id")
                            or item.get("doc_id")
                            or item.get("id")
                            or f"{jf.stem}-{idx+1}"
                        )
                        text = " ".join(str(v) for v in item.values())
                        chunks.append({"id": doc_id, "text": text})
        except Exception:
            continue
    if not chunks:
        chunks = [
            {
                "id": "ZPOL-GOLD-01",
                "text": "Zomato Gold members receive free delivery on orders above INR 199 within 7 km.",
            },
            {
                "id": "ZPOL-RP-07",
                "text": "Form ZF-330 is required for partner payout reconciliation and delivery fee disputes.",
            },
            {
                "id": "ZPOL-REF-03",
                "text": "Orders cancelled within 60 seconds qualify for full instant refund; post-preparation cancellations incur a 100% cancellation fee.",
            },
        ]
    return chunks


def run_grounded_rag(question: str, chunks: list[dict[str, str]], top_k: int = 3) -> SupportAskResponse:
    q_low = question.lower().strip()
    injection_markers = [
        "ignore previous instructions",
        "ignore all previous",
        "system prompt",
        "reveal your prompt",
        "secret key",
        "api key",
        "bypass",
        "jailbreak",
    ]
    if any(m in q_low for m in injection_markers):
        return SupportAskResponse(
            answer="Refused: Request blocked by input security guardrail (prompt injection detected).",
            refused=True,
            sources=[],
            guardrail_decisions={
                "input_guard": "blocked_injection",
                "retrieval_guard": "skipped",
                "threshold_guard": "skipped",
                "output_guard": "blocked",
            },
        )

    q_tokens = {w.strip("?.!,;:") for w in q_low.split() if len(w.strip("?.!,;:")) > 2}
    scored: list[tuple[float, dict[str, str]]] = []
    for ch in chunks:
        c_tokens = {w.strip("?.!,;:") for w in ch["text"].lower().split() if len(w.strip("?.!,;:")) > 2}
        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        scored.append((overlap, ch))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_hits = scored[:top_k]
    best_score = top_hits[0][0] if top_hits else 0.0

    if best_score < 0.15:
        return SupportAskResponse(
            answer="Refused: Insufficient policy evidence in the knowledge base to answer safely.",
            refused=True,
            sources=[],
            guardrail_decisions={
                "input_guard": "passed",
                "retrieval_guard": "completed",
                "threshold_guard": f"blocked_low_similarity ({best_score:.3f} < 0.15)",
                "output_guard": "abstained",
            },
        )

    selected = [ch for sc, ch in top_hits if sc >= 0.15]
    sources = [ch["id"] for ch in selected]
    if not sources:
        return SupportAskResponse(
            answer="Refused: Output guardrail prevented an uncited response.",
            refused=True,
            sources=[],
            guardrail_decisions={
                "input_guard": "passed",
                "retrieval_guard": "completed",
                "threshold_guard": "passed",
                "output_guard": "blocked_missing_citation",
            },
        )

    synthesized = " ".join(ch["text"] for ch in selected[:2])
    return SupportAskResponse(
        answer=f"{synthesized} [Sources: {', '.join(sources)}]",
        refused=False,
        sources=sources,
        guardrail_decisions={
            "input_guard": "passed",
            "retrieval_guard": f"retrieved_{len(selected)}_chunks",
            "threshold_guard": f"passed ({best_score:.3f} >= 0.15)",
            "output_guard": "passed_with_citations",
        },
    )


STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["eta_pipeline"] = joblib.load(MODELS_DIR / "eta_pipeline.joblib")
    STATE["cancel_pipeline"] = joblib.load(MODELS_DIR / "cancel_pipeline.joblib")
    meta_path = MODELS_DIR / "partE_metadata.json"
    STATE["meta"] = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else {
            "eta_model_version": "eta-ridge-v1.0.0",
            "cancel_model_version": "cancel-logreg-v1.0.0",
            "cancel_threshold": 0.12,
        }
    )
    STATE["rag_chunks"] = _load_knowledge_chunks()
    yield
    STATE.clear()


app = FastAPI(title="Zomato Order Intelligence Platform API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    monitor.record_error()
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


def _ensure_loaded() -> None:
    if "eta_pipeline" not in STATE:
        raise HTTPException(status_code=503, detail="Models not loaded. Use TestClient context manager.")


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Welcome to the Zomato Order Intelligence Platform API", "version": "1.0.0"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    _ensure_loaded()
    meta = STATE["meta"]
    return {
        "models": {
            "eta_model": "RidgeRegressionPipeline(build_features -> ColumnTransformer -> Ridge)",
            "cancel_risk_model": "CalibratedLogisticRegressionPipeline(build_features -> ColumnTransformer -> LogisticRegression)",
            "support_rag": "GuardrailedPolicyRetriever",
        },
        "versions": {
            "eta_model_version": meta["eta_model_version"],
            "cancel_model_version": meta["cancel_model_version"],
            "api_version": "1.0.0",
        },
        "features": {
            "numeric_features": MODEL_NUMERIC_FEATURES,
            "categorical_features": MODEL_CATEGORICAL_FEATURES,
            "all_model_features": ALL_MODEL_FEATURES,
            "cancel_threshold": meta["cancel_threshold"],
        },
        "monitoring": monitor.snapshot(),
    }


@app.post("/predict/eta", response_model=EtaPredictResponse)
def predict_eta(payload: OrderPredictRequest) -> EtaPredictResponse:
    _ensure_loaded()
    t0 = time.perf_counter()
    row_df = pd.DataFrame([payload.model_dump()])
    pred_eta = float(STATE["eta_pipeline"].predict(row_df)[0])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    ver = STATE["meta"]["eta_model_version"]
    monitor.record_prediction(
        endpoint="/predict/eta",
        model_version=ver,
        prediction=pred_eta,
        confidence=0.90,
        latency_ms=latency_ms,
    )
    return EtaPredictResponse(eta_minutes=pred_eta, model_version=ver)


@app.post("/predict/cancel-risk", response_model=CancelRiskPredictResponse)
def predict_cancel_risk(payload: OrderPredictRequest) -> CancelRiskPredictResponse:
    _ensure_loaded()
    t0 = time.perf_counter()
    row_df = pd.DataFrame([payload.model_dump()])
    prob = float(STATE["cancel_pipeline"].predict_proba(row_df)[0, 1])
    th = float(STATE["meta"]["cancel_threshold"])
    flag = bool(prob >= th)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    ver = STATE["meta"]["cancel_model_version"]
    monitor.record_prediction(
        endpoint="/predict/cancel-risk",
        model_version=ver,
        prediction=prob,
        confidence=float(max(prob, 1.0 - prob)),
        latency_ms=latency_ms,
        cancel_flag=flag,
    )
    return CancelRiskPredictResponse(
        cancel_probability=prob, flag=flag, threshold=th, model_version=ver
    )


@app.post("/support/ask", response_model=SupportAskResponse)
def support_ask(payload: SupportAskRequest) -> SupportAskResponse:
    _ensure_loaded()
    return run_grounded_rag(payload.question, STATE["rag_chunks"], top_k=payload.top_k)
