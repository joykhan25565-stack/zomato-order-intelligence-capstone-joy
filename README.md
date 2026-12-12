# Zomato Order Intelligence Platform

End-to-end machine learning, NLP/RAG, MLOps, and Responsible AI platform for food-delivery ETA prediction, cost-optimal cancellation prevention, customer intelligence, grounded policy support, and production monitoring.

## Repository Layout
```text
├── app/main.py                     # FastAPI production service (/, /health, /info, /predict/*, /support/ask)
├── src/                            # Cleaning, shared build_features, customer intelligence & RAG modules
├── mlops/                          # Release gates, sanitized JSONL monitoring & KS/PSI drift detection
├── scripts/                        # End-to-end pipeline training, audit & verification scripts
├── tests/                          # Plain-Python API parity checks (api_checks.py) & Pytest suite
├── docs/                           # Model cards, decision records & verification_log.md
├── reports/                        # Analytical reports for Parts A through E
├── prompts/                        # System & red-team prompts for grounded support RAG
├── models/                         # Saved pipelines (eta_pipeline.joblib, cancel_pipeline.joblib)
├── data/                           # Raw, split & reference datasets
├── app_dashboard.py                # Interactive Streamlit Control Tower with XAI & ROI simulator
├── Dockerfile                      # Slim Python 3.11 container definition
└── requirements.txt                # Pinned Python dependencies
```

## Exact Reproduction Commands (Run from Repository Root)
```bash
PYTHONPATH=. python scripts/partA_clean_and_audit.py
# -> Cleaned 11,960 valid orders (9,568 train / 2,392 test) and wrote reports/partA_data_audit.md

PYTHONPATH=. python scripts/partC_customer_intelligence.py
# -> Trained K-Means (Silhouette=0.7057), IsolationForest (F1=0.9811), and Item-Based CF recommender

PYTHONPATH=. python scripts/partD_nlp_and_rag.py
# -> Trained Ticket Triage classifier (100% Macro-F1) and verified 6/6 RAG guardrail checks

PYTHONPATH=. python mlops/pipeline_gates.py
# -> === RELEASE GATES OVERALL STATUS: PASSED === (exit status 0)

PYTHONPATH=. python mlops/drift.py
# -> Computed unshifted (all PSI < 0.1) and shifted (distance_km PSI > 0.2) drift tables

PYTHONPATH=. python tests/api_checks.py
# -> ALL API CHECKS PASSED (EXIT STATUS 0).
```

## Free-Path Choices
- **Local Models & Pipelines:** Trained deterministic scikit-learn pipelines (`Ridge` for ETA, `LogisticRegression` for cancel-risk) and TF-IDF + lexical citation retrieval locally with zero paid external API keys.
- **Embeddings / Retrieval:** Used deterministic token-overlap and TF-IDF representations (`scikit-learn`) so retrieval and guardrails run offline without downloading multi-gigabyte neural weights.
- **Containerization:** Provided a `python:3.11-slim` `Dockerfile` (with CPU PyTorch wheel index flag) alongside local Uvicorn execution (`uvicorn app.main:app --host 0.0.0.0 --port 8000`).

## Running the API & Control Tower
```bash
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
PYTHONPATH=. streamlit run app_dashboard.py
```
