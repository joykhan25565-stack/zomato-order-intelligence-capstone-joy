# Architecture & MLOps Decision Records

## ADR-001: Embed `build_features` Inside Serialized Joblib Pipelines
- **Context:** Separate feature code in training scripts and FastAPI endpoints risks training-serving skew.
- **Decision:** Wrap `build_features` in `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as step 0 of `eta_pipeline.joblib` and `cancel_pipeline.joblib`.
- **Consequence:** Exact `1e-9` parity between offline evaluation and live API serving.

## ADR-002: Exclude Post-Order Features (`prep_time_min`, `rider_load`) from Inference Models
- **Context:** Actual kitchen prep duration and mid-trip rider load are unavailable at checkout.
- **Decision:** Exclude both from `ALL_MODEL_FEATURES` while continuing to monitor them in `mlops/drift.py`.
- **Consequence:** Zero checkout-time leakage and safe API inference when optional telemetry is omitted.

## ADR-003: Zero-Identifier Sanitized Prediction Logging
- **Context:** Production SLO monitoring requires latency and drift telemetry without risking customer PII exposure.
- **Decision:** Omit `customer_id`, `restaurant_id`, `city`, and raw request bodies from `logs/predictions.jsonl`.
- **Consequence:** Zero re-identification risk while preserving full latency and drift observability.

## Risk Register
| Risk ID | Risk Description | Likelihood | Impact | Mitigation |
| :--- | :--- | :---: | :---: | :--- |
| R-01 | Monsoon weather shift degrades ETA and cancel-risk calibration | Medium | High | Automated `PSI > 0.20` + `KS p < 0.01` retraining trigger |
| R-02 | Geographic selection-rate disparity across cities | Medium | Medium | Quarterly fairness audit + human-in-the-loop band review |
| R-03 | Prompt injection against `/support/ask` | Medium | High | Multi-stage input, retrieval, threshold, and citation guardrails |
