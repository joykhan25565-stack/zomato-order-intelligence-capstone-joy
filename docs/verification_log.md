# Verification Log — Zomato Order Intelligence Platform

## 1. Automated API Checks (`tests/api_checks.py`)
```bash
PYTHONPATH=. python tests/api_checks.py
```
Exit Status: `0`
```text
[PASS] Both saved pipelines embed build_features as step 0.
[PASS] GET /, GET /health == {'status': 'ok'}, GET /info returned 200.
[PASS] Invalid bodies (items=0 and missing weather) returned HTTP 422.
[PASS] 5/5 test rows matched offline ETA and cancel-risk pipelines within 1e-9.
[PASS] /support/ask answered grounded query and refused prompt injection.
ALL API CHECKS PASSED (EXIT STATUS 0).
```

## 2. Packaging & Container Verification (`Dockerfile`)
Docker Desktop is not installed or running in this local Windows environment (free-path local Uvicorn execution used instead). The production `Dockerfile` (`python:3.11-slim`, cached `requirements.txt` with CPU PyTorch index, `uvicorn app.main:app --host 0.0.0.0 --port 8000`) and `.dockerignore` are included.

## 3. Release Gates (`mlops/pipeline_gates.py`)

### 3.1 Passing Run (Exit Status `0`)
```bash
PYTHONPATH=. python mlops/pipeline_gates.py
```
```text
=== RELEASE GATES OVERALL STATUS: PASSED ===
[PASS] 1. Data-Quality Gate
   - Passed: 0 missing values, 13 features, binary target, 0 constant features, minority share=0.0654 (>= 0.05).
[PASS] 2. Model Gate
   - Passed: ETA RMSE=8.3974 (43.1% below baseline 14.7496), PR-AUC=0.2563 (>= 2x pos_rate 0.1313), 0 NaNs.
[PASS] 3. Output Gate
   - Passed: cancel-risk labels strictly in {0, 1}, min ETA prediction=31.92 min (> 0).
Exiting with status code (0).
```

### 3.2 Deliberately Failing Run (Exit Status `1`)
```bash
PYTHONPATH=. python mlops/pipeline_gates.py --simulate-constant-feature
```
```text
=== RELEASE GATES OVERALL STATUS: FAILED ===
[FAIL] 1. Data-Quality Gate
   - Constant feature(s) detected with zero variance: ['distance_km'].
[PASS] 2. Model Gate
   - Passed: ETA RMSE=8.3974 (43.1% below baseline 14.7496), PR-AUC=0.2563 (>= 2x pos_rate 0.1313), 0 NaNs.
[PASS] 3. Output Gate
   - Passed: cancel-risk labels strictly in {0, 1}, min ETA prediction=31.92 min (> 0).
Exiting with non-zero status code (1) due to release gate failure.
```

**Minority-Share Threshold Note:** The 5% minority-class share threshold is kept configurable because naturally rare events (such as severe fraud or rare delivery failures occurring at 0.5%-2% base rates) require relaxing the floor so valid training batches are not falsely blocked.

## 4. Structured Logging & Latency Distribution (200 Simulated Requests)
| Metric | Value |
| :--- | :--- |
| Total Predictions Recorded | 200 |
| Total Validation Errors Recorded | 0 |
| Last-100 Cancel Flag Gauge | 0.24 |
| **P50 Latency** | **24.5931 ms** |
| **P95 Latency** | **33.9107 ms** |
| **P99 Latency** | **47.2737 ms** |

**Why P99 Matters More Than Average:** Mean latency hides tail spikes caused by garbage collection or cold cache misses, whereas P99 directly measures the worst-case checkout experience for the slowest 1% of live customer orders.

### 20 Sample Sanitized Log Lines (`logs/predictions.jsonl` — zero PII or raw payloads)
```json
{"timestamp": "2026-12-12T15:03:02.306443+00:00", "model_version": "eta-ridge-v1.0.0", "endpoint": "/predict/eta", "prediction": 53.845475, "confidence": 0.9, "latency_ms": 24.9094}
{"timestamp": "2026-12-12T15:03:02.344625+00:00", "model_version": "cancel-logreg-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.06498, "confidence": 0.93502, "latency_ms": 29.1148}
{"timestamp": "2026-12-12T15:03:02.381368+00:00", "model_version": "eta-ridge-v1.0.0", "endpoint": "/predict/eta", "prediction": 50.378734, "confidence": 0.9, "latency_ms": 27.8282}
{"timestamp": "2026-12-12T15:03:02.416088+00:00", "model_version": "cancel-logreg-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.011417, "confidence": 0.988583, "latency_ms": 26.9224}
{"timestamp": "2026-12-12T15:03:02.452663+00:00", "model_version": "eta-ridge-v1.0.0", "endpoint": "/predict/eta", "prediction": 45.176011, "confidence": 0.9, "latency_ms": 28.2556}
{"timestamp": "2026-12-12T15:03:02.486587+00:00", "model_version": "cancel-logreg-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.037659, "confidence": 0.962341, "latency_ms": 26.3928}
{"timestamp": "2026-12-12T15:03:02.522250+00:00", "model_version": "eta-ridge-v1.0.0", "endpoint": "/predict/eta", "prediction": 63.965949, "confidence": 0.9, "latency_ms": 26.994}
{"timestamp": "2026-12-12T15:03:02.556130+00:00", "model_version": "cancel-logreg-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.058078, "confidence": 0.941922, "latency_ms": 26.3707}
{"timestamp": "2026-12-12T15:03:02.588273+00:00", "model_version": "eta-ridge-v1.0.0", "endpoint": "/predict/eta", "prediction": 70.857366, "confidence": 0.9, "latency_ms": 24.7822}
{"timestamp": "2026-12-12T15:03:02.615489+00:00", "model_version": "cancel-logreg-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.014976, "confidence": 0.985024, "latency_ms": 21.387}
{"timestamp": "2026-12-12T15:03:02.640240+00:00", "model_version": "eta-ridge-v1.0.0", "endpoint": "/predict/eta", "prediction": 63.40909, "confidence": 0.9, "latency_ms": 19.1375}
{"timestamp": "2026-12-12T15:03:02.664229+00:00", "model_version": "cancel-logreg-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.052619, "confidence": 0.947381, "latency_ms": 18.7377}
{"timestamp": "2026-12-12T15:03:02.688154+00:00", "model_version": "eta-ridge-v1.0.0", "endpoint": "/predict/eta", "prediction": 46.188403, "confidence": 0.9, "latency_ms": 18.6723}
{"timestamp": "2026-12-12T15:03:02.715044+00:00", "model_version": "cancel-logreg-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.049728, "confidence": 0.950272, "latency_ms": 20.2614}
{"timestamp": "2026-12-12T15:03:02.739897+00:00", "model_version": "eta-ridge-v1.0.0", "endpoint": "/predict/eta", "prediction": 49.381691, "confidence": 0.9, "latency_ms": 18.8553}
{"timestamp": "2026-12-12T15:03:02.766343+00:00", "model_version": "cancel-logreg-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.102051, "confidence": 0.897949, "latency_ms": 20.5614}
{"timestamp": "2026-12-12T15:03:02.800535+00:00", "model_version": "eta-ridge-v1.0.0", "endpoint": "/predict/eta", "prediction": 60.129524, "confidence": 0.9, "latency_ms": 27.5442}
{"timestamp": "2026-12-12T15:03:02.835132+00:00", "model_version": "cancel-logreg-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.134186, "confidence": 0.865814, "latency_ms": 26.2637}
{"timestamp": "2026-12-12T15:03:02.872093+00:00", "model_version": "eta-ridge-v1.0.0", "endpoint": "/predict/eta", "prediction": 85.155372, "confidence": 0.9, "latency_ms": 29.8568}
{"timestamp": "2026-12-12T15:03:02.907896+00:00", "model_version": "cancel-logreg-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0.014707, "confidence": 0.985293, "latency_ms": 28.4491}
```
