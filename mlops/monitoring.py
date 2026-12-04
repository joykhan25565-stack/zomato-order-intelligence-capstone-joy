"""Structured prediction logging and in-memory telemetry (Counter, Gauge, Latency)."""

from __future__ import annotations
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import numpy as np

LOG_FILE = Path("logs/predictions.jsonl")


class ServiceMonitor:
    def __init__(self, log_path: Path = LOG_FILE) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.total_predictions: int = 0
        self.total_errors: int = 0
        self.recent_cancel_flags: deque[int] = deque(maxlen=100)
        self.latencies_ms: list[float] = []

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def record_prediction(
        self,
        *,
        endpoint: str,
        model_version: str,
        prediction: float | int,
        confidence: float,
        latency_ms: float,
        cancel_flag: bool | None = None,
    ) -> dict:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": round(float(prediction), 6),
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 4),
        }
        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))
            if cancel_flag is not None:
                self.recent_cancel_flags.append(1 if cancel_flag else 0)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return entry

    def snapshot(self) -> dict:
        with self._lock:
            gauge = (
                float(sum(self.recent_cancel_flags) / len(self.recent_cancel_flags))
                if self.recent_cancel_flags
                else 0.0
            )
            arr = np.array(self.latencies_ms, dtype=float) if self.latencies_ms else np.array([0.0])
            return {
                "counters": {
                    "total_predictions": self.total_predictions,
                    "total_errors": self.total_errors,
                },
                "gauges": {
                    "last_100_cancel_flag_share": round(gauge, 4),
                    "window_size": len(self.recent_cancel_flags),
                },
                "latency_ms": {
                    "count": len(self.latencies_ms),
                    "p50": round(float(np.percentile(arr, 50)), 4),
                    "p95": round(float(np.percentile(arr, 95)), 4),
                    "p99": round(float(np.percentile(arr, 99)), 4),
                },
            }


monitor = ServiceMonitor()
