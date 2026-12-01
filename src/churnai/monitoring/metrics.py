"""In-process request metrics: counts, error rates and latency percentiles.

Latency is kept twice: for all requests together, and per route, so a fast ``/health``
probe can't hide a slow ``/predict``. Requests that run the model also report the time
spent inside it (``model_ms``: the prediction and, for ``/explain``, SHAP), which separates
model cost from HTTP, validation and serialisation overhead.
"""

from __future__ import annotations

import threading
from collections import Counter, defaultdict, deque
from typing import Any

import numpy as np

HTTP_ERROR_STATUS = 400
PERCENTILES = (50, 95, 99)
LATENCY_DECIMALS = 2


def latency_summary(values: list[float] | np.ndarray) -> dict[str, float | int | None]:
    """count, avg, p50/p95/p99 and max in milliseconds (None when there are no values)."""
    latencies = np.asarray(values, dtype=float)
    summary: dict[str, float | int | None] = {"count": int(latencies.size), "avg_ms": None}
    summary.update({f"p{p}_ms": None for p in PERCENTILES})
    summary["max_ms"] = None
    if latencies.size:
        summary["avg_ms"] = round(float(latencies.mean()), LATENCY_DECIMALS)
        for p in PERCENTILES:
            summary[f"p{p}_ms"] = round(float(np.percentile(latencies, p)), LATENCY_DECIMALS)
        summary["max_ms"] = round(float(latencies.max()), LATENCY_DECIMALS)
    return summary


class RequestMetrics:
    """Thread-safe collector. Latency stats cover a rolling window of requests (per route too)."""

    def __init__(self, latency_window: int) -> None:
        self._lock = threading.Lock()
        self._window = latency_window
        self._requests: Counter[str] = Counter()
        self._errors: Counter[str] = Counter()
        self._latencies: deque[float] = deque(maxlen=latency_window)
        self._by_route: defaultdict[str, deque[float]] = defaultdict(self._new_window)
        self._model_by_route: defaultdict[str, deque[float]] = defaultdict(self._new_window)

    def _new_window(self) -> deque[float]:
        return deque(maxlen=self._window)

    def record(
        self, route: str, status_code: int, latency_ms: float, model_ms: float | None = None
    ) -> None:
        with self._lock:
            self._requests[route] += 1
            if status_code >= HTTP_ERROR_STATUS:
                self._errors[route] += 1
            self._latencies.append(latency_ms)
            self._by_route[route].append(latency_ms)
            if model_ms is not None:
                self._model_by_route[route].append(model_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            requests = dict(self._requests)
            errors = dict(self._errors)
            latencies = list(self._latencies)
            by_route = {r: list(v) for r, v in self._by_route.items()}
            model_by_route = {r: list(v) for r, v in self._model_by_route.items()}

        overall = latency_summary(latencies)
        latency = {k: v for k, v in overall.items() if k not in ("count", "max_ms")}
        return {
            "requests_total": sum(requests.values()),
            "errors_total": sum(errors.values()),
            "requests_by_route": requests,
            "errors_by_route": errors,
            "latency": latency,
            "latency_by_route": {r: latency_summary(v) for r, v in sorted(by_route.items())},
            "model_latency_by_route": {r: latency_summary(v) for r, v in sorted(model_by_route.items())},
        }
