"""Prometheus metrics. Defined once at import so multiple app instances share the registry."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "hcr_http_requests_total",
    "HTTP requests handled",
    ["method", "path", "status"],
)
HTTP_DURATION = Histogram(
    "hcr_http_request_duration_seconds",
    "HTTP request duration",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)
PREDICTIONS = Counter(
    "hcr_predictions_total",
    "Recognition requests",
    ["mode", "status"],
)
PREDICTION_CONFIDENCE = Histogram(
    "hcr_prediction_confidence",
    "Mean per-token confidence of predictions",
    ["mode"],
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)
FEEDBACK = Counter("hcr_feedback_total", "Feedback submissions", ["rating"])
JOBS = Counter("hcr_jobs_total", "Async job transitions", ["status"])
JOBS_QUEUED = Gauge("hcr_jobs_queued", "Jobs currently queued")
RATE_LIMITED = Counter("hcr_rate_limited_total", "Requests rejected by the rate limiter", ["tier"])
