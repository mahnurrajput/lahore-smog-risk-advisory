"""Prometheus metrics for the Flask API (Module 10.1).

Every metric has a `model_version` label, so a dashboard can compare the champion with the
model before it. Labels never contain input values: `path` is the matched route
("/predict"), or "unmatched" for 404s, so a client cannot create endless label values.

The API runs one gunicorn worker (see docker/Dockerfile.api), so the default registry is
correct. With more workers, prometheus_client's multiprocess mode would be needed.
"""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS = Counter(
    "requests_total", "All HTTP requests", ["method", "path", "status", "model_version"]
)
ERRORS = Counter(
    "errors_total", "Requests that failed on the server (HTTP 5xx)", ["path", "model_version"]
)
INVALID_REQUESTS = Counter(
    "invalid_requests_total", "Requests refused as invalid input (HTTP 400)", ["model_version"]
)
LATENCY = Histogram(
    "request_latency_seconds",
    "Time to answer a request",
    ["path", "model_version"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)


def record_request(method, path, status, seconds, model_version):
    """Count one finished request."""
    REQUESTS.labels(method, path, str(status), model_version).inc()
    LATENCY.labels(path, model_version).observe(seconds)
    if status >= 500:
        ERRORS.labels(path, model_version).inc()


def record_invalid(model_version):
    INVALID_REQUESTS.labels(model_version).inc()


def render():
    """Body and content type for GET /metrics."""
    return generate_latest(), CONTENT_TYPE_LATEST
