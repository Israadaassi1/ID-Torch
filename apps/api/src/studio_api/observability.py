"""Prometheus metrics for the API (docs/10-devops-deployment.md §6, FR-14.1).

Exposes request-rate/latency/status counters scraped at GET /metrics. Labels use
the matched *route template* (e.g. /projects/{project_id}/runs), never the raw
path, so per-resource UUIDs don't explode label cardinality.
"""

from contextlib import AbstractContextManager

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.requests import Request
from starlette.responses import Response

REQUESTS = Counter(
    "studio_http_requests_total",
    "Total HTTP requests.",
    ["method", "route", "status"],
)
LATENCY = Histogram(
    "studio_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["method", "route"],
)
# Saturation signal: requests currently being handled. Labeled by method only —
# the matched route isn't known until after dispatch. Rising in-flight with flat
# latency means a pileup the histogram won't reveal until requests complete.
IN_PROGRESS = Gauge(
    "studio_http_requests_in_progress",
    "In-flight HTTP requests.",
    ["method"],
)


def track_in_progress(method: str) -> AbstractContextManager[None]:
    """inc on enter / dec on exit — dec runs even if the request raises."""
    return IN_PROGRESS.labels(method).track_inprogress()


def _route_label(request: Request) -> str:
    """The matched route template, or 'unmatched' for 404s (bounds cardinality)."""
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else "unmatched"


def record_request(request: Request, status_code: int, duration_seconds: float) -> None:
    route = _route_label(request)
    REQUESTS.labels(request.method, route, str(status_code)).inc()
    LATENCY.labels(request.method, route).observe(duration_seconds)


def render_latest() -> Response:
    """Prometheus exposition-format response for the /metrics scrape."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
