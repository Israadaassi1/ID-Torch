"""Metrics, error reporting and traces for the API (docs/10-devops-deployment.md §6).

Three signals, wired independently so a deployment can take as much as it has
somewhere to send (FR-14.1, R8.2):

- **Metrics** — always on. Request-rate/latency/status counters scraped at
  GET /metrics. Labels use the matched *route template* (e.g.
  /projects/{project_id}/runs), never the raw path, so per-resource UUIDs
  don't explode label cardinality.
- **Sentry** — on when `sentry_dsn` is set, off when it isn't, the same
  degrade mode as `smtp_host`. Errors only; see `_sentry_options`.
- **OpenTelemetry traces** — on when `otel_exporter_endpoint` is set. Empty
  installs no tracer provider at all, so an untraced deployment pays nothing
  beyond one `if` per request in `annotate_request_id`.

All three are correlated by the one request id `logging.py` already puts in
every log line: there is no second id to reconcile.
"""

from contextlib import AbstractContextManager
from typing import Any

import sentry_sdk
from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.celery import CeleryInstrumentor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.resources import (
    DEPLOYMENT_ENVIRONMENT,
    SERVICE_NAME,
    SERVICE_VERSION,
    Resource,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.types import Event, Hint
from starlette.requests import Request
from starlette.responses import Response

from studio_api import __version__
from studio_api.settings import Settings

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

# Set by configure_sentry/configure_tracing. annotate_request_id runs on every
# request, so it checks these rather than asking the SDKs whether they are live.
_sentry_enabled = False
_tracing_enabled = False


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


# Request headers an error report may carry off the host. An allow-list, not a
# deny-list, for the reason sandbox_env.py gives: a deny-list by name misses
# what it doesn't recognise — the next proxy or client to forward a credential
# under a header we never thought of. Authorization and Cookie are the obvious
# ones; "x-studio-internal-token" is the one that gets added later and leaks.
_SAFE_HEADERS = frozenset(
    {
        "accept",
        "accept-encoding",
        "accept-language",
        "content-length",
        "content-type",
        "host",
        "user-agent",
        "x-request-id",
    }
)


def scrub_event(event: Event, _hint: Hint) -> Event:
    """Drop credential-bearing parts of the request before the event is sent."""
    request: Any = event.get("request")
    if isinstance(request, dict):
        headers = request.get("headers")
        if isinstance(headers, dict):
            request["headers"] = {k: v for k, v in headers.items() if k.lower() in _SAFE_HEADERS}
        # query_string is not incidental here: the GitHub OAuth callback carries
        # an authorization `code` in it, and a refresh carries a token in the
        # body. None of it helps debugging a traceback.
        for part in ("cookies", "data", "query_string"):
            request.pop(part, None)
    return event


def _sentry_options(settings: Settings) -> dict[str, Any]:
    """Sentry init kwargs. Split out so tests can assert the posture without a DSN."""
    return {
        "dsn": settings.sentry_dsn,
        # Both tags point at something real: STUDIO_ENV and the version in
        # studio_api/__init__.py, so an issue names a release you can check out.
        "environment": settings.env,
        "release": f"studio-api@{__version__}",
        "integrations": [FastApiIntegration()],
        # Errors only — traces are OpenTelemetry's job below. Sampling the same
        # requests into two backends buys two half-pictures.
        "traces_sample_rate": 0.0,
        "send_default_pii": False,
        # The expensive leak is not the headers, it's the frame locals: any
        # traceback through settings.py or db.py holds database_url (password
        # inside it) and jwt_secret as ordinary locals, and no name-based filter
        # would recognise either value.
        "include_local_variables": False,
        "max_request_body_size": "never",
        "before_send": scrub_event,
    }


def configure_sentry(settings: Settings) -> bool:
    """Install Sentry error reporting; returns whether it was enabled."""
    global _sentry_enabled
    if not settings.sentry_dsn:
        return False
    sentry_sdk.init(**_sentry_options(settings))
    _sentry_enabled = True
    return True


def otel_resource(settings: Settings, service_name: str = "studio-api") -> Resource:
    """Resource attributes every span is tagged with.

    `service_name` separates the API from the workers in the trace backend:
    both emit spans for the same request (the API's handler, then the task the
    worker runs for it), and a single service name would make "which process
    was slow?" unanswerable.
    """
    return Resource.create(
        {
            SERVICE_NAME: service_name,
            SERVICE_VERSION: __version__,
            DEPLOYMENT_ENVIRONMENT: settings.env,
        }
    )


def _build_provider(settings: Settings, service_name: str) -> TracerProvider:
    """A provider exporting to the configured OTLP endpoint. Callers check the
    endpoint is non-empty first; this never decides whether tracing is on."""
    provider = TracerProvider(resource=otel_resource(settings, service_name))
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_exporter_endpoint))
    )
    return provider


def configure_tracing(app: FastAPI, settings: Settings) -> bool:
    """Install the tracer provider and instrumentation; returns whether it was enabled.

    An empty endpoint installs nothing — not a no-op exporter, no provider at
    all — so the global tracer provider stays the API's own no-op default and
    untraced deployments keep today's cost profile exactly.
    """
    global _tracing_enabled
    if not settings.otel_exporter_endpoint:
        return False
    provider = _build_provider(settings, "studio-api")
    trace.set_tracer_provider(provider)
    # /metrics and /health are scraped every few seconds by Prometheus and the
    # orchestrator's probes; tracing them would be most of the trace volume and
    # none of the insight.
    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=provider, excluded_urls="/metrics,/api/v1/health"
    )
    # No engine= argument: db.py builds its AsyncEngine lazily on first use, so
    # there is nothing to hand over here. Instrumenting the module patches
    # create_async_engine itself, which also covers the engines the Celery
    # workers build in their own processes.
    SQLAlchemyInstrumentor().instrument(tracer_provider=provider)
    _tracing_enabled = True
    return True


def configure_worker_tracing(settings: Settings) -> bool:
    """Install tracing inside a Celery worker process; returns whether it was enabled.

    Separate from `configure_tracing` for two reasons, both of which bite if
    ignored:

    **It must run after the fork, not at import.** A `BatchSpanProcessor` owns a
    background export thread, and `fork()` does not carry threads into the
    child — instrument the parent and every worker child would collect spans
    into a queue nothing ever drains. `celery_app.py` therefore calls this from
    the `worker_process_init` signal, which fires inside each child.

    **It is what actually links an API request to the task it queued.**
    `CeleryInstrumentor` injects the trace context into the task message on
    publish and extracts it on consume, so the worker's span becomes a child of
    the request's span rather than an unrelated root — the "API→Celery span
    links" docs/10 §6 promises, which the FastAPI and SQLAlchemy
    instrumentations alone do not provide.

    Tagged as a different service than the API so the two are distinguishable
    in the trace backend while still sharing one trace.
    """
    global _tracing_enabled
    if not settings.otel_exporter_endpoint:
        return False
    provider = _build_provider(settings, "studio-worker")
    trace.set_tracer_provider(provider)
    # The celery instrumentation ships no typed __init__, same situation as
    # celery itself (see pyproject's mypy overrides). Suppressed on this line
    # only, rather than relaxing strictness for the whole file.
    CeleryInstrumentor().instrument(tracer_provider=provider)  # type: ignore[no-untyped-call]
    # Same reasoning as the API path: patching the module covers the engine the
    # worker builds lazily in its own process.
    SQLAlchemyInstrumentor().instrument(tracer_provider=provider)
    _tracing_enabled = True
    return True


def annotate_request_id(request_id: str) -> None:
    """Carry the log's request_id onto the active span and the Sentry scope.

    The same value logging.py stamps on every line and the middleware returns in
    x-request-id, so a span or a Sentry issue is enough to find the log lines —
    no second correlation id to keep in sync.
    """
    if _tracing_enabled:
        trace.get_current_span().set_attribute("studio.request_id", request_id)
    if _sentry_enabled:
        sentry_sdk.set_tag("request_id", request_id)
