"""Sentry and OpenTelemetry wiring (R8.2, docs/10 §6).

These tests never reach the network: the enabled Sentry path is asserted through
`_sentry_options` rather than by calling `sentry_sdk.init` with a live DSN, and
the enabled trace path exports into an in-memory exporter.
"""

import sentry_sdk
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from studio_api import __version__, observability
from studio_api.main import create_app
from studio_api.settings import Settings

# What a real error report's request looks like: a couple of harmless headers
# next to several that carry a credential, including one nobody would have
# thought to add to a deny-list.
EVENT = {
    "message": "boom",
    "request": {
        "url": "http://api/api/v1/auth/github/callback",
        "method": "GET",
        "headers": {
            "Content-Type": "application/json",
            "User-Agent": "studio-web/1.0",
            "Authorization": "Bearer eyJhbGciOi.payload.sig",
            "Cookie": "studio_refresh=abc123",
            "X-Api-Key": "sk-live-xxx",
            "X-Studio-Internal-Token": "internal-xxx",
        },
        "cookies": {"studio_refresh": "abc123"},
        "query_string": "code=gho_oauthcode&state=nonce",
        "data": {"refresh_token": "rt_xxx"},
    },
}


def _settings(**overrides: str) -> Settings:
    return Settings(jwt_secret="x" * 32, **overrides)


def test_blank_dsn_configures_no_sentry_client() -> None:
    assert observability.configure_sentry(_settings(sentry_dsn="")) is False
    assert not sentry_sdk.get_client().is_active()


def test_blank_endpoint_installs_no_tracer_provider() -> None:
    app = create_app()
    assert observability.configure_tracing(app, _settings(otel_exporter_endpoint="")) is False
    # Not a no-op provider of our own: the global one is left untouched, so an
    # untraced deployment keeps the API's default (and its zero cost).
    assert not isinstance(trace.get_tracer_provider(), TracerProvider)


def test_sentry_options_do_not_opt_into_pii_or_frame_locals() -> None:
    options = observability._sentry_options(_settings(sentry_dsn="https://k@example/1", env="prod"))

    assert options["dsn"] == "https://k@example/1"
    assert options["send_default_pii"] is False
    # Frame locals are the real leak: a traceback through settings.py carries
    # database_url and jwt_secret as ordinary local variables.
    assert options["include_local_variables"] is False
    assert options["max_request_body_size"] == "never"
    assert options["before_send"] is observability.scrub_event
    # Errors only — tracing is OTLP's job.
    assert options["traces_sample_rate"] == 0.0


def test_sentry_release_and_environment_point_at_real_values() -> None:
    options = observability._sentry_options(_settings(sentry_dsn="https://k@example/1", env="prod"))

    assert options["environment"] == "prod"
    assert options["release"] == f"studio-api@{__version__}"


def test_sentry_uses_the_fastapi_integration() -> None:
    options = observability._sentry_options(_settings(sentry_dsn="https://k@example/1"))

    assert any(type(i).__name__ == "FastApiIntegration" for i in options["integrations"])


def test_scrub_event_keeps_only_allow_listed_headers() -> None:
    scrubbed = observability.scrub_event(dict(EVENT), {})  # type: ignore[arg-type]

    headers = scrubbed["request"]["headers"]
    assert headers == {"Content-Type": "application/json", "User-Agent": "studio-web/1.0"}


def test_scrub_event_drops_cookies_body_and_query_string() -> None:
    scrubbed = observability.scrub_event(dict(EVENT), {})  # type: ignore[arg-type]

    request = scrubbed["request"]
    # The OAuth callback's `code` lives in the query string and a refresh token
    # in the body; neither helps debug a traceback.
    for part in ("cookies", "data", "query_string"):
        assert part not in request
    assert request["url"] == "http://api/api/v1/auth/github/callback"


def test_scrub_event_passes_through_an_event_with_no_request() -> None:
    assert observability.scrub_event({"message": "boom"}, {}) == {  # type: ignore[arg-type]
        "message": "boom"
    }


def test_otel_resource_identifies_the_service_and_release() -> None:
    attributes = observability.otel_resource(_settings(env="staging")).attributes

    assert attributes["service.name"] == "studio-api"
    assert attributes["service.version"] == __version__
    assert attributes["deployment.environment"] == "staging"


def test_annotate_request_id_tags_the_active_span(monkeypatch) -> None:
    """The log's request_id has to land on the span — one id across all signals."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(observability, "_tracing_enabled", True)

    with provider.get_tracer(__name__).start_as_current_span("request"):
        observability.annotate_request_id("0123456789abcdef")

    (span,) = exporter.get_finished_spans()
    assert span.attributes is not None
    assert span.attributes["studio.request_id"] == "0123456789abcdef"


def test_annotate_request_id_is_inert_when_nothing_is_configured(monkeypatch) -> None:
    tagged: list[tuple[str, str]] = []
    monkeypatch.setattr(observability, "_tracing_enabled", False)
    monkeypatch.setattr(observability, "_sentry_enabled", False)
    monkeypatch.setattr(sentry_sdk, "set_tag", lambda k, v: tagged.append((k, v)))

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with provider.get_tracer(__name__).start_as_current_span("request"):
        observability.annotate_request_id("0123456789abcdef")

    assert tagged == []
    (span,) = exporter.get_finished_spans()
    assert not span.attributes


def test_annotate_request_id_tags_the_sentry_scope(monkeypatch) -> None:
    tagged: list[tuple[str, str]] = []
    monkeypatch.setattr(observability, "_sentry_enabled", True)
    monkeypatch.setattr(sentry_sdk, "set_tag", lambda k, v: tagged.append((k, v)))

    observability.annotate_request_id("0123456789abcdef")

    assert tagged == [("request_id", "0123456789abcdef")]


def test_create_app_installs_both_sinks(monkeypatch) -> None:
    """Guards the failure mode of a configure_* that exists but nobody calls."""
    called: list[str] = []

    def fake_sentry(settings: Settings) -> bool:
        called.append("sentry")
        return False

    def fake_tracing(app: object, settings: Settings) -> bool:
        called.append("tracing")
        return False

    monkeypatch.setattr(observability, "configure_sentry", fake_sentry)
    monkeypatch.setattr(observability, "configure_tracing", fake_tracing)

    create_app()

    assert called == ["sentry", "tracing"]


# --- Celery worker tracing (R8.2's "API->Celery span links") ------------------


def test_blank_endpoint_installs_no_worker_tracing() -> None:
    """Same degrade mode as the API path: an untraced deployment's workers pay
    nothing, and nothing is installed that would need draining."""
    assert observability.configure_worker_tracing(_settings(otel_exporter_endpoint="")) is False


def test_worker_and_api_are_separate_services_in_one_trace() -> None:
    """Both processes emit spans for the same request. Sharing a service name
    would make "which process was slow?" unanswerable in the trace backend."""
    settings = _settings(otel_exporter_endpoint="http://tempo:4318/v1/traces")
    api_attrs = observability.otel_resource(settings).attributes
    worker_attrs = observability.otel_resource(settings, "studio-worker").attributes

    assert api_attrs["service.name"] == "studio-api"
    assert worker_attrs["service.name"] == "studio-worker"
    # Same release and environment on both, so a trace is attributable to one build.
    assert api_attrs["service.version"] == worker_attrs["service.version"] == __version__
    assert api_attrs["deployment.environment"] == worker_attrs["deployment.environment"]


def test_worker_tracing_is_installed_after_the_fork_not_at_import() -> None:
    """The fork-safety wiring, which is the part that fails silently.

    A BatchSpanProcessor's export thread does not survive `fork()`, so
    instrumenting at import would leave each worker child queueing spans that
    nothing drains — traces would simply never arrive, with no error anywhere.
    Celery's `worker_process_init` fires inside the child, so that is where the
    handler must be connected; this asserts the connection itself, since
    nothing else in the suite would notice if it were dropped.
    """
    from celery.signals import worker_process_init

    import studio_api.jobs.celery_app  # noqa: F401 — importing connects the handler

    connected = [receiver for _sender, receiver in worker_process_init.receivers]
    names = [getattr(r() if callable(r) else r, "__name__", "") for r in connected]
    assert "_init_worker_tracing" in names
