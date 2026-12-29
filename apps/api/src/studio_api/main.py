import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import cast

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from studio_api import __version__, observability, sandbox_runner
from studio_api.agent.router import router as agent_router
from studio_api.api.health import router as health_router
from studio_api.auth.router import auth_router, me_router
from studio_api.collab.router import router as collab_router
from studio_api.datasets.router import router as datasets_router
from studio_api.db import dispose_engine
from studio_api.deploy import inference
from studio_api.deploy.router import router as deploy_router
from studio_api.deploy.router import serving as serving_router
from studio_api.docs.router import router as docs_router
from studio_api.errors import register_error_handlers
from studio_api.events.router import router as activity_router
from studio_api.experiments.router import router as experiments_router
from studio_api.explain.router import router as explain_router
from studio_api.hpo.router import router as hpo_router
from studio_api.jobs.router import router as jobs_router
from studio_api.logging import configure_logging, new_request_id, request_id_var
from studio_api.mlmodels.router import router as mlmodels_router
from studio_api.monitor.router import router as monitor_router
from studio_api.projects.router import router as projects_router
from studio_api.ratelimit.middleware import rate_limit_request
from studio_api.realtime.router import router as realtime_router
from studio_api.registry.router import router as registry_router
from studio_api.runs.router import router as runs_router
from studio_api.settings import Settings, get_settings

logger = logging.getLogger("studio.api")

# Swagger UI (/docs) needs inline scripts/styles; the API's JSON responses do
# not. A page rendered from an API response should never execute anything.
_JSON_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"

# Response headers the web app may read across origins.
_EXPOSED_HEADERS = ["Retry-After", "x-request-id"]


def _apply_security_headers(response: Response, request: Request, settings: Settings) -> None:
    """Baseline hardening headers on every response (NFR-4 / security §10)."""
    headers = response.headers
    headers.setdefault("X-Content-Type-Options", "nosniff")
    headers.setdefault("X-Frame-Options", "DENY")
    headers.setdefault("Referrer-Policy", "no-referrer")
    headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    # A strict CSP is safe for JSON/error responses but would break Swagger UI.
    if not request.url.path.startswith("/docs"):
        headers.setdefault("Content-Security-Policy", _JSON_CSP)
    # HSTS only makes sense over TLS; in local HTTP dev browsers ignore it, but
    # we gate it on non-debug to avoid pinning during development.
    if not settings.debug:
        headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.debug)
    logger.info("studio-api starting", extra={"extra_fields": {"env": settings.env}})
    # A killed API leaves its model servers' workspaces behind.
    await asyncio.to_thread(sandbox_runner.clean_workspaces)
    yield
    await inference.close_all()
    await dispose_engine()
    logger.info("studio-api stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    # Before the app exists: an exception while building it is exactly the kind
    # of startup failure worth reporting. No-ops when sentry_dsn is unset.
    observability.configure_sentry(settings)
    app = FastAPI(
        title="ID-Torch",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/api/v1/openapi.json",
    )

    # Each middleware added wraps the ones before it, so from the outside in:
    # request_context, CORS, rate_limit. A 429 therefore leaves through CORS,
    # and a preflight is answered before it can be counted.
    @app.middleware("http")
    async def rate_limit(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        limited = await rate_limit_request(request)
        return limited if limited is not None else await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=_EXPOSED_HEADERS,
    )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or new_request_id()
        request_id_var.set(request_id)
        request.state.request_id = request_id
        observability.annotate_request_id(request_id)
        started = time.perf_counter()
        with observability.track_in_progress(request.method):
            try:
                response = await call_next(request)
            except Exception:
                observability.record_request(request, 500, time.perf_counter() - started)
                raise
        response.headers["x-request-id"] = request_id
        _apply_security_headers(response, request, settings)
        observability.record_request(
            request, response.status_code, time.perf_counter() - started
        )
        return response

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        """Prometheus scrape target (docs/10 §6). Not proxied publicly by nginx."""
        return observability.render_latest()

    register_error_handlers(app)

    # Starlette answers an unhandled exception outside every middleware, so this
    # response has to get its headers here. The exception still propagates, to
    # the server log and Sentry.
    unexpected = cast(
        Callable[[Request, Exception], Awaitable[Response]], app.exception_handlers[Exception]
    )

    async def unexpected_error(request: Request, exc: Exception) -> Response:
        response = await unexpected(request, exc)
        _apply_security_headers(response, request, settings)
        if request_id := getattr(request.state, "request_id", None):
            response.headers["x-request-id"] = request_id
        origin = request.headers.get("origin")
        if origin and (origin in settings.cors_origins or "*" in settings.cors_origins):
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Expose-Headers"] = ", ".join(_EXPOSED_HEADERS)
            response.headers.add_vary_header("Origin")
        return response

    app.add_exception_handler(Exception, unexpected_error)
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(auth_router, prefix="/api/v1")
    app.include_router(me_router, prefix="/api/v1")
    app.include_router(projects_router, prefix="/api/v1")
    app.include_router(jobs_router, prefix="/api/v1")
    app.include_router(activity_router, prefix="/api/v1")
    app.include_router(realtime_router, prefix="/api/v1")
    app.include_router(datasets_router, prefix="/api/v1")
    app.include_router(mlmodels_router, prefix="/api/v1")
    app.include_router(runs_router, prefix="/api/v1")
    app.include_router(experiments_router, prefix="/api/v1")
    app.include_router(registry_router, prefix="/api/v1")
    app.include_router(deploy_router, prefix="/api/v1")
    app.include_router(serving_router, prefix="/api/v1")
    app.include_router(monitor_router, prefix="/api/v1")
    app.include_router(docs_router, prefix="/api/v1")
    app.include_router(hpo_router, prefix="/api/v1")
    app.include_router(explain_router, prefix="/api/v1")
    app.include_router(agent_router, prefix="/api/v1")
    app.include_router(collab_router, prefix="/api/v1")
    # Last, so OpenTelemetry's ASGI middleware ends up outermost: Starlette
    # treats the most recently added middleware as the outer layer, which puts
    # the server span around request_context and lets annotate_request_id above
    # stamp the request id on a span that is already current. No-ops when
    # otel_exporter_endpoint is unset.
    observability.configure_tracing(app, settings)
    return app


app = create_app()
