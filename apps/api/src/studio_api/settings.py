from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="STUDIO_", extra="ignore")

    env: str = "dev"  # dev | staging | prod
    debug: bool = True

    # Infrastructure
    database_url: str = "postgresql+asyncpg://studio:studio@localhost:5433/studio"
    redis_url: str = "redis://localhost:6379/0"
    s3_endpoint: str = "http://localhost:9000"  # internal endpoint (server-side ops)
    # Browser-facing endpoint used to presign URLs handed to the client. Falls
    # back to s3_endpoint when unset (fine when API and browser share a host,
    # e.g. local dev without Docker). In Docker/prod set this to the public
    # storage URL the browser can reach — the API's own s3_endpoint (minio:9000)
    # is not resolvable from the browser.
    s3_public_endpoint: str = ""
    s3_access_key: str = "studio"
    s3_secret_key: str = "studio-secret"

    # API behavior
    cors_origins: list[str] = ["http://localhost:3000"]

    # Auth (docs/08-security.md §2). HS256 for the monolith; switch to RS256
    # when the realtime gateway is extracted to a separate verifier service.
    jwt_secret: str = "dev-only-insecure-secret-change-me-0123456789ab"  # ≥32 bytes required
    jwt_algorithm: str = "HS256"
    access_token_ttl_seconds: int = 15 * 60
    refresh_token_ttl_days: int = 30

    # Jobs
    celery_eager: bool = False  # tests: run tasks inline without a broker

    # Sandbox isolation (R1.1, docs/02-architecture.md §4, docs/08-security.md
    # §3). "subprocess" is today's dev-mode seam: a plain child process, no
    # network isolation or resource caps. "container" runs the same code
    # inside the pinned runtime image with --network none and CPU/RAM caps —
    # needs a container runtime (gVisor-backed in production), so it is not
    # the default; existing deployments are unaffected until explicitly set.
    sandbox_mode: str = "subprocess"  # "subprocess" | "container"
    # The image infra/compose.dev.yaml builds: it has torch, shap, captum,
    # onnx, ruff and pytest.
    sandbox_image: str = "studio-api:dev"
    sandbox_memory_limit: str = "2g"
    sandbox_cpu_limit: str = "2"
    sandbox_pids_limit: int = 512  # counts threads as well as processes
    sandbox_tmp_size: str = "512m"  # tmpfs /tmp; counts against the memory limit
    # Largest model file the worker will take out of a sandbox workspace (both modes).
    sandbox_max_output_bytes: int = 1024**3
    # "" = plain Docker namespace isolation. "runsc" = gVisor, which
    # infra/ansible/roles/docker already provisions as a named Docker
    # runtime on hosts that ran that role — genuine kernel-level isolation,
    # not just namespaces. Left empty by default since a host that hasn't
    # run that role (a laptop with plain Docker Desktop, for instance)
    # doesn't have the `runsc` runtime registered at all.
    sandbox_container_runtime: str = ""
    # Wall-clock cap for one explainability job's subprocess (R1.1). Generous
    # because SHAP's permutation explainer and t-SNE are genuinely slow on
    # real data, but finite: in-process compute could previously hang the
    # worker forever. Kept below jobs/service.py::reap_stale_jobs' 30-minute
    # staleness window so a stuck explanation fails as itself, with the
    # model's own stderr, rather than later and anonymously as a reaped job.
    explain_timeout_seconds: int = 900
    # Wall-clock cap for a deployment build's export subprocess, which imports
    # the user's model. Below the 30-minute staleness window, as above.
    export_timeout_seconds: int = 600

    # Rate limiting (docs/05-api-spec.md §1)
    rate_limit_enabled: bool = True
    rate_limit_api_per_minute: int = 100
    rate_limit_auth_per_minute: int = 10

    # AI provider (unused until Phase 2; kept here so the seam exists from day one)
    anthropic_api_key: str = ""

    # Email (FR-16.1, FR-14.4). An empty smtp_host means "not configured" —
    # same degrade-mode philosophy as anthropic_api_key: the platform stays
    # useful (invitations still work via the copyable link) without it.
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = "noreply@studio.local"
    smtp_use_tls: bool = True
    # The browser-facing origin for links embedded in outbound email (an
    # invite link) — the API itself has no notion of this otherwise, since
    # normally the web client builds these from window.location.origin.
    web_base_url: str = "http://localhost:3000"

    # OAuth (FR-1.1, docs/08-security.md §3). An empty github_client_id means
    # "not configured" — same degrade-mode philosophy as the other optional
    # integrations above: email/password auth keeps working without it.
    github_client_id: str = ""
    github_client_secret: str = ""
    # The API's own public origin, for the redirect_uri GitHub calls back —
    # distinct from web_base_url, which is where the *browser* ends up after.
    api_base_url: str = "http://localhost:8000"

    # Observability (R8.2, docs/10-devops-deployment.md §6). Prometheus metrics
    # are always on; these two are the off-host sinks, and both empty means
    # "not configured" — same degrade-mode philosophy as the integrations
    # above. Sentry takes a DSN; the OTel value is the full OTLP/HTTP traces
    # endpoint (e.g. http://otel-collector:4318/v1/traces), and leaving it
    # empty installs no tracer provider at all rather than a no-op one.
    sentry_dsn: str = ""
    otel_exporter_endpoint: str = ""

    @field_validator("jwt_secret")
    @classmethod
    def _jwt_secret_min_length(cls, v: str) -> str:
        if len(v.encode()) < 32:
            raise ValueError("STUDIO_JWT_SECRET must be at least 32 bytes for HS256")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
