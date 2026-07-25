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

    # Rate limiting (docs/05-api-spec.md §1)
    rate_limit_enabled: bool = True
    rate_limit_api_per_minute: int = 100
    rate_limit_auth_per_minute: int = 10

    # AI provider (unused until Phase 2; kept here so the seam exists from day one)
    anthropic_api_key: str = ""

    @field_validator("jwt_secret")
    @classmethod
    def _jwt_secret_min_length(cls, v: str) -> str:
        if len(v.encode()) < 32:
            raise ValueError("STUDIO_JWT_SECRET must be at least 32 bytes for HS256")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
