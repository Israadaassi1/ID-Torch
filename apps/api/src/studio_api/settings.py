from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="STUDIO_", extra="ignore")

    env: str = "dev"  # dev | staging | prod
    debug: bool = True

    # Infrastructure
    database_url: str = "postgresql+asyncpg://studio:studio@localhost:5433/studio"
    redis_url: str = "redis://localhost:6379/0"
    s3_endpoint: str = "http://localhost:9000"
    s3_access_key: str = "studio"
    s3_secret_key: str = "studio-secret"

    # API behavior
    cors_origins: list[str] = ["http://localhost:3000"]

    # AI provider (unused until Phase 2; kept here so the seam exists from day one)
    anthropic_api_key: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
