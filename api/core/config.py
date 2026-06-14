"""Application settings (pydantic-settings, env-driven)."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- infra ---
    redis_url: str = "redis://localhost:6379"
    celery_broker_url: str | None = None
    celery_result_backend: str | None = None

    # --- paths ---
    output_dir: str = "data/processed/outputs"
    upload_dir: str = "data/processed/uploads"
    chroma_dir: str = "data/processed/chroma"

    # --- generation ---
    base_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    result_ttl_seconds: int = 3600

    # --- rate limiting ---
    rate_limit_per_minute: int = 20
    rate_limit_window_seconds: int = 60

    # --- safety / branding ---
    enable_nsfw_filter: bool = True
    enable_watermark: bool = True
    watermark_text: str = "AI Generated"

    # --- CORS ---
    cors_origins: list[str] = ["*"]

    @property
    def broker_url(self) -> str:
        return self.celery_broker_url or f"{self.redis_url}/0"

    @property
    def result_backend(self) -> str:
        return self.celery_result_backend or f"{self.redis_url}/1"

    @property
    def rate_limit_redis(self) -> str:
        return f"{self.redis_url}/2"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
