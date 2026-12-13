"""Runtime settings for the API, read from environment variables or a ``.env`` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings use the ``HYBRIDREC_`` prefix, e.g. ``HYBRIDREC_MODEL_PATH``."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRIDREC_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    model_path: Path = Field(
        default=Path("artifacts/model.joblib"),
        description="Trained engine artifact to load at startup",
    )
    default_k: int = Field(default=10, ge=1)
    max_k: int = Field(default=100, ge=1)
    api_key: SecretStr | None = Field(
        default=None, description="If set, /api/v1 requests must send it in 'X-API-Key'"
    )
    cors_origins: list[str] = Field(
        default_factory=list, description='JSON list, e.g. ["http://localhost:3000"]'
    )
    enable_demo_ui: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
