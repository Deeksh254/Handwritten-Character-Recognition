"""Runtime configuration.

Every value can be overridden with an environment variable prefixed with ``HCR_``,
for example ``HCR_DATABASE_URL`` or ``HCR_API_KEYS``. A ``DATABASE_URL`` variable is
also honoured so managed Postgres providers can be used without renaming anything.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HCR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Handwritten Character Recognition API"
    version: str = "1.0.0"
    environment: str = "development"

    # Empty string means "use the local SQLite file under data/".
    database_url: str = ""
    database_echo: bool = False

    # Same env var the Gradio app already understands.
    crnn_checkpoint: str = "runs/crnn/best.pt"

    # "label:key,other-label:key" or "key,key". Leave empty for local development.
    api_keys: str = ""
    admin_key: str = ""

    rate_limit_requests: int = Field(default=60, ge=1)
    anonymous_rate_limit_requests: int = Field(default=10, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)

    max_upload_bytes: int = Field(default=8 * 1024 * 1024, ge=1024)
    max_image_side: int = Field(default=2000, ge=128)

    cors_origins: str = "*"
    job_poll_interval_seconds: float = Field(default=0.5, gt=0)
    enable_metrics: bool = True

    @property
    def database_uri(self) -> str:
        url = (os.environ.get("DATABASE_URL") or self.database_url or "").strip()
        if url.startswith("postgres://"):
            url = "postgresql+asyncpg://" + url[len("postgres://"):]
        elif url.startswith("postgresql://"):
            url = "postgresql+asyncpg://" + url[len("postgresql://"):]
        if url:
            return url
        return f"sqlite+aiosqlite:///{ROOT / 'data' / 'hcr.db'}"

    @property
    def checkpoint_path(self) -> Path:
        path = Path(self.crnn_checkpoint)
        return path if path.is_absolute() else ROOT / path

    @property
    def cors_origin_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if not raw or raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    @property
    def api_key_map(self) -> dict[str, str]:
        """label -> raw key. Entries without a label get a stable generated label."""
        keys: dict[str, str] = {}
        for index, entry in enumerate(self.api_keys.split(",")):
            entry = entry.strip()
            if not entry:
                continue
            if ":" in entry:
                label, key = entry.split(":", 1)
                label, key = label.strip(), key.strip()
            else:
                label, key = f"env-{index + 1}", entry
            if key:
                keys[label or f"env-{index + 1}"] = key
        return keys

    @property
    def auth_required(self) -> bool:
        """Production always needs a key; local runs may stay anonymous."""
        return self.environment == "production" or bool(self.api_keys or self.admin_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
