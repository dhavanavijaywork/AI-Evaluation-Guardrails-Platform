"""Centralized environment-based configuration for TRUST-AI."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # App metadata
    app_name: str = "TRUST-AI"
    app_version: str = "1.0.0"
    app_env: str = "development"
    log_level: str = "INFO"

    # Server & API
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    # Storage paths
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'trust_ai.db').as_posix()}"
    datasets_dir: Path = PROJECT_ROOT / "datasets"
    reports_dir: Path = PROJECT_ROOT / "reports"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # Upload & validation limits
    max_upload_size_mb: int = Field(default=5, ge=1, le=50)
    max_dataset_items: int = Field(default=500, ge=1, le=5000)

    # Evaluation mode
    evaluation_mode: Literal["auto", "deterministic", "gemini"] = "deterministic"

    # Optional Google Gemini API (official google-genai SDK)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_seconds: int = Field(default=25, ge=5, le=120)

    # Optional Langfuse monitoring
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_sqlite_url(cls, v: str) -> str:
        if isinstance(v, str) and v.startswith("sqlite:///./"):
            rel = v[len("sqlite:///./") :]
            return f"sqlite:///{(PROJECT_ROOT / rel).as_posix()}"
        return v

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def gemini_configured(self) -> bool:
        key = (self.gemini_api_key or "").strip()
        return bool(key and key.lower() not in {"your_api_key", "changeme", "none", "null"})

    @property
    def langfuse_configured(self) -> bool:
        return bool(
            (self.langfuse_public_key or "").strip()
            and (self.langfuse_secret_key or "").strip()
        )

    @property
    def effective_evaluation_mode(self) -> str:
        if self.evaluation_mode == "gemini" and self.gemini_configured:
            return "gemini"
        if self.evaluation_mode == "auto" and self.gemini_configured:
            return "gemini"
        return "deterministic"

    def ensure_directories(self) -> None:
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
