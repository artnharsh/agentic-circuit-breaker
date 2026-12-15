"""
Engine configuration — loaded from .env via pydantic-settings.
All thresholds and keys live here. Never hardcode values in business logic.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ENV = Path(__file__).resolve().parents[4] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(_REPO_ENV), ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM Provider ─────────────────────────────────────────────────────────
    llm_provider: Literal["openai", "anthropic", "groq", "gemini", "mock"] = Field(
        default="mock",
        alias="LLM_PROVIDER",
    )
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=768, alias="LLM_MAX_TOKENS")

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
        alias="GEMINI_BASE_URL",
    )
    gemini_reasoning_effort: str = Field(default="low", alias="GEMINI_REASONING_EFFORT")

    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_MODEL")
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        alias="GROQ_BASE_URL",
    )

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_base_url: str = Field(default="", alias="OPENAI_BASE_URL")

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-haiku-4-5", alias="ANTHROPIC_MODEL")

    # ── Pipeline ─────────────────────────────────────────────────────────────
    recursion_limit: int = Field(default=24, alias="RECURSION_LIMIT")
    enable_web_tools: bool = Field(default=False, alias="ENABLE_WEB_TOOLS")

    # ── Circuit Breaker Thresholds ────────────────────────────────────────────
    similarity_half_open: float = Field(default=0.85, alias="SIMILARITY_HALF_OPEN")
    similarity_open: float = Field(default=0.95, alias="SIMILARITY_OPEN")
    similarity_window: int = Field(default=2, alias="SIMILARITY_WINDOW")

    # ── Storage ───────────────────────────────────────────────────────────────
    db_url: str = Field(
        default="sqlite+aiosqlite:///./data/circuit_breaker.db",
        alias="DB_URL",
    )

    # ── Corpus ───────────────────────────────────────────────────────────────
    corpus_dir: str = Field(default="", alias="CORPUS_DIR")

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    log_level: str = Field(default="info", alias="LOG_LEVEL")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings singleton."""
    return Settings()
