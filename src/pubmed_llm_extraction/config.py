"""Application settings, read from environment variables and an optional `.env` file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The default search: "carbapenem resistance", publication date 1-30 Jan 2022,
# has abstract, free full text, humans.
DEFAULT_SEARCH_URL = (
    "https://pubmed.ncbi.nlm.nih.gov/?term=carbapenem+resistance"
    "&filter=dates.2022%2F1%2F1-2022%2F1%2F30&filter=simsearch1.fha"
    "&filter=simsearch2.ffrft&filter=hum_ani.humans"
)

LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "host.docker.internal")


class Settings(BaseSettings):
    """All tunables in one place. Field names map to upper-case environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Scraping ---
    search_url: str = DEFAULT_SEARCH_URL
    http_timeout_seconds: float = Field(60.0, gt=0)
    http_max_retries: int = Field(3, ge=1, description="Total attempts per HTTP request.")
    user_agent: str = "pubmed-llm-extraction/1.0 (research-paper insight extraction)"
    ncbi_api_key: SecretStr | None = None

    # --- LLM: any OpenAI-compatible endpoint (default: Google Gemini free tier) ---
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_api_key: SecretStr | None = None
    llm_requests_per_minute: float = Field(10.0, ge=0, description="0 disables throttling.")
    llm_max_concurrency: int = Field(2, ge=1, le=16)
    llm_max_retries: int = Field(5, ge=1, description="Total attempts per abstract.")
    llm_timeout_seconds: float = Field(90.0, gt=0)
    llm_json_mode: Literal["schema", "json_object"] = "schema"

    # --- Storage ---
    output_dir: Path = Path("output")
    cache_dir: Path = Path("data/cache")

    @field_validator("llm_api_key", "ncbi_api_key", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        """Treat `LLM_API_KEY=` (empty, as in .env.example) the same as an unset variable."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def llm_is_local(self) -> bool:
        """Local servers such as Ollama do not need an API key."""
        return any(host in self.llm_base_url for host in LOCAL_HOSTS)


class ConfigurationError(Exception):
    """The environment / .env file contains invalid settings."""


def describe_validation_error(exc: ValidationError) -> str:
    """One line per invalid setting, named as the environment variable the user has to fix."""
    lines = [
        f"  {'.'.join(str(p) for p in error['loc']).upper()}: {error['msg']}"
        for error in exc.errors()
    ]
    return "Invalid configuration (check your .env file or environment):\n" + "\n".join(lines)


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance (also used as a FastAPI dependency).

    Raises ConfigurationError with a readable message instead of a pydantic traceback.
    """
    try:
        return Settings()
    except ValidationError as exc:
        raise ConfigurationError(describe_validation_error(exc)) from exc
