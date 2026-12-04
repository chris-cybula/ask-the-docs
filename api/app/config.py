# Settings
# Typed settings from api/.env and env vars (database URL, allowed hosts, Voyage AI key, all-time token budget and rate limits,
# Anthropic key and the monthly Claude budget in US dollars, Langfuse keys, address, monthly unit cap, sample rate and
# the day its billing period starts);
# api/.env wins over env vars.

from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

API_DIR = Path(__file__).resolve().parent.parent

ENV_FILE = API_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+asyncpg://docs:docs@127.0.0.1:5433/ask_the_docs"

    api_allowed_hosts: tuple[str, ...] = ("localhost", "127.0.0.1", "::1")

    voyage_api_key: SecretStr | None = None

    voyage_token_budget: int = Field(default=200_000_000, ge=0)

    voyage_requests_per_minute: int = Field(default=3, gt=0)

    voyage_tokens_per_minute: int = Field(default=10_000, gt=0)

    anthropic_api_key: SecretStr | None = None

    claude_monthly_budget_usd: Decimal = Field(default=Decimal(5), ge=0)

    langfuse_public_key: str | None = None

    langfuse_secret_key: SecretStr | None = None

    langfuse_base_url: str = "https://cloud.langfuse.com"

    langfuse_monthly_units: int = Field(default=40_000, ge=0)

    langfuse_sample_rate: float = Field(default=1.0, ge=0, le=1)

    langfuse_period_start_day: int = Field(default=1, ge=1, le=28)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return init_settings, dotenv_settings, env_settings, file_secret_settings


@lru_cache
def get_settings() -> Settings:
    return Settings()
