"""Application settings, loaded from environment variables (and a local .env)."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embed_model: str = "gemini-embedding-001"

    allowed_origins_raw: str = Field(
        default="https://fatah-illah.github.io", alias="ALLOWED_ORIGINS"
    )
    denylist_raw: SecretStr = Field(default=SecretStr(""), alias="DENYLIST")
    # Fail closed by default: /chat refuses to run (503) without a denylist instead of
    # silently answering with the output filter disabled. Set false only for local tinkering.
    require_denylist: bool = True

    relevance_threshold: float = Field(default=0.58, ge=-1.0, le=1.0)
    retrieval_k: int = Field(default=4, ge=1, le=10)

    # In-process limits. On Vercel (serverless) each instance keeps its own counters, so
    # these are best-effort there; the Vercel WAF rate-limit rule is the hard per-IP limit.
    rate_limit_per_minute: int = Field(default=10, ge=1)
    rate_limit_per_day: int = Field(default=60, ge=1)
    global_daily_cap: int = Field(default=500, ge=1)

    # How the client IP is found behind the platform proxy: the entry TRUSTED_PROXY_HOPS from
    # the right of CLIENT_IP_HEADER. Vercel overwrites X-Forwarded-For with the client IP, so
    # 1 is correct there. 0 means "use the socket peer".
    client_ip_header: str = "X-Forwarded-For"
    trusted_proxy_hops: int = Field(default=1, ge=0, le=5)

    # Key for hashing client IPs in logs. Unset: random per process.
    log_ip_salt: SecretStr | None = None
    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR)$")

    @property
    def allowed_origins(self) -> list[str]:
        return _split_csv(self.allowed_origins_raw)

    @property
    def denylist(self) -> list[str]:
        return _split_csv(self.denylist_raw.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    return Settings()
