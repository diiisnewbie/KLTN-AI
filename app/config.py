from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    # BE → AI: BE gửi header X-Internal-Key = khoá này. Bắt buộc ≥ 32 ký tự (khoá rỗng = ai cũng gọi được).
    internal_key: str = Field(min_length=32)
    # AI → BE (đồng bộ): khoá RIÊNG, khác internal_key. Trống → tắt đồng bộ.
    be_base_url: str = "http://localhost:8080"
    be_internal_key: str = ""
    # Trang /docs, /redoc, /openapi.json — chỉ bật khi phát triển
    docs_enabled: bool = False

    openai_api_key: str = ""
    embed_backend: str = "openai"
    embed_model: str = "text-embedding-3-large"
    embed_dim: int = 1024
    embed_price_per_m: float = 0.13  # USD / 1 triệu token đầu vào

    budget_daily_usd: float = 0.25
    budget_monthly_usd: float = 2.5
    max_calls_per_minute: int = 120


@lru_cache
def settings() -> Settings:
    return Settings()
