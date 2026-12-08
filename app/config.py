from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    internal_key: str
    be_base_url: str = "http://localhost:8080"

    openai_api_key: str = ""
    embed_backend: str = "openai"
    embed_model: str = "text-embedding-3-large"
    embed_dim: int = 1024
    embed_price_per_m: float = 0.13  # USD / 1 triệu token đầu vào
    llm_enabled: bool = True
    llm_model: str = "gpt-5.4-mini"
    llm_price_in_per_m: float = 0.75  # USD / 1 triệu token vào
    llm_price_out_per_m: float = 4.50  # USD / 1 triệu token ra (gồm token suy luận)
    llm_max_output_tokens: int = 800

    budget_daily_usd: float = 0.25
    budget_monthly_usd: float = 2.5
    max_calls_per_minute: int = 30

    t_same_topic: float = 0.55
    t_suspected: float = 0.65
    t_duplicate: float = 0.78


@lru_cache
def settings() -> Settings:
    return Settings()
