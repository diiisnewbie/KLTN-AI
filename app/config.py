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
    llm_enabled: bool = True
    llm_model: str = "gpt-5.4-mini"
    llm_price_in_per_m: float = 0.75  # USD / 1 triệu token vào
    llm_price_out_per_m: float = 4.50  # USD / 1 triệu token ra (gồm token suy luận)
    llm_max_output_tokens: int = 800

    budget_daily_usd: float = 0.25
    budget_monthly_usd: float = 2.5
    max_calls_per_minute: int = 120

    # Trọng số 5 phần + ngưỡng: bình phương tối thiểu có ràng buộc (w ≥ 0, Σw = 1) và kiểm chứng chéo trên dữ liệu
    # tổng hợp từ 14 sáng kiến Khoa CNTT — docs/test-data/ai-weights/KET-QUA.md (2026-12-09). Chạy lại fit.py khi có dữ liệu mới.
    w_overview: float = 0.17
    w_problem: float = 0.0
    w_solution: float = 0.83
    w_result: float = 0.0
    w_other: float = 0.0
    t_same_topic: float = 0.56
    t_suspected: float = 0.75
    t_duplicate: float = 0.79


@lru_cache
def settings() -> Settings:
    return Settings()
