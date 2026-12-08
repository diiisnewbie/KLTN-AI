"""embed(texts) → vector EMBED_DIM chiều. Hiện chỉ có backend OpenAI."""
from openai import OpenAI

from app import usage
from app.config import settings

_client: OpenAI | None = None


def _openai() -> OpenAI:
    global _client
    if _client is None:  # một client dùng chung → giữ kết nối (keep-alive)
        _client = OpenAI(api_key=settings().openai_api_key, timeout=15, max_retries=2)
    return _client


def embed(texts: list[str]) -> list[list[float]]:
    s = settings()
    if s.embed_backend != "openai":
        raise ValueError(f"EMBED_BACKEND không hỗ trợ: {s.embed_backend}")
    # ước lượng thô ~3 ký tự/token tiếng Việt để xét trần trước khi gọi
    usage.ensure_budget(sum(len(t) for t in texts) / 3 * s.embed_price_per_m / 1e6)
    resp = _openai().embeddings.create(model=s.embed_model, input=texts, dimensions=s.embed_dim)
    tokens = resp.usage.prompt_tokens
    usage.record("embed", tokens, 0, tokens * s.embed_price_per_m / 1e6)
    return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
