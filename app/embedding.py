"""embed(texts) → vector EMBED_DIM chiều. Hiện chỉ có backend OpenAI. Không gọi được → một trong các lỗi AI_DOWN."""
import openai
from openai import OpenAI

from app import usage
from app.breaker import CircuitBreaker, CircuitOpen
from app.config import settings

AI_DOWN = (openai.OpenAIError, usage.BudgetExceeded, CircuitOpen)  # bên gọi chuyển sang tìm theo chữ trùng
PAUSE_S = 120  # lỗi tạm thời: mạng, timeout, máy chủ OpenAI
PAUSE_CONFIG_S = 600  # phải có người xử lý: hết tiền, sai khoá, sai model
breaker = CircuitBreaker(threshold=3)
_client: OpenAI | None = None


def _openai() -> OpenAI:
    global _client
    if _client is None:  # một client dùng chung → giữ kết nối (keep-alive)
        _client = OpenAI(api_key=settings().openai_api_key, timeout=15, max_retries=1)
    return _client


def _report(e: openai.OpenAIError) -> None:
    """Phân loại lỗi OpenAI cho circuit breaker."""
    if isinstance(e, (openai.BadRequestError, openai.UnprocessableEntityError)):
        breaker.success()  # OpenAI vẫn chạy, chỉ bài này bị từ chối (vd. quá dài)
    elif isinstance(e, openai.RateLimitError):
        if "insufficient" in str(e).lower():  # insufficient_quota / insufficient credits
            breaker.failure("Tài khoản OpenAI hết tiền hoặc hết hạn mức", PAUSE_CONFIG_S, trip=True)
        else:
            breaker.failure("OpenAI giới hạn tốc độ gọi", PAUSE_S)
    elif isinstance(e, (openai.APIConnectionError, openai.InternalServerError)):  # gồm cả timeout
        breaker.failure("Không kết nối được OpenAI hoặc máy chủ OpenAI lỗi", PAUSE_S)
    elif isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError)):
        breaker.failure("Khoá OpenAI sai hoặc không có quyền", PAUSE_CONFIG_S, trip=True)
    else:
        breaker.failure(f"Lỗi gọi OpenAI ({type(e).__name__})", PAUSE_CONFIG_S, trip=True)


def embed(texts: list[str]) -> list[list[float]]:
    s = settings()
    if s.embed_backend != "openai":
        raise ValueError(f"EMBED_BACKEND không hỗ trợ: {s.embed_backend}")
    breaker.before_call()
    try:
        # ước lượng thô ~3 ký tự/token tiếng Việt để xét trần trước khi gọi
        usage.ensure_budget(sum(len(t) for t in texts) / 3 * s.embed_price_per_m / 1e6)
        resp = _openai().embeddings.create(model=s.embed_model, input=texts, dimensions=s.embed_dim)
    except openai.OpenAIError as e:
        _report(e)
        raise
    except Exception:
        breaker.release()
        raise
    breaker.success()
    tokens = resp.usage.prompt_tokens
    usage.record("embed", tokens, 0, tokens * s.embed_price_per_m / 1e6)
    return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
