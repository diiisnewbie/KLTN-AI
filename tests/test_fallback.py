"""OpenAI lỗi → circuit breaker ngắt, tìm theo đoạn chữ trùng."""
import os
from types import SimpleNamespace

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://u:p@localhost/x")
os.environ.setdefault("INTERNAL_KEY", "k" * 32)

import httpx2  # noqa: E402
import openai  # noqa: E402
import pytest  # noqa: E402

from app import embedding, overlap, usage  # noqa: E402
from app.breaker import CircuitBreaker, CircuitOpen  # noqa: E402

REQ = httpx2.Request("POST", "https://api.openai.com/v1/embeddings")


def status_error(cls, code: int, message: str = "x"):
    return cls(message, response=httpx2.Response(code, request=REQ), body=None)


@pytest.fixture
def ai(monkeypatch):
    """embed() với OpenAI giả: ai.error = lỗi sẽ ném (None: trả vector), ai.calls = số lần gọi thật, ai.now = đồng hồ."""
    fake = SimpleNamespace(error=None, calls=0, now=0.0)

    def create(**kwargs):
        fake.calls += 1
        if fake.error:
            raise fake.error
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1), data=[SimpleNamespace(index=0, embedding=[1.0] * 1024)])

    monkeypatch.setattr(embedding, "_openai", lambda: SimpleNamespace(embeddings=SimpleNamespace(create=create)))
    monkeypatch.setattr(embedding, "breaker", CircuitBreaker(3, clock=lambda: fake.now))
    monkeypatch.setattr(usage, "ensure_budget", lambda usd: None)
    monkeypatch.setattr(usage, "record", lambda *a: None)
    return fake


def fail(times: int = 1):
    for _ in range(times):
        with pytest.raises(embedding.AI_DOWN):
            embedding.embed(["a"])


def test_breaker_opens_after_three_failures_then_recovers(ai):
    ai.error = openai.APITimeoutError(REQ)
    fail(2)
    assert embedding.breaker.status()["state"] == "CLOSED"
    fail(1)
    fail(5)
    assert ai.calls == 3  # đã ngắt: không gọi OpenAI nữa
    ai.now = embedding.PAUSE_S
    fail(1)
    assert ai.calls == 4  # gọi thử một lần, vẫn lỗi → ngắt tiếp
    fail(1)
    assert ai.calls == 4
    ai.now *= 2
    ai.error = None
    assert embedding.embed(["a"])
    assert embedding.breaker.status() == {"state": "CLOSED", "reason": None}


def test_half_open_lets_one_caller_probe():
    now = [0.0]
    b = CircuitBreaker(1, clock=lambda: now[0])
    b.failure("x", 10)
    now[0] = 10
    b.before_call()
    with pytest.raises(CircuitOpen):
        b.before_call()
    b.release()  # lượt thử không gọi ra ngoài → lượt sau được thử
    b.before_call()


@pytest.mark.parametrize("error", [
    status_error(openai.RateLimitError, 429, "You exceeded your current quota: insufficient_quota"),
    status_error(openai.AuthenticationError, 401)])
def test_config_errors_open_at_once(ai, error):
    ai.error = error
    fail(2)
    assert ai.calls == 1


def test_rejected_document_does_not_open_breaker(ai):
    ai.error = status_error(openai.BadRequestError, 400, "maximum context length")
    fail(5)
    assert ai.calls == 5 and embedding.breaker.status()["state"] == "CLOSED"


def test_over_budget_releases_probe(ai, monkeypatch):
    ai.error = status_error(openai.AuthenticationError, 401)
    fail(1)
    ai.now, ai.error = embedding.PAUSE_CONFIG_S, None

    def broke(usd):
        raise usage.BudgetExceeded("hết")
    monkeypatch.setattr(usage, "ensure_budget", broke)
    fail(1)
    monkeypatch.setattr(usage, "ensure_budget", lambda usd: None)
    assert embedding.embed(["a"])


def test_wait_for_slot_leaves_half_for_users(monkeypatch):
    clock = [1000.0]
    slept = []

    def sleep(s):
        slept.append(s)
        clock[0] += s
    monkeypatch.setattr(usage, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(usage, "_paused_until", 0.0)
    half = usage.settings().max_calls_per_minute // 2
    monkeypatch.setattr(usage, "_calls", type(usage._calls)([1000.0] * (half - 1)))
    usage.wait_for_slot()
    assert not slept
    usage._calls.append(1000.0)
    usage.wait_for_slot()
    assert 60 <= sum(slept) <= 62


def test_shingles_match_only_copied_runs():
    a = set(overlap.shingles(["một hai ba bốn năm sáu bảy tám chín"]))
    assert len(a) == 2
    assert a & set(overlap.shingles(["Đầu bài. MỘT hai, ba bốn năm sáu bảy tám!"]))
    assert not a & set(overlap.shingles(["một hai ba bốn năm sáu bảy khác chín"]))
    assert overlap.shingles(["quá ngắn"]) == []
