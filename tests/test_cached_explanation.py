import asyncio
import os

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://u:p@localhost/x")
os.environ.setdefault("INTERNAL_KEY", "k" * 32)

from app import api, judge  # noqa: E402


class _Conn:
    def __enter__(self): return self
    def __exit__(self, *e): return False


def _no_llm(*a, **k):
    raise AssertionError("không được gọi LLM")


def test_no_cache(monkeypatch):
    monkeypatch.setattr(judge, "cached", lambda a, b, author=False: None)
    monkeypatch.setattr(judge, "_ask", _no_llm)
    assert asyncio.run(api.cached_explanation("a", "b")) == {"cached": False}


def test_cache_hit_but_document_gone(monkeypatch):
    monkeypatch.setattr(judge, "cached", lambda a, b, author=False: {"level": "SUSPECTED", "overlappingSections": ["solution"], "explanation": "x"})
    monkeypatch.setattr(api.search.engine, "connect", lambda: _Conn())
    monkeypatch.setattr(api.search, "_chunks", lambda conn, ids: {})
    assert asyncio.run(api.cached_explanation("a", "b")) == {"cached": False}


def test_author_reads_author_variant(monkeypatch):
    seen = {}
    monkeypatch.setattr(judge, "cached", lambda a, b, author=False: seen.setdefault("author", author) and None)
    asyncio.run(api.cached_explanation("a", "b", author=True))
    assert seen["author"] is True


def test_cache_hit_returns_scores_and_final_level(monkeypatch):
    monkeypatch.setattr(judge, "cached", lambda a, b, author=False: {"level": "SUSPECTED", "overlappingSections": ["solution"], "explanation": "x"})
    monkeypatch.setattr(judge, "_ask", _no_llm)
    monkeypatch.setattr(api.search.engine, "connect", lambda: _Conn())
    monkeypatch.setattr(api.search, "_chunks", lambda conn, ids: {i: {"solution": ("t", [1.0])} for i in ids})
    monkeypatch.setattr(api.search, "pair_scores", lambda x, y: ({"solution": 0.8}, 0.5))  # chép 50% → Trùng cao
    r = asyncio.run(api.cached_explanation("a", "b"))
    assert r["cached"] is True and r["explanation"] == "x" and r["copiedRatio"] == 0.5
    assert r["level"] == judge.final_level(api.search.level_of(r["score"], 0.5), "SUSPECTED", 0.5)


def test_old_cache_drops_sections_one_side_lacks(monkeypatch):
    monkeypatch.setattr(judge, "cached", lambda a, b, author=False: {"level": "SUSPECTED", "overlappingSections": ["solution", "other"], "explanation": "x"})
    monkeypatch.setattr(api.search.engine, "connect", lambda: _Conn())
    monkeypatch.setattr(api.search, "_chunks", lambda conn, ids: {i: {"solution": ("t", [1.0])} for i in ids})
    monkeypatch.setattr(api.search, "pair_scores", lambda x, y: ({"solution": 0.8}, 0.0))
    assert asyncio.run(api.cached_explanation("a", "b"))["overlappingSections"] == ["solution"]
