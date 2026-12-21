"""Tìm theo đoạn chữ trùng trên Postgres thật. Chỉ chạy khi có TEST_DATABASE_URL — DB TẠM, đã `alembic upgrade head`; test xoá sạch ai.documents."""
import os

import pytest

URL = os.environ.get("TEST_DATABASE_URL")
if not URL:
    pytest.skip("cần TEST_DATABASE_URL", allow_module_level=True)

from sqlalchemy import create_engine, text  # noqa: E402

from app import api, search, sync, usage  # noqa: E402
from app.breaker import CircuitOpen  # noqa: E402
from app.text import Field, InnovationIn  # noqa: E402

FORM = "tôi xin cam đoan mọi thông tin nêu trong đơn này là trung thực"
COPIED = "hệ thống tự động nhắc lịch bảo trì thiết bị phòng máy qua thư điện tử mỗi tuần"


def words(seed: str) -> str:
    return " ".join(f"{seed}{i}" for i in range(30))


def doc(id_: str, solution: str, day: int, **kw) -> InnovationIn:
    return InnovationIn(**{"id": id_, "title": f"Bài {id_}", "status": "SUBMITTED", "roundId": "r1",
                           "submittedAt": f"2026-12-{day:02}T00:00:00Z",
                           "fields": [Field(label="Giải pháp", value=f"{solution}. {FORM}")], **kw})


@pytest.fixture
def ai(monkeypatch):
    engine = create_engine(URL)
    for m in (search, sync):
        monkeypatch.setattr(m, "engine", engine)
    with engine.begin() as c:
        c.execute(text("truncate ai.documents cascade"))
    up = {"ok": True}

    def embed(texts):
        if not up["ok"]:
            raise CircuitOpen("tắt")
        return [[1.0] + [0.0] * 1023 for _ in texts]
    monkeypatch.setattr(search, "embed", embed)
    monkeypatch.setattr(usage, "engine", engine)
    yield up
    engine.dispose()


def ids(result):
    return [c["documentId"] for c in result["candidates"]]


def test_falls_back_to_text_and_recovers(ai):
    for i in range(8):
        search.index(doc(f"n{i}", words(f"x{i}y"), 1))
    search.index(doc("copy", f"{words('a')} {COPIED}", 2))
    search.index(doc("rejected", f"{words('b')} {COPIED}", 2, status="KHOA_REJECTED"))
    search.index(doc("later", f"{words('c')} {COPIED}", 9))
    search.index(doc("old", f"{words('d')} {COPIED}", 1, roundId="r0"))
    search.index(doc("known", COPIED, 1, roundId="r0", recognized=True, status="FINAL_APPROVED"))
    search.index(doc("me", words("cũ"), 5))
    assert api._check(doc("me", words("cũ"), 5))["method"] == "AI"

    ai["ok"] = False
    assert api._check(doc("me", words("cũ"), 5))["method"] == "AI"  # nội dung không đổi: vector có sẵn
    fresh = doc("new", f"{words('e')} {COPIED}", 5)
    result = api._check(fresh)
    # cùng đợt nộp trước + đã công nhận; câu biểu mẫu (mọi bài đều có) không kéo n0..n7 vào
    assert result["method"] == "TEXT" and sorted(ids(result)) == ["copy", "known"]
    draft = search.check_draft(doc("draft", COPIED, 5))
    assert draft["method"] == "TEXT" and sorted(ids(draft)) == ["copy", "known", "later", "new"]
    assert ids(search.check_draft(doc("draft", words("z"), 5))) == []

    # sửa bài lúc AI lỗi: vector cũ không được dùng cho nội dung mới
    assert api._check(doc("me", COPIED, 5))["method"] == "TEXT"
    ai["ok"] = True
    assert api._check(fresh)["method"] == "AI"
    with search.engine.connect() as c:
        assert c.execute(text("select array_agg(id) from ai.documents where embedding is null")).scalar() == ["me"]
    assert sync.usage()["missingVectors"] == 1


def test_sync_backfills_shingles_without_openai(ai):
    search.index(doc("a", COPIED, 1))
    with search.engine.begin() as c:
        c.execute(text("update ai.documents set shingles = null"))
    ai["ok"] = False
    assert search.index(doc("a", COPIED, 1)) == (0.0, True)
    with search.engine.connect() as c:
        assert c.execute(text("select cardinality(shingles) from ai.documents")).scalar() > 0
