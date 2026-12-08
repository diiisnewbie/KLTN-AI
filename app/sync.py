"""Đồng bộ kho đối chiếu: kéo toàn bộ sáng kiến (trừ nháp) từ BE, cập nhật kho, gỡ sáng kiến không còn ở BE.
BE gọi POST /sync/run (lịch đêm, nút QLKH). Chạy nền, mỗi lúc một lượt; nội dung không đổi → không gọi embedding."""
import logging
import threading
from datetime import datetime, timezone

import httpx2
from fastapi import APIRouter, HTTPException
from sqlalchemy import text

from app import search
from app.config import settings
from app.db import engine
from app.text import InnovationIn

log = logging.getLogger(__name__)
router = APIRouter()
PAGE_SIZE = 100

# shortcut: trạng thái lượt đồng bộ trong RAM, 1 tiến trình; chạy nhiều worker thì chuyển sang bảng ai.syncs
_lock = threading.Lock()
state: dict = {"running": False}


def pull() -> dict:
    s = settings()
    stats = {"indexed": 0, "failed": 0, "removed": 0}
    seen: set[str] = set()
    complete = True
    with httpx2.Client(base_url=s.be_base_url, headers={"X-Internal-Key": s.be_internal_key}, timeout=60) as be:
        page = 0
        while True:
            r = be.get("/internal/ai/innovations", params={"page": page, "size": PAGE_SIZE})
            r.raise_for_status()
            body = r.json()
            for item in body["items"]:
                seen.add(item["id"])
                try:
                    search.index(InnovationIn(**item))
                    stats["indexed"] += 1
                except Exception as e:  # một sáng kiến lỗi không dừng cả lượt (hết ngân sách thì dừng hẳn)
                    complete = False
                    stats["failed"] += 1
                    log.warning("sync: %s lỗi: %s", item.get("id"), e)
                    if type(e).__name__ == "BudgetExceeded":
                        raise
            page += 1
            if page * PAGE_SIZE >= body["total"] or not body["items"]:
                break
    if complete:  # chỉ gỡ khi đã kéo đủ, tránh xoá nhầm khi lượt bị gián đoạn
        with engine.begin() as conn:
            gone = [r[0] for r in conn.execute(text("select id from ai.documents")) if r[0] not in seen]
            for doc_id in gone:
                conn.execute(text("delete from ai.pair_judgements where doc_a = :id or doc_b = :id"), {"id": doc_id})
                conn.execute(text("delete from ai.documents where id = :id"), {"id": doc_id})
        stats["removed"] = len(gone)
    return stats


def _run() -> None:
    try:
        state.update(pull(), error=None)
    except Exception as e:
        log.exception("sync lỗi")
        state["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        state.update(running=False, finishedAt=datetime.now(timezone.utc).isoformat())


@router.post("/sync/run", status_code=202)
def run() -> dict:
    if not settings().be_internal_key:
        raise HTTPException(503, "Chưa cấu hình BE_INTERNAL_KEY")
    with _lock:
        if state.get("running"):
            raise HTTPException(409, "Đang đồng bộ")
        state.clear()
        state.update(running=True, startedAt=datetime.now(timezone.utc).isoformat())
    threading.Thread(target=_run, daemon=True).start()
    return state


@router.get("/sync/status")
def status() -> dict:
    return state
