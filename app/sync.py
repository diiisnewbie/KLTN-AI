"""Đồng bộ kho đối chiếu: kéo toàn bộ sáng kiến (trừ nháp) từ BE, cập nhật kho, gỡ sáng kiến không còn ở BE.
BE gọi POST /sync/run (lịch đêm, nút QLKH). Chạy nền, mỗi lúc một lượt; nội dung không đổi → không gọi embedding.
OpenAI lỗi → vẫn lưu nội dung, vector tạo ở lượt sau."""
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
from app.embedding import breaker
from app.usage import month_cost, wait_for_slot

log = logging.getLogger(__name__)
router = APIRouter()
PAGE_SIZE = 100

# shortcut: trạng thái lượt đồng bộ trong RAM, 1 tiến trình; chạy nhiều worker thì chuyển sang bảng ai.syncs
_lock = threading.Lock()
state: dict = {"running": False}


MASS_REMOVAL_RATIO = 0.20  # một lượt định xoá quá tỉ lệ này của kho (và quá MASS_REMOVAL_MIN) → không xoá, chờ người xác nhận
MASS_REMOVAL_MIN = 10


def mass_removal(gone: int, total: int) -> bool:
    """gone: số bài định xoá ngoài phần dọn theo đợt (đợt đã công bố); xoá nhiều bất thường thường do BE trả danh sách sai."""
    return gone > MASS_REMOVAL_MIN and gone > MASS_REMOVAL_RATIO * total


def unexpected_removals(rows, seen: set[str], ended: set[str]) -> list[str]:
    """Bài BE không còn trả về, trừ bài chưa công nhận của đợt đã công bố (rời kho theo quy tắc)."""
    return [r.id for r in rows if r.id not in seen and (r.recognized or r.round_id not in ended)]


def pull(force: bool = False) -> dict:
    s = settings()
    stats = {"indexed": 0, "failed": 0, "removed": 0, "removalBlocked": 0}
    seen: set[str] = set()
    ended: set[str] = set()  # đợt đã công bố: bài chưa công nhận của đợt rời kho, không tính vào chốt xoá hàng loạt
    complete = True
    with httpx2.Client(base_url=s.be_base_url, headers={"X-Internal-Key": s.be_internal_key}, timeout=60) as be:
        page = 0
        while True:
            r = be.get("/internal/ai/innovations", params={"page": page, "size": PAGE_SIZE})
            r.raise_for_status()
            body = r.json()
            ended.update(body.get("endedRounds") or [])
            for item in body["items"]:
                seen.add(item["id"])
                wait_for_slot()
                try:
                    search.index(InnovationIn(**item))
                    stats["indexed"] += 1
                except Exception as e:  # một sáng kiến lỗi không dừng cả lượt
                    complete = False
                    stats["failed"] += 1
                    log.warning("sync: %s lỗi: %s", item.get("id"), e)
            page += 1
            if page * PAGE_SIZE >= body["total"] or not body["items"]:
                break
    if complete:  # chỉ gỡ khi đã kéo đủ, tránh xoá nhầm khi lượt bị gián đoạn
        with engine.begin() as conn:
            rows = conn.execute(text("select id, round_id, recognized from ai.documents")).all()
            gone = [r.id for r in rows if r.id not in seen]
            unexpected = unexpected_removals(rows, seen, ended)
            if not force and mass_removal(len(unexpected), len(rows)):
                log.warning("sync: định xoá %d/%d sáng kiến — chặn, cần xác nhận", len(unexpected), len(rows))
                stats["removalBlocked"] = len(unexpected)
                gone = []
            for doc_id in gone:
                conn.execute(text("delete from ai.documents where id = :id"), {"id": doc_id})
        stats["removed"] = len(gone)
    return stats


def _run(force: bool) -> None:
    try:
        stats = pull(force)
        blocked = stats["removalBlocked"]
        state.update(stats, error=None if not blocked else
                     f"Không xoá {blocked} sáng kiến khỏi kho (quá {int(MASS_REMOVAL_RATIO * 100)}% kho) — hãy kiểm tra dữ liệu, "
                     "đúng thì chạy lại và xác nhận xoá.")
    except Exception as e:
        log.exception("sync lỗi")
        state["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        state.update(running=False, finishedAt=datetime.now(timezone.utc).isoformat())


@router.post("/sync/run", status_code=202)
def run(force: bool = False) -> dict:
    """force: cho phép xoá hàng loạt (người dùng đã xác nhận sau khi lượt trước bị chặn)."""
    if not settings().be_internal_key:
        raise HTTPException(503, "Chưa cấu hình BE_INTERNAL_KEY")
    with _lock:
        if state.get("running"):
            raise HTTPException(409, "Đang đồng bộ")
        state.clear()
        state.update(running=True, startedAt=datetime.now(timezone.utc).isoformat())
    threading.Thread(target=_run, args=(force,), daemon=True).start()
    return state


@router.get("/sync/status")
def status() -> dict:
    return state


@router.get("/usage")
def usage() -> dict:
    """Chi phí OpenAI tháng này (giờ Việt Nam) so với trần, trạng thái circuit breaker, số bài đang thiếu vector."""
    with engine.connect() as conn:
        missing = conn.execute(text("select count(*) from ai.documents where embedding is null")).scalar()
    return {**month_cost(), "ai": breaker.status(), "missingVectors": missing}
