"""Rà soát cả đợt (QLKH): so mọi sáng kiến của đợt với nhau (hai chiều) và với sáng kiến đã công nhận,
gom cặp ≥ Nghi trùng thành nhóm (A~B, B~C ⇒ A–B–C). Không gọi LLM, không embed lại → gần như không tốn phí."""
import json
import logging
import threading

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app import search
from app.db import engine
from app.usage import month_cost

log = logging.getLogger(__name__)
router = APIRouter()
FLAGGED = ("SUSPECTED", "DUPLICATE")


def groups_of(pairs: list[dict]) -> list[list[str]]:
    """Gom cặp thành nhóm liên thông (union-find); nhóm lớn trước."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        parent[find(p["a"])] = find(p["b"])
    out: dict[str, list[str]] = {}
    for x in parent:
        out.setdefault(find(x), []).append(x)
    return sorted((sorted(g) for g in out.values()), key=len, reverse=True)


def _scan(scan_id: int, round_id: str) -> None:
    try:
        with engine.connect() as conn:
            ids = [r[0] for r in conn.execute(text(
                "select id from ai.documents where round_id = :r and status <> 'DRAFT' order by first_seen_at"), {"r": round_id})]
        with engine.begin() as conn:
            conn.execute(text("update ai.scans set total = :n where id = :id"), {"n": len(ids), "id": scan_id})
        pairs: dict[tuple[str, str], dict] = {}
        for i, doc_id in enumerate(ids, 1):
            for c in search.check(doc_id, round_id, include_later=True)["candidates"]:
                if c["level"] in FLAGGED:
                    a, b = sorted((doc_id, c["documentId"]))
                    pairs[(a, b)] = {"a": a, "b": b, "score": c["score"], "level": c["level"], "copiedRatio": c["copiedRatio"]}
            if i % 10 == 0 or i == len(ids):
                with engine.begin() as conn:
                    conn.execute(text("update ai.scans set progress = :p where id = :id"), {"p": i, "id": scan_id})
        flagged = list(pairs.values())
        with engine.connect() as conn:
            members = {r[0]: {"id": r[0], "title": r[1], "departmentName": r[2], "academicYear": r[3], "recognized": r[4],
                              "roundId": r[5]}
                       for r in conn.execute(text("""select id, title, department_name, academic_year, recognized, round_id
                                                     from ai.documents where id = any(:ids)"""),
                                             {"ids": list({x for p in flagged for x in (p["a"], p["b"])})})}
        groups = [{"members": [members[m] for m in g if m in members],
                   "pairs": sorted((p for p in flagged if p["a"] in g), key=lambda p: -p["score"])}
                  for g in groups_of(flagged)]
        with engine.begin() as conn:
            conn.execute(text("""update ai.scans set status = 'DONE', groups = cast(:g as jsonb), finished_at = now()
                                 where id = :id"""), {"g": json.dumps(groups, ensure_ascii=False), "id": scan_id})
    except Exception:
        log.exception("scan %s lỗi", scan_id)
        with engine.begin() as conn:
            conn.execute(text("update ai.scans set status = 'FAILED', finished_at = now() where id = :id"), {"id": scan_id})


class ScanIn(BaseModel):
    roundId: str


def _view(row) -> dict:
    return {"id": row[0], "roundId": row[1], "status": row[2], "progress": row[3], "total": row[4], "groups": row[5],
            "startedAt": row[6].isoformat(), "finishedAt": row[7].isoformat() if row[7] else None}


COLS = "id, round_id, status, progress, total, groups, started_at, finished_at"


@router.post("/scans", status_code=202)
def start(body: ScanIn) -> dict:
    try:
        with engine.begin() as conn:
            # lượt bị bỏ dở (service khởi động lại giữa chừng) không được chặn lượt mới mãi
            conn.execute(text("""update ai.scans set status = 'FAILED', finished_at = now()
                                 where status = 'RUNNING' and started_at < now() - interval '1 hour'"""))
            row = conn.execute(text(f"insert into ai.scans (round_id, status) values (:r, 'RUNNING') returning {COLS}"),
                               {"r": body.roundId}).first()
    except IntegrityError:
        raise HTTPException(409, "Đợt này đang được rà soát")
    threading.Thread(target=_scan, args=(row[0], body.roundId), daemon=True).start()
    return _view(row)


@router.get("/scans/latest")
def latest(roundId: str) -> dict:
    with engine.connect() as conn:
        row = conn.execute(text(f"select {COLS} from ai.scans where round_id = :r order by id desc limit 1"),
                           {"r": roundId}).first()
    if row is None:
        raise HTTPException(404, "Đợt này chưa được rà soát")
    return _view(row)


@router.get("/usage")
def usage() -> dict:
    """Chi phí OpenAI tháng này (giờ Việt Nam) so với trần."""
    return month_cost()
