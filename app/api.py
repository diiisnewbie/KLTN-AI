"""API nội bộ cho BE (bắt buộc X-Internal-Key, gắn ở main.py)."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app import overlap, search
from app.text import InnovationIn, compared, sections

router = APIRouter()


def _check(doc: InnovationIn) -> dict:
    change, has_vector = search.index(doc)
    later = change is not None and change > search.MAX_SMALL_CHANGE  # sửa nhiều: coi như nộp mới
    if has_vector:
        result = search.check(doc.id, doc.roundId, include_later=later)
    else:  # OpenAI không dùng được
        result = search.check_text(doc.id, doc.roundId, overlap.shingles(compared(sections(doc))), include_later=later)
    result["changeRatio"] = None if change is None else round(change, 4)
    return result


@router.post("/innovations/{innovation_id}/check")
async def check(innovation_id: str, doc: InnovationIn) -> dict:
    if doc.id != innovation_id:
        raise HTTPException(400, "id không khớp")
    return await run_in_threadpool(_check, doc)


@router.post("/innovations/{innovation_id}/check-draft")
async def check_draft(innovation_id: str, doc: InnovationIn) -> dict:
    """Bản nháp: chỉ embedding + tìm kiếm, không lưu kho."""
    if doc.id != innovation_id:
        raise HTTPException(400, "id không khớp")
    return await run_in_threadpool(search.check_draft, doc)


@router.delete("/innovations/{innovation_id}", status_code=204)
async def delete(innovation_id: str) -> None:
    await run_in_threadpool(search.remove, innovation_id)


@router.get("/pairs/compare")
async def compare(a: str, b: str) -> dict:
    result = await run_in_threadpool(search.compare, a, b)
    if result is None:
        raise HTTPException(404, "Sáng kiến chưa có trong kho đối chiếu")
    return result


class DraftPair(BaseModel):
    doc: InnovationIn  # bản nháp (không có trong kho)
    other: str  # sáng kiến tương tự trong kết quả kiểm tra nháp


@router.post("/pairs/compare-draft")
async def compare_draft(pair: DraftPair) -> dict:
    result = await run_in_threadpool(search.compare_draft, pair.doc, pair.other)
    if result is None:
        raise HTTPException(404, "Sáng kiến không nằm trong kho đối chiếu của bản nháp")
    return result
