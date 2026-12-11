"""API nội bộ cho BE (bắt buộc X-Internal-Key, gắn ở main.py)."""
import openai
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app import judge, search
from app.text import InnovationIn
from app.usage import BudgetExceeded

router = APIRouter()


def _check(doc: InnovationIn) -> dict:
    change = search.index(doc)
    later = change is not None and change > search.MAX_SMALL_CHANGE  # sửa nhiều: coi như nộp mới
    result = judge.annotate(search.check(doc.id, doc.roundId, include_later=later))
    result["changeRatio"] = None if change is None else round(change, 4)
    return result


@router.post("/innovations/{innovation_id}/check")
async def check(innovation_id: str, doc: InnovationIn) -> dict:
    if doc.id != innovation_id:
        raise HTTPException(400, "id không khớp")
    try:
        return await run_in_threadpool(_check, doc)
    except BudgetExceeded as e:
        raise HTTPException(429, str(e))
    except openai.OpenAIError as e:
        raise HTTPException(502, f"OpenAI lỗi: {type(e).__name__}")


@router.post("/innovations/{innovation_id}/check-draft")
async def check_draft(innovation_id: str, doc: InnovationIn) -> dict:
    """Bản nháp: chỉ embedding + tìm kiếm, không lưu kho, không gọi LLM."""
    if doc.id != innovation_id:
        raise HTTPException(400, "id không khớp")
    try:
        return await run_in_threadpool(search.check_draft, doc)
    except BudgetExceeded as e:
        raise HTTPException(429, str(e))
    except openai.OpenAIError as e:
        raise HTTPException(502, f"OpenAI lỗi: {type(e).__name__}")


@router.delete("/innovations/{innovation_id}", status_code=204)
async def delete(innovation_id: str) -> None:
    await run_in_threadpool(search.remove, innovation_id)


@router.get("/pairs/compare")
async def compare(a: str, b: str) -> dict:
    result = await run_in_threadpool(search.compare, a, b)
    if result is None:
        raise HTTPException(404, "Sáng kiến chưa có trong kho đối chiếu")
    return result


class Pair(BaseModel):
    a: str  # sáng kiến đang xem
    b: str  # sáng kiến tương tự
    author: bool = False  # người xem là tác giả của a: lời giải thích không nói nội dung của b


def _pair_scores(a: str, b: str) -> tuple[dict[str, float], float, float] | None:
    with search.engine.connect() as conn:
        docs = search._chunks(conn, [a, b])
    if a not in docs or b not in docs:
        return None
    scores, copied = search.pair_scores(docs[a], docs[b])
    return scores, round(search.weighted(scores), 4), copied


def _with_scores(j: dict, scores: dict[str, float], score: float, copied: float) -> dict:
    return {**j, "score": score, "sections": scores, "copiedRatio": round(copied, 4),
            # bản lưu cũ (trước bộ lọc ở judge.explain) còn phần một bên không có, vd "other"
            "overlappingSections": [s for s in j["overlappingSections"] if s in scores],
            "level": judge.final_level(search.level_of(score, copied), j["level"], copied)}


def _explain(pair: Pair) -> dict:
    s = _pair_scores(pair.a, pair.b)
    if s is None:
        raise KeyError
    scores, score, copied = s
    return _with_scores(judge.explain(pair.a, pair.b, score, pair.author), scores, score, copied)


def _cached_explain(a: str, b: str, author: bool = False) -> dict | None:
    """Lời giải thích đã lưu cho đúng nội dung hiện tại của cả hai bài; không gọi LLM."""
    hit = judge.cached(a, b, author)  # cùng khoá cache với /pairs/explain (chiều a/b, author, prompt, model)
    if hit is None:
        return None
    s = _pair_scores(a, b)
    return None if s is None else _with_scores(hit, *s)


@router.get("/pairs/explanation")
async def cached_explanation(a: str, b: str, author: bool = False) -> dict:
    """Chỉ đọc cache: miễn phí, không gọi LLM. {cached: false} khi chưa có hoặc một trong hai bài đã đổi."""
    hit = await run_in_threadpool(_cached_explain, a, b, author)
    return {"cached": False} if hit is None else {"cached": True, **hit}


@router.post("/pairs/explain")
async def explain(pair: Pair) -> dict:
    """[Giải thích]: cache có thì miễn phí; không thì gọi LLM một lần."""
    try:
        return await run_in_threadpool(_explain, pair)
    except KeyError:
        raise HTTPException(404, "Sáng kiến chưa có trong kho đối chiếu")
    except BudgetExceeded as e:
        raise HTTPException(429, str(e))
    except openai.OpenAIError as e:
        raise HTTPException(502, f"OpenAI lỗi: {type(e).__name__}")


class DraftPair(BaseModel):
    doc: InnovationIn  # bản nháp (không có trong kho)
    other: str  # sáng kiến tương tự trong kết quả kiểm tra nháp


@router.post("/pairs/compare-draft")
async def compare_draft(pair: DraftPair) -> dict:
    result = await run_in_threadpool(search.compare_draft, pair.doc, pair.other)
    if result is None:
        raise HTTPException(404, "Sáng kiến không nằm trong kho đối chiếu của bản nháp")
    return result


@router.post("/pairs/explain-draft")
async def explain_draft(pair: DraftPair) -> dict:
    try:
        result = await run_in_threadpool(judge.explain_draft, pair.doc, pair.other)
    except BudgetExceeded as e:
        raise HTTPException(429, str(e))
    except openai.OpenAIError as e:
        raise HTTPException(502, f"OpenAI lỗi: {type(e).__name__}")
    if result is None:
        raise HTTPException(404, "Sáng kiến không nằm trong kho đối chiếu của bản nháp")
    return result
