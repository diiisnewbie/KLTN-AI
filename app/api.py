"""API nội bộ cho BE (bắt buộc X-Internal-Key, gắn ở main.py)."""
import openai
from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from app import search
from app.text import InnovationIn
from app.usage import BudgetExceeded

router = APIRouter()


def _check(doc: InnovationIn) -> dict:
    search.index(doc)
    return search.check(doc.id, doc.roundId)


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


@router.delete("/innovations/{innovation_id}", status_code=204)
async def delete(innovation_id: str) -> None:
    await run_in_threadpool(search.remove, innovation_id)


@router.get("/pairs/compare")
async def compare(a: str, b: str) -> dict:
    result = await run_in_threadpool(search.compare, a, b)
    if result is None:
        raise HTTPException(404, "Sáng kiến chưa có trong kho đối chiếu")
    return result
