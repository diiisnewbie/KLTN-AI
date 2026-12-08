"""Chặn spam token: trần ngân sách ngày/tháng (ai.usage_daily) và cầu dao số lần gọi/phút."""
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone

from sqlalchemy import text

from app.config import settings
from app.db import engine

VN = timezone(timedelta(hours=7))  # Việt Nam không có giờ mùa hè
BREAKER_PAUSE_S = 120


class BudgetExceeded(Exception):
    pass


# shortcut: cầu dao giữ trong bộ nhớ của 1 tiến trình; chạy nhiều worker thì mỗi worker đếm riêng → chuyển sang DB/Redis khi scale.
_calls: deque[float] = deque()
_lock = threading.Lock()
_paused_until = 0.0


def _today():
    return datetime.now(VN).date()


def ensure_budget(estimated_usd: float) -> None:
    """Gọi TRƯỚC mỗi lần gọi OpenAI. Vượt trần hoặc cầu dao đang ngắt → BudgetExceeded."""
    global _paused_until
    with _lock:  # nhiều luồng cùng gọi: đếm và giữ chỗ trong một bước
        now = time.monotonic()
        if now < _paused_until:
            raise BudgetExceeded("Tạm ngắt do gọi AI quá dày")
        while _calls and now - _calls[0] > 60:
            _calls.popleft()
        if len(_calls) >= settings().max_calls_per_minute:
            _paused_until = now + BREAKER_PAUSE_S
            raise BudgetExceeded("Tạm ngắt do gọi AI quá dày")
        _calls.append(now)

    today = _today()
    with engine.connect() as conn:
        day, month = conn.execute(text("""
            select coalesce(sum(cost_usd) filter (where day = :d), 0),
                   coalesce(sum(cost_usd) filter (where day >= date_trunc('month', cast(:d as date))), 0)
            from ai.usage_daily"""), {"d": today}).one()
    s = settings()
    if float(day) + estimated_usd > s.budget_daily_usd or float(month) + estimated_usd > s.budget_monthly_usd:
        raise BudgetExceeded("Hết hạn mức AI")


def record(kind: str, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
    with engine.begin() as conn:
        conn.execute(text("""
            insert into ai.usage_daily (day, kind, calls, input_tokens, output_tokens, cost_usd)
            values (:d, :k, 1, :i, :o, :c)
            on conflict (day, kind) do update set
                calls = ai.usage_daily.calls + 1,
                input_tokens = ai.usage_daily.input_tokens + excluded.input_tokens,
                output_tokens = ai.usage_daily.output_tokens + excluded.output_tokens,
                cost_usd = ai.usage_daily.cost_usd + excluded.cost_usd"""),
            {"d": _today(), "k": kind, "i": input_tokens, "o": output_tokens, "c": cost_usd})


def month_cost() -> dict:
    """Chi phí tháng này theo loại (embed / llm) và trần ngày / tháng."""
    with engine.connect() as conn:
        rows = conn.execute(text("""
            select kind, sum(calls), sum(cost_usd) from ai.usage_daily
            where day >= date_trunc('month', cast(:d as date)) group by kind"""), {"d": _today()}).all()
    s = settings()
    by_kind = {k: {"calls": int(c), "costUsd": float(v)} for k, c, v in rows}
    return {"month": _today().strftime("%Y-%m"), "costUsd": round(sum(x["costUsd"] for x in by_kind.values()), 6),
            "byKind": by_kind, "budgetMonthlyUsd": s.budget_monthly_usd, "budgetDailyUsd": s.budget_daily_usd}
