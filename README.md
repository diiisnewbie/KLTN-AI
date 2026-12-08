# KLTN-AI — kiểm tra trùng sáng kiến

Service FastAPI cho hệ thống quản lý sáng kiến (BE: KLTN-BE). Tìm sáng kiến tương tự bằng embedding + full-text,
LLM chỉ giải thích các cặp trùng cao. Kết quả chỉ mang tính tham khảo.

Plan chi tiết: `docs/PLAN-AI-KIEM-TRA-TRUNG-SANG-KIEN.md` trong thư mục dự án KLTN.

## Chạy local

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"     # Linux/macOS: .venv/bin/pip
cp .env.example .env                      # điền DATABASE_URL, INTERNAL_KEY, OPENAI_API_KEY
.venv/Scripts/alembic upgrade head        # tạo schema ai (+ extension vector)
.venv/Scripts/uvicorn app.main:app --reload
curl http://localhost:8000/health
```

## Docker

```bash
docker build -t kltn-ai .
docker run --env-file .env -p 127.0.0.1:8000:8000 kltn-ai
```

Chỉ mở cổng trong mạng nội bộ (`127.0.0.1` hoặc network của docker compose): BE gọi kèm header `X-Internal-Key`.

## Chặn spam token

- Không gọi lại khi nội dung không đổi (`content_hash`) và cache lời chấm theo cặp (`ai.pair_judgements`).
- Trần ngân sách ngày/tháng (`BUDGET_DAILY_USD`, `BUDGET_MONTHLY_USD`) tính từ `ai.usage_daily`; vượt trần → không gọi OpenAI.
- Cầu dao `MAX_CALLS_PER_MINUTE`.
- Trên OpenAI: dùng key của một Project riêng và đặt budget limit cho project đó.

## Dữ liệu

Toàn bộ bảng nằm trong schema `ai` của Postgres dùng chung; không đụng bảng của BE.
