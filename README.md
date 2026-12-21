# KLTN-AI — kiểm tra trùng sáng kiến

Service FastAPI cho hệ thống quản lý sáng kiến (BE: KLTN-BE). Tìm 3 sáng kiến giống nhất (1 vector embedding
toàn bài, cosine). AI không kết luận trùng — người duyệt mở [So sánh] và tự đánh giá.

Plan: `docs/PLAN-AI-KIEM-TRA-TRUNG-DON-GIAN.md` trong thư mục dự án KLTN.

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

## Deploy trên Dokploy

AI chạy cạnh BE trên cùng server Dokploy, **chỉ trong mạng nội bộ** `dokploy-network` — không gắn domain, không publish cổng 8000.

1. Image: push `main` → GitHub Actions (`.github/workflows/docker-image.yml`) chạy test, build, đẩy `<DOCKERHUB_USERNAME>/kltn-ai:latest`
   (secret repo: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, tuỳ chọn `DOKPLOY_WEBHOOK_URL`).
   **Create Application** → Provider **Docker** → Docker Image `<DOCKERHUB_USERNAME>/kltn-ai:latest` (giống app BE).
2. **Không** thêm Domain, **không** thêm Port. Ghi lại **App Name** (vd `kltn-ai-x1y2z3`) — đó là hostname nội bộ.
3. Environment (khoá mới cho production, mỗi khoá ≥ 32 ký tự, vd `openssl rand -hex 32`):

   | Biến | Giá trị |
   |---|---|
   | `DATABASE_URL` | `postgresql+psycopg://…/…?sslmode=require` (Neon dùng chung với BE) |
   | `OPENAI_API_KEY` | key của Project OpenAI riêng, có budget limit |
   | `INTERNAL_KEY` | khoá BE → AI (= `AI_INTERNAL_KEY` ở BE) |
   | `BE_BASE_URL` | `http://<App Name của BE>:8080` (gọi nội bộ, không qua domain) |
   | `BE_INTERNAL_KEY` | khoá AI → BE (= `AI_INBOUND_KEY` ở BE), **khác** `INTERNAL_KEY` |
   | `DOCS_ENABLED` | `false` |
   | `BUDGET_DAILY_USD`, `BUDGET_MONTHLY_USD`, … | tuỳ chọn, mặc định xem `.env.example` |

4. Health check: `GET /health` cổng 8000. Lúc khởi động container tự chạy `alembic upgrade head` (schema `ai`).
5. Ở **BE** thêm: `AI_ENABLED=true`, `AI_BASE_URL=http://<App Name của AI>:8000`, `AI_INTERNAL_KEY`, `AI_INBOUND_KEY` rồi redeploy BE.
6. Kiểm tra: trang **Đồng bộ AI** của FE → **[Đồng bộ kho đối chiếu]** → hiện "Đồng bộ lần cuối … N sáng kiến".

Tắt AI: `AI_ENABLED=false` ở BE (giao diện AI tự ẩn, nghiệp vụ sáng kiến chạy bình thường).

## Chặn spam token

- Không gọi lại khi nội dung không đổi (`content_hash`).
- Trần ngân sách ngày/tháng (`BUDGET_DAILY_USD`, `BUDGET_MONTHLY_USD`) tính từ `ai.usage_daily`; vượt trần → không gọi OpenAI.
- Giới hạn `MAX_CALLS_PER_MINUTE`; đồng bộ chỉ dùng nửa hạn mức này.
- Trên OpenAI: dùng key của một Project riêng và đặt budget limit cho project đó.

## Khi OpenAI lỗi

- Circuit breaker (`app/breaker.py`): 3 lỗi mạng / máy chủ liên tiếp → ngừng gọi 2 phút; hết tiền / sai khoá → ngừng ngay 10 phút.
  Hết giờ thì gọi thử một lần: được → mở lại, lỗi → ngừng tiếp.
- Trong lúc đó tìm theo đoạn chữ trùng (cụm 8 từ, `ai.documents.shingles`, chỉ mục GIN); kết quả có `method: "TEXT"`.
- Bài lưu lúc lỗi không có vector; lần đồng bộ / kiểm tra sau tự tạo lại.

## Dữ liệu

Toàn bộ bảng nằm trong schema `ai` của Postgres dùng chung; không đụng bảng của BE.
