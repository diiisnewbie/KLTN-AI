"""Rút gọn AI: 1 vector toàn bài ở ai.documents; bỏ vector từng phần, full-text, cache LLM, rà soát đợt.
docs/PLAN-AI-KIEM-TRA-TRUNG-DON-GIAN.md. Sau khi chạy: đồng bộ (/sync/run) để embed lại cả kho.

Revision ID: 0003
"""
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP TABLE IF EXISTS ai.pair_judgements")
    op.execute("DROP TABLE IF EXISTS ai.scans")
    op.execute("ALTER TABLE ai.documents ADD COLUMN IF NOT EXISTS embedding vector(1024)")
    op.execute("ALTER TABLE ai.documents ADD COLUMN IF NOT EXISTS embed_model text")  # null → lần đồng bộ sau embed lại
    op.execute("CREATE INDEX IF NOT EXISTS ix_documents_embedding ON ai.documents USING hnsw (embedding vector_cosine_ops)")
    # chunks chỉ còn chữ từng phần cho [So sánh]; chỉ mục của các cột bị xoá tự mất theo
    for col in ("tsv", "embedding", "embed_model"):
        op.execute(f"ALTER TABLE ai.chunks DROP COLUMN IF EXISTS {col}")


def downgrade() -> None:
    raise NotImplementedError("Không quay lại được: vector từng phần và cache LLM đã bị xoá")
