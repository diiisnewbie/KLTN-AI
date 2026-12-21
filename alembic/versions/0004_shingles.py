"""Mã các cụm 8 từ của từng bài: tìm bài chép nguyên văn khi OpenAI lỗi, không phải quét cả kho (GIN).
null = chưa tạo → lần đồng bộ sau bổ sung (không gọi OpenAI).

Revision ID: 0004
"""
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE ai.documents ADD COLUMN IF NOT EXISTS shingles bigint[]")
    op.execute("CREATE INDEX IF NOT EXISTS ix_documents_shingles ON ai.documents USING gin (shingles)")


def downgrade() -> None:
    op.execute("ALTER TABLE ai.documents DROP COLUMN IF EXISTS shingles")
