"""Thời điểm sáng kiến vào kho lần đầu (≈ thứ tự nộp): nộp sau so với nộp trước, không ngược lại.

Revision ID: 0002
"""
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("alter table ai.documents add column if not exists first_seen_at timestamptz not null default now()")


def downgrade() -> None:
    op.execute("alter table ai.documents drop column if exists first_seen_at")
