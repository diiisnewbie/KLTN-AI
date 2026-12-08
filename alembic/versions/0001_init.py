"""schema ai: tài liệu, đoạn + vector, cache chấm cặp, chi phí, rà soát

Revision ID: 0001
Revises:
"""
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""
    CREATE TABLE ai.documents (
        id              text PRIMARY KEY,          -- = innovation id của BE
        title           text NOT NULL,
        round_id        text,
        academic_year   text,
        department_id   text,
        department_name text,
        status          text NOT NULL,
        recognized      boolean NOT NULL DEFAULT false,
        content_hash    text NOT NULL,
        synced_at       timestamptz NOT NULL DEFAULT now()
    )""")
    op.execute("CREATE INDEX ix_documents_round ON ai.documents (round_id)")

    op.execute("""
    CREATE TABLE ai.chunks (
        id          bigserial PRIMARY KEY,
        document_id text NOT NULL REFERENCES ai.documents(id) ON DELETE CASCADE,
        section     text NOT NULL,                 -- problem | solution | result | other
        text        text NOT NULL,
        tsv         tsvector GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED,
        embedding   vector(1024) NOT NULL,
        embed_model text NOT NULL,
        UNIQUE (document_id, section)
    )""")
    op.execute("CREATE INDEX ix_chunks_embedding ON ai.chunks USING hnsw (embedding vector_cosine_ops)")
    op.execute("CREATE INDEX ix_chunks_tsv ON ai.chunks USING gin (tsv)")

    # cache lời chấm của LLM: cùng nội dung + model + prompt thì không gọi lại
    op.execute("""
    CREATE TABLE ai.pair_judgements (
        doc_a          text NOT NULL,
        doc_b          text NOT NULL,
        hash_a         text NOT NULL,
        hash_b         text NOT NULL,
        llm_model      text NOT NULL,
        prompt_version text NOT NULL,
        score          real NOT NULL,
        level          text NOT NULL,
        sections       jsonb NOT NULL DEFAULT '[]',
        explanation    text,
        created_at     timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (doc_a, doc_b, hash_a, hash_b, llm_model, prompt_version),
        CHECK (doc_a < doc_b)
    )""")

    # trần ngân sách: mọi lần gọi OpenAI đều cộng vào đây trước khi xét lần gọi tiếp
    op.execute("""
    CREATE TABLE ai.usage_daily (
        day           date NOT NULL,
        kind          text NOT NULL,              -- embed | llm
        calls         integer NOT NULL DEFAULT 0,
        input_tokens  bigint NOT NULL DEFAULT 0,
        output_tokens bigint NOT NULL DEFAULT 0,
        cost_usd      numeric(10, 6) NOT NULL DEFAULT 0,
        PRIMARY KEY (day, kind)
    )""")

    op.execute("""
    CREATE TABLE ai.scans (
        id          bigserial PRIMARY KEY,
        round_id    text NOT NULL,
        status      text NOT NULL,               -- RUNNING | DONE | FAILED
        progress    integer NOT NULL DEFAULT 0,
        total       integer NOT NULL DEFAULT 0,
        groups      jsonb NOT NULL DEFAULT '[]',
        cost_usd    numeric(10, 6) NOT NULL DEFAULT 0,
        started_at  timestamptz NOT NULL DEFAULT now(),
        finished_at timestamptz
    )""")
    # một đợt chỉ có một lượt rà soát đang chạy
    op.execute("CREATE UNIQUE INDEX ux_scans_running ON ai.scans (round_id) WHERE status = 'RUNNING'")


def downgrade() -> None:
    for table in ("scans", "usage_daily", "pair_judgements", "chunks", "documents"):
        op.execute(f"DROP TABLE IF EXISTS ai.{table}")
