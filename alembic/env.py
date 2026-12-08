from logging.config import fileConfig

from alembic import context
from sqlalchemy import text

from app.db import engine

if context.config.config_file_name:
    fileConfig(context.config.config_file_name)

SCHEMA = "ai"

with engine.begin() as conn:
    # bảng phiên bản của Alembic nằm trong schema ai → schema phải có trước
    conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}"))
    context.configure(connection=conn, version_table_schema=SCHEMA, target_metadata=None)
    with context.begin_transaction():
        context.run_migrations()
