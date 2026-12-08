from sqlalchemy import create_engine, text

from app.config import settings

# pool_pre_ping: Neon đóng kết nối rảnh, kiểm tra trước khi dùng lại
engine = create_engine(settings().database_url, pool_pre_ping=True, pool_size=5)


def ping() -> bool:
    with engine.connect() as conn:
        return conn.execute(text("select 1")).scalar() == 1
