import hmac

from fastapi import Depends, FastAPI, Header, HTTPException

from app import db
from app.config import settings


def require_internal_key(x_internal_key: str = Header(default="")) -> None:
    if not hmac.compare_digest(x_internal_key, settings().internal_key):
        raise HTTPException(status_code=401, detail="Invalid internal key")


app = FastAPI(title="KLTN-AI", version="0.1.0")


@app.get("/health")
def health() -> dict:
    try:
        ok = db.ping()
    except Exception:
        ok = False
    if not ok:
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ok"}


# Các router nghiệp vụ (bước 2+) đăng ký với dependencies=[Depends(require_internal_key)]
internal = [Depends(require_internal_key)]
