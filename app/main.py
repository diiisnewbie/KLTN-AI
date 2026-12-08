import hmac

from fastapi import Depends, FastAPI, Header, HTTPException

from app import api, db, scans, sync
from app.config import settings


def require_internal_key(x_internal_key: str = Header(default="")) -> None:
    if not hmac.compare_digest(x_internal_key, settings().internal_key):
        raise HTTPException(status_code=401, detail="Invalid internal key")


_docs = settings().docs_enabled
app = FastAPI(title="KLTN-AI", version="0.1.0", docs_url="/docs" if _docs else None,
              redoc_url="/redoc" if _docs else None, openapi_url="/openapi.json" if _docs else None)


@app.get("/health")
def health() -> dict:
    try:
        ok = db.ping()
    except Exception:
        ok = False
    if not ok:
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ok"}


app.include_router(api.router, dependencies=[Depends(require_internal_key)])
app.include_router(sync.router, dependencies=[Depends(require_internal_key)])
app.include_router(scans.router, dependencies=[Depends(require_internal_key)])
