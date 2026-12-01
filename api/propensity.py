"""Vercel entry point: the Payment Propensity page's data (read-only), /api/phase2/scores and /api/phase2/story.

The page itself is the React app in app/frontend, built for /propensity/ (npm run build:site). This serves only the
app backend's Phase 2 GET endpoints; nothing here writes to the database. Open site, no sign-in (see api/index.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app" / "backend"))

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from salud_app.db import DatabaseNotConfigured  # noqa: E402
from salud_app.routers import phase2  # noqa: E402

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(phase2.router, prefix="/api")


@app.middleware("http")
async def headers(request: Request, call_next):
    if request.method != "GET":
        return JSONResponse(status_code=405, content={"detail": "read-only"})
    r = await call_next(request)
    r.headers["X-Robots-Tag"] = "noindex, nofollow"
    r.headers["Cache-Control"] = "no-store"
    r.headers["X-Content-Type-Options"] = "nosniff"
    return r


@app.exception_handler(DatabaseNotConfigured)
@app.exception_handler(RuntimeError)
def unavailable(_: Request, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)[:300]})
