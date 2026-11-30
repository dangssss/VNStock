"""FastAPI entry point — ``uvicorn vnstock_api.main:app``.

Contract: ``contracts/api/openapi.yaml`` (every path here must be declared there — services/api/tests). Port of
``archive/v1-poc:app/api/main.py`` on the v2 serving views: serving_batch (Spark batch), serving_rt (streaming), app
(user data), Elasticsearch vnstock-news. Responses are ``{meta, data}``; market money in VND.
"""

from __future__ import annotations

from fastapi import Depends, FastAPI

from vnstock_api import content, market, user
from vnstock_api.deps import require_key

app = FastAPI(
    title="VNStock Serving API",
    version="1.1.0",
    description="Serving layer (Lambda) — dữ liệu DNSE. Không phải khuyến nghị đầu tư.",
    docs_url="/docs",
    redoc_url=None,
)
app.include_router(market.public)
app.include_router(market.router)
app.include_router(content.router)
app.include_router(user.router)


@app.get("/api/v1/whoami", tags=["system"], include_in_schema=False, dependencies=[Depends(require_key)])
def whoami() -> dict:
    return {"authenticated": True}
