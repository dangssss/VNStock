"""FastAPI entry point — ``uvicorn vnstock_api.main:app``.

Contract: ``contracts/api/openapi.yaml``. Endpoints are ported from ``archive/v1-poc:app/api/main.py``
one router at a time (see MIGRATION.md); only ``/api/v1/health`` exists in the skeleton.
"""

from __future__ import annotations

import hmac
import os
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, Header, HTTPException, status

app = FastAPI(title="VNStock Serving API", version="1.0.0", docs_url="/docs", redoc_url=None)


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    """Constant-time API key check; every endpoint except /health depends on it."""
    expected = os.getenv("API_KEY", "")
    if not expected or not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="missing or invalid X-API-Key")


@app.get("/api/v1/health", tags=["system"], operation_id="health")
def health() -> dict:
    # TODO(migration): read freshness of each layer from serving_rt / serving_batch metadata.
    return {"status": "ok", "layers": {}, "checked_at": datetime.now(UTC).isoformat()}


@app.get("/api/v1/whoami", tags=["system"], include_in_schema=False, dependencies=[Depends(require_key)])
def whoami() -> dict:
    return {"authenticated": True}
