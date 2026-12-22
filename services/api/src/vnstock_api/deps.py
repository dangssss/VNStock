"""Shared plumbing: Mongo / Elasticsearch handles, API key, small TTL cache, the {meta, data} envelope.

Handles are created lazily from settings + env (MONGO_URI, API_KEY) and can be swapped in tests (``set_handles``).
"""

from __future__ import annotations

import hmac
import math
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import cache
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import Header, HTTPException, status

from vnstock_common.settings import load_settings

VN = ZoneInfo("Asia/Ho_Chi_Minh")
_handles: dict[str, Any] = {}
_cache: dict[tuple, tuple[float, Any]] = {}


@cache
def settings() -> dict:
    return load_settings()


def _client() -> Any:
    if "client" not in _handles:
        from pymongo import MongoClient

        uri = os.getenv(settings()["serving"]["mongo"]["uri_env"], "mongodb://localhost:27017")
        _handles["client"] = MongoClient(uri, serverSelectionTimeoutMS=3000, tz_aware=True)
    return _handles["client"]


def db(name: str) -> Any:
    """'realtime' → serving_rt, 'batch' → serving_batch, 'app' → app (configs serving.mongo.databases)."""
    return _client()[settings()["serving"]["mongo"]["databases"][name]]


def es() -> Any:
    if "es" not in _handles:
        from elasticsearch import Elasticsearch

        _handles["es"] = Elasticsearch(settings()["serving"]["elasticsearch"]["url"], request_timeout=5, max_retries=0)
    return _handles["es"]


def set_handles(client: Any = None, es_client: Any = None) -> None:
    """Tests: inject a mongomock client / fake ES; clears the cache."""
    _handles.clear()
    _cache.clear()
    if client is not None:
        _handles["client"] = client
    if es_client is not None:
        _handles["es"] = es_client


def es_enabled() -> bool:
    """False where the environment does not deploy Elasticsearch (staging): skip ES instead of timing out."""
    return bool(settings()["serving"]["elasticsearch"].get("enabled", True))


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    """Constant-time API key check (NF-32); every endpoint except /health depends on it."""
    expected = os.getenv("API_KEY", "")
    # compare bytes: compare_digest raises TypeError on non-ASCII str, which would answer 500 instead of 401
    if not expected or not x_api_key or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="missing or invalid X-API-Key")


def cached(key: tuple, ttl: float, fn: Callable[[], Any]) -> Any:
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < ttl:
        return hit[1]
    val = fn()
    _cache[key] = (time.monotonic(), val)
    return val


def clean(x: Any) -> Any:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def pick(row: dict, keys: list[str]) -> dict:
    return {k: clean(row.get(k)) for k in keys}


def respond(data: Any, meta: dict | None = None) -> dict:
    meta = dict(meta or {})
    as_of = [m for m in (meta.get("batch_as_of"), meta.get("speed_as_of")) if m]
    if as_of:
        meta["as_of"] = max(as_of)
    meta["generated_at"] = datetime.now(UTC)
    return {"meta": meta, "data": data}


def now_vn() -> datetime:
    return datetime.now(VN)
