"""Đọc cấu hình từ .env (không cần thư viện ngoài) và biến môi trường."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_env(path: str | os.PathLike = ".env") -> None:
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _list(name: str, default: str) -> list[str]:
    return [x.strip().upper() for x in os.environ.get(name, default).split(",") if x.strip()]


@dataclass(frozen=True)
class Settings:
    api_key: str
    api_secret: str
    rest_url: str
    ws_url: str
    data_dir: Path
    baskets: list[str]
    indexes: list[str]
    stream_budget: int
    max_connections: int
    ohlc_per_hour: int
    ohlc_daily_guard: int
    secdef_per_minute: int
    other_per_second: float
    timezone: str


def settings(env_file: str | os.PathLike = ".env", require_keys: bool = True) -> Settings:
    load_env(env_file)
    key, secret = os.environ.get("DNSE_API_KEY", ""), os.environ.get("DNSE_API_SECRET", "")
    if require_keys and (not key or not secret):
        raise SystemExit("Thiếu DNSE_API_KEY / DNSE_API_SECRET: sao chép .env.example thành .env rồi điền khóa.")
    return Settings(
        api_key=key,
        api_secret=secret,
        rest_url=os.environ.get("DNSE_REST_URL", "https://openapi.dnse.com.vn").rstrip("/"),
        ws_url=os.environ.get("DNSE_WS_URL", "wss://ws-openapi.dnse.com.vn").rstrip("/"),
        data_dir=Path(os.environ.get("DATA_DIR", "data")),
        baskets=_list("DNSE_BASKETS", "VN30"),
        indexes=_list("DNSE_INDEXES", "VNINDEX,VN30,HNX,HNX30,UPCOM"),
        stream_budget=int(os.environ.get("DNSE_STREAM_BUDGET", "190")),
        max_connections=int(os.environ.get("DNSE_MAX_CONNECTIONS", "10")),
        ohlc_per_hour=int(os.environ.get("OHLC_PER_HOUR", "50000")),
        ohlc_daily_guard=int(os.environ.get("OHLC_DAILY_GUARD", "90000")),
        secdef_per_minute=int(os.environ.get("SECDEF_PER_MINUTE", "15")),
        other_per_second=float(os.environ.get("OTHER_PER_SECOND", "5")),
        timezone=os.environ.get("CRAWL_TZ", "Asia/Ho_Chi_Minh"),
    )
