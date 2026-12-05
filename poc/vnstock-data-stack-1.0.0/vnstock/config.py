"""Cấu hình lấy từ biến môi trường (ô CONFIG trong sơ đồ)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _list(value: str) -> list[str]:
    return [x.strip().upper() for x in value.split(",") if x.strip()]


@dataclass(frozen=True)
class Config:
    mongo_uri: str
    mongo_db: str
    kafka_bootstrap: str
    api_key: str
    api_url: str
    app_password: str
    dnse_api_key: str
    dnse_api_secret: str
    dnse_rest_url: str
    dnse_ws_url: str
    baskets: list
    indexes: list
    stream_budget: int
    max_connections: int
    crawl_dir: str
    sectors_csv: str
    min_value_vnd: float
    price_unit_vnd: float
    tick_qty_unit: float
    amount_unit_vnd: float
    tick_ttl_days: int
    tracked_top_volume: int
    ohlc_daily_guard: int
    ohlc_per_hour: int
    secdef_per_minute: int
    realtime_scope: str
    ui_refresh_seconds: int
    speed_flush_seconds: float
    lake_uri: str
    webhdfs_url: str
    hdfs_user: str
    checkpoint_dir: str
    slack_alerts: str
    slack_ops: str
    alert_pct: tuple
    alert_volume_x: float
    speed_trigger_seconds: int
    mlflow_uri: str
    state_dir: str


def load() -> Config:
    e = os.environ.get
    return Config(
        mongo_uri=e("MONGO_URI", "mongodb://localhost:27017"),
        mongo_db=e("MONGO_DB", "market"),
        kafka_bootstrap=e("KAFKA_BOOTSTRAP", "localhost:9094"),
        api_key=e("API_KEY", ""),
        api_url=e("API_URL", "http://localhost:8000").rstrip("/"),
        app_password=e("APP_PASSWORD", ""),
        dnse_api_key=e("DNSE_API_KEY", ""),
        dnse_api_secret=e("DNSE_API_SECRET", ""),
        dnse_rest_url=e("DNSE_REST_URL", "https://openapi.dnse.com.vn"),
        dnse_ws_url=e("DNSE_WS_URL", "wss://ws-openapi.dnse.com.vn"),
        baskets=_list(e("DNSE_BASKETS", "VN30")),
        indexes=_list(e("DNSE_INDEXES", "VNINDEX,VN30,HNX,HNX30,UPCOM")),
        stream_budget=int(e("DNSE_STREAM_BUDGET", "190")),
        max_connections=int(e("DNSE_MAX_CONNECTIONS", "10")),
        crawl_dir=e("CRAWL_DIR", "/crawl"),
        sectors_csv=e("SECTORS_CSV", "/crawl/sectors_dnse.csv"),
        min_value_vnd=float(e("MIN_VALUE_VND", "1e9")),
        # Đơn vị DNSE (ô Giới hạn DNSE): giá nghìn đồng, KL tick theo lô 10 CP, GT tỷ đồng.
        price_unit_vnd=float(e("PRICE_UNIT_VND", "1000")),
        tick_qty_unit=float(e("TICK_QTY_UNIT", "10")),
        amount_unit_vnd=float(e("AMOUNT_UNIT_VND", "1e9")),
        tick_ttl_days=int(e("TICK_TTL_DAYS", "90")),
        tracked_top_volume=int(e("TRACKED_TOP_VOLUME", "15")),
        ohlc_daily_guard=int(e("OHLC_DAILY_GUARD", "90000")),
        ohlc_per_hour=int(e("OHLC_PER_HOUR", "50000")),
        secdef_per_minute=int(e("SECDEF_PER_MINUTE", "15")),
        # market: tick realtime cho toàn bộ cổ phiếu (1 stream/mã) + kênh chi tiết
        # cho mã theo dõi; tracked: chỉ mã theo dõi.
        realtime_scope=e("REALTIME_SCOPE", "market").strip().lower(),
        ui_refresh_seconds=max(5, int(e("UI_REFRESH_SECONDS", "30"))),
        speed_flush_seconds=float(e("SPEED_FLUSH_SECONDS", "5")),
        # Batch layer: master dataset bất biến trên HDFS (hdfs://) hoặc thư mục dùng chung
        # (file://).
        lake_uri=e("LAKE_URI", "file:///tmp/vnstock-lake").rstrip("/"),
        webhdfs_url=e("WEBHDFS_URL", "http://namenode:9870"),
        hdfs_user=e("HDFS_USER", "root"),
        checkpoint_dir=e("CHECKPOINT_DIR", "/tmp/vnstock-checkpoints"),  # noqa: S108 - container-local default
        slack_alerts=e("SLACK_WEBHOOK_ALERTS", ""),
        slack_ops=e("SLACK_WEBHOOK_OPS", ""),
        alert_pct=tuple(float(x) for x in e("ALERT_PCT_LEVELS", "0.03,0.05").split(",")),
        alert_volume_x=float(e("ALERT_VOLUME_X", "2.0")),
        speed_trigger_seconds=int(e("SPEED_TRIGGER_SECONDS", "5")),
        mlflow_uri=e("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
        state_dir=e("STATE_DIR", "/tmp/vnstock-state"),  # noqa: S108 - container-local default
    )
