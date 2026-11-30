"""One logging setup for every service: JSON lines (Kibana) or console, level/format from settings.logging."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

QUIET = ("elastic_transport", "kafka", "py4j", "pymongo", "urllib3", "websockets")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False)


def setup_logging(settings: dict | None = None, service: str | None = None) -> None:
    cfg = (settings or {}).get("logging", {})
    handler = logging.StreamHandler(sys.stdout)
    if cfg.get("format", "json") == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s — %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(cfg.get("level", "INFO"))
    for name in QUIET:
        logging.getLogger(name).setLevel(logging.WARNING)
    if service:
        logging.getLogger(service).info("starting %s (env=%s)", service, (settings or {}).get("env"))
