"""Slack Incoming Webhook client shared by producers (ops alerts) and services/notifier (product alerts).

    from vnstock_common.slack import send, ops_alert
    send("alerts", "🔺 FPT +5,2%", fields={"Giá": "47,90"}, url="http://…/symbol/FPT")
    ops_alert("DNSE producer: auth failed", error="…")      # never raises

- channel "alerts" → #stock-alerts, "ops" → #stock-ops; webhook URLs come from env vars named in
  configs (alerts.slack.*_webhook_env), default SLACK_WEBHOOK_ALERTS / SLACK_WEBHOOK_OPS.
- HTTP 429: wait Retry-After then retry (max 3). Other errors raise SlackError. Webhook URLs are never logged.

Ported from archive/v1-poc:pipeline/slack_notify.py.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone

import urllib3

log = logging.getLogger(__name__)
_http = urllib3.PoolManager(timeout=urllib3.Timeout(connect=5, read=10))
_VN = timezone(timedelta(hours=7))
WEBHOOK_ENV = {"alerts": "SLACK_WEBHOOK_ALERTS", "ops": "SLACK_WEBHOOK_OPS"}


class SlackError(Exception):
    pass


def webhook(channel: str) -> str:
    return os.getenv(WEBHOOK_ENV[channel], "")


def build_payload(title: str, fields: dict | None = None, url: str | None = None, note: str | None = None) -> dict:
    ts = datetime.now(_VN).strftime("%H:%M:%S %d/%m/%Y")
    blocks: list[dict] = [{"type": "section", "text": {"type": "mrkdwn", "text": f"*{title}*"}}]
    if fields:
        items = list(fields.items())[:10]
        blocks.append({"type": "section", "fields": [{"type": "mrkdwn", "text": f"*{k}*\n{v}"} for k, v in items]})
    if url:
        button = {"type": "button", "text": {"type": "plain_text", "text": "Xem trên dashboard"}, "url": url}
        blocks.append({"type": "actions", "elements": [button]})
    ctx = f"{ts} · Không phải khuyến nghị đầu tư" + (f" · {note}" if note else "")
    blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": ctx}]})
    return {"text": title, "blocks": blocks}


def send(
    channel: str,
    title: str,
    fields: dict | None = None,
    url: str | None = None,
    note: str | None = None,
    retries: int = 3,
) -> None:
    hook = webhook(channel)
    if not hook:
        raise SlackError(f"webhook for channel '{channel}' is not configured ({WEBHOOK_ENV[channel]})")
    body = json.dumps(build_payload(title, fields, url, note)).encode()
    for attempt in range(retries + 1):
        r = _http.request("POST", hook, body=body, headers={"Content-Type": "application/json"})
        if r.status == 200:
            return
        if r.status == 429 and attempt < retries:
            time.sleep(int(r.headers.get("Retry-After", "1")))
            continue
        raise SlackError(f"Slack returned HTTP {r.status}: {r.data.decode()[:200]}")


def ops_alert(title: str, **fields) -> None:
    """Post to #stock-ops if configured; never breaks the caller."""
    if not webhook("ops"):
        return
    try:
        send("ops", title, fields={k: str(v)[:300] for k, v in fields.items()})
    except Exception as e:
        log.error("ops alert failed: %s", e)
