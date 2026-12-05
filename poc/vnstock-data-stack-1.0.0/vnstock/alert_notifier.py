"""alert-notifier (consumer group alert-notifier): Kafka `alerts` -> Slack.

#stock-alerts: cảnh báo giá, khối lượng, đỉnh lịch sử, chỉ số (speed layer phát hiện)
#data-ops:     lỗi vận hành (hdfs-sink, rest-ingest...)
Tối đa 20 tin mỗi phút mỗi kênh; vượt thì gộp thành một tin tổng hợp. Không cấu hình webhook thì chỉ ghi log.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque

import requests

from . import bus

log = logging.getLogger("vnstock.alert_notifier")
ICON = {
    "price_up": ":chart_with_upwards_trend:",
    "price_down": ":chart_with_downwards_trend:",
    "ceiling": ":large_purple_circle:",
    "floor": ":large_blue_circle:",
    "volume_spike": ":loudspeaker:",
    "new_ath": ":trophy:",
    "index_move": ":bar_chart:",
}


def slack_message(a: dict) -> dict:
    kind = a.get("type") or ""
    icon = ":rotating_light:" if kind.startswith("ops.") else ICON.get(kind, ":bell:")
    facts = []
    if a.get("price") is not None:
        facts.append(f"Giá *{a['price']:,.2f}*")
    if a.get("pct") is not None:
        facts.append(f"so với TC *{a['pct'] * 100:+.2f}%*")
    if a.get("pred_vol") is not None:
        facts.append(f"biến động dự báo {a['pred_vol'] * 100:.2f}%/ngày")
    context = " · ".join(
        filter(None, [str(a.get("at") or ""), "Không phải khuyến nghị đầu tư" if not kind.startswith("ops.") else ""])
    )
    return {
        "text": f"{icon} {a.get('title')}",
        "blocks": [
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"{icon} *{a.get('title')}*" + (f"\n{' · '.join(facts)}" if facts else ""),
                },
            },
            {"type": "context", "elements": [{"type": "mrkdwn", "text": context or " "}]},
        ],
    }


class Notifier:
    def __init__(self, webhooks: dict[str, str], post=requests.post, clock=time.monotonic, per_minute: int = 20):
        self.webhooks, self.post, self.clock, self.per_minute = webhooks, post, clock, per_minute
        self.sent: dict[str, deque] = defaultdict(deque)
        self.overflow: dict[str, list] = defaultdict(list)

    def _send(self, channel: str, payload: dict) -> None:
        url = self.webhooks.get(channel)
        if not url:
            log.info("[#%s] %s", channel, payload["text"])
            return
        r = self.post(url, json=payload, timeout=10)
        if getattr(r, "status_code", 200) >= 300:
            log.warning("Slack #%s trả HTTP %s: %s", channel, r.status_code, getattr(r, "text", "")[:200])

    def _window(self, channel: str) -> deque:
        window = self.sent[channel]
        while window and self.clock() - window[0] > 60:
            window.popleft()
        return window

    def handle(self, alert: dict) -> str:
        channel = alert.get("channel") or (
            "data-ops" if str(alert.get("type", "")).startswith("ops.") else "stock-alerts"
        )
        window = self._window(channel)
        if len(window) >= self.per_minute:
            self.overflow[channel].append(alert)
            return "gộp"
        window.append(self.clock())
        self._send(channel, slack_message(alert))
        return "gửi"

    def flush_overflow(self) -> None:
        for channel, alerts in list(self.overflow.items()):
            if alerts and len(self._window(channel)) < self.per_minute:
                names = ", ".join(sorted({a.get("symbol") or a.get("type", "") for a in alerts})[:20])
                self._send(channel, {"text": f":bell: Thêm {len(alerts)} cảnh báo trong phút qua: {names}"})
                self.sent[channel].append(self.clock())
                self.overflow[channel] = []

    def run(self, consumer, stop=lambda: False) -> None:
        while not stop():
            for msgs in consumer.poll(timeout_ms=1000, max_records=200).values():
                for msg in msgs:
                    try:
                        self.handle(bus.decode(msg.value))
                    except Exception as exc:
                        log.warning("Không gửi được cảnh báo offset %s: %s", msg.offset, exc)
            self.flush_overflow()
            consumer.commit()


def main() -> None:
    from . import config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config.load()
    Notifier({"stock-alerts": cfg.slack_alerts, "data-ops": cfg.slack_ops}).run(
        bus.consumer(cfg, "alert-notifier", ("alerts",))
    )


if __name__ == "__main__":
    main()
