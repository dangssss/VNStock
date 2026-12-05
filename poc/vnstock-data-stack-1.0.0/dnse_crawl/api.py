"""Gọi REST DNSE qua SDK chính thức: giới hạn tốc độ, chặn hạn mức ngày, thử lại khi 429/5xx."""

from __future__ import annotations

import json
import logging
import time
from collections import deque

log = logging.getLogger("dnse_crawl.api")


class AuthError(RuntimeError):
    pass


class ApiError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, text: str = ""):
        super().__init__(message)
        self.status, self.text = status, text


class QuotaExceededError(RuntimeError):
    pass


class RateLimiter:
    """Cửa sổ trượt: tối đa `limit` lượt trong `period` giây."""

    def __init__(self, limit: int, period: float, clock=time.monotonic, sleep=time.sleep):
        self.limit, self.period, self.clock, self.sleep = limit, period, clock, sleep
        self.calls: deque[float] = deque()

    def acquire(self) -> None:
        while True:
            now = self.clock()
            while self.calls and now - self.calls[0] >= self.period:
                self.calls.popleft()
            if len(self.calls) < self.limit:
                self.calls.append(now)
                return
            self.sleep(self.period - (now - self.calls[0]) + 0.01)


class DnseRest:
    def __init__(self, settings, store, client=None, sleep=time.sleep):
        if client is None:
            from dnse import DNSEClient

            client = DNSEClient(api_key=settings.api_key, api_secret=settings.api_secret, base_url=settings.rest_url)
        self.client, self.store, self.sleep = client, store, sleep
        self.daily_guard = settings.ohlc_daily_guard
        self.limiters = {
            "ohlc": RateLimiter(settings.ohlc_per_hour, 3600, sleep=sleep),
            "secdef": RateLimiter(settings.secdef_per_minute, 60, sleep=sleep),
            "other": RateLimiter(max(1, int(settings.other_per_second)), 1, sleep=sleep),
        }

    def _count_ohlc(self) -> None:
        quota = self.store.state.setdefault("quota", {})
        today = self.store.today()
        if quota.get("date") != today:
            quota.clear()
            quota["date"] = today
        if quota.get("ohlc", 0) >= self.daily_guard:
            raise QuotaExceededError(
                f"Đã dùng {quota['ohlc']} lượt OHLC hôm nay (chặn ở {self.daily_guard}); chạy lại vào ngày mai."
            )
        quota["ohlc"] = quota.get("ohlc", 0) + 1

    def call(self, kind: str, method: str, *args, **kwargs):
        fn = getattr(self.client, method)
        delay = 1.0
        for attempt in range(1, 7):
            self.limiters[kind].acquire()
            if kind == "ohlc":
                self._count_ohlc()
            status, body = fn(*args, **kwargs)
            if status is not None and 200 <= status < 300:
                try:
                    return json.loads(body) if body else None
                except json.JSONDecodeError:
                    return body
            text = (body or "")[:300]
            if status in (401, 403):
                raise AuthError(
                    f"DNSE từ chối xác thực (HTTP {status}): {text}. Kiểm tra API key/secret và DNSE_API_VERSION."
                )
            if status in (429,) or status is None or status >= 500:
                log.warning("HTTP %s ở %s (lần %d), chờ %.0f s: %s", status, method, attempt, delay, text)
                self.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            raise ApiError(f"HTTP {status} ở {method}{args} {kwargs}: {text}", status, text)
        raise ApiError(f"Hết lượt thử lại ở {method}{args} {kwargs}", status, text)
