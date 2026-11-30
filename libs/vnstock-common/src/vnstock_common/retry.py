"""Retry a store call while ES/Mongo/Kafka is temporarily unavailable instead of crash-looping the container.

Kafka offsets are committed only after a successful write, so retrying the same batch loses nothing.
Exceptions listed in ``fatal`` (bad data — retrying will not help) are re-raised at once so the caller can
dead-letter the record instead of getting stuck on it forever.

Ported from archive/v1-poc:pipeline/retry.py (ops_alert moved to vnstock_common.slack.ops_alert).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

log = logging.getLogger(__name__)


def until_ok[T](
    fn: Callable[[], T],
    what: str,
    should_stop: Callable[[], bool] = lambda: False,
    max_wait: float = 60.0,
    fatal: tuple[type[BaseException], ...] = (),
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    wait = 1.0
    while True:
        try:
            return fn()
        except fatal:
            raise
        except Exception as e:
            if should_stop():
                raise
            log.warning("%s failed (%s: %s) — retry in %.0fs", what, type(e).__name__, str(e)[:120], wait)
            sleep(wait)
            wait = min(wait * 2, max_wait)
