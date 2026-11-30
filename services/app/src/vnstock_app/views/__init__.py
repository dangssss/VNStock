"""One module per page (``render(ctx)``); named ``views`` so Streamlit does not auto-discover a ``pages/`` folder."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta


@dataclass
class Ctx:
    window: str = "24h"
    exchange: str = "ALL"
    refresh: timedelta | None = None
