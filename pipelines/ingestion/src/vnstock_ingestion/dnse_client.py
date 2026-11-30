"""DNSE OpenAPI wire protocol shared by producer_dnse (WebSocket) and rest_ingest (REST).

Signing follows the official SDK github.com/dnse-tech/openapi-sdk, verified against the live API on 25/11/2026:
- WebSocket auth: hex(HMAC-SHA256(secret, "{api_key}:{timestamp}:{nonce}"))
- REST: urlencode(base64(HMAC-SHA256(secret, "(request-target): <method> <path>\\ndate: <RFC1123>\\nnonce: <hex>")))

Ported from archive/v1-poc:pipeline/dnse_common.py and dnse_rest.py.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import uuid
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any
from urllib import parse

import msgpack
import urllib3

VN = timezone(timedelta(hours=7))


# ── WebSocket ─────────────────────────────────────────────────────────
def sign(api_key: str, api_secret: str, timestamp: int, nonce: str) -> str:
    msg = f"{api_key}:{timestamp}:{nonce}".encode()
    return hmac.new(api_secret.encode(), msg, hashlib.sha256).hexdigest()


def decode(raw: str | bytes | bytearray) -> Any:
    """We ask for encoding=json but the server confirms channels as *.msgpack, so accept both."""
    if isinstance(raw, bytes | bytearray):
        try:
            return json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return msgpack.unpackb(raw, raw=False, strict_map_key=False)
    return json.loads(raw)


# ── Time ──────────────────────────────────────────────────────────────
def to_iso(t: Any) -> str | None:
    """DNSE mixes {Seconds, Nanos}, epoch (s or ms) and naive VN-local strings → ISO-8601 UTC."""
    if isinstance(t, dict) and "Seconds" in t:
        ts = int(t["Seconds"]) + int(t.get("Nanos", 0)) / 1e9
        return datetime.fromtimestamp(ts, UTC).isoformat()
    if isinstance(t, int | float) and not isinstance(t, bool):
        return datetime.fromtimestamp(t / 1000 if t > 1e11 else t, UTC).isoformat()
    if isinstance(t, str) and t:
        # "2026-11-25 08:00:19.517" (security_definition, estimated index): VN local time without offset
        try:
            d = datetime.fromisoformat(t.replace(" ", "T"))
        except ValueError:
            return None
        if d.tzinfo is None:
            d = d.replace(tzinfo=VN)
        return d.astimezone(UTC).isoformat()
    return None


def pick_secdef(records: Any, board: str = "G1", day: date | None = None) -> dict | None:
    """LATEST secdef record of ``board`` (optionally only for VN date ``day``).

    /price/{sym}/secdef can return several records for the same board including stale ones
    (e.g. AAV: one from 14/05/2026 at 6.8 and one from 25/11/2026 at 3.4) — never take the first one.
    """
    if not isinstance(records, list):
        return None
    candidates = []
    for r in records:
        if r.get("boardId") != board or r.get("basicPrice") is None:
            continue
        iso = to_iso(r.get("time"))
        if not iso:
            continue
        t = datetime.fromisoformat(iso).astimezone(VN)
        if day is not None and t.date() != day:
            continue
        candidates.append((t, r))
    return max(candidates, key=lambda x: x[0])[1] if candidates else None


# ── REST ──────────────────────────────────────────────────────────────
class RestClient:
    def __init__(self, base_url: str, api_key: str, api_secret: str, api_version: str) -> None:
        self.base_url, self.api_key, self.api_secret, self.api_version = base_url, api_key, api_secret, api_version
        self._http = urllib3.PoolManager(maxsize=8, timeout=urllib3.Timeout(connect=10, read=60))

    @classmethod
    def from_settings(cls, cfg: dict, api_key: str, api_secret: str) -> RestClient:
        return cls(cfg["rest_url"], api_key, api_secret, str(cfg["rest_api_version"]))

    def headers(self, method: str, path: str, now: datetime | None = None, nonce: str | None = None) -> dict:
        date_s = (now or datetime.now(UTC)).strftime("%a, %d %b %Y %H:%M:%S %z")
        nonce = nonce or uuid.uuid4().hex
        to_sign = f"(request-target): {method.lower()} {path}\ndate: {date_s}\nnonce: {nonce}"
        mac = hmac.new(self.api_secret.encode(), to_sign.encode(), hashlib.sha256).digest()
        sig = parse.quote(base64.b64encode(mac).decode(), safe="")
        return {
            "Date": date_s,
            "x-api-key": self.api_key,
            "version": self.api_version,
            "X-Signature": (
                f'Signature keyId="{self.api_key}",algorithm="hmac-sha256",'
                f'headers="(request-target) date",signature="{sig}",nonce="{nonce}"'
            ),
        }

    def get(self, path: str, query: dict | None = None) -> tuple[int, Any]:
        url = self.base_url + path + (("?" + parse.urlencode(query)) if query else "")
        r = self._http.request("GET", url, headers=self.headers("GET", path))
        body: Any = r.data.decode("utf-8", "replace")
        with contextlib.suppress(json.JSONDecodeError):
            body = json.loads(body)
        return r.status, body

    def working_dates(self) -> list[str]:
        status, body = self.get("/market/working-dates")
        if status != 200:
            raise RuntimeError(f"HTTP {status}")
        return body["workingDates"]

    def ohlc(self, symbol: str, resolution: str, start: int, end: int, kind: str = "STOCK") -> list[dict]:
        """Bars from GET /price/ohlc as [{t, o, h, l, c, v}] (t = epoch seconds). ``resolution``: 1D | 1H | 1."""
        query = {"type": kind, "symbol": symbol, "resolution": resolution, "from": start, "to": end}
        status, body = self.get("/price/ohlc", query)
        if status != 200 or not isinstance(body, dict):
            raise RuntimeError(f"OHLC {symbol} {resolution} HTTP {status}: {str(body)[:150]}")
        cols = [body.get(k, []) for k in ("t", "o", "h", "l", "c", "v")]
        return [dict(zip("tohlcv", row, strict=True)) for row in zip(*cols, strict=False)]

    def instruments(self, page_size: int = 500) -> list[dict]:
        """Every listed instrument from GET /market/instruments (all pages)."""
        out, page = [], 1
        while True:
            status, body = self.get("/market/instruments", {"limit": page_size, "page": page})
            data = body.get("data", []) if status == 200 and isinstance(body, dict) else []
            out += data
            if len(data) < page_size:
                return out
            page += 1
