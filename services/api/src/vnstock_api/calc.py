# ruff: noqa: E501 — v1 formulas kept on one line each
"""Pure calculations for the API — port of archive/v1-poc:pipeline/analytics.py (windows, trending, categories).

Windows (PRD-08 §3, Q10): 1h = the last 60 trading minutes (lunch skipped); 24h = the latest session (% vs reference);
7d = 7 calendar days (% vs the last close before that).
"""

from __future__ import annotations

import math
import unicodedata
from datetime import date, datetime, time, timedelta

from vnstock_common.market_calendar import AFTERNOON, MORNING, VN, is_trading_day

W_VOLUME, W_CHANGE, W_NEWS = 0.5, 0.3, 0.2  # PRD-08 §4.1 (Q12)
SESSION_MINUTES = 270  # 9:00–11:30 + 13:00–15:00 (v1 1h volume expectation)


def _sessions(d: date) -> list[tuple[datetime, datetime]]:
    return [(datetime.combine(d, a, VN), datetime.combine(d, b, VN)) for a, b in (MORNING, AFTERNOON)]


def last_session_day(now: datetime) -> date:
    """Day of the latest session that has started (today after 9:00 on a trading day)."""
    now = now.astimezone(VN)
    d = now.date()
    if is_trading_day(d) and now.time() >= MORNING[0]:
        return d
    d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def trading_minutes_back(now: datetime, minutes: int) -> datetime:
    """Start of the last ``minutes`` trading minutes before ``now`` (lunch break and holidays skipped)."""
    now = now.astimezone(VN)
    d = last_session_day(now)
    close = datetime.combine(d, AFTERNOON[1], VN)
    cursor = min(now, close) if d == now.date() else close
    left = float(minutes)
    while True:
        for start, end in reversed(_sessions(d)):
            if cursor <= start:
                continue
            seg_end = min(cursor, end)
            avail = (seg_end - start).total_seconds() / 60
            if avail >= left:
                return seg_end - timedelta(minutes=left)
            left -= avail
            cursor = start
        d -= timedelta(days=1)
        while not is_trading_day(d):
            d -= timedelta(days=1)
        cursor = datetime.combine(d, AFTERNOON[1], VN)


def pct(last: float | None, base: float | None) -> float | None:
    if last is None or not base:
        return None
    return round((float(last) - float(base)) / float(base) * 100, 2)


def zscores(values: list[float | None]) -> list[float | None]:
    xs = [v for v in values if v is not None]
    if len(xs) < 3:
        return [None for _ in values]
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs)) or 1.0
    return [None if v is None else (v - m) / sd for v in values]


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def trending(rows: list[dict], with_news: bool = False) -> list[dict]:
    """CH-02: score = 0.5·z(log volume ratio) + 0.3·z(|%|) + 0.2·z(news); missing parts re-weighted."""
    zv = zscores([math.log(r["volume_ratio"]) if r.get("volume_ratio") else None for r in rows])
    zc = zscores([abs(r["pct"]) if r.get("pct") is not None else None for r in rows])
    zn = zscores([r.get("news_count") for r in rows]) if with_news else [None] * len(rows)
    out = []
    for r, v, c, n in zip(rows, zv, zc, zn, strict=True):
        parts = [(W_VOLUME, v), (W_CHANGE, c), (W_NEWS, n)]
        used = [(w, z) for w, z in parts if z is not None]
        if not used:
            continue
        total = sum(w for w, _ in used)
        score = sum(w / total * z for w, z in used)
        out.append({**r, "score": round(score, 3), "z_volume": _r(v), "z_change": _r(c), "z_news": _r(n),
                    "components": [k for (_, z), k in zip(parts, ("volume", "change", "news"), strict=True) if z is not None]})  # fmt: skip
    return sorted(out, key=lambda x: -x["score"])


def categories(rows: list[dict]) -> list[dict]:
    """CH-07: per sector — value-weighted %, advancers/decliners, mean trending score."""
    agg: dict[str, dict] = {}
    for r in rows:
        if r.get("pct") is None:
            continue
        a = agg.setdefault(r.get("sector") or "Chưa phân loại",
                           {"w": 0.0, "wp": 0.0, "advancers": 0, "decliners": 0, "unchanged": 0, "scores": [], "n": 0})  # fmt: skip
        w = float(r.get("value_vnd") or 0)
        a["w"] += w
        a["wp"] += w * r["pct"]
        a["n"] += 1
        a["advancers" if r["pct"] > 0 else "decliners" if r["pct"] < 0 else "unchanged"] += 1
        if r.get("score") is not None:
            a["scores"].append(r["score"])
    out = [
        {
            "category": name,
            "pct": round(a["wp"] / a["w"], 2) if a["w"] else None,
            "value_vnd": round(a["w"]),
            "symbols": a["n"],
            "advancers": a["advancers"],
            "decliners": a["decliners"],
            "unchanged": a["unchanged"],
            "score": round(sum(a["scores"]) / len(a["scores"]), 3) if a["scores"] else None,
        }  # fmt: skip
        for name, a in agg.items()
    ]
    return sorted(out, key=lambda x: -(x["value_vnd"] or 0))


def fold(x: str | None) -> str:
    """Lower-case without Vietnamese marks: 'hoa phat' finds 'Hòa Phát'."""
    x = unicodedata.normalize("NFD", (x or "").lower().replace("đ", "d"))
    return "".join(c for c in x if unicodedata.category(c) != "Mn")


def session_start(d: date) -> datetime:
    return datetime.combine(d, time(0), VN)
