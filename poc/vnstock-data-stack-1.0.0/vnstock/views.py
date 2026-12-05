"""Ghép batch views từ số liệu đã tổng hợp theo mã (spark/batch_views.py gọi các hàm thuần ở đây).

batch_snapshot (14 phiên gần nhất/mã + số liệu 24h/7d) · batch_stats (ATH, KL TB 20 phiên, 52 tuần)
batch_refs (giá TC/trần/sàn chính thức) · top_lists · daily_summary · sectors
Khung thời gian: 24h = phiên gần nhất so với giá tham chiếu, 7d = 7 ngày lịch; 1h chỉ có ở speed layer.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from statistics import mean, pstdev

log = logging.getLogger("vnstock.views")
TOP_N = 30
ATH_STAR_BEFORE = "2012-03-31"  # lịch sử 1D DNSE bắt đầu từ 03/2012: ATH của mã niêm yết sớm hơn có thể chưa đủ


def symbol_row(
    symbol: str, bars: list[dict], inst: dict | None, ref_doc: dict | None, unit: float, full: dict | None = None
) -> dict | None:
    """bars: các phiên gần nhất (tăng dần). full: số liệu trên TOÀN BỘ lịch sử do Spark tính sẵn
    (ath, ath_date, history_from, sessions, high_52w, low_52w); thiếu thì tính từ bars."""
    bars = [b for b in bars if b.get("close")]
    if not bars:
        return None
    last, prev = bars[-1], (bars[-2] if len(bars) > 1 else None)
    last_day = dt.date.fromisoformat(last["date"])
    if ref_doc and ref_doc.get("date") == last["date"] and ref_doc.get("ref"):
        ref, ref_source = ref_doc["ref"], "secdef"
    else:
        ref, ref_source = (prev["close"] if prev else None), "prev_close"
    hist20 = [b.get("volume") or 0 for b in bars[-21:-1]]
    avg_vol_20 = mean(hist20) if hist20 else None
    full = full or {}
    ath_bar = max(bars, key=lambda b: b.get("high") or b["close"])
    ath = full.get("ath") or ath_bar.get("high") or ath_bar["close"]
    ath_date = full.get("ath_date") or ath_bar["date"]
    year = bars[-252:]
    cutoff = (last_day - dt.timedelta(days=7)).isoformat()
    base7 = next((b for b in reversed(bars) if b["date"] <= cutoff), None)
    week = [b for b in bars if b["date"] > cutoff]
    vol = last.get("volume") or 0
    return {
        "symbol": symbol,
        "exchange": (inst or {}).get("exchange"),
        "name": (inst or {}).get("name"),
        "baskets": (inst or {}).get("baskets", []),
        "date": last["date"],
        "close": last["close"],
        "open": last.get("open"),
        "high": last.get("high"),
        "low": last.get("low"),
        "ref": ref,
        "ref_source": ref_source,
        "chg_1d": (last["close"] / ref - 1) if ref else None,
        "chg_7d": (last["close"] / base7["close"] - 1) if base7 else None,
        "volume_1d": vol,
        "value_1d": last["close"] * unit * vol,
        "volume_7d": sum(b.get("volume") or 0 for b in week),
        "value_7d": sum(b["close"] * unit * (b.get("volume") or 0) for b in week),
        "avg_vol_20": avg_vol_20,
        "vol_ratio": (vol / avg_vol_20) if avg_vol_20 else None,
        "ath": ath,
        "ath_date": ath_date,
        "ath_star": (full.get("history_from") or bars[0]["date"]) <= ATH_STAR_BEFORE,
        "pct_from_ath": last["close"] / ath - 1 if ath else None,
        "new_ath": ath_date == last["date"],
        "high_52w": full.get("high_52w") or max(b.get("high") or b["close"] for b in year),
        "low_52w": full.get("low_52w") or min(b.get("low") or b["close"] for b in year),
        "history_from": full.get("history_from") or bars[0]["date"],
        "sessions": full.get("sessions") or len(bars),
        "bars": [{k: b.get(k) for k in ("date", "open", "high", "low", "close", "volume")} for b in bars[-14:]],
        "ceiling": (ref_doc or {}).get("ceiling") if ref_source == "secdef" else None,
        "floor": (ref_doc or {}).get("floor") if ref_source == "secdef" else None,
    }


def _z(values: list[float]) -> list[float]:
    if len(values) < 2:
        return [0.0] * len(values)
    m, s = mean(values), pstdev(values)
    return [(v - m) / s if s else 0.0 for v in values]


def trending_scores(rows: list[dict], news_counts: dict | None = None) -> list[tuple[float, dict]]:
    """UC3: điểm = 0,5·z(KL/kỳ vọng) + 0,3·z(|%|) + 0,2·z(số tin). Chưa có tin (đợt 2) thì thành phần tin bằng 0."""
    pool = [r for r in rows if r.get("vol_ratio") is not None and r.get("chg_1d") is not None]
    z1 = _z([math.log1p(r["vol_ratio"]) for r in pool])
    z2 = _z([abs(r["chg_1d"]) for r in pool])
    z3 = _z([(news_counts or {}).get(r["symbol"], 0) for r in pool])
    return sorted(
        ((0.5 * a + 0.3 * b + 0.2 * c, r) for a, b, c, r in zip(z1, z2, z3, pool, strict=False)),
        key=lambda x: -x[0],
    )


ITEM_KEYS = (
    "symbol",
    "exchange",
    "close",
    "ref",
    "chg_1d",
    "chg_7d",
    "volume_1d",
    "value_1d",
    "volume_7d",
    "value_7d",
    "vol_ratio",
    "pct_from_ath",
    "ath",
    "new_ath",
)


def _item(r: dict, **extra) -> dict:
    return {**{k: r.get(k) for k in ITEM_KEYS}, **extra}


def build_lists(active: list[dict], min_value: float, as_of: str, news_counts: dict | None = None) -> list[dict]:
    liquid = [r for r in active if (r.get("value_1d") or 0) >= min_value]
    out = []

    def add(name, window, rows, **extra):
        out.append(
            {
                "_id": f"{name}:{window}",
                "name": name,
                "window": window,
                "as_of": as_of,
                "items": [_item(r, **extra) for r in rows[:TOP_N]],
            }
        )

    for window, chg, vol, val in (
        ("24h", "chg_1d", "volume_1d", "value_1d"),
        ("7d", "chg_7d", "volume_7d", "value_7d"),
    ):
        pool = [r for r in liquid if r.get(chg) is not None]
        add("gainers", window, sorted(pool, key=lambda r: -r[chg]))
        add("losers", window, sorted(pool, key=lambda r: r[chg]))
        add("volume", window, sorted(active, key=lambda r: -(r.get(vol) or 0)))
        add("value", window, sorted(active, key=lambda r: -(r.get(val) or 0)))
    add(
        "ath", "24h", sorted([r for r in liquid if r.get("pct_from_ath") is not None], key=lambda r: -r["pct_from_ath"])
    )
    ranked = trending_scores(liquid, news_counts)
    out.append(
        {
            "_id": "trending:24h",
            "name": "trending",
            "window": "24h",
            "as_of": as_of,
            "items": [_item(r, score=round(s, 4)) for s, r in ranked[:TOP_N]],
        }
    )
    # UC6 Nổi bật: KL đột biến >= 2x, biến động >= 3%, sát (>= -3%) hoặc vượt ATH
    add("spikes", "24h", sorted([r for r in liquid if (r.get("vol_ratio") or 0) >= 2], key=lambda r: -r["vol_ratio"]))
    add(
        "movers",
        "24h",
        sorted([r for r in liquid if abs(r.get("chg_1d") or 0) >= 0.03], key=lambda r: -abs(r["chg_1d"])),
    )
    add(
        "near_ath",
        "24h",
        sorted(
            [r for r in liquid if r.get("new_ath") or (r.get("pct_from_ath") or -1) >= -0.03],
            key=lambda r: -(r.get("pct_from_ath") or 0),
        ),
    )
    return out


def build_summary(active: list[dict], as_of: str, index_rows: list[dict]) -> dict:
    breadth = {"advances": 0, "declines": 0, "unchanged": 0}
    exchanges: dict[str, dict] = {}
    for r in active:
        c = r.get("chg_1d") or 0
        key = "advances" if c > 0 else "declines" if c < 0 else "unchanged"
        breadth[key] += 1
        ex = exchanges.setdefault(
            r.get("exchange") or "KHÁC",
            {"advances": 0, "declines": 0, "unchanged": 0, "volume": 0.0, "value": 0.0, "symbols": 0},
        )
        ex[key] += 1
        ex["volume"] += r.get("volume_1d") or 0
        ex["value"] += r.get("value_1d") or 0
        ex["symbols"] += 1
    idx = index_rows
    movers = sorted([r for r in active if r.get("chg_1d") is not None], key=lambda r: r["chg_1d"])
    return {
        "_id": as_of,
        "date": as_of,
        "breadth": breadth,
        "exchanges": exchanges,
        "indexes": idx,
        "volume": sum(e["volume"] for e in exchanges.values()),
        "value": sum(e["value"] for e in exchanges.values()),
        "top_gainers": [_item(r) for r in movers[::-1][:5]],
        "top_losers": [_item(r) for r in movers[:5]],
    }


def sector_docs(sector_map: dict[str, list[str]], active: list[dict]) -> list[dict]:
    """UC5: % bình quân gia quyền theo giá trị giao dịch cho từng ngành."""
    by_sym = {r["symbol"]: r for r in active}
    docs = []
    for name, symbols in sorted(sector_map.items()):
        members = [by_sym[s] for s in symbols if s in by_sym]
        perf = {}
        for window, chg, val in (("24h", "chg_1d", "value_1d"), ("7d", "chg_7d", "value_7d")):
            w = [(r[chg], r.get(val) or 0) for r in members if r.get(chg) is not None]
            total = sum(v for _, v in w)
            perf[window] = {"pct": (sum(c * v for c, v in w) / total) if total else None, "value": total}
        top = sorted(members, key=lambda r: -(r.get("value_1d") or 0))[:5]
        docs.append(
            {
                "_id": name,
                "name": name,
                "symbols": sorted(symbols),
                "perf": perf,
                "members": len(members),
                "top": [_item(r) for r in top],
            }
        )
    return docs


def assemble(
    cfg, rows: list[dict], inst_rows: list[dict], ref_rows: list[dict], sector_rows: list[dict], index_rows: list[dict]
) -> dict:
    """Ghép toàn bộ batch view từ số liệu theo mã do Spark tổng hợp (rows: symbol, ath, ath_date, history_from,
    sessions, high_52w, low_52w, recent = 30 phiên gần nhất) và các bảng tham chiếu đã đọc từ master dataset."""
    from . import fields as fx

    inst: dict[str, dict] = {}
    for r in inst_rows:  # bản sau thắng; dòng có "basket" chỉ bổ sung thành phần rổ
        sym = (r.get("symbol") or "").upper()
        doc = inst.setdefault(sym, {"exchange": None, "name": None, "baskets": []})
        if r.get("basket") and r["basket"] not in doc["baskets"]:
            doc["baskets"].append(r["basket"])
        doc["exchange"] = fx.exchange(fx.pick(r, fx.EXCHANGE)) or doc["exchange"]
        doc["name"] = fx.pick(r, fx.NAME) or doc["name"]
    refs = {}
    for r in sorted(ref_rows, key=lambda r: r.get("date") or ""):
        refs[(r.get("symbol") or "").upper()] = {
            "date": r.get("date"),
            "ref": fx.num(fx.pick(r, fx.REF)),
            "ceiling": fx.num(fx.pick(r, fx.CEILING)),
            "floor": fx.num(fx.pick(r, fx.FLOOR)),
        }
    out = []
    for a in rows:
        full = {k: a[k] for k in ("ath", "ath_date", "history_from", "sessions", "high_52w", "low_52w")}
        row = symbol_row(
            a["symbol"], a["recent"], inst.get(a["symbol"]), refs.get(a["symbol"]), cfg.price_unit_vnd, full
        )
        if row:
            out.append(row)
    as_of = max(r["date"] for r in out)
    active = [r for r in out if r["date"] == as_of]
    sector_map: dict[str, list[str]] = {}
    for r in sector_rows:
        name, sym = (
            fx.pick(r, ("sector", "industry", "nganh", "ngành", "name")),
            fx.pick(r, ("symbol", "ma", "mã", "ticker")),
        )
        if name and sym:
            sector_map.setdefault(str(name).strip(), []).append(str(sym).strip().upper())
    stat_keys = (
        "symbol",
        "ath",
        "ath_date",
        "ath_star",
        "pct_from_ath",
        "high_52w",
        "low_52w",
        "avg_vol_20",
        "history_from",
        "sessions",
        "date",
    )
    return {
        "as_of": as_of,
        "batch_snapshot": [{"_id": r["symbol"], **r} for r in out],
        "batch_stats": [{"_id": r["symbol"], **{k: r[k] for k in stat_keys}} for r in out],
        "batch_refs": [
            {
                "_id": r["symbol"],
                "symbol": r["symbol"],
                "date": r["date"],
                "ref": r["ref"],
                "ceiling": r["ceiling"],
                "floor": r["floor"],
                "ref_source": r["ref_source"],
            }
            for r in out
        ],
        "top_lists": build_lists(active, cfg.min_value_vnd, as_of),
        "daily_summary": [build_summary(active, as_of, index_rows)],
        "sectors": sector_docs(sector_map, active),
        "batch_series": [
            {
                "_id": a["symbol"],
                "symbol": a["symbol"],
                "bars": [
                    {k: b.get(k) for k in ("date", "open", "high", "low", "close", "volume")}
                    for b in a.get("year") or a["recent"]
                ],
            }
            for a in rows
        ],
    }
