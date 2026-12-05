"""Luật cảnh báo (speed layer phát hiện, alert-notifier định tuyến). Mỗi cảnh báo có _id cố định theo
ngày + mã + loại + mức, nên mỗi mức chỉ báo một lần mỗi ngày dù Spark xử lý lại dữ liệu."""

from __future__ import annotations

LIMITS = {"HOSE": 0.07, "HNX": 0.10, "UPCOM": 0.15}  # biên độ dao động theo sàn


def _alert(doc: dict, kind: str, level: int, title: str, **extra) -> dict:
    return {
        "_id": f"{doc['date']}:{doc['symbol']}:{kind}:{level}",
        "date": doc["date"],
        "symbol": doc["symbol"],
        "type": kind,
        "level": level,
        "title": title,
        "price": doc.get("price"),
        "pct": doc.get("pct"),
        "at": doc.get("as_of"),
        "channel": "stock-alerts",
        **extra,
    }


def symbol_alerts(
    doc: dict, ctx: dict, pct_levels=(0.03, 0.05), volume_x: float = 2.0, minute: int | None = None
) -> list[dict]:
    """doc: một dòng rt_symbols; ctx: số liệu batch của mã (exchange, avg_vol_20, ath, ath_star, pred_vol)."""
    out, sym, pct, price = [], doc["symbol"], doc.get("pct"), doc.get("price")
    extra = {"pred_vol": ctx["pred_vol"]} if ctx.get("pred_vol") is not None else {}
    if pct is not None:
        limit = LIMITS.get(ctx.get("exchange") or "", 0.07)
        if pct >= limit - 0.002:
            out.append(_alert(doc, "ceiling", 1, f"{sym} chạm trần ({pct * 100:+.2f}%)", **extra))
        elif pct <= -limit + 0.002:
            out.append(_alert(doc, "floor", 1, f"{sym} chạm sàn ({pct * 100:+.2f}%)", **extra))
        crossed = [i for i, lv in enumerate(sorted(pct_levels), 1) if abs(pct) >= lv]
        if crossed:  # chỉ báo mức cao nhất đã vượt
            word = "tăng" if pct > 0 else "giảm"
            out.append(
                _alert(
                    doc,
                    f"price_{'up' if pct > 0 else 'down'}",
                    crossed[-1],
                    f"{sym} {word} {abs(pct) * 100:.2f}% so với tham chiếu",
                    **extra,
                )
            )
    avg, vol = ctx.get("avg_vol_20"), doc.get("volume") or 0
    if avg and minute is not None and minute >= 15 and vol >= 100_000:
        expected = avg * min(minute + 1, 255) / 255  # KL kỳ vọng tới thời điểm này của phiên
        ratio = vol / expected
        if ratio >= volume_x:
            out.append(
                _alert(
                    doc,
                    "volume_spike",
                    1,
                    f"{sym} KL đột biến {ratio:.1f} lần so với cùng thời điểm",
                    ratio=round(ratio, 2),
                    **extra,
                )
            )
    ath = ctx.get("ath")
    if ath and price and price > ath:
        star = " (lịch sử từ 03/2012)" if ctx.get("ath_star") else ""
        out.append(_alert(doc, "new_ath", 1, f"{sym} vượt đỉnh lịch sử {ath:,.2f}{star}", ath=ath, **extra))
    return out


def index_alerts(doc: dict, levels=(0.01, 0.02)) -> list[dict]:
    pct = doc.get("pct")
    if pct is None:
        return []
    crossed = [i for i, lv in enumerate(sorted(levels), 1) if abs(pct) >= lv]
    if not crossed:
        return []
    d = {"date": doc["date"], "symbol": doc["index"], "price": doc.get("value"), "pct": pct, "as_of": doc.get("as_of")}
    return [
        _alert(d, "index_move", crossed[-1], f"{doc['index']} {'tăng' if pct > 0 else 'giảm'} {abs(pct) * 100:.2f}%")
    ]
