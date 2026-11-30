"""Danh mục đầu tư (PRD-06 PF-05, PF-06; PRD-02 DB-32; T-206). Thuần logic → test được.

Port nguyên từ archive/v1-poc:pipeline/portfolio.py (dữ liệu app.portfolios của v1 giữ nguyên đơn vị).

Đơn vị: giá & giá vốn = nghìn đồng / cổ phiếu (như bảng giá DNSE); giá trị = đồng.
Ngoài phạm vi (P2): điều chỉnh giá vốn sau chia cổ tức bằng cổ phiếu / quyền mua (EV).
"""

import csv
import io

HEADERS = {
    "symbol": {"symbol", "mã", "ma", "ticker", "mã ck", "ma ck"},
    "qty": {"qty", "quantity", "số lượng", "so luong", "sl", "khối lượng", "khoi luong"},
    "avg_cost": {"avg_cost", "cost", "giá vốn", "gia von", "giá mua", "gia mua", "price"},
    "note": {"note", "ghi chú", "ghi chu"},
}
EXPORT_COLUMNS = ["symbol", "qty", "avg_cost", "note"]


def _num(x) -> float | None:
    """'1.000' / '1,000' / '45,15' / '45.15' → số. Dấu cuối cùng (',' hoặc '.') theo sau ≤ 2 chữ số = phần thập phân."""
    s = str(x or "").strip().replace(" ", "").replace(" ", "")
    if not s:
        return None
    last = max(s.rfind(","), s.rfind("."))
    if last >= 0 and len(s) - last - 1 <= 2 and s.count(s[last]) == 1:
        s = s[:last].replace(",", "").replace(".", "") + "." + s[last + 1 :]
    else:
        s = s.replace(",", "").replace(".", "")
    return float(s)


def merge(positions: list[dict]) -> list[dict]:
    """Gộp mã trùng: cộng số lượng, giá vốn bình quân gia quyền."""
    out: dict[str, dict] = {}
    for p in positions:
        sym = p["symbol"].upper()
        if sym in out:
            o = out[sym]
            q = o["qty"] + p["qty"]
            o["avg_cost"] = round((o["qty"] * o["avg_cost"] + p["qty"] * p["avg_cost"]) / q, 4)
            o["qty"] = q
            o["note"] = o.get("note") or p.get("note")
        else:
            out[sym] = {"symbol": sym, "qty": p["qty"], "avg_cost": p["avg_cost"], "note": p.get("note") or None}
    return list(out.values())


def parse_csv(text: str, known: set[str] | None = None) -> tuple[list[dict], list[str]]:
    """→ (vị thế đã gộp, lỗi theo dòng). Giá vốn > 1.000 coi là đồng → đổi sang nghìn đồng."""
    text = text.lstrip("﻿")
    try:
        dialect = csv.Sniffer().sniff(text.splitlines()[0] if text else "", delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    if not rows:
        return [], ["file rỗng"]
    head = [h.strip().lower() for h in rows[0]]
    col = {k: next((i for i, h in enumerate(head) if h in names), None) for k, names in HEADERS.items()}
    missing = [k for k in ("symbol", "qty", "avg_cost") if col[k] is None]
    if missing:
        return [], [f"thiếu cột: {', '.join(missing)} (cần symbol/Mã, qty/Số lượng, avg_cost/Giá vốn)"]
    out, errors = [], []
    for n, r in enumerate(rows[1:], start=2):
        if not any(c.strip() for c in r):
            continue

        def get(k: str, r: list[str] = r) -> str:
            return r[col[k]].strip() if col[k] is not None and col[k] < len(r) else ""

        sym = get("symbol").upper()
        try:
            qty, cost = _num(get("qty")), _num(get("avg_cost"))
        except ValueError:
            errors.append(f"dòng {n}: số không hợp lệ")
            continue
        if not sym:
            errors.append(f"dòng {n}: thiếu mã")
        elif known is not None and sym not in known:
            errors.append(f"dòng {n}: mã {sym} không có trong danh mục DNSE")
        elif not qty or qty <= 0 or qty != int(qty):
            errors.append(f"dòng {n}: số lượng phải là số nguyên > 0")
        elif cost is None or cost <= 0:
            errors.append(f"dòng {n}: giá vốn phải > 0")
        else:
            out.append(
                {
                    "symbol": sym,
                    "qty": int(qty),
                    "avg_cost": round(cost / 1000 if cost > 1000 else cost, 4),
                    "note": get("note") or None,
                }
            )
    return merge(out), errors


def to_csv(positions: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=EXPORT_COLUMNS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for p in positions:
        w.writerow({**p, "note": p.get("note") or ""})
    return buf.getvalue()


def valuation(positions: list[dict], quotes: dict[str, dict]) -> tuple[list[dict], dict]:
    """quotes: {mã: {price, ref_price}} (nghìn đ). Mã chưa có giá → định giá theo giá vốn, đánh dấu priced=False."""
    rows = []
    for p in positions:
        q = quotes.get(p["symbol"]) or {}
        price, ref = q.get("price"), q.get("ref_price")
        cost = p["qty"] * p["avg_cost"] * 1000
        value = p["qty"] * (price if price else p["avg_cost"]) * 1000
        rows.append(
            {
                **p,
                "price": price,
                "ref_price": ref,
                "priced": bool(price),
                "cost_vnd": cost,
                "value_vnd": value,
                "pnl_vnd": value - cost,
                "pnl_pct": (value / cost - 1) * 100 if cost else None,
                "day_pnl_vnd": p["qty"] * (price - ref) * 1000 if price and ref else None,
                "day_pct": (price / ref - 1) * 100 if price and ref else None,
            }
        )
    total_value = sum(r["value_vnd"] for r in rows)
    total_cost = sum(r["cost_vnd"] for r in rows)
    for r in rows:
        r["weight_pct"] = r["value_vnd"] / total_value * 100 if total_value else None
    rows.sort(key=lambda r: -r["value_vnd"])
    day = [r["day_pnl_vnd"] for r in rows if r["day_pnl_vnd"] is not None]
    prev_value = sum(r["value_vnd"] - r["day_pnl_vnd"] for r in rows if r["day_pnl_vnd"] is not None)
    totals = {
        "positions": len(rows),
        "value_vnd": total_value,
        "cost_vnd": total_cost,
        "pnl_vnd": total_value - total_cost,
        "pnl_pct": (total_value / total_cost - 1) * 100 if total_cost else None,
        "day_pnl_vnd": sum(day) if day else None,
        "day_pct": sum(day) / prev_value * 100 if day and prev_value else None,
        "unpriced": [r["symbol"] for r in rows if not r["priced"]],
    }
    for d in rows + [totals]:  # đồng: làm tròn, tránh sai số dấu phẩy động
        for k in ("cost_vnd", "value_vnd", "pnl_vnd", "day_pnl_vnd"):
            if d.get(k) is not None:
                d[k] = round(d[k])
    return rows, totals
