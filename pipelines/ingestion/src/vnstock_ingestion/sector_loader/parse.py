"""Pure parsing for the DNSE price-board sector pages (no browser) + in-page scripts.

Verified on the live site 30/11/2026:
- the sector list {sectorId, slug, name} is embedded in the Next.js payload (``self.__next_f.push``);
- per-sector counts ("Ngân hàng ⏎ 28 mã | …") are on the heatmap page but NOT in body.innerText → read per card;
- the symbol column header is responsive: "Mã CK" in a narrow window, "Mã chứng khoán" at 1400 px (headless);
- sector members arrive over WebSocket and the table only renders visible rows → scroll in 40 % steps
  and stop only at the bottom with nothing new (80 % steps skipped 6/28 banks).
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

from vnstock_common.market_calendar import VN

NEXT_CHUNK = re.compile(r'self\.__next_f\.push\(\[1,"((?:[^"\\]|\\.)*)"\]\)')
SECTORS = re.compile(r'"sectors":\s*(\[.*?\])')
SYMBOL = re.compile(r"[A-Z][A-Z0-9]{2,7}")

# heatmap cards → [[name, count], …]
COUNTS_JS = r"""() => {
  const out = [];
  for (const el of document.querySelectorAll('div')) {
    const t = (el.innerText || '').trim();
    if (t.length > 200) continue;
    const m = t.match(/^([^\n]+?)\n+(\d+) mã \|/);
    if (m) out.push([m[1].trim(), +m[2]]);
  }
  return out;
}"""

# scroll the symbol table (header "Mã CK" when narrow, "Mã chứng khoán" at ≥ ~1400 px) and collect the first
# column; returns {symbols, steps} or null
MEMBERS_JS = r"""async ({step, waitMs, maxSteps}) => {
  const isSymbolHeader = th => /^Mã( CK| chứng khoán)$/.test(th.innerText.trim());
  const table = [...document.querySelectorAll('table')]
    .find(t => [...t.querySelectorAll('thead th')].some(isSymbolHeader));
  if (!table) return null;
  let sc = table.parentElement;
  while (sc && !(sc.scrollHeight > sc.clientHeight + 20 && /auto|scroll/.test(getComputedStyle(sc).overflowY)))
    sc = sc.parentElement;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const seen = [];
  const read = () => { for (const r of table.querySelectorAll('tbody tr')) {
    const td = r.querySelector('td');
    const p = td && [...td.querySelectorAll('*')]
      .find(e => !e.children.length && /^[A-Z][A-Z0-9]{2,7}$/.test(e.textContent.trim()));
    if (p && !seen.includes(p.textContent.trim())) seen.push(p.textContent.trim());
  } };
  if (!sc) { read(); return {symbols: seen, steps: 0}; }      // short sector: no scroll container
  sc.scrollTop = 0; await sleep(waitMs);
  let stale = 0, steps = 0;
  while (stale < 3 && steps < maxSteps) {
    steps++;
    const before = seen.length;
    read();
    const atEnd = sc.scrollTop + sc.clientHeight >= sc.scrollHeight - 2;
    sc.scrollTop += Math.floor(sc.clientHeight * step);
    await sleep(waitMs);
    stale = (seen.length === before && atEnd) ? stale + 1 : 0;
  }
  return {symbols: seen, steps};
}"""


def parse_sectors(html: str) -> list[dict]:
    """Sector list [{sectorId, slug, name}] from the Next.js flight payload embedded in the page."""
    payload = "".join(json.loads(f'"{chunk}"') for chunk in NEXT_CHUNK.findall(html))
    m = SECTORS.search(payload)
    if not m:
        raise ValueError("sector list not found in page payload — has the page structure changed?")
    sectors = json.loads(m.group(1))
    return [{"sectorId": str(s["sectorId"]), "slug": s["slug"], "name": s["name"]} for s in sectors]


def expected_counts(cards: list | None) -> dict[str, int]:
    """[[name, count]] from the heatmap cards → {name: count} (first occurrence wins)."""
    out: dict[str, int] = {}
    for name, count in cards or []:
        out.setdefault(name, int(count))
    return out


def check_complete(found: dict[str, list[str]], expected: dict[str, int]) -> list[str]:
    """Problems that must block publishing: a sector without a page count, or a count mismatch."""
    problems = []
    for name, symbols in found.items():
        exp = expected.get(name)
        if exp is None:
            problems.append(f"{name}: no count on the heatmap page")
        elif exp != len(symbols):
            problems.append(f"{name}: read {len(symbols)} symbols, page says {exp}")
    dupes = sorted({s for syms in found.values() for s in syms if sum(s in v for v in found.values()) > 1})
    if dupes:
        problems.append(f"symbols in more than one sector: {dupes[:10]}")
    return problems


def sector_records(sector: dict, symbols: list[str], run_id: str, now: datetime | None = None) -> list[dict]:
    now = now or datetime.now(UTC)
    return [
        {
            "symbol": sym,
            "sector_id": sector["sectorId"],
            "sector_slug": sector["slug"],
            "sector_name": sector["name"],
            "sector_size": len(symbols),
            "snapshot_date": now.astimezone(VN).date().isoformat(),
            "run_id": run_id,
            "ingest_time": now.isoformat(),
        }
        for sym in symbols
        if SYMBOL.fullmatch(sym)
    ]
