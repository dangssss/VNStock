# ruff: noqa: E501, E731, E741, SIM115, B905, B023 — ported verbatim from v1 (operator report script)
"""Tổng hợp file đo tải của infra/scripts/load/load_sampler.py (T-505) — port nguyên từ archive/v1-poc:ops/load_report.py.

    python infra/scripts/load/load_report.py runs/load-20261127.jsonl
In ra: msg/s theo pha phiên, lag lớn nhất, CPU/RAM đỉnh, tốc độ tăng dung lượng (Mongo/ES/HDFS/ổ đĩa).
"""

import json
import sys
from datetime import datetime

PHASES = [
    ("ATO", "09:00", "09:15"),
    ("Sáng", "09:15", "11:30"),
    ("Nghỉ trưa", "11:30", "13:00"),
    ("Chiều", "13:00", "14:30"),
    ("ATC", "14:30", "14:45"),
    ("Sau ATC", "14:45", "15:05"),
]


def load(path):
    rows = [json.loads(l) for l in open(path)]
    for r in rows:
        r["t"] = datetime.fromisoformat(r["ts"])
    return rows


def ok(r, k):
    v = r.get(k)
    return isinstance(v, dict) and "error" not in v


def rates(rows):
    """Mỗi cặp mẫu liên tiếp → msg/s Kafka (tổng + theo topic), ops/s Mongo."""
    out = []
    for a, b in zip(rows, rows[1:]):
        dt = (b["t"] - a["t"]).total_seconds()
        if dt <= 0:
            continue
        rec = {"t": b["t"], "hm": b["t"].strftime("%H:%M")}
        if ok(a, "kafka") and ok(b, "kafka"):
            oa, ob = a["kafka"]["offsets"], b["kafka"]["offsets"]
            rec["topics"] = {t: max(0, ob[t] - oa.get(t, 0)) / dt for t in ob}
            rec["kafka"] = sum(rec["topics"].values())
            rec["lag"] = b["kafka"]["lag"]
        if ok(a, "mongo") and ok(b, "mongo"):
            rec["mongo_w"] = sum(max(0, b["mongo"]["ops"][k] - a["mongo"]["ops"][k]) for k in ("insert", "update")) / dt
        if ok(b, "docker"):
            rec["cpu"] = sum(c["cpu"] for c in b["docker"].values())
            rec["mem"] = sum(c["mem_mb"] for c in b["docker"].values())
        out.append(rec)
    return out


def phase_of(hm):
    for name, s, e in PHASES:
        if s <= hm < e:
            return name
    return None


def main(path):
    rows = load(path)
    rs = rates(rows)
    if not any("kafka" in r for r in rs):
        print(f"# {path}: {len(rows)} mẫu — cần ≥ 2 mẫu có số liệu Kafka để tính tốc độ")
        return
    print(f"# {path}: {len(rows)} mẫu, {rows[0]['ts']} → {rows[-1]['ts']}\n")
    print("## Tải theo pha (msg Kafka/s trung bình · đỉnh 30s; Mongo ghi/s; CPU tổng %; RAM tổng MB)")
    print("| Pha | mẫu | Kafka TB | Kafka đỉnh | Mongo ghi TB | Mongo ghi đỉnh | CPU TB | CPU đỉnh | RAM đỉnh |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, *_ in PHASES:
        p = [r for r in rs if phase_of(r["hm"]) == name and "kafka" in r]
        if not p:
            print(f"| {name} | 0 | — | — | — | — | — | — | — |")
            continue
        avg = lambda k: sum(r.get(k, 0) for r in p) / len(p)
        mx = lambda k: max(r.get(k, 0) for r in p)
        print(
            f"| {name} | {len(p)} | {avg('kafka'):.1f} | {mx('kafka'):.1f} | {avg('mongo_w'):.1f} | {mx('mongo_w'):.1f} "
            f"| {avg('cpu'):.0f} | {mx('cpu'):.0f} | {mx('mem'):.0f} |"
        )
    peak = max((r for r in rs if "kafka" in r), key=lambda r: r["kafka"])
    print(
        f"\nĐỉnh Kafka: {peak['kafka']:.1f} msg/s lúc {peak['hm']} — "
        + ", ".join(f"{t} {v:.1f}" for t, v in sorted(peak["topics"].items(), key=lambda x: -x[1]) if v >= 0.5)
    )
    first, last = next(r for r in rows if ok(r, "kafka")), rows[-1]
    tot = {t: last["kafka"]["offsets"][t] - first["kafka"]["offsets"].get(t, 0) for t in last["kafka"]["offsets"]}
    print("Message trong lúc đo: " + ", ".join(f"{t} {n:,}" for t, n in sorted(tot.items(), key=lambda x: -x[1]) if n))

    print("\n## Lag lớn nhất theo consumer group")
    lag = {}
    for r in rs:
        for g, v in (r.get("lag") or {}).items():
            if v >= lag.get(g, (-1, ""))[0]:
                lag[g] = (v, r["hm"])
    print(", ".join(f"{g} {v:,} ({hm})" for g, (v, hm) in sorted(lag.items(), key=lambda x: -x[1][0])))

    print("\n## Container: CPU đỉnh % · RAM đỉnh MB (top 12 theo RAM)")
    cpu, mem = {}, {}
    for r in rows:
        if ok(r, "docker"):
            for n, c in r["docker"].items():
                cpu[n] = max(cpu.get(n, 0), c["cpu"])
                mem[n] = max(mem.get(n, 0), c["mem_mb"])
    for n in sorted(mem, key=lambda n: -mem[n])[:12]:
        print(f"- {n}: CPU {cpu[n]:.0f}% · RAM {mem[n]:.0f} MB")
    print(f"Tổng RAM đỉnh (cộng đỉnh từng container): {sum(mem.values()) / 1024:.2f} GB")

    print("\n## Tăng dung lượng trong lúc đo")
    hours = (rows[-1]["t"] - rows[0]["t"]).total_seconds() / 3600
    a = next(r for r in rows if ok(r, "mongo") and ok(r, "es") and ok(r, "hdfs"))
    b = next(r for r in reversed(rows) if ok(r, "mongo") and ok(r, "es") and ok(r, "hdfs"))
    es_a, es_b = sum(i["mb"] for i in a["es"].values()), sum(i["mb"] for i in b["es"].values())
    items = [
        ("Mongo dataSize", a["mongo"]["data_mb"], b["mongo"]["data_mb"]),
        (
            "Mongo storage+index",
            a["mongo"]["storage_mb"] + a["mongo"]["index_mb"],
            b["mongo"]["storage_mb"] + b["mongo"]["index_mb"],
        ),
        ("ES (tổng index)", es_a, es_b),
        ("HDFS /lake", a["hdfs"]["lake_mb"], b["hdfs"]["lake_mb"]),
    ]
    for name, x, y in items:
        print(f"- {name}: {x:,.0f} → {y:,.0f} MB (+{y - x:,.0f} MB)")
    print(
        f"- Ổ đĩa trống: {rows[0]['disk_free_gb']} → {rows[-1]['disk_free_gb']} GB "
        f"(−{rows[0]['disk_free_gb'] - rows[-1]['disk_free_gb']:.1f} GB trong {hours:.1f} giờ)"
    )
    grow = sorted(((n, b["es"][n]["mb"] - a["es"].get(n, {"mb": 0})["mb"]) for n in b["es"]), key=lambda x: -x[1])[:5]
    print("- ES tăng nhiều nhất: " + ", ".join(f"{n} +{v:,.0f} MB" for n, v in grow))


if __name__ == "__main__":
    main(sys.argv[1])
