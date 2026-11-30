# ruff: noqa: E501, S603, S607 — operator script: runs the local docker CLI
"""Sample real load during a session (T-505) — one JSON line every INTERVAL seconds, on the host.

    python infra/scripts/load/load_sampler.py --until 15:05 [--interval 30] [--out runs/load-YYYYmmdd.jsonl]
    python infra/scripts/load/load_report.py runs/load-YYYYmmdd.jsonl          # summary per session phase

Port of archive/v1-poc:ops/load_sampler.py for the v2 stack:
- docker stats: CPU %, RAM per container
- Kafka: end offset per topic (→ msg/s) and lag per consumer group (hdfs-sink, es-sink, news-processor,
  alert-engine, alert-notifier, …), probed from a batch container on the internal listener
- Mongo: opcounters + size of serving_rt, serving_batch and app (summed)
- Elasticsearch: docs + size of every vnstock-* index;  HDFS: size of /lake (WebHDFS);  free disk on the host
Ports and credentials come from .env (MONGO_PORT, MONGO_ROOT_*, ES_PORT, HDFS_UI_PORT); environment variables win.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote_plus

import httpx
from pymongo import MongoClient

VN = timezone(timedelta(hours=7))
ROOT = Path(__file__).resolve().parents[3]
DATABASES = ("serving_rt", "serving_batch", "app")


def load_env() -> dict:
    env = {}
    for name in (".env.example", ".env"):  # .env wins
        path = ROOT / name
        if path.exists():
            for line in path.read_text().splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip()
    env.update(
        {k: v for k, v in os.environ.items() if k in env or k.endswith(("_PORT", "_PASSWORD", "_USER"))}
    )  # env wins
    return env


def _bytes(s: str) -> float:
    s = s.strip()
    units = {"KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "TiB": 2**40, "kB": 1e3, "MB": 1e6, "GB": 1e9, "B": 1}
    for u, m in units.items():
        if s.endswith(u):
            return float(s[: -len(u)]) * m
    return float(s or 0)


def docker_stats() -> dict:
    out = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}"],
        capture_output=True, text=True, timeout=60,
    ).stdout  # fmt: skip
    res = {}
    for line in out.splitlines():
        name, cpu, mem = line.split("\t")
        res[name] = {"cpu": float(cpu.rstrip("%") or 0), "mem_mb": round(_bytes(mem.split("/")[0]) / 2**20, 1)}
    return res


KAFKA_PROBE = """
import json
from kafka import KafkaAdminClient, KafkaConsumer, TopicPartition
b = "kafka:29092"
admin, cons = KafkaAdminClient(bootstrap_servers=b), KafkaConsumer(bootstrap_servers=b)
tps = [TopicPartition(t, p) for t in cons.topics() if not t.startswith("__") for p in (cons.partitions_for_topic(t) or [])]
ends = cons.end_offsets(tps)
off, lag = {}, {}
for tp, o in ends.items():
    off[tp.topic] = off.get(tp.topic, 0) + o
groups = [g["group_id"] for g in admin.list_groups()]
for g, committed in (admin.list_group_offsets(groups) if groups else {}).items():
    lag[g] = sum(max(0, ends.get(tp, 0) - m.offset) for tp, m in committed.items() if m.offset >= 0)
print(json.dumps({"offsets": off, "lag": lag}))
"""


def kafka_stats(container: str) -> dict:
    """Run inside a pipeline container (internal listener kafka:29092): independent of the host listener."""
    r = subprocess.run(
        ["docker", "exec", container, "python", "-c", KAFKA_PROBE], capture_output=True, text=True, timeout=60
    )
    if r.returncode:
        raise RuntimeError(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "docker exec failed")
    return json.loads(r.stdout.strip().splitlines()[-1])


def mongo_stats(client: MongoClient) -> dict:
    ss = client.admin.command("serverStatus")
    sizes = [client[d].command("dbStats") for d in DATABASES]
    return {
        "ops": {k: ss["opcounters"][k] for k in ("insert", "update", "query", "delete")},
        "data_mb": round(sum(s["dataSize"] for s in sizes) / 1e6, 1),
        "storage_mb": round(sum(s["storageSize"] for s in sizes) / 1e6, 1),
        "index_mb": round(sum(s["indexSize"] for s in sizes) / 1e6, 1),
    }


def es_stats(es_url: str) -> dict:
    r = httpx.get(
        f"{es_url}/_cat/indices/vnstock-*",
        params={"format": "json", "bytes": "b", "h": "index,docs.count,store.size"},
        timeout=10,
    ).json()
    return {i["index"]: {"docs": int(i["docs.count"] or 0), "mb": round(int(i["store.size"] or 0) / 1e6, 1)} for i in r}


def hdfs_stats(webhdfs: str) -> dict:
    r = httpx.get(
        f"{webhdfs}/webhdfs/v1/lake", params={"op": "GETCONTENTSUMMARY", "user.name": "hadoop"}, timeout=10
    ).json()["ContentSummary"]
    return {"lake_mb": round(r["length"] / 1e6, 1), "files": r["fileCount"]}


def safe(fn, *a):  # noqa: ANN001, ANN201
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001 — one failing source must not lose the other samples
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--until", default="15:05", help="HH:MM VN time")
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--out")
    ap.add_argument("--kafka-container", default="vnstock-hdfs-sink-1", help="a running container with kafka-python")
    a = ap.parse_args()
    env = load_env()
    now = datetime.now(VN)
    hh, mm = map(int, a.until.split(":"))
    end = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    out = Path(a.out or ROOT / "runs" / f"load-{now:%Y%m%d}.jsonl")
    out.parent.mkdir(exist_ok=True)
    user, pw = env.get("MONGO_ROOT_USER", "root"), env.get("MONGO_ROOT_PASSWORD", "")
    client = MongoClient(
        f"mongodb://{quote_plus(user)}:{quote_plus(pw)}@127.0.0.1:{env.get('MONGO_PORT', '27017')}/?authSource=admin",
        serverSelectionTimeoutMS=5000,
    )
    es_url = f"http://127.0.0.1:{env.get('ES_PORT', '9200')}"
    webhdfs = f"http://127.0.0.1:{env.get('HDFS_UI_PORT', '9870')}"
    print(f"ghi {out} mỗi {a.interval}s đến {end:%H:%M}", flush=True)
    while datetime.now(VN) < end:
        t0 = time.time()
        du = shutil.disk_usage(str(ROOT))
        rec = {
            "ts": datetime.now(VN).isoformat(timespec="seconds"),
            "docker": safe(docker_stats),
            "kafka": safe(kafka_stats, a.kafka_container),
            "mongo": safe(mongo_stats, client),
            "es": safe(es_stats, es_url),
            "hdfs": safe(hdfs_stats, webhdfs),
            "disk_free_gb": round(du.free / 1e9, 1),
        }
        with out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        time.sleep(max(1, a.interval - (time.time() - t0)))
    print("xong", flush=True)


if __name__ == "__main__":
    main()
