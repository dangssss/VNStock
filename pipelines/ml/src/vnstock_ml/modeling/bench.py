"""Đo thời gian và RAM cho bảng so sánh Spark GBT với LightGBM (task T068; log T068 mục 1.4).

Hai job chạy trong container Linux, cùng ``--cpus 4 --memory 4g``, rồi đo cùng một cách:

- **RSS đỉnh** từng tiến trình trong container (``VmHWM`` trong ``/proc/<pid>/status``), cộng lại. Với Spark là JVM +
  Python, với LightGBM là một tiến trình Python. Đây là số chính.
- ``memory.peak`` của cgroup v2: tính cả page cache (file panel, jar), nên chỉ báo kèm.

Runner LightGBM (container ``vnstock/ml``):

    python -m vnstock_ml.modeling.bench lgbm data/processed/ml_spark/job.json

chạy :func:`~vnstock_ml.modeling.lgbm.lgbm_forecast` của T060 trên đúng panel mà job Spark đọc
(``train spark-prepare``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

PROC = Path("/proc")
CGROUP_PEAK = Path("/sys/fs/cgroup/memory.peak")


def parse_status(text: str) -> tuple[str, int | None]:
    """(tên tiến trình, ``VmHWM`` theo byte) từ nội dung ``/proc/<pid>/status``; ``None`` nếu không có dòng đó."""
    name, hwm = "", None
    for line in text.splitlines():
        key, _, val = line.partition(":")
        if key == "Name":
            name = val.strip()
        elif key == "VmHWM":
            num, unit = val.split()
            if unit != "kB":
                raise ValueError(f"đơn vị VmHWM lạ: {unit!r}")
            hwm = int(num) * 1024
    return name, hwm


def memory_report() -> dict:
    """RSS đỉnh từng tiến trình đang sống + tổng, và ``memory.peak`` của cgroup. Rỗng khi không chạy trên Linux."""
    procs = []
    if PROC.is_dir():
        for d in PROC.iterdir():
            if not d.name.isdigit():
                continue
            try:
                name, hwm = parse_status((d / "status").read_text())
            except (OSError, ValueError):
                continue  # tiến trình vừa thoát, hoặc luồng nhân không có VmHWM
            if hwm:
                procs.append({"pid": int(d.name), "name": name, "vmhwm_bytes": hwm})
    peak = int(CGROUP_PEAK.read_text()) if CGROUP_PEAK.exists() else None
    return {
        "rss_peak_sum_bytes": sum(p["vmhwm_bytes"] for p in procs) if procs else None,
        "processes": sorted(procs, key=lambda p: -p["vmhwm_bytes"]),
        "cgroup_peak_bytes": peak,
    }


def environment() -> dict:
    """Thông tin máy chạy job: số CPU container thấy được, Python, nền tảng."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "sched_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    }


def load_job(path: str | Path) -> tuple[dict, Path]:
    """``job.json`` của ``train spark-prepare`` và thư mục chứa nó (đường dẫn trong job tính từ đó)."""
    p = Path(path)
    job = json.loads(p.read_text(encoding="utf-8"))
    need = {"panel", "panel_sha256", "folds", "features", "categorical", "horizon", "label_floor", "seed"}
    missing = need - set(job)
    if missing:
        raise ValueError(f"{p}: job thiếu khoá {sorted(missing)}")
    return job, p.parent


def run_lgbm(job_path: str | Path, out_name: str = "lgbm_bench") -> dict:
    """LightGBM của T060 trên panel của job; ghi dự báo, bảng fold và ``run.json`` (thời gian, RAM)."""
    t0 = time.time()
    import numpy as np
    import pandas as pd

    from vnstock_ml.config import LgbmConfig
    from vnstock_ml.modeling.lgbm import lgbm_forecast
    from vnstock_ml.modeling.split import Fold

    job, base = load_job(job_path)
    out = base / out_name
    out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(base / job["panel"])
    t_read = time.time() - t0
    folds = [Fold(**f) for f in job["folds"]]
    lc = LgbmConfig(**job["lgbm"])
    t1 = time.time()
    res = lgbm_forecast(panel, folds, tuple(job["features"]), lc, job["seed"], job["horizon"], job["label_floor"])
    t_fit = time.time() - t1
    mem = memory_report()
    keep = ~np.isnan(res.pred)
    pred = panel.loc[keep, ["symbol", "sess"]].assign(lgbm=res.pred[keep])
    pred.to_parquet(out / "predictions.parquet", index=False)
    res.fold_table().to_csv(out / "folds.csv", index=False)
    import lightgbm

    run = {
        "model": "lgbm",
        "panel_sha256": job["panel_sha256"],
        "seconds_total": time.time() - t0,
        "seconds_read": t_read,
        "seconds_folds": t_fit,
        "memory": mem,
        "env": {**environment(), "lightgbm": lightgbm.__version__},
    }
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m vnstock_ml.modeling.bench", description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=["lgbm"])
    ap.add_argument("job", help="job.json do `train spark-prepare` ghi")
    a = ap.parse_args(argv)
    run = run_lgbm(a.job)
    rss = run["memory"]["rss_peak_sum_bytes"]
    print(f"lgbm: {run['seconds_folds']:.1f}s fit 12 fold, RSS đỉnh {rss / 2**20 if rss else float('nan'):.0f} MiB")


if __name__ == "__main__":
    main()
