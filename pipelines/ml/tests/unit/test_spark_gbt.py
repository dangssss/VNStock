"""T068 — Spark ML GBT (vnstock_ml.modeling.spark_gbt), đo tài nguyên (bench), stage ``spark-compare`` (log T068).

Phần thuần (smearing, tham số, tên ô vector, đọc ``/proc``, so sánh trên dự báo giả) chạy ở mọi máy. Phần Spark
(:func:`~vnstock_ml.modeling.spark_gbt.self_check`) cần pyspark + Java 17: máy DS và CI không có nên bỏ qua; chạy trong
image ``vnstock/spark`` bằng ``python -m vnstock_ml.modeling.spark_gbt --self-check`` (log T068 mục 1.5).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from vnstock_common.settings import load_settings
from vnstock_ml.config import load_config
from vnstock_ml.data.snapshot import sha256_version
from vnstock_ml.experiments.spark_gbt import MODELS, run_spark_compare
from vnstock_ml.features import feature_set_version
from vnstock_ml.modeling import bench
from vnstock_ml.modeling.lgbm import to_sigma
from vnstock_ml.modeling.metrics import qlike
from vnstock_ml.modeling.spark_gbt import (
    gbt_params,
    importance_by_feature,
    qlike_var,
    slot_names,
    smear_factor,
)

DV = "sha256:" + "b" * 64


@pytest.fixture(scope="module")
def cfg():
    return load_config(load_settings("dev", environ={}))


def test_smearing_la_hang_so_lam_qlike_nho_nhat():
    rng = np.random.default_rng(3)
    m = rng.normal(-8, 1, 4000)
    y2 = np.exp(m + rng.normal(0, 0.8, 4000))
    c = smear_factor(y2, m)
    assert c == pytest.approx(np.mean(y2 / np.exp(m)))

    def q(k: float) -> float:
        return float(np.mean(qlike_var(y2, k * c * np.exp(m))))

    assert q(1.0) < q(0.99) and q(1.0) < q(1.01)  # đạo hàm QLIKE theo c bằng 0 tại c
    assert c == pytest.approx(np.exp(0.8**2 / 2), rel=0.05)  # nhiễu log chuẩn: E[exp(ε)] = exp(σ²/2) (Duan 1983)


def test_smearing_tu_choi_dau_vao_sai():
    with pytest.raises(ValueError, match="cùng cỡ"):
        smear_factor(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="cùng cỡ"):
        smear_factor(np.ones(3), np.ones(2))


def test_qlike_phuong_sai_trung_qlike_cua_metrics_va_chan_duoi():
    y, h = np.array([0.01, 0.02, 0.03]), np.array([0.015, 0.02, 0.025])
    assert np.allclose(qlike_var(y**2, h**2), qlike(y, h), rtol=0, atol=1e-15)
    assert to_sigma(np.array([0.0, 1e-8, 4e-4]), 0.001) == pytest.approx([0.001, 0.001, 0.02])


def test_tham_so_spark_dich_tu_cau_hinh(cfg):
    p = gbt_params(asdict(cfg.spark_gbt), cfg.seed)
    assert (p["lossType"], p["seed"]) == ("squared", cfg.seed)
    assert (p["maxDepth"], p["stepSize"], p["maxIter"], p["validationTol"]) == (6, 0.05, 1000, 0.0)
    assert (p["subsamplingRate"], p["featureSubsetStrategy"], p["minInstancesPerNode"], p["maxBins"]) == (
        0.8,
        "0.5",
        10000,
        255,
    )


def test_ten_o_vector_va_gop_do_quan_trong():
    slots = slot_names(("a", "b", "ex_code"), ("ex_code",), {"ex_code": 4})
    assert slots == ["a", "b", "ex_code=0", "ex_code=1", "ex_code=2", "ex_code=3", "ex_code=?"]
    imp = importance_by_feature(slots, np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.05, 0.0]))
    assert imp == pytest.approx({"a": 0.5, "b": 0.2, "ex_code": 0.3})
    with pytest.raises(ValueError):  # số ô khác số giá trị: sai cách đặt tên, không được gộp im lặng
        importance_by_feature(slots, np.ones(3))


def test_doc_rss_dinh_tu_proc_status():
    status = "Name:\tjava\nVmPeak:\t 9000 kB\nVmHWM:\t  2048 kB\nVmRSS:\t 1024 kB\n"
    assert bench.parse_status(status) == ("java", 2048 * 1024)
    assert bench.parse_status("Name:\tkthreadd\nState:\tS (sleeping)\n") == ("kthreadd", None)


def test_job_thieu_khoa_bi_chan(tmp_path):
    (tmp_path / "job.json").write_text(json.dumps({"panel": "p.parquet"}), encoding="utf-8")
    with pytest.raises(ValueError, match="thiếu khoá"):
        bench.load_job(tmp_path / "job.json")


def _java_17() -> bool:
    if shutil.which("java") is None:
        return False
    out = subprocess.run(["java", "-version"], capture_output=True, text=True, check=False).stderr  # noqa: S607
    ver = out.split('"')[1] if '"' in out else ""
    return not ver.startswith("1.") and ver.split(".")[0].isdigit() and int(ver.split(".")[0]) >= 17


def test_spark_tu_kiem():
    """Spark thật trên panel tổng hợp: early stopping, c, fit lại, đủ dự báo (chạy được khi có pyspark + Java 17)."""
    pytest.importorskip("pyspark")
    if not _java_17():
        pytest.skip("Spark 4.2 cần Java 17: chạy trong image vnstock/spark (--self-check)")
    from vnstock_ml.modeling.spark_gbt import self_check

    r = self_check()
    assert set(r["folds"]) == {"val0", "test0"}


# --- stage spark-compare trên dự báo giả -----------------------------------------------------------------------------

FOLDS = [
    {"role": "val", "k": 0, "train_start": 0, "train_end": 49, "test_start": 55, "test_end": 64},
    {"role": "test", "k": 0, "train_start": 10, "train_end": 64, "test_start": 70, "test_end": 79},
]
SYMS = [f"S{i}" for i in range(8)]


def _dirs(tmp_path, *, bench_scale: float = 1.0, drop_pred: str | None = None, hole: bool = False):
    """Thư mục giả của baselines, lgbm (T060) và spark-prepare + hai job; trả (base, lgbm, spark)."""
    rng = np.random.default_rng(11)
    ev = pd.DataFrame(
        [
            (s, t, f"{f['role']}{f['k']}")
            for f in FOLDS
            for t in range(f["test_start"], f["test_end"] + 1)
            for s in SYMS
        ],
        columns=["symbol", "sess", "fold"],
    )
    ev["y"] = np.exp(rng.normal(-4, 0.4, len(ev)))
    for m, sd in [("naive", 0.6), ("naive_cal", 0.45), ("har", 0.35)]:
        ev[m] = ev["y"] * np.exp(rng.normal(0, sd, len(ev)))
    lg = ev["y"] * np.exp(rng.normal(0, 0.25, len(ev)))
    gb = ev["y"] * np.exp(rng.normal(0, 0.3, len(ev)))
    meta = {"data_version": DV, "feature_set_version": feature_set_version(), "har_spec": "harlog_pool_wls_w250"}
    base, lgbm, spark = tmp_path / "base", tmp_path / "lgbm", tmp_path / "spark"
    for d in (base, lgbm, spark / "spark_gbt", spark / "lgbm_bench"):
        d.mkdir(parents=True)
    ev.to_parquet(base / "predictions.parquet", index=False)
    (base / "predictions.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    ev[["symbol", "sess", "fold", "y"]].assign(lgbm=lg).to_parquet(lgbm / "predictions_lgbm.parquet", index=False)
    (lgbm / "predictions_lgbm.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    train_rows = pd.DataFrame({"symbol": "S0", "sess": range(10), "y": 0.02})  # dòng train: không có trong ô chấm
    pd.concat([train_rows, ev[["symbol", "sess", "y"]]]).to_parquet(spark / "panel.parquet", index=False)
    job = {
        "panel": "panel.parquet",
        "panel_sha256": sha256_version(spark / "panel.parquet"),
        "data_version": DV,
        "feature_set_version": feature_set_version(),
        "folds": FOLDS,
        "features": ["x"],
        "categorical": [],
        "horizon": 5,
        "label_floor": 0.001,
        "seed": 1,
        "keep_model": "test0",
        "lgbm": {"max_rounds": 3000, "es_sessions": 5, "early_stopping_rounds": 100},
        "spark_gbt": {},
    }
    (spark / "job.json").write_text(json.dumps(job), encoding="utf-8")
    mem = {"rss_peak_sum_bytes": 3 * 2**30, "cgroup_peak_bytes": 4 * 2**30, "processes": []}
    for i, f in enumerate(FOLDS):
        name = f"{f['role']}{f['k']}"
        part = ev["fold"] == name
        pred = ev.loc[part, ["symbol", "sess"]].assign(sigma=gb[part])
        if hole and i == 1:
            pred = pred.iloc[1:]  # thiếu dự báo một ô
        if name != drop_pred:
            pred.to_parquet(spark / "spark_gbt" / f"pred_{name}.parquet", index=False)
        info = {"fold": name, "best_iter": 100 + i, "hit_cap": False, "smear": 1.2, "es_qlike": 0.6, "seconds": 300.0}
        info |= {"importance": {"x": 1.0}}
        (spark / "spark_gbt" / f"fold_{name}.json").write_text(json.dumps(info), encoding="utf-8")
    run = {"started": "t", "panel_sha256": job["panel_sha256"], "folds_done": ["val0", "test0"], "seconds_total": 700.0}
    run |= {"memory": mem, "env": {"spark": "4.2.0", "java": "17.0.21.1"}}
    (spark / "spark_gbt" / "run.json").write_text(json.dumps([run]), encoding="utf-8")
    ev[["symbol", "sess"]].assign(lgbm=lg * bench_scale).to_parquet(spark / "lgbm_bench" / "predictions.parquet")
    lrun = {"panel_sha256": job["panel_sha256"], "seconds_total": 12.0}
    lrun |= {"memory": {"rss_peak_sum_bytes": 2**29, "cgroup_peak_bytes": 2**29 + 2**20, "processes": []}}
    (spark / "lgbm_bench" / "run.json").write_text(json.dumps(lrun), encoding="utf-8")
    pd.DataFrame({"fold": ["val0", "test0"], "best_iter": [50, 60], "seconds": [4.0, 6.0]}).to_csv(
        spark / "lgbm_bench" / "folds.csv", index=False
    )
    return base, lgbm, spark


CELLS = {"val": 80, "test": 80}


def test_so_sanh_cham_cung_o_va_bang_tai_nguyen(cfg, tmp_path):
    base, lgbm, spark = _dirs(tmp_path)
    res = run_spark_compare(cfg, spark, base, lgbm, log_mlflow=False, cells=CELLS)
    tab = res["tables"]["test"][0].set_index("model")
    assert list(tab.index) == MODELS
    assert {"skill_qlike_vs_lgbm", "dm_p_vs_lgbm", "skill_qlike_vs_har", "dm_p_vs_har"} <= set(tab.columns)
    assert res["reproduce"]["max_rel_diff"] == 0 and res["reproduce"]["rows"] == 160
    assert res["reproduce"]["qlike_test_bench"] == pytest.approx(res["reproduce"]["qlike_test_t060"])
    r = res["resources"].set_index("đo")
    assert r.loc["giây fit 12 fold", "lgbm"] == 10.0 and r.loc["giây fit 12 fold", "spark_gbt"] == 600.0
    assert r.loc["RSS đỉnh, MiB (cộng các tiến trình)", "spark_gbt"] == 3 * 1024
    assert r.loc["RSS đỉnh, MiB (cộng các tiến trình)", "lgbm"] == 512
    assert (spark / "compare" / "spark_vs_lgbm_resources.csv").exists()


def test_lightgbm_trong_container_lech_t060_thi_dung(cfg, tmp_path):
    base, lgbm, spark = _dirs(tmp_path, bench_scale=1 + 1e-5)
    with pytest.raises(ValueError, match="lệch T060"):
        run_spark_compare(cfg, spark, base, lgbm, log_mlflow=False, cells=CELLS)


def test_thieu_fold_hoac_thieu_o_thi_dung(cfg, tmp_path):
    base, lgbm, spark = _dirs(tmp_path / "a", drop_pred="test0")
    with pytest.raises(FileNotFoundError, match="test0"):
        run_spark_compare(cfg, spark, base, lgbm, log_mlflow=False, cells=CELLS)
    base, lgbm, spark = _dirs(tmp_path / "b", hole=True)
    with pytest.raises(ValueError, match="chấm 79 ô"):
        run_spark_compare(cfg, spark, base, lgbm, log_mlflow=False, cells=CELLS)


def test_panel_bi_doi_sau_khi_chay_thi_dung(cfg, tmp_path):
    base, lgbm, spark = _dirs(tmp_path)
    pd.DataFrame({"symbol": ["S0"], "sess": [0], "y": [0.5]}).to_parquet(spark / "panel.parquet", index=False)
    with pytest.raises(ValueError, match="sha256"):
        run_spark_compare(cfg, spark, base, lgbm, log_mlflow=False, cells=CELLS)
