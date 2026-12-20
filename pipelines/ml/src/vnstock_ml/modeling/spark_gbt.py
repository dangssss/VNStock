"""Spark ML GBT — ứng viên chạy trên Spark (task T068; ADR-0013 mục 4; log T068 mục 1).

Chạy trong image ``vnstock/spark`` (Java 17, pyspark 4.2), local mode, cùng panel và fold với LightGBM:

    docker run --rm --cpus 4 --memory 4g -v <repo>:/work -w /work -e PYTHONPATH=/work/pipelines/ml/src \\
        vnstock/spark:dev python -m vnstock_ml.modeling.spark_gbt data/processed/ml_spark/job.json

- **Nhãn và loss.** ``ln(y²)``, loss ``squared`` (Spark GBT chỉ có ``squared`` và ``absolute``). Phương sai dự báo
  ``σ̂² = c · exp(m(x))`` với ``c = mean(y² / exp(m))`` trên đoạn early stopping: smearing của Duan (1983), cũng là
  hằng số làm QLIKE nhỏ nhất cho dạng ``c · exp(m)`` (:func:`smear_factor`). Tính ngoài mẫu vì cây khớp train sát
  hơn hồi quy HAR, nên phần dư trong mẫu làm ``c`` thấp.
- **Pipeline.** ``Imputer`` (median, 18 feature số) → ``OneHotEncoder`` (``ex_code``, 3 mức: one-hot cho đúng tập
  điểm chia của biến phân loại) → ``VectorAssembler`` (còn NaN thì lỗi) → ``GBTRegressor``. Tiền xử lý fit trên
  phần fit, không đọc đoạn early stopping hay đoạn chấm. NaN ở biến phân loại thành mã riêng
  (``categorical_missing`` của job), như nhánh "thiếu" của LightGBM.
- **Số cây.** Early stopping của Spark (``validationIndicatorCol``, ``validationTol``) trên đúng đoạn của LightGBM
  (:func:`~vnstock_ml.modeling.lgbm.inner_split`), rồi fit lại trên cả cửa sổ với số cây tốt nhất (như ``refit_full``).
- **Đầu vào** là ``job.json`` do ``train spark-prepare`` ghi; job không đọc cấu hình môi trường. Đầu ra trong
  ``<thư mục job>/spark_gbt/``: dự báo và thông tin từng fold (chạy lại thì bỏ qua fold đã xong), model của fold
  ``keep_model``, ``run.json`` (thời gian, RAM, phiên bản).

pyspark chỉ được import trong hàm: phần thuần (tham số, smearing, đọc job) test được trên máy không có Java.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from vnstock_ml.modeling.bench import environment, load_job, memory_report

LABEL, VALID, FEATURES = "ly", "is_es", "features"
OUT = "spark_gbt"


@dataclass(frozen=True)
class GbtFoldInfo:
    fold: str
    train_start: int
    train_end: int
    fit_end: int  # phiên cuối của phần fit khi early stopping
    es_start: int  # phiên đầu đoạn early stopping
    n_fit: int
    n_es: int
    n_train: int  # số dòng của lần fit lại trên cả cửa sổ
    n_pred: int
    best_iter: int
    hit_cap: bool  # early stopping không dừng trước trần maxIter
    smear: float  # c của σ̂² = c · exp(m)
    es_mse_log: float  # MSE trên ln y² ở đoạn early stopping (loss lúc train)
    es_qlike: float  # QLIKE trung bình ở đoạn early stopping sau hiệu chỉnh (c ước lượng trên chính đoạn này)
    seconds_es: float
    seconds_refit: float
    seconds_predict: float
    seconds: float


def smear_factor(y2: np.ndarray, log_pred: np.ndarray) -> float:
    """``c = mean(y² / exp(m))``: smearing của Duan (1983) và là nghiệm của d/dc mean QLIKE(y², c · exp(m)) = 0."""
    y2, log_pred = np.asarray(y2, dtype="float64"), np.asarray(log_pred, dtype="float64")
    if y2.size == 0 or y2.shape != log_pred.shape:
        raise ValueError("smear_factor cần hai mảng cùng cỡ, không rỗng")
    return float(np.mean(y2 / np.exp(log_pred)))


def qlike_var(y2: np.ndarray, var: np.ndarray) -> np.ndarray:
    """QLIKE từng quan sát trên phương sai (cùng công thức với :func:`~vnstock_ml.modeling.metrics.qlike`)."""
    r = np.asarray(y2, dtype="float64") / np.asarray(var, dtype="float64")
    return r - np.log(r) - 1.0


def sigma(var: np.ndarray, floor: float) -> np.ndarray:
    """σ̂ từ phương sai, chặn dưới ở ``floor`` như LightGBM (``lgbm._sigma``)."""
    return np.sqrt(np.clip(var, floor**2, None))


def gbt_params(p: Mapping, seed: int) -> dict:
    """Tham số ``GBTRegressor`` từ mục ``spark_gbt`` của job (= :class:`~vnstock_ml.config.SparkGbtConfig`)."""
    return {
        "lossType": "squared",
        "maxDepth": int(p["max_depth"]),
        "stepSize": float(p["step_size"]),
        "maxIter": int(p["max_iter"]),
        "validationTol": float(p["validation_tol"]),
        "subsamplingRate": float(p["subsampling_rate"]),
        "featureSubsetStrategy": str(p["feature_subset"]),
        "minInstancesPerNode": int(p["min_instances_per_node"]),
        "maxBins": int(p["max_bins"]),
        "seed": int(seed),
        "cacheNodeIds": True,
        "checkpointInterval": 10,  # cắt lineage của RDD sai số mỗi 10 cây (cần setCheckpointDir)
        "maxMemoryInMB": 512,
    }


def slot_names(features: tuple[str, ...], categorical: tuple[str, ...], sizes: Mapping[str, int]) -> list[str]:
    """Tên từng ô của vector ``features``: feature số rồi các mức one-hot.

    ``sizes``: số mức của từng biến phân loại (``OneHotEncoderModel.categorySizes``). Với ``dropLast=False`` và
    ``handleInvalid="keep"``, mỗi biến có ``sizes[c]`` ô cho các mức đã thấy + 1 ô cho mức lạ (``c=?``).
    """
    num = [f for f in features if f not in categorical]
    return num + [f"{c}={i}" for c in categorical for i in range(sizes[c])] + [f"{c}=?" for c in categorical]


def importance_by_feature(slots: list[str], values: np.ndarray) -> dict[str, float]:
    """Gộp ``featureImportances`` của Spark về tên feature gốc (cộng các ô one-hot của cùng biến)."""
    out: dict[str, float] = {}
    for name, v in zip(slots, values, strict=True):
        key = name.split("=", 1)[0]
        out[key] = out.get(key, 0.0) + float(v)
    return out


# --- phần chạy Spark -------------------------------------------------------------------------------------------------


def spark_session(master: str, driver_memory: str):
    """SparkSession local mode. Ghi đè ``fs.defaultFS`` của image (``hdfs://namenode:8020``) để chỉ dùng file cục bộ."""
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master(master)
        .appName("vnstock-ml-spark-gbt")
        .config("spark.driver.memory", driver_memory)
        .config("spark.hadoop.fs.defaultFS", "file:///")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setCheckpointDir("file:///tmp/spark-gbt-checkpoint")
    return spark


def preprocess_stages(features: tuple[str, ...], categorical: tuple[str, ...]) -> list:
    """Imputer (median) → OneHotEncoder → VectorAssembler; tên ô theo :func:`slot_names`."""
    from pyspark.ml.feature import Imputer, OneHotEncoder, VectorAssembler

    num = [f for f in features if f not in categorical]
    imp = Imputer(strategy="median", inputCols=num, outputCols=[f"{c}__imp" for c in num])
    ohe = OneHotEncoder(
        inputCols=list(categorical),
        outputCols=[f"{c}__ohe" for c in categorical],
        dropLast=False,
        handleInvalid="keep",
    )
    asm = VectorAssembler(
        inputCols=[*imp.getOutputCols(), *ohe.getOutputCols()], outputCol=FEATURES, handleInvalid="error"
    )
    return [imp, ohe, asm]


def _arrays(df, cols: list[str]) -> dict[str, np.ndarray]:
    rows = df.select(*cols).collect()
    return {c: np.array([r[c] for r in rows]) for c in cols}


def fit_fold(panel, fold, job: dict) -> tuple[GbtFoldInfo, dict[str, np.ndarray], object, dict[str, float]]:
    """Một fold: early stopping trên phần fit → ``c`` trên đoạn early stopping → fit lại cả cửa sổ → dự báo đoạn chấm.

    ``panel``: DataFrame Spark có ``symbol, sess, y`` + feature (đã lọc universe, có nhãn). Trả (thông tin fold, dự báo
    ``symbol, sess, log_pred, var, sigma``, PipelineModel cuối, độ quan trọng theo feature).
    """
    from pyspark.ml import Pipeline
    from pyspark.ml.regression import GBTRegressor
    from pyspark.sql import functions as F  # noqa: N812 (quy ước của pyspark)

    from vnstock_ml.modeling.lgbm import inner_split

    feats, cat = tuple(job["features"]), tuple(job["categorical"])
    params = gbt_params(job["spark_gbt"], job["seed"])
    t0 = time.time()
    fit_end, es_start = inner_split(fold, int(job["lgbm"]["es_sessions"]), int(job["horizon"]))
    missing = {c: float(v) for c, v in job.get("categorical_missing", {}).items()}
    data = panel.fillna(missing).withColumn(LABEL, F.log(F.col("y") * F.col("y")))
    window = data.filter((F.col("sess") >= fold.train_start) & (F.col("sess") <= fold.train_end))
    fit = window.filter(F.col("sess") <= fit_end).withColumn(VALID, F.lit(False))
    es = window.filter(F.col("sess") >= es_start).withColumn(VALID, F.lit(True))
    prep = Pipeline(stages=preprocess_stages(feats, cat)).fit(fit)
    both = prep.transform(fit.unionByName(es)).select(FEATURES, LABEL, "y", VALID).cache()
    n_fit, n_es = both.filter(~F.col(VALID)).count(), both.filter(F.col(VALID)).count()
    gbt = GBTRegressor(featuresCol=FEATURES, labelCol=LABEL, validationIndicatorCol=VALID, **params)
    m_es = gbt.fit(both)
    best = len(m_es.trees)
    es_out = _arrays(m_es.transform(both.filter(F.col(VALID))), ["y", LABEL, "prediction"])
    both.unpersist()
    y2 = es_out["y"] ** 2
    c = smear_factor(y2, es_out["prediction"])
    es_qlike = float(np.mean(qlike_var(y2, c * np.exp(es_out["prediction"]))))
    es_mse = float(np.mean((es_out[LABEL] - es_out["prediction"]) ** 2))
    t1 = time.time()
    refit = GBTRegressor(featuresCol=FEATURES, labelCol=LABEL, **{**params, "maxIter": best})
    final = Pipeline(stages=[*preprocess_stages(feats, cat), refit]).fit(window)
    n_train = window.count()
    t2 = time.time()
    test = data.filter((F.col("sess") >= fold.test_start) & (F.col("sess") <= fold.test_end))
    out = _arrays(final.transform(test), ["symbol", "sess", "prediction"])
    var = c * np.exp(out["prediction"].astype("float64"))
    pred = {
        "symbol": out["symbol"],
        "sess": out["sess"].astype("int64"),
        "log_pred": out["prediction"].astype("float64"),
        "var": var,
        "sigma": sigma(var, float(job["label_floor"])),
    }
    t3 = time.time()
    sizes = dict(zip(cat, (int(s) for s in final.stages[1].categorySizes), strict=True))
    slots = slot_names(feats, cat, sizes)
    imp = importance_by_feature(slots, final.stages[-1].featureImportances.toArray())
    info = GbtFoldInfo(
        fold=fold.name,
        train_start=fold.train_start,
        train_end=fold.train_end,
        fit_end=fit_end,
        es_start=es_start,
        n_fit=n_fit,
        n_es=n_es,
        n_train=n_train,
        n_pred=len(var),
        best_iter=best,
        hit_cap=best >= params["maxIter"],
        smear=c,
        es_mse_log=es_mse,
        es_qlike=es_qlike,
        seconds_es=t1 - t0,
        seconds_refit=t2 - t1,
        seconds_predict=t3 - t2,
        seconds=t3 - t0,
    )
    return info, pred, final, imp


def _write_pred(path: Path, fold: str, pred: dict[str, np.ndarray]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = {k: pa.array(v) for k, v in pred.items()}
    pq.write_table(pa.table({**cols, "fold": pa.array([fold] * len(pred["sess"]))}), path)


def run(job_path: str | Path, *, only: tuple[str, ...] = (), force: bool = False) -> dict:
    """Chạy các fold của job (``only``: tên fold cần chạy; mặc định tất cả). Fold đã có đủ đầu ra thì bỏ qua."""
    t0 = time.time()
    from vnstock_ml.modeling.split import Fold

    job, base = load_job(job_path)
    out = base / OUT
    out.mkdir(parents=True, exist_ok=True)
    p = job["spark_gbt"]
    spark = spark_session(p["master"], p["driver_memory"])
    panel = spark.read.parquet(f"file://{(base / job['panel']).resolve().as_posix()}").cache()
    n_rows = panel.count()
    t_read = time.time() - t0
    done, skipped = [], []
    for f in (Fold(**d) for d in job["folds"]):
        if only and f.name not in only:
            continue
        info_path, pred_path = out / f"fold_{f.name}.json", out / f"pred_{f.name}.parquet"
        if not force and info_path.exists() and pred_path.exists():
            skipped.append(f.name)
            continue
        info, pred, model, imp = fit_fold(panel, f, job)
        _write_pred(pred_path, f.name, pred)
        if f.name == job.get("keep_model"):
            model.write().overwrite().save(f"file://{(out / f'model_{f.name}').resolve().as_posix()}")
        info_path.write_text(json.dumps({**asdict(info), "importance": imp}, indent=2), encoding="utf-8")
        done.append(f.name)
        print(f"{f.name}: {info.best_iter} cây, c = {info.smear:.4f}, {info.seconds:.0f}s", flush=True)
    mem = memory_report()  # đọc khi JVM còn sống
    sc = spark.sparkContext
    rec = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t0)),
        "panel_sha256": job["panel_sha256"],
        "n_rows": n_rows,
        "folds_done": done,
        "folds_skipped": skipped,
        "seconds_total": time.time() - t0,
        "seconds_read": t_read,
        "memory": mem,
        "env": {
            **environment(),
            "spark": spark.version,
            "java": sc._jvm.java.lang.System.getProperty("java.version"),
            "master": sc.master,
            "driver_memory": sc.getConf().get("spark.driver.memory"),
            "default_parallelism": sc.defaultParallelism,
        },
    }
    spark.stop()
    run_path = out / "run.json"
    runs = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else []
    run_path.write_text(json.dumps([*runs, rec], indent=2), encoding="utf-8")
    return rec


# --- tự kiểm trên panel tổng hợp (chạy trong container; log T068 mục 1.5) ---------------------------------------------


def self_check() -> dict:
    """Panel tổng hợp nhỏ, 2 fold: kiểm early stopping, ``c``, fit lại, đủ dự báo. Lỗi thì ``AssertionError``.

    Dữ liệu: ``ln y² = 2·ln x0 + 0,5·x1 + nhiễu`` (log), 3 sàn, 5 % NaN ở một feature; đủ để cây học được và Imputer,
    OneHotEncoder có việc làm. Kích thước nhỏ nên tham số cây được thu nhỏ theo (min 50 dòng/lá, 60 cây).
    """
    import tempfile

    import pyarrow as pa
    import pyarrow.parquet as pq

    from vnstock_ml.modeling.split import Fold

    rng = np.random.default_rng(7)
    n_sym, n_sess = 40, 160
    sym = np.repeat([f"S{i:02d}" for i in range(n_sym)], n_sess)
    sess = np.tile(np.arange(n_sess), n_sym)
    x0 = rng.uniform(0.01, 0.05, sym.size)
    x1 = rng.normal(size=sym.size)
    ex = np.repeat(rng.integers(0, 3, n_sym), n_sess).astype("float64")
    ex[: n_sess // 2] = np.nan  # mã đầu không rõ sàn nửa đầu lịch sử, như ACG (log T068 mục 1.7)
    ly = 2 * np.log(x0) + 0.5 * x1 + 0.3 * (ex == 1) + rng.normal(scale=0.5, size=sym.size)
    y = np.exp(ly / 2)
    x1n = np.where(rng.random(sym.size) < 0.05, np.nan, x1)
    folds = [Fold("val", 0, 20, 119, 125, 134), Fold("test", 0, 41, 140, 146, 155)]
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        pq.write_table(
            pa.table({"symbol": sym, "sess": sess, "y": y, "x0": x0, "x1": x1n, "ex_code": ex}), base / "panel.parquet"
        )
        job = {
            "panel": "panel.parquet",
            "panel_sha256": "synthetic",
            "folds": [asdict(f) for f in folds],
            "features": ["x0", "x1", "ex_code"],
            "categorical": ["ex_code"],
            "categorical_missing": {"ex_code": 3.0},
            "horizon": 5,
            "label_floor": 0.001,
            "seed": 42,
            "keep_model": "test0",
            "lgbm": {"es_sessions": 21},
            "spark_gbt": {
                "max_depth": 3,
                "step_size": 0.1,
                "max_iter": 60,
                "validation_tol": 0.0,
                "subsampling_rate": 0.8,
                "feature_subset": "all",
                "min_instances_per_node": 50,
                "max_bins": 32,
                "master": "local[2]",
                "driver_memory": "1g",
            },
        }
        (base / "job.json").write_text(json.dumps(job), encoding="utf-8")
        rec = run(base / "job.json")
        infos = {f.name: json.loads((base / OUT / f"fold_{f.name}.json").read_text()) for f in folds}
        import pyarrow.parquet as pq2

        for f in folds:
            i = infos[f.name]
            t = pq2.read_table(base / OUT / f"pred_{f.name}.parquet").to_pydict()
            n_test = n_sym * (f.test_end - f.test_start + 1)
            assert i["n_pred"] == n_test == len(t["sess"]), f"{f.name}: thiếu dự báo"
            assert all(f.test_start <= s <= f.test_end for s in t["sess"]), f"{f.name}: dự báo ngoài đoạn chấm"
            assert all(math.isfinite(v) and v > 0 for v in t["sigma"]), f"{f.name}: σ̂ không dương hoặc không hữu hạn"
            assert 1 <= i["best_iter"] <= 60, f"{f.name}: số cây ngoài [1; trần]"
            assert i["smear"] > 0, f"{f.name}: c ≤ 0"
            # n_fit, n_es khớp inner_split; fit lại trên cả cửa sổ
            assert i["n_fit"] == n_sym * (i["fit_end"] - f.train_start + 1), f"{f.name}: sai số dòng fit"
            assert i["n_es"] == n_sym * (f.train_end - i["es_start"] + 1), f"{f.name}: sai số dòng early stopping"
            assert i["n_train"] == n_sym * (f.train_end - f.train_start + 1), f"{f.name}: fit lại không đủ cửa sổ"
            assert abs(sum(i["importance"].values()) - 1) < 1e-9 and set(i["importance"]) == {"x0", "x1", "ex_code"}
        from pyspark.ml import PipelineModel

        spark = spark_session("local[1]", "1g")
        model = PipelineModel.load(f"file://{(base / OUT / 'model_test0').resolve().as_posix()}")
        assert len(model.stages[-1].trees) == infos["test0"]["best_iter"], "model fit lại không dùng số cây tốt nhất"
        spark.stop()
        # c là hằng số làm QLIKE nhỏ nhất cho dạng c · exp(m)
        m = rng.normal(size=500)
        y2 = np.exp(m + rng.normal(scale=0.7, size=500))
        c = smear_factor(y2, m)
        q = [float(np.mean(qlike_var(y2, k * c * np.exp(m)))) for k in (0.9, 1.0, 1.1)]
        assert q[1] < q[0] and q[1] < q[2], "c không làm QLIKE nhỏ nhất"
        return {"folds": infos, "run": rec}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m vnstock_ml.modeling.spark_gbt", description=__doc__.splitlines()[0])
    ap.add_argument("job", nargs="?", help="job.json do `train spark-prepare` ghi")
    ap.add_argument("--fold", action="append", default=[], help="chỉ chạy fold này (lặp lại được), vd --fold val0")
    ap.add_argument("--force", action="store_true", help="chạy lại cả fold đã có đầu ra")
    ap.add_argument("--self-check", action="store_true", help="tự kiểm trên panel tổng hợp nhỏ (log T068 mục 1.5)")
    a = ap.parse_args(argv)
    if a.self_check:
        r = self_check()
        best = {k: v["best_iter"] for k, v in r["folds"].items()}
        print(f"self-check đạt: số cây tốt nhất {best}, {r['run']['seconds_total']:.0f}s")
        return
    if not a.job:
        ap.error("cần job.json (hoặc --self-check)")
    rec = run(a.job, only=tuple(a.fold), force=a.force)
    rss = rec["memory"]["rss_peak_sum_bytes"]
    print(f"xong {rec['folds_done']}; bỏ qua {rec['folds_skipped']}; {rec['seconds_total']:.0f}s; RSS {rss} byte")


if __name__ == "__main__":
    main()
