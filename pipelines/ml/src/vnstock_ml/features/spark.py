"""Lưới phiên, universe và bộ feature v1 bằng Spark Window (task T080; ADR-0013 mục 3).

Bản Spark của :func:`~vnstock_ml.features.grid.build_grid`, :func:`~vnstock_ml.features.grid.add_universe` và
:func:`~vnstock_ml.features.v1.build_features`. Mọi cửa sổ là ``partitionBy(symbol).orderBy(sess)``, khung chỉ gồm các
dòng ≤ t. Bản pandas là tham chiếu của phép so C11 (:func:`compare`); log T080 mục 1.3 ghi mức khớp mong đợi:

- tổng, trung bình: khung ``rowsBetween(-(n-1), 0)`` được tính lại từ đầu theo thứ tự dòng, đúng thứ tự của
  :func:`~vnstock_ml.features.grid.window_sum` → trùng từng bit;
- trung vị ``percentile(x, 0.5)`` = 0,5·a + 0,5·b = (a + b)/2 của pandas → trùng từng bit;
- độ lệch chuẩn từ hai tổng Σx, Σx² (:func:`_std`, như ``grid.window_std``) → trùng từng bit;
- EWMA (dạng đóng, :func:`ewma_column`) → lệch tương đối ~1e-15;
- ``log`` của Java có thể lệch numpy 1 ulp. Ngưỡng trần/sàn và hằng số ``4·ln 2`` tính sẵn bằng numpy.

Spark 4 bật ANSI: chia cho 0 là lỗi, nên mọi phép chia đều chặn mẫu số hoặc trả trống như bản pandas.
"""

from __future__ import annotations

import numpy as np
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F  # noqa: N812

from vnstock_ml.data.quality import HOSE_HNX_CHANGE
from vnstock_ml.features.grid import UNIVERSE_WINDOW
from vnstock_ml.features.v1 import EX_CODE, FEATURES_V1, PARAMS

#: λ^{-k} của EWMA dạng đóng tràn số thực khi k ≈ 11.450 với λ = 0,94; dừng sớm, báo rõ (lịch dev: 3.677 phiên).
MAX_EWMA_SESSIONS = 10_000

BAR_COLS = [
    "symbol",
    "sess",
    "exchange",
    "ex_at",
    "open_vnd",
    "high_vnd",
    "low_vnd",
    "close_vnd",
    "value_vnd",
    "is_traded",
    "is_repaired",
    "r",
    "gap",
    "is_bad_bar",
    "bad_return",
    "is_jump",
]
FLAGS = ("is_traded", "is_repaired", "is_bad_bar", "bad_return", "is_jump")
PRICES = ("open_vnd", "high_vnd", "low_vnd", "close_vnd")


def _w() -> Window:
    return Window.partitionBy("symbol").orderBy("sess")


def _rows(n: int) -> Window:
    return _w().rowsBetween(-(n - 1), Window.currentRow)


def _cum() -> Window:
    return _w().rowsBetween(Window.unboundedPreceding, Window.currentRow)


def _mean(col: str | Column, n: int, min_periods: int | None = None) -> Column:
    """Trung bình n dòng ≤ t, bỏ trống; trống khi có ít hơn ``min_periods`` giá trị (như ``roll(..., "mean")``)."""
    c = F.col(col) if isinstance(col, str) else col
    return F.when(F.count(c).over(_rows(n)) >= (min_periods or n), F.avg(c).over(_rows(n)))


def _sum(col: str | Column, n: int) -> Column:
    c = F.col(col) if isinstance(col, str) else col
    return F.when(F.count(c).over(_rows(n)) >= n, F.sum(c).over(_rows(n)))


def _median(col: str | Column, n: int, min_periods: int | None = None) -> Column:
    c = F.col(col) if isinstance(col, str) else col
    return F.when(F.count(c).over(_rows(n)) >= (min_periods or n), F.percentile(c, F.lit(0.5)).over(_rows(n)))


def _std(col: str, n: int) -> Column:
    """Như :func:`~vnstock_ml.features.grid.window_std`: cùng hai tổng có thứ tự, cùng thứ tự phép tính, trùng từng bit.

    Không dùng ``stddev_samp`` (Welford): khác thuật toán thì không trùng bit với bản pandas.
    """
    x = F.col(col)
    c = F.count(x).over(_rows(n))
    s1, s2 = F.sum(x).over(_rows(n)), F.sum(x * x).over(_rows(n))
    var = (c * s2 - s1 * s1) / F.greatest(c * (c - 1), F.lit(1))  # mẫu số ≥ 1: ANSI không cho chia 0
    return F.when(c >= 2, F.sqrt(F.greatest(var, F.lit(0.0))))


def _log_floor(c: Column, floor: float) -> Column:
    """``np.log(s.clip(lower=floor))``: trống giữ trống (``greatest`` của Spark bỏ qua null nên phải chặn riêng)."""
    return F.when(c.isNotNull(), F.log(F.greatest(c, F.lit(floor))))


def build_grid(bars: DataFrame, calendar: DataFrame, extend_to: int, extend_within: int = UNIVERSE_WINDOW) -> DataFrame:
    """Lưới (mã × phiên) từ nến đã qua DQ gate; ``calendar`` có cột ``sess``, ``trade_date``.

    Như bản pandas với ``extend_to`` (predict): mã có nến cuối trong ``extend_within`` phiên trước phiên cuối được kéo
    dòng tới phiên cuối. Cột ``after_last_bar`` đánh dấu các dòng kéo thêm đó để train bỏ đi (log T080 mục 1.5).
    """
    b = bars.where(F.col("sess") >= 0).select(*BAR_COLS)
    span = b.groupBy("symbol").agg(F.min("sess").alias("first_sess"), F.max("sess").alias("last_bar"))
    near = F.col("last_bar").between(extend_to - extend_within, extend_to - 1)
    hi = F.when(near, F.lit(extend_to)).otherwise(F.col("last_bar"))
    rows = span.select("symbol", "first_sess", "last_bar", F.explode(F.sequence("first_sess", hi)).alias("sess"))
    g = rows.join(b, ["symbol", "sess"], "left").join(calendar.select("sess", "trade_date"), "sess")
    for c in FLAGS:
        g = g.withColumn(c, F.coalesce(F.col(c), F.lit(False)))
    # sàn hiện tại / sàn tại ngày: dòng không có nến lấy theo nến gần nhất trước đó của cùng mã (như ffill)
    g = g.withColumn("exchange", F.last("exchange", ignorenulls=True).over(_cum()))
    g = g.withColumn("ex_at", F.last("ex_at", ignorenulls=True).over(_cum()))
    for c in PRICES:
        g = g.withColumn(c, F.when(~F.col("is_bad_bar"), F.col(c).cast("double")))
    g = g.withColumn("value_vnd", F.when(F.col("is_traded"), F.col("value_vnd").cast("double")).otherwise(F.lit(0.0)))
    r_use = F.when(F.col("is_traded"), F.when(F.col("bad_return"), F.lit(0.0)).otherwise(F.col("r")))
    g = g.withColumn("r_use", r_use).withColumn("r1", F.coalesce(F.col("r_use"), F.lit(0.0)))
    g = g.withColumn("r2", F.col("r1") * F.col("r1"))  # = r_use.fillna(0) ** 2 (numpy bình phương bằng phép nhân)
    return g.withColumn("after_last_bar", F.col("sess") > F.col("last_bar"))


def add_universe(grid: DataFrame, min_value_vnd: float, min_traded_ratio: float, min_history: int) -> DataFrame:
    n = UNIVERSE_WINDOW
    g = grid.withColumn("adv20", _median("value_vnd", n))
    g = g.withColumn("traded20", _mean(F.col("is_traded").cast("double"), n))
    g = g.withColumn("age", F.sum(F.col("is_traded").cast("long")).over(_cum()))
    ok = (F.col("adv20") >= min_value_vnd) & (F.col("traded20") >= min_traded_ratio) & (F.col("age") >= min_history)
    return g.withColumn("in_universe", F.coalesce(ok, F.lit(False)))


def ewma_column(x: str, lam: float) -> Column:
    """σ² EWMA ``adjust=False`` của pandas ở dạng đóng: y_t = λ^k·(x_0 + (1 − λ)·Σ_{j=1..k} λ^{−j}·x_j).

    k đếm từ dòng đầu của mã (lưới liền nên k = số dòng trước đó). Spark không có phép đệ quy theo dòng; tổng tích luỹ
    trên khung ``unboundedPreceding`` cộng dần theo thứ tự nên sai số chỉ cỡ vài ulp mỗi số hạng.
    """
    k = (F.row_number().over(_w()) - 1).cast("double")
    term = F.when(k > 0, F.col(x) * F.pow(F.lit(lam), -k)).otherwise(F.lit(0.0))
    x0 = F.first(x).over(_cum())
    return F.pow(F.lit(lam), k) * (x0 + F.lit(1.0 - lam) * F.sum(term).over(_cum()))


def _band_thresholds(tol: float) -> dict[tuple[str, bool], tuple[float, float]]:
    """(sàn, trước mốc đổi biên độ) → (ngưỡng trần, ngưỡng sàn) của log-lợi suất, tính bằng numpy như bản pandas."""
    lims = {("HOSE", True): 0.05, ("HOSE", False): 0.07, ("HNX", True): 0.07, ("HNX", False): 0.10}
    v = np.array(list(lims.values()))  # phép trên mảng như bản pandas (np.log1p(lim) với lim là mảng)
    up, dn = np.log1p(v) - tol, np.log1p(-v) + tol
    return {k: (float(up[i]), float(dn[i])) for i, k in enumerate(lims)}


def _tick(close: Column, ex: Column) -> Column:
    hose = F.when(close < 10_000, F.lit(10.0)).when(close < 50_000, F.lit(50.0)).otherwise(F.lit(100.0))
    return F.when(close.isNotNull(), F.when(ex == "HOSE", hose).otherwise(F.lit(100.0)))


def build_features(grid: DataFrame, floor: float = 1e-3) -> DataFrame:
    """19 feature của :data:`~vnstock_ml.features.v1.FEATURES_V1` (cùng công thức, cùng tham số ``PARAMS``)."""
    p = PARAMS
    traded = F.col("is_traded")
    g = grid
    for n in (5, 20, 60):
        g = g.withColumn(f"cc{n}", F.sqrt(_mean("r2", n)))
    g = g.withColumn("ewma", F.sqrt(ewma_column("r2", float(p["ewma_lambda"]))))
    g = g.withColumn("range1", F.when(traded, F.log(F.col("high_vnd") / F.col("low_vnd"))))
    four_ln2 = float(4 * np.log(2))
    g = g.withColumn("pk_d", F.when(~F.col("is_repaired"), F.col("range1") * F.col("range1")) / F.lit(four_ln2))
    g = g.withColumn("pk5", F.sqrt(_mean("pk_d", int(p["pk_short"]), int(p["pk_short_min"]))))
    g = g.withColumn("pk20", F.sqrt(_mean("pk_d", int(p["pk_long"]), int(p["pk_long_min"]))))
    g = g.withColumn("vol_ratio", _log_floor(F.col("cc5"), floor) - _log_floor(F.col("cc60"), floor))

    zt = float(p["ret_zero_tol"])
    for n in (5, 20):
        s = _sum("r1", n)
        g = g.withColumn(f"ret{n}", F.when(F.abs(s) < zt, F.lit(0.0)).otherwise(s))
    w, mp = int(p["ma_window"]), int(p["ma_min"])
    g = g.withColumn("ma", _mean("close_vnd", w, mp))
    g = g.withColumn("sd", F.when(F.count("close_vnd").over(_rows(w)) >= mp, _std("close_vnd", w)))
    g = g.withColumn("dist_ma20", F.col("close_vnd") / F.col("ma") - 1)
    pctb = (F.col("close_vnd") - (F.col("ma") - 2 * F.col("sd"))) / (4 * F.col("sd"))
    g = g.withColumn("abs_pctb", F.when(F.col("sd") > 0, F.abs(pctb - 0.5)))  # sd = 0: pandas ra ±inf/NaN → trống

    ex = F.coalesce(F.col("ex_at"), F.col("exchange"))
    g = g.withColumn("ex", ex)
    before = F.col("trade_date") < F.lit(HOSE_HNX_CHANGE.date())
    thr = _band_thresholds(float(p["hit_tol"]))
    ex_c = F.col("ex")

    def band(i: int) -> Column:  # i = 0: ngưỡng trần, 1: ngưỡng sàn; sàn khác HOSE/HNX → trống
        c = F.when((ex_c == "HOSE") & before, F.lit(thr[("HOSE", True)][i]))
        c = c.when(ex_c == "HOSE", F.lit(thr[("HOSE", False)][i]))
        c = c.when((ex_c == "HNX") & before, F.lit(thr[("HNX", True)][i]))
        return c.when(ex_c == "HNX", F.lit(thr[("HNX", False)][i]))

    up, dn = band(0), band(1)
    one = F.coalesce(F.col("gap") == 1, F.lit(False))
    has_band = F.col("ex").isin("HOSE", "HNX")
    hit_up = F.coalesce((F.col("r_use") >= up) & one, F.lit(False)).cast("double")
    hit_dn = F.coalesce((F.col("r_use") <= dn) & one, F.lit(False)).cast("double")
    g = g.withColumn("hit_up", F.when(has_band, hit_up)).withColumn("hit_dn", F.when(has_band, hit_dn))

    eps = float(p["value_eps_bn"])
    g = g.withColumn("v_bn", F.col("value_vnd") / 1e9)
    g = g.withColumn("med_v", _median("v_bn", 20, 15))
    g = g.withColumn("vol_surp", F.log((F.col("v_bn") + eps) / (F.col("med_v") + eps)))
    g = g.withColumn("log_adv", _log_floor(F.col("adv20") / 1e9, eps))
    close_tr = F.when(traded, F.col("close_vnd"))
    g = g.withColumn("rel_tick", _tick(close_tr, F.col("ex")) / close_tr)
    code = F.lit(None).cast("double")
    for name, v in EX_CODE.items():
        code = F.when(F.col("ex") == name, F.lit(float(v))).otherwise(code)
    return g.withColumn("ex_code", code)


def table_rows(features: DataFrame, fsv: str, source_data_version: str) -> DataFrame:
    """Đúng các cột của contract ``gold.ml_features`` 1.1.0."""
    label_excluded = F.col("bad_return") | F.col("is_jump")
    return features.select(
        "symbol",
        "trade_date",
        F.lit(fsv).alias("feature_set_version"),
        "in_universe",
        *FEATURES_V1,
        "is_traded",
        label_excluded.alias("label_excluded"),
        "after_last_bar",
        F.lit(source_data_version).alias("source_data_version"),
        F.current_timestamp().alias("computed_at"),
    )


def check_ewma_range(grid: DataFrame) -> int:
    """Số phiên dài nhất của một mã; vượt :data:`MAX_EWMA_SESSIONS` thì raise thay vì ghi EWMA tràn số."""
    n = grid.groupBy("symbol").count().agg(F.max("count")).first()[0] or 0
    if n > MAX_EWMA_SESSIONS:
        raise ValueError(f"mã dài {n} phiên > {MAX_EWMA_SESSIONS}: EWMA dạng đóng sẽ tràn số (λ^-k), cần đổi cách tính")
    return int(n)


def spark_session(master: str, driver_memory: str) -> SparkSession:
    return (
        SparkSession.builder.master(master)
        .appName("vnstock-ml-features")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.session.timeZone", "Asia/Ho_Chi_Minh")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


__all__ = [
    "BAR_COLS",
    "MAX_EWMA_SESSIONS",
    "add_universe",
    "build_features",
    "build_grid",
    "check_ewma_range",
    "ewma_column",
    "spark_session",
    "table_rows",
]
