"""Khung dữ liệu chung của train, predict, monitor: đọc ``gold.ml_features`` hoặc tính bằng pandas (T080).

ADR-0013 mục 3: train và predict cùng đọc bảng feature do job Spark ghi (:mod:`vnstock_ml.features.job`), để chỉ có
một logic feature. Bản pandas (:func:`from_bars`) giữ làm tham chiếu cho phép so C11, cho ablation (cần cột của lưới
không có trong bảng) và cho test. Thiết kế: log 2026-12-22-ml-features-spark-t080 mục 1.5, 1.6.

Khung trả về: ``symbol, sess, trade_date, in_universe``, 19 feature, ``y``, ``r_use``, ``after_last_bar``, đã sắp theo
(symbol, sess); ``sess`` là vị trí trên lịch của chính khung đó.

- Nhãn tính ở đây, từ ``r1`` của bảng (ADR: nhãn không nằm trong bảng feature): ``r1²`` trùng từng bit ``r2`` của lưới.
- ``r_use`` = ``r1``: chỉ GARCH dùng, luôn qua ``fillna(0)``.
- ``after_last_bar``: dòng kéo từ nến cuối của mã tới phiên cuối (≤ 20 phiên). Train bỏ; predict, monitor giữ để mã
  nghỉ đúng phiên cuối vẫn được chấm (T081).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.data import CheckedBars, TradingCalendar, check_freshness
from vnstock_ml.data.snapshot import Snapshot, delta_version
from vnstock_ml.features.grid import add_universe, build_grid
from vnstock_ml.features.v1 import FEATURES_V1, build_features, feature_set_version
from vnstock_ml.labels import make_labels

DATASET = "gold.ml_features"
#: Cột của bảng mà người đọc cần (contract 1.1.0).
TABLE_COLUMNS = [
    "symbol",
    "trade_date",
    "in_universe",
    *FEATURES_V1,
    "is_traded",
    "label_excluded",
    "after_last_bar",
    "source_data_version",
    "computed_at",
]
#: Đệm đọc mỗi cột của Parquet (byte).
READ_BUFFER = 1 << 20
FRAME_COLUMNS = ["symbol", "sess", "trade_date", "in_universe", *FEATURES_V1, "y", "r_use", "after_last_bar"]


class FeatureTableError(RuntimeError):
    """Bảng feature không dùng được: chưa có, thiếu partition của ``feature_set_version``, hoặc cũ so với lịch."""


@dataclass
class FeatureFrame:
    frame: pd.DataFrame
    calendar: TradingCalendar
    snapshot: Snapshot  # data_version là của nến (bảng ghi lại ở cột source_data_version)
    fsv: str
    table: str | None = None  # "delta:gold.ml_features@v<n>" khi đọc từ bảng


def _labels(grid: pd.DataFrame, cfg: MLConfig) -> pd.Series:
    return make_labels(grid, cfg.horizon_days, cfg.label_floor)["y"]


def from_bars(checked: CheckedBars, cfg: MLConfig, *, extend: bool) -> FeatureFrame:
    """Bản pandas: lưới (kéo tới phiên cuối nếu ``extend``), universe, feature, nhãn — như trước T080."""
    cal = checked.calendar
    t = len(cal) - 1
    grid = build_grid(checked.bars, cal, extend_to=t if extend else None)
    u = cfg.universe
    grid = add_universe(grid, u.min_value_vnd, u.min_traded_ratio, u.min_history)
    f = build_features(grid, cfg.label_floor)
    f["y"] = _labels(grid, cfg).to_numpy()
    f["r_use"] = grid["r_use"].to_numpy()
    last_bar = checked.bars[checked.bars["sess"] >= 0].groupby("symbol")["sess"].max()
    f["after_last_bar"] = (f["sess"].to_numpy() > f["symbol"].map(last_bar).to_numpy()).astype(bool)
    return FeatureFrame(f[FRAME_COLUMNS].reset_index(drop=True), cal, checked.snapshot, feature_set_version())


def table_location(cfg: MLConfig, settings: Mapping) -> tuple[str, dict[str, str] | None]:
    """URI cho delta-rs: thư mục cục bộ (dev) hoặc dataset trên lake."""
    if cfg.features.path is not None:
        return str(cfg.features.path), None
    from vnstock_batch.lake import dataset_uri, storage_options
    from vnstock_common.contracts import load_registry

    return dataset_uri(dict(settings), load_registry().dataset(DATASET)), storage_options(dict(settings))


def frame_from_table(df: pd.DataFrame, cfg: MLConfig, *, training: bool) -> tuple[pd.DataFrame, TradingCalendar]:
    """Dòng của bảng (một ``feature_set_version``) → khung chung + lịch. Tách riêng để test không cần Delta."""
    df = df.copy(deep=False)  # chỉ gán lại cột, không sửa dữ liệu của người gọi; chép sâu tốn thêm một lần bảng
    # kiểu như bản pandas: Arrow trả symbol kiểu category hoặc chuỗi, ex_code kiểu int khi partition không có ô trống
    df["symbol"] = df["symbol"].astype(object)
    for c in FEATURES_V1:
        if df[c].dtype != "float64":
            df[c] = df[c].astype("float64")
    df["trade_date"] = pd.to_datetime(df["trade_date"]).astype("datetime64[ns]")
    cal = TradingCalendar(df["trade_date"].unique(), source=DATASET)
    df["sess"] = cal.sess_of(df["trade_date"])
    df = df.sort_values(["symbol", "sess"], kind="mergesort").reset_index(drop=True)
    if training:
        df = df[~df["after_last_bar"].to_numpy(bool)].reset_index(drop=True)
    for c in ("in_universe", "is_traded", "label_excluded", "after_last_bar"):
        df[c] = df[c].astype(bool)
    grid = pd.DataFrame(
        {
            "symbol": df["symbol"],
            "sess": df["sess"],
            "trade_date": df["trade_date"],
            "r2": df["r1"] * df["r1"],
            "bad_return": df["label_excluded"],
            "is_jump": False,
            "is_traded": df["is_traded"],
        }
    )
    df["y"] = _labels(grid, cfg).to_numpy()
    df["r_use"] = df["r1"]
    return df[FRAME_COLUMNS], cal


def _read_rows(dt, fsv: str, start: date | None, end: date | None) -> tuple[pd.DataFrame, list[str], pd.Timestamp]:
    """Dòng của partition ``fsv`` trong [start, end], các ``source_data_version`` gặp phải, ``computed_at`` lớn nhất.

    Đọc từng lô và lọc ngay, không qua ``DeltaTable.to_pandas``: job Spark ghi row group tới 1,7 triệu dòng, sắp theo
    mã, nên lọc theo ngày không bỏ được row group nào. ``to_pandas`` giữ nhiều lô đã giải nén cùng lúc và mở rộng chuỗi
    phiên bản ở mọi dòng, làm predict chạm trần 2 GB của container (log T080 mục 2.10).
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    keep = pc.field("feature_set_version") == fsv
    if start is not None:
        keep &= pc.field("trade_date") >= start
    if end is not None:
        keep &= pc.field("trade_date") <= end
    opts = ds.ParquetReadOptions(dictionary_columns={"symbol", "source_data_version"})
    scan = dt.to_pyarrow_dataset(parquet_read_options=opts).scanner(
        columns=TABLE_COLUMNS,
        filter=keep,
        batch_size=65_536,
        batch_readahead=2,
        fragment_readahead=1,
        # đệm 1 MiB mỗi cột: mặc định 8 KiB làm số lần đọc tăng vọt trên ổ mạng và volume của Docker Desktop
        fragment_scan_options=ds.ParquetFragmentScanOptions(
            use_buffered_stream=True, buffer_size=READ_BUFFER, pre_buffer=False
        ),
    )
    parts, versions, computed = [], set(), []
    for batch in scan.to_batches():
        if batch.num_rows == 0:
            continue
        versions.update(v for v in pc.unique(batch.column("source_data_version")).to_pylist() if v is not None)
        computed.append(pc.max(batch.column("computed_at")).as_py())
        parts.append(batch.drop_columns(["source_data_version", "computed_at"]))
    if not parts:
        return pd.DataFrame(columns=TABLE_COLUMNS), [], pd.NaT
    table = pa.Table.from_batches(parts).unify_dictionaries()
    del parts
    df = table.to_pandas(split_blocks=True, self_destruct=True)
    del table
    pa.default_memory_pool().release_unused()
    return df, sorted(versions), pd.Timestamp(max(computed))


def read_table(
    cfg: MLConfig,
    settings: Mapping,
    *,
    start: date | None = None,
    end: date | None = None,
    asof: date | None = None,
    training: bool = False,
) -> FeatureFrame:
    """Đọc partition ``feature_set_version`` hiện tại của bảng trong [start, end]; ``asof``: kiểm độ tươi theo lịch."""
    from deltalake import DeltaTable

    uri, opts = table_location(cfg, settings)
    fsv = feature_set_version()
    if not DeltaTable.is_deltatable(uri, storage_options=opts):
        raise FeatureTableError(f"chưa có bảng {DATASET} tại {uri}: chạy job vnstock_ml.features.job build trước")
    dt = DeltaTable(uri, storage_options=opts)
    df, versions, computed_at = _read_rows(dt, fsv, start, end)
    if df.empty:
        raise FeatureTableError(f"{DATASET} (v{dt.version()}) không có dòng feature_set_version={fsv} trong khoảng đọc")
    if len(versions) != 1:
        raise FeatureTableError(f"{DATASET}: partition {fsv} trộn nhiều bản nến {versions}")
    frame, cal = frame_from_table(df, cfg, training=training)
    del df
    if asof is not None:
        try:
            check_freshness(cal.last.date(), cal, asof, cfg.dq.max_stale_sessions)
        except Exception as e:  # StaleDataError: bảng chưa có phiên cần chấm
            raise FeatureTableError(f"{DATASET}: {e}") from e
    table = delta_version(DATASET, dt.version())
    snap = Snapshot(
        data_version=str(versions[0]),
        source=f"{table} ({uri})",
        rows=len(frame),
        symbols=int(frame["symbol"].nunique()),
        first_date=f"{cal.first:%Y-%m-%d}",
        last_date=f"{cal.last:%Y-%m-%d}",
        checked_at=computed_at.isoformat(),
    )
    return FeatureFrame(frame, cal, snap, fsv, table)


def load_frame(
    cfg: MLConfig,
    settings: Mapping | None = None,
    *,
    start: date | None = None,
    end: date | None = None,
    asof: date | None = None,
    training: bool = False,
) -> FeatureFrame:
    """Theo ``ml.features.source``: ``table`` đọc bảng, ``compute`` chạy DQ gate rồi tính bằng pandas."""
    if cfg.features.source == "table":
        if settings is None:
            from vnstock_common.settings import load_settings

            settings = load_settings()
        return read_table(cfg, settings, start=start, end=end, asof=asof, training=training)
    from vnstock_ml.data import load_checked_bars

    checked = load_checked_bars(cfg, start=start, end=end, asof=asof)
    return from_bars(checked, cfg, extend=not training)


def as_frame(obj: CheckedBars | FeatureFrame, cfg: MLConfig) -> FeatureFrame:
    """Test và chấm bù truyền nến đã qua gate thì tính bằng pandas, như trước T080."""
    return obj if isinstance(obj, FeatureFrame) else from_bars(obj, cfg, extend=True)


def compare(ref: pd.DataFrame, got: pd.DataFrame, columns: list[str]) -> dict[str, dict]:
    """So từng cột trên cùng (symbol, trade_date): số ô khác, NaN khác chỗ, lệch tuyệt đối/tương đối lớn nhất (C11)."""
    keys = ["symbol", "trade_date"]
    a = ref.set_index(keys).sort_index()
    b = got.set_index(keys).sort_index()
    if not a.index.equals(b.index):
        only_a, only_b = a.index.difference(b.index), b.index.difference(a.index)
        raise AssertionError(f"tập dòng khác nhau: {len(only_a)} chỉ ở bản pandas, {len(only_b)} chỉ ở bảng")
    out: dict[str, dict] = {}
    for c in columns:
        x, y = a[c].to_numpy("float64"), b[c].to_numpy("float64")
        nan_x, nan_y = np.isnan(x), np.isnan(y)
        both = ~nan_x & ~nan_y
        d = np.abs(x[both] - y[both])
        rel = d / np.maximum(np.abs(x[both]), 1e-300)
        out[c] = {
            "rows": int(len(x)),
            "nan_mismatch": int((nan_x != nan_y).sum()),
            "cells_different": int((d > 0).sum()),
            "max_abs": float(d.max()) if len(d) else 0.0,
            "max_rel": float(rel.max()) if len(rel) else 0.0,
        }
    return out
