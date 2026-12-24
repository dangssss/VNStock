"""Adapter đọc nến ngày từ các nguồn về schema chuẩn (task T031; ADR-0013 mục 2).

Ba nguồn, một đầu ra (:mod:`vnstock_ml.data.schema`):

========================  ======================================================  ==========================
Nguồn                     Dùng khi                                                ``data_version``
========================  ======================================================  ==========================
:class:`DeltaSource`      chạy trong stack (Airflow): ``gold.bars_1d`` trên lake  ``delta:gold.bars_1d@v<n>``
:class:`ParquetSource`    file export của gold (``/lake/exports/gold/bars_1d``)   ``sha256:…``
:class:`DnseCrawlSource`  máy DS: bản kéo một lượt từ DNSE                        ``sha256:…``
========================  ======================================================  ==========================

Vì sao cần :class:`DnseCrawlSource`: lúc làm EDA và train, lake còn nối giá chưa điều chỉnh với 14 ngày đã điều chỉnh
sau GDKHQ (ADR-0013 Bối cảnh; sửa ở ``rest_ingest``, log 2026-12-24-ingestion-price-scale), nên mọi số của báo cáo lấy
từ bản kéo một lượt. Bản kéo giữ **giá theo nghìn đồng** của DNSE (trung vị giá đóng cửa 8,11 = 8.110 đồng), adapter
nhân 1.000 rồi làm tròn về đồng như gold. 8,6 % giá trong bản kéo không tròn đồng sau khi nhân (giá đã điều chỉnh có
phần lẻ, lẻ nhiều nhất 0,5 đồng); làm tròn lệch tối đa 0,5 đồng, tức 0,09 % ở giá thấp nhất 1 % (540 đồng) — nhỏ hơn
nhiều so với bước giá 100 đồng.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Protocol

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from vnstock_ml.data.schema import conform
from vnstock_ml.data.snapshot import delta_version, sha256_version

#: DNSE trả giá theo nghìn đồng.
DNSE_PRICE_UNIT_VND = 1000
GOLD_BARS_TABLE = "gold.bars_1d"


class BarSource(Protocol):
    name: str

    def read(self, start: date | None = None, end: date | None = None) -> pd.DataFrame:
        """Nến trong ``[start, end]`` (cả hai đầu, ``None`` = không giới hạn), theo schema chuẩn."""
        ...

    def data_version(self) -> str: ...


def _date_filter(start: date | None, end: date | None) -> ds.Expression | None:
    expr = None
    if start is not None:
        expr = pc.field("trade_date") >= pd.Timestamp(start).date()
    if end is not None:
        e = pc.field("trade_date") <= pd.Timestamp(end).date()
        expr = e if expr is None else expr & e
    return expr


class ParquetSource:
    """File Parquet đã theo schema gold (cột ``*_vnd``, ``volume_shares``)."""

    name = "parquet"

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def read(self, start: date | None = None, end: date | None = None) -> pd.DataFrame:
        table = ds.dataset(self.path, format="parquet").to_table(filter=_date_filter(start, end))
        return conform(table.to_pandas())

    def data_version(self) -> str:
        return sha256_version(self.path)


class DnseCrawlSource:
    """Bản kéo DNSE trên máy DS: ``open/high/low/close`` theo nghìn đồng, ``time_local`` có giờ nến."""

    name = "dnse_crawl"
    _COLUMNS = ["symbol", "trade_date", "exchange", "open", "high", "low", "close", "volume", "time_local"]

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def read(self, start: date | None = None, end: date | None = None) -> pd.DataFrame:
        table = ds.dataset(self.path, format="parquet").to_table(columns=self._COLUMNS, filter=_date_filter(start, end))
        return to_vnd(table.to_pandas())

    def data_version(self) -> str:
        return sha256_version(self.path)


def to_vnd(raw: pd.DataFrame) -> pd.DataFrame:
    """Bản kéo DNSE (nghìn đồng) → schema chuẩn (đồng). Tách riêng để test đổi đơn vị không cần file."""
    out = pd.DataFrame(
        {
            "symbol": raw["symbol"],
            "trade_date": raw["trade_date"],
            "exchange": raw["exchange"],
            "volume_shares": raw["volume"],
            "bar_time": raw["time_local"].astype("string").str.slice(11, 16),
        }
    )
    for col in ("open", "high", "low", "close"):
        out[f"{col}_vnd"] = (raw[col] * DNSE_PRICE_UNIT_VND).round()
    out["value_vnd"] = out["close_vnd"] * out["volume_shares"]
    return conform(out)


class DeltaSource:
    """``gold.bars_1d`` trên lake (delta-rs); ``version`` cố định để đọc lại đúng một bản (time travel)."""

    name = "delta"

    def __init__(self, uri: str, storage_options: dict[str, str] | None = None, version: int | None = None) -> None:
        from deltalake import DeltaTable  # chỉ cần khi chạy trong stack

        self._table = DeltaTable(uri, storage_options=storage_options, version=version)

    @property
    def version(self) -> int:
        return int(self._table.version())

    def read(self, start: date | None = None, end: date | None = None) -> pd.DataFrame:
        table = self._table.to_pyarrow_dataset().to_table(filter=_date_filter(start, end))
        return conform(table.to_pandas())

    def data_version(self) -> str:
        return delta_version(GOLD_BARS_TABLE, self.version)


def source_from_config(cfg) -> BarSource:
    """Chọn adapter theo ``ml.data.source``. Nguồn ``delta`` lấy đường dẫn lake từ contract ``gold.bars_1d``."""
    kind = cfg.data.source
    if kind == "parquet":
        return ParquetSource(cfg.data.path)
    if kind == "dnse_crawl":
        return DnseCrawlSource(cfg.data.path)
    from vnstock_common.contracts import load_registry
    from vnstock_common.settings import load_settings

    settings = load_settings()
    dataset = load_registry().dataset(GOLD_BARS_TABLE)
    uri = settings["lake"]["uri"].rstrip("/") + "/" + dataset.spec["storage"]["location"].lstrip("/")
    return DeltaSource(uri, settings["lake"].get("storage_options") or None)
