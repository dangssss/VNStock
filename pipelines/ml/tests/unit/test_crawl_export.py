"""CSV crawler DNSE → parquet ``dnse_crawl``: sàn từ danh mục, ngày theo giờ VN, đọc lại được bằng DnseCrawlSource."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from vnstock_ml.data.crawl_export import BAR_COLUMNS, export
from vnstock_ml.data.sources import DnseCrawlSource

HEADER = "symbol,resolution,time,time_local,open,high,low,close,volume\n"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8-sig")


def crawl_dir(tmp_path: Path) -> Path:
    root = tmp_path / "dnse"
    write(
        root / "instruments.csv",
        "symbol,marketId,securityGroupId,listedDate\n"
        "FPT,STO,ST,2006-12-13\nSHS,STX,ST,2009-07-20\nE1VFVN30,STO,EF,\n41I1H1000,DVX,FU,\n",
    )
    write(
        root / "ohlc/1D/FPT.csv",
        HEADER + "FPT,1D,1670896800,2022-12-27T07:00:00+07:00,80.1,81.0,79.5,80.5,1200\n"
        "FPT,1D,1670904000,2022-12-27T09:00:00+07:00,80.1,81.0,79.5,80.5,1500000.0\n",
    )
    write(root / "ohlc/1D/SHS.csv", HEADER + "SHS,1D,1765328400,2026-12-10T08:00:00+07:00,12.3,12.6,12.1,12.4,300\n")
    write(root / "ohlc/1D/E1V.csv", HEADER + "E1V,1D,1765328400,2026-12-10T08:00:00+07:00,30,31,29,30.5,10\n")
    write(root / "ohlc/1D/ZZZ.csv", HEADER)  # mã không có nến
    write(
        root / "ohlc_index/1D/VNINDEX.csv",
        HEADER + "VNINDEX,1D,1765328400,2026-12-10T08:00:00+07:00,1700.5,1710,1690,1705.25,900000000\n",
    )
    return root


def test_export_san_va_ngay(tmp_path):
    stats = export(crawl_dir(tmp_path), tmp_path / "interim")
    assert stats == {"stock_bars": 3, "stock_symbols": 2, "dropped_symbols": 1, "index_bars": 1, "index_symbols": 1}
    s = pd.read_parquet(tmp_path / "interim/dnse_bars_1d_stock.parquet")
    assert list(s.columns) == [*BAR_COLUMNS, "exchange"]
    assert dict(zip(s.symbol, s.exchange, strict=True)) == {"FPT": "HOSE", "SHS": "HNX"}
    # hai nến cùng ngày (đổi giờ đóng dấu) được giữ nguyên để notebook 01 khử trùng
    assert (s.symbol == "FPT").sum() == 2
    assert s.trade_date.tolist() == [date(2022, 12, 27)] * 2 + [date(2026, 12, 10)]
    assert s.volume.dtype == "int64" and s.volume.tolist() == [1200, 1_500_000, 300]
    i = pd.read_parquet(tmp_path / "interim/dnse_bars_1d_index.parquet")
    assert "exchange" not in i.columns and i.close.tolist() == [1705.25]


def test_parquet_doc_lai_bang_nguon_dnse_crawl(tmp_path):
    export(crawl_dir(tmp_path), tmp_path / "interim")
    bars = DnseCrawlSource(tmp_path / "interim/dnse_bars_1d_stock.parquet").read(start=date(2026, 1, 1))
    assert bars["symbol"].tolist() == ["SHS"]
    assert bars["close_vnd"].tolist() == [12_400]
    assert bars["bar_time"].tolist() == ["08:00"]
