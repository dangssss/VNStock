"""CSV của crawler DNSE → bản kéo parquet cho nguồn ``dnse_crawl`` (EDA notebook 01–06, train trên máy DS).

    python -m vnstock_ml.data.crawl_export [--crawl data/raw/dnse] [--out data/interim]
    make ml-crawl          # = crawler REST (poc/…/dnse_crawl) + lệnh này

Đầu vào là thư mục ``DATA_DIR`` của crawler ``dnse_crawl.rest`` (``poc/vnstock-data-stack-1.0.0``):

- ``instruments.csv``: danh mục mã (``marketId`` STO/STX/UPX → sàn hiện tại, ``securityGroupId`` ST = cổ phiếu);
- ``ohlc/1D/<mã>.csv``: nến ngày cổ phiếu (``ohlc --all --resolution 1D``);
- ``ohlc_index/1D/<chỉ số>.csv``: nến ngày chỉ số (``index-history``).

Đầu ra (schema :class:`vnstock_ml.data.sources.DnseCrawlSource` đọc, giá **nghìn đồng** như DNSE trả):

- ``dnse_bars_1d_stock.parquet``: ``symbol, trade_date, time_local, open, high, low, close, volume, exchange``;
  chỉ mã nhóm ST có sàn; giữ mọi nến, kể cả hai nến cùng ngày do đổi giờ đóng dấu (notebook 01 khử trùng);
- ``dnse_bars_1d_index.parquet``: cùng cột, không có ``exchange``.

``trade_date`` là ngày của ``time_local`` (giờ Việt Nam). Bản kéo không tái lập được từ API (giá đã điều chỉnh đổi sau
mỗi lần GDKHQ), nên sau khi xuất phải ``dvc add`` + ``make data-push`` (data/README.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

#: ``marketId`` của DNSE → tên sàn dùng trong panel (notebook 06 ``MARKET``).
MARKET = {"STO": "HOSE", "STX": "HNX", "UPX": "UPCoM"}
STOCK_GROUP = "ST"
BAR_COLUMNS = ["symbol", "trade_date", "time_local", "open", "high", "low", "close", "volume"]


def exchanges(instruments: pd.DataFrame) -> pd.Series:
    """Mã cổ phiếu (nhóm ST) → sàn hiện tại; mã không thuộc 3 sàn bị bỏ."""
    ins = instruments[instruments["securityGroupId"] == STOCK_GROUP].drop_duplicates("symbol")
    ex = ins.set_index("symbol")["marketId"].map(MARKET)
    return ex.dropna().rename("exchange")


def read_bars(folder: Path) -> pd.DataFrame:
    """Gộp ``<mã>.csv`` của crawler; ``trade_date`` = ngày theo giờ địa phương của nến."""
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"không có CSV nến trong {folder} — chạy crawler trước (make ml-crawl)")
    frames = [pd.read_csv(f, encoding="utf-8-sig", dtype={"symbol": str, "time_local": str}) for f in files]
    bars = pd.concat([f for f in frames if len(f)], ignore_index=True)
    bars["trade_date"] = pd.to_datetime(bars["time_local"].str.slice(0, 10)).dt.date
    for col in ("open", "high", "low", "close"):
        bars[col] = bars[col].astype("float64")
    bars["volume"] = bars["volume"].astype("float64").round().astype("int64")
    return bars[BAR_COLUMNS].sort_values(["symbol", "trade_date", "time_local"], ignore_index=True)


def export(crawl: Path, out: Path) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=True)
    ex = exchanges(pd.read_csv(crawl / "instruments.csv", encoding="utf-8-sig", dtype=str))
    stock = read_bars(crawl / "ohlc" / "1D")
    known = stock["symbol"].isin(ex.index)
    dropped = int(stock.loc[~known, "symbol"].nunique())
    stock = stock[known].merge(ex, left_on="symbol", right_index=True, how="left")
    stock.to_parquet(out / "dnse_bars_1d_stock.parquet", index=False)
    index = read_bars(crawl / "ohlc_index" / "1D")
    index.to_parquet(out / "dnse_bars_1d_index.parquet", index=False)
    return {
        "stock_bars": len(stock),
        "stock_symbols": int(stock["symbol"].nunique()),
        "dropped_symbols": dropped,
        "index_bars": len(index),
        "index_symbols": int(index["symbol"].nunique()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vnstock_ml.data.crawl_export", description=__doc__.splitlines()[0])
    ap.add_argument("--crawl", type=Path, default=Path("data/raw/dnse"), help="DATA_DIR của crawler")
    ap.add_argument("--out", type=Path, default=Path("data/interim"))
    args = ap.parse_args(argv)
    stats = export(args.crawl, args.out)
    print(
        f"{stats['stock_bars']:,} nến · {stats['stock_symbols']:,} mã (bỏ {stats['dropped_symbols']} mã không phải "
        f"cổ phiếu 3 sàn) · chỉ số: {stats['index_bars']:,} nến, {stats['index_symbols']} chỉ số → {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
