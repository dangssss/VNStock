"""T031 (C07 — đổi đơn vị) và T033 (data_version): adapter nguồn và snapshot."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from vnstock_ml.data.schema import SchemaError, conform
from vnstock_ml.data.snapshot import Snapshot, delta_version, load_last_good, save_last_good, sha256_version
from vnstock_ml.data.sources import DnseCrawlSource, ParquetSource, to_vnd
from vnstock_ml.tracking import validate_tags


def crawl_frame() -> pd.DataFrame:
    """Hai nến theo đúng định dạng bản kéo DNSE: giá nghìn đồng, có giờ nến."""
    return pd.DataFrame(
        {
            "symbol": ["FPT", "FPT"],
            "trade_date": pd.to_datetime(["2026-12-09", "2026-12-10"]).date,
            "exchange": ["HOSE", "HOSE"],
            "open": [12.5, 12.72],
            "high": [12.9, 12.8],
            "low": [12.4, 12.7183],  # giá đã điều chỉnh có phần lẻ đồng
            "close": [12.72, 12.75],
            "volume": [1_000.0, 2_500.0],
            "time_local": ["2026-12-09T07:00:00+07:00", "2026-12-10T09:00:00+07:00"],
        }
    )


# ── C07: đổi đơn vị ───────────────────────────────────────────────────────────────────────────────────────────────


def test_C07_nghin_dong_thanh_dong():
    b = to_vnd(crawl_frame())
    assert b["close_vnd"].tolist() == [12_720, 12_750]
    assert b["open_vnd"].tolist() == [12_500, 12_720]
    assert b["low_vnd"].tolist() == [12_400, 12_718]  # 12,7183 nghìn → làm tròn về đồng
    assert b["close_vnd"].dtype == "int64"


def test_C07_gia_tri_giao_dich_dung_thang():
    b = to_vnd(crawl_frame())
    # 12.720 đồng × 1.000 cp = 12,72 triệu đồng (không phải 12.720 "nghìn đồng × cp")
    assert b["value_vnd"].tolist() == [12_720_000, 31_875_000]


def test_C07_gio_nen():
    assert to_vnd(crawl_frame())["bar_time"].tolist() == ["07:00", "09:00"]


def test_schema_thieu_cot_bat_buoc():
    with pytest.raises(SchemaError, match="close_vnd"):
        conform(
            pd.DataFrame(
                {
                    "symbol": ["A"],
                    "trade_date": ["2026-01-02"],
                    "open_vnd": [1],
                    "high_vnd": [1],
                    "low_vnd": [1],
                    "volume_shares": [1],
                }
            )
        )


def test_ten_san_cua_lake_ve_nhan_chuan():
    gold = to_vnd(crawl_frame()).drop(columns="bar_time")
    assert conform(gold.assign(exchange=["UPCOM", None]))["exchange"].tolist() == ["UPCoM", pd.NA]
    with pytest.raises(SchemaError, match="STO"):  # nguồn đổi cách ghi: dừng, không chấm sai biên độ trong im lặng
        conform(gold.assign(exchange="STO"))


def test_doc_file_va_loc_ngay(tmp_path):
    p = tmp_path / "crawl.parquet"
    crawl_frame().to_parquet(p, index=False)
    src = DnseCrawlSource(p)
    assert len(src.read()) == 2
    one = src.read(start=date(2026, 12, 10))
    assert one["trade_date"].tolist() == [pd.Timestamp("2026-12-10")]
    gold = tmp_path / "gold.parquet"
    src.read().to_parquet(gold, index=False)
    assert ParquetSource(gold).read(end=date(2026, 12, 9))["close_vnd"].tolist() == [12_720]


# ── T033: data_version ────────────────────────────────────────────────────────────────────────────────────────────


def test_cung_file_cung_hash_doi_byte_doi_hash(tmp_path):
    p = tmp_path / "a.parquet"
    crawl_frame().to_parquet(p, index=False)
    v1 = sha256_version(p)
    assert v1 == sha256_version(p)
    renamed = p.rename(tmp_path / "b.parquet")
    assert sha256_version(renamed) == v1  # hash theo nội dung, không theo tên
    df = crawl_frame()
    df.loc[1, "close"] = 12.76
    df.to_parquet(renamed, index=False)
    assert sha256_version(renamed) != v1


def test_data_version_hop_le_voi_tag_mlflow(tmp_path):
    p = tmp_path / "a.parquet"
    crawl_frame().to_parquet(p, index=False)
    for v in (sha256_version(p), delta_version("gold.bars_1d", 42)):
        validate_tags({"data_version": v, "feature_set_version": "v1", "git_commit": "a" * 40, "fold": "all"}, folds=6)
    assert delta_version("gold.bars_1d", 42) == "delta:gold.bars_1d@v42"


def test_last_good_ghi_doc(tmp_path):
    path = tmp_path / "sub" / "last_good.json"
    assert load_last_good(path) is None
    days = pd.to_datetime(["2026-12-01", "2026-12-10", "2026-12-01"])
    bars = pd.DataFrame({"symbol": ["AAA", "AAA", "BBB"], "trade_date": days})
    snap = Snapshot.of(bars, "sha256:" + "0" * 64, "dnse_crawl")
    assert (snap.rows, snap.symbols, snap.first_date, snap.last_date) == (3, 2, "2026-12-01", "2026-12-10")
    save_last_good(path, snap)
    assert load_last_good(path) == snap
    assert not path.with_suffix(".json.tmp").exists()
