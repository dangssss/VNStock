"""T080 — kho feature ``gold.ml_features`` và tổng trượt theo thứ tự (log 2026-12-22-ml-features-spark-t080).

Bảng giả dựng từ chính bản pandas, đúng các cột job Spark ghi (contract 1.1.0), rồi đọc lại qua ``frame_from_table`` và
qua Delta thật (delta-rs): phải trùng từng bit với ``from_bars`` — nhãn, universe, 19 feature, dòng kéo sau nến cuối.
Phần Spark cần Java 17 nên không chạy ở đây; chạy trong image ``vnstock/spark``:
``python -m vnstock_ml.features.job self-check`` (nến giả) và ``... parity`` (C11 trên dữ liệu thật).
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from vnstock_common.settings import load_settings
from vnstock_ml.config import UniverseConfig, load_config
from vnstock_ml.data import CheckedBars, Snapshot
from vnstock_ml.data.quality import clean_bars
from vnstock_ml.features import FEATURES_V1, add_universe, build_features, build_grid, feature_set_version, job
from vnstock_ml.features.grid import positions, roll
from vnstock_ml.features.store import (
    TABLE_COLUMNS,
    FeatureTableError,
    _read_rows,
    compare,
    frame_from_table,
    from_bars,
    read_table,
)

FSV = feature_set_version()
DV = "sha256:" + "d" * 64


@pytest.fixture(scope="module")
def cfg(synth):
    c = load_config(load_settings("dev", environ={}))
    return replace(c, universe=UniverseConfig(**synth.UNIVERSE))


@pytest.fixture(scope="module")
def checked(synth) -> CheckedBars:
    raw = synth.make_raw(1)
    raw = raw[~((raw["symbol"] == "CCC") & (raw["trade_date"] > synth.SESS[-4]))]  # CCC nghỉ 3 phiên cuối
    res = clean_bars(raw, **synth.KW)
    assert res.report.passed
    b = res.bars
    snap = Snapshot.now(DV, "test", len(b), 5, f"{b['trade_date'].min():%Y-%m-%d}", f"{b['trade_date'].max():%Y-%m-%d}")
    return CheckedBars(b, res.calendar, res.report, snap)


def table_rows(checked: CheckedBars, cfg) -> pd.DataFrame:
    """Dòng bảng như ``features.spark.table_rows`` ghi, nhưng tính bằng pandas (lưới kéo tới phiên cuối)."""
    t = len(checked.calendar) - 1
    u = cfg.universe
    grid = add_universe(build_grid(checked.bars, checked.calendar, extend_to=t), u.min_value_vnd,
                        u.min_traded_ratio, u.min_history)  # fmt: skip
    f = build_features(grid, cfg.label_floor)
    last = checked.bars[checked.bars["sess"] >= 0].groupby("symbol")["sess"].max()
    out = f[["symbol", "trade_date", "in_universe", *FEATURES_V1]].copy()
    out["trade_date"] = out["trade_date"].dt.date  # contract: kiểu date, như Spark ghi
    out["feature_set_version"] = FSV
    out["is_traded"] = grid["is_traded"].to_numpy()
    out["label_excluded"] = (grid["bad_return"] | grid["is_jump"]).to_numpy()
    out["after_last_bar"] = f["sess"].to_numpy() > f["symbol"].map(last).to_numpy()
    out["source_data_version"] = DV
    out["computed_at"] = pd.Timestamp("2026-12-22 16:00", tz="Asia/Ho_Chi_Minh")
    return out


@pytest.fixture(scope="module")
def rows(checked, cfg):
    return table_rows(checked, cfg)


def same(got: pd.DataFrame, ref: pd.DataFrame) -> None:
    """Trùng từng bit. Riêng ``r_use``: bảng chỉ có ``r1`` (đã điền 0); GARCH luôn ``fillna(0)`` nên không đổi."""
    pd.testing.assert_frame_equal(got, ref.assign(r_use=ref["r_use"].fillna(0.0)), check_exact=True)


# ── tổng trượt theo thứ tự (Spark cộng lại khung từ cũ tới mới) ──────
def _explicit(x: np.ndarray, sym: np.ndarray, n: int, mp: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        total, cnt = 0.0, 0
        for k in range(n - 1, -1, -1):
            j = i - k
            if j >= 0 and sym[j] == sym[i] and not np.isnan(x[j]):
                total += x[j]
                cnt += 1
        if cnt >= mp:
            out[i] = total
    return out


def test_roll_cong_theo_thu_tu_cu_toi_moi_trung_tung_bit():
    rng = np.random.default_rng(0)
    sym = np.repeat(["A", "B", "C"], [40, 7, 25])
    x = rng.normal(0, 0.02, len(sym))
    x[rng.random(len(sym)) < 0.1] = np.nan
    df = pd.DataFrame({"symbol": sym, "x": x})
    for n, mp in ((5, 5), (20, 15)):
        want = _explicit(x, sym, n, mp)
        got = roll(df, "x", n, "sum", min_periods=mp).to_numpy()
        assert np.array_equal(got, want, equal_nan=True)
        cnt = _explicit(np.where(np.isnan(x), np.nan, 1.0), sym, n, mp)
        mean = roll(df, "x", n, "mean", min_periods=mp).to_numpy()
        assert np.array_equal(mean, want / cnt, equal_nan=True)


def test_do_lech_chuan_tu_hai_tong_dung_tuyet_doi_voi_gia_nguyen():
    """Giá nguyên đồng: c·Σx² − (Σx)² là số nguyên < 2^53, nên chỉ phép chia và phép căn làm tròn, mỗi phép 1 lần."""
    rng = np.random.default_rng(1)
    sym = np.repeat(["A", "B"], [30, 40])
    x = np.r_[np.full(30, 23_500.0), 1_000_000 + 100.0 * rng.integers(0, 60, 40)]  # A đứng giá; B giá lớn
    x[45] = np.nan  # nến hỏng: bỏ khỏi cửa sổ
    sd = roll(pd.DataFrame({"symbol": sym, "x": x}), "x", 20, "std", min_periods=15).to_numpy()
    assert np.isnan(sd[:14]).all() and (sd[14:30] == 0).all()  # rolling().std() cũ để lại ~1e-5 ở cửa sổ kiểu này
    for i in range(30 + 14, 70):
        w = [int(v) for v in x[max(30, i - 19) : i + 1] if not np.isnan(v)]
        c = len(w)
        if c < 15:
            assert np.isnan(sd[i])
            continue
        num, den = c * sum(v * v for v in w) - sum(w) ** 2, c * (c - 1)  # số nguyên Python: đúng tuyệt đối
        assert sd[i] == math.sqrt(num / den)  # int / int của Python làm tròn đúng một lần, như numpy
        assert sd[i] == pytest.approx(np.std(w, ddof=1), rel=1e-12)


def test_positions_doi_luoi_sap_theo_ma():
    assert positions(pd.Series(["A", "A", "B", "B", "B"])).tolist() == [0, 1, 0, 1, 2]
    with pytest.raises(ValueError, match="mỗi mã một khối liền"):
        positions(pd.Series(["A", "B", "A"]))


def test_ret_tong_bang_0_ra_dung_0(checked, cfg):
    f = from_bars(checked, cfg, extend=True).frame
    for c in ("ret5", "ret20"):
        tiny = (f[c].abs() > 0) & (f[c].abs() < 1e-12)
        assert not tiny.any(), f"{c}: còn {int(tiny.sum())} ô sai số làm tròn"
        assert (f[c] == 0).sum() > 0  # giá quay về mức cũ → tổng log-lợi suất đúng bằng 0


# ── đọc bảng ra đúng khung của bản pandas ───────────────────────────
def test_doc_bang_trung_tung_bit_voi_ban_pandas(checked, cfg, rows):
    ref = from_bars(checked, cfg, extend=True)
    got, cal = frame_from_table(rows.sample(frac=1, random_state=3).copy(), cfg, training=False)
    assert cal.sessions.equals(checked.calendar.sessions)
    same(got, ref.frame)
    assert got["after_last_bar"].sum() == 3 and set(got.loc[got["after_last_bar"], "symbol"]) == {"CCC"}


def test_train_bo_dong_keo_va_nhan_nhu_luoi_khong_keo(checked, cfg, rows):
    """Dòng kéo (r = 0) không được làm nhãn của các phiên cuối thật có giá trị: train dùng lưới không kéo."""
    ref = from_bars(checked, cfg, extend=False)
    got, _ = frame_from_table(rows.copy(), cfg, training=True)
    same(got, ref.frame)
    ext = from_bars(checked, cfg, extend=True).frame
    ccc = lambda f: f[f["symbol"] == "CCC"].set_index("trade_date")["y"]  # noqa: E731
    assert ccc(ext).notna().sum() > ccc(got).notna().sum()  # có kéo thì thêm nhãn giả ở cuối CCC


def test_doc_qua_delta_loc_partition_va_ngay(checked, cfg, rows, tmp_path):
    from deltalake import write_deltalake

    old = rows.assign(feature_set_version="v1-00000000", cc5=99.0)  # partition của bộ feature khác: không được đọc
    write_deltalake(str(tmp_path / "t"), pd.concat([rows, old]), partition_by=["feature_set_version"])
    c = replace(cfg, features=replace(cfg.features, path=tmp_path / "t"))
    full = read_table(c, {})
    assert full.table == "delta:gold.ml_features@v0" and full.snapshot.data_version == DV and full.fsv == FSV
    same(full.frame, from_bars(checked, cfg, extend=True).frame)

    start = checked.calendar.sessions[100].date()
    part = read_table(c, {}, start=start)
    assert part.calendar.first.date() == start and len(part.calendar) == len(checked.calendar) - 100
    keys = ["symbol", "trade_date"]
    a = full.frame[full.frame["trade_date"] >= pd.Timestamp(start)].set_index(keys)
    b = part.frame.set_index(keys)
    cols = [*FEATURES_V1, "y"]
    pd.testing.assert_frame_equal(b[cols], a.loc[b.index, cols], check_exact=True)

    last = checked.calendar.sessions[-1].date()
    read_table(c, {}, asof=last)  # đủ tươi
    with pytest.raises(FeatureTableError, match="trễ"):
        read_table(c, {}, asof=date(last.year + 1, 1, 15))


def test_doc_tung_lo_trung_to_pandas_khi_bang_nhieu_file(checked, cfg, rows, tmp_path):
    """Đọc từng lô (log T080 mục 2.10) phải ra đúng những dòng ``DeltaTable.to_pandas`` trả về, kể cả khi mỗi file có
    từ điển mã riêng; ``computed_at`` lấy lớn nhất trên mọi file."""
    from deltalake import DeltaTable, write_deltalake

    uri = str(tmp_path / "t")
    syms = sorted(rows["symbol"].unique())
    late = pd.Timestamp("2027-01-01T00:00:00Z")
    for i, s in enumerate(reversed(syms)):  # một file mỗi mã
        part = rows[rows["symbol"] == s]
        if i == 0:
            part = part.assign(computed_at=late)
        write_deltalake(uri, part, partition_by=["feature_set_version"], mode="append")
    dt = DeltaTable(uri)
    lo, hi = checked.calendar.sessions[40].date(), checked.calendar.sessions[120].date()
    got, versions, computed = _read_rows(dt, FSV, lo, hi)
    assert versions == [DV] and computed == late
    want = dt.to_pandas()
    want = want[want["trade_date"].between(lo, hi)]
    keys = ["symbol", "trade_date"]
    cols = [c for c in TABLE_COLUMNS if c not in ("source_data_version", "computed_at")]
    assert list(got.columns) == cols and got["symbol"].nunique() == len(set(want["symbol"]))
    a = got.assign(symbol=got["symbol"].astype(str)).sort_values(keys).reset_index(drop=True)
    b = want[cols].assign(symbol=want["symbol"].astype(str)).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=True, check_dtype=False)


def test_bang_tron_nhieu_ban_nen_thi_tu_choi(cfg, rows, tmp_path):
    from deltalake import write_deltalake

    half = rows["symbol"] == rows["symbol"].iloc[0]
    mixed = rows.assign(source_data_version=np.where(half, DV, "sha256:" + "f" * 64))
    write_deltalake(str(tmp_path / "t"), mixed, partition_by=["feature_set_version"])
    with pytest.raises(FeatureTableError, match="trộn nhiều bản nến"):
        read_table(replace(cfg, features=replace(cfg.features, path=tmp_path / "t")), {})


def test_frame_from_table_khong_sua_du_lieu_cua_nguoi_goi(cfg, rows):
    before = rows.copy(deep=True)
    frame_from_table(rows, cfg, training=False)
    pd.testing.assert_frame_equal(rows, before, check_exact=True)


def test_bang_chua_co_hoac_thieu_partition(cfg, rows, tmp_path):
    from deltalake import write_deltalake

    c = replace(cfg, features=replace(cfg.features, path=tmp_path / "none"))
    with pytest.raises(FeatureTableError, match="chưa có bảng"):
        read_table(c, {})
    write_deltalake(str(tmp_path / "other"), rows.assign(feature_set_version="v1-00000000"),
                    partition_by=["feature_set_version"])  # fmt: skip
    with pytest.raises(FeatureTableError, match="không có dòng"):
        read_table(replace(cfg, features=replace(cfg.features, path=tmp_path / "other")), {})


def test_compare_bat_nan_lech_cho_va_tap_dong_khac(checked, cfg):
    ref = from_bars(checked, cfg, extend=True).frame
    got = ref.copy()
    got.loc[got.index[50], "cc5"] = np.nan
    got.loc[got.index[60], "pk5"] += 1e-8
    res = compare(ref, got, ["cc5", "pk5", "cc20"])
    assert res["cc5"]["nan_mismatch"] == 1 and res["cc20"]["cells_different"] == 0
    assert job.verdict(res) == ["cc5", "pk5"]
    with pytest.raises(AssertionError, match="tập dòng khác nhau"):
        compare(ref, got.iloc[1:], ["cc5"])


def test_nen_gia_cua_self_check_qua_gate_va_du_ca_bien(cfg):
    """Dữ liệu của ``job self-check`` phải có đủ ca biên thì phép so Spark mới có ý nghĩa."""
    ck = job.synthetic_checked()
    c = replace(cfg, universe=UniverseConfig(min_value_vnd=1e9, min_traded_ratio=0.9, min_history=60))
    f = from_bars(ck, c, extend=True).frame
    s = f.set_index("symbol")
    assert (f["hit_up"] == 1).any() and (f["hit_dn"] == 1).any()
    assert sorted(f["ex_code"].dropna().unique()) == [0, 1, 2] and s.loc["DDD", "hit_up"].isna().all()
    assert f["after_last_bar"].sum() == 4 and s.loc["FFF", "abs_pctb"].isna().sum() >= 10
    assert (ck.bars["bad_return"] | ck.bars["is_jump"]).any() and f["in_universe"].any()


def test_cau_hinh_nguon_feature(synth):
    s = load_settings("dev", environ={})
    c = load_config(s)
    assert c.features.source == "table" and c.features.path.as_posix().endswith("data/processed/ml_features")
    bad = {**s, "ml": {**s["ml"], "features": {**s["ml"]["features"], "source": "spark"}}}
    with pytest.raises(ValueError, match="ml.features.source"):
        load_config(bad)
