"""T032 (C06 — luật DQ) và T034 (C14 — dữ liệu cũ phải fail): DQ gate của khối ML."""

from __future__ import annotations

import dataclasses
from datetime import date

import numpy as np
import pandas as pd
import pytest

from vnstock_common.settings import load_settings
from vnstock_ml.config import load_config
from vnstock_ml.data import DQGateError, load_checked_bars, load_exchange_history
from vnstock_ml.data.calendar import StaleDataError, TradingCalendar, check_freshness
from vnstock_ml.data.price_limits import band_limits
from vnstock_ml.data.quality import clean_bars
from vnstock_ml.data.snapshot import load_last_good
from vnstock_ml.data.sources import ParquetSource

SESS = pd.bdate_range("2026-01-05", periods=30)  # thứ Hai–Sáu, đủ dài cho trung vị 21 phiên
SYMS = ("AAA", "BBB", "CCC", "DDD", "EEE")
KW = {"price_tol": 0.005, "tick_vnd": 100, "min_coverage": 0.5}


def make_bars(sessions=SESS, symbols=SYMS, price=10_000, exchange="HOSE") -> pd.DataFrame:
    rows = [
        {
            "symbol": s,
            "trade_date": d,
            "exchange": exchange,
            "open_vnd": price,
            "high_vnd": price,
            "low_vnd": price,
            "close_vnd": price,
            "volume_shares": 1_000,
            "bar_time": "09:00",
        }
        for s in symbols
        for d in sessions
    ]
    return pd.DataFrame(rows)


def set_close(
    df: pd.DataFrame, sym: str, i: int, close: int, high: int | None = None, low: int | None = None, d=SESS
) -> None:
    m = (df.symbol == sym) & (df.trade_date == d[i])
    df.loc[m, ["open_vnd", "close_vnd"]] = close
    df.loc[m, "high_vnd"] = high if high is not None else close
    df.loc[m, "low_vnd"] = low if low is not None else close


def row(res, sym: str, i: int, d=SESS) -> pd.Series:
    b = res.bars
    return b[(b.symbol == sym) & (b.trade_date == d[i])].iloc[0]


def check(res, name: str):
    return next(c for c in res.report.checks if c.name == name)


# ── C06: luật làm sạch ────────────────────────────────────────────────────────────────────────────────────────────


def test_C06_trung_giu_khoi_luong_lon_nhat_hoa_lay_0900():
    df = make_bars()
    extra = df[(df.trade_date == SESS[3]) & df.symbol.isin(["AAA", "BBB"])].copy()
    extra["bar_time"] = "07:00"
    extra.loc[extra.symbol == "AAA", "volume_shares"] = 5_000  # AAA: nến 07:00 khớp nhiều hơn → giữ 07:00
    extra.loc[extra.symbol == "AAA", "close_vnd"] = 10_100
    extra.loc[extra.symbol == "BBB", "close_vnd"] = 9_900  # BBB: hoà khối lượng → giữ 09:00
    res = clean_bars(pd.concat([df, extra]), **KW)
    assert res.report.counts["duplicates_merged"] == 2
    assert row(res, "AAA", 3).close_vnd == 10_100
    assert row(res, "BBB", 3).close_vnd == 10_000
    assert check(res, "pk_unique").passed


def test_C06_gia_khong_duong_bi_loai():
    df = make_bars()
    df.loc[(df.symbol == "CCC") & (df.trade_date == SESS[7]), "close_vnd"] = 0
    res = clean_bars(df, **KW)
    assert res.report.counts["nonpositive_price"] == 1
    assert not ((res.bars.symbol == "CCC") & (res.bars.trade_date == SESS[7])).any()


def test_C06_close_ngoai_high_low_duoc_sua_va_gan_co():
    df = make_bars()
    df.loc[(df.symbol == "DDD") & (df.trade_date == SESS[8]), "close_vnd"] = 10_300
    res = clean_bars(df, **KW)
    r = row(res, "DDD", 8)
    assert r.is_repaired and r.high_vnd == 10_300 and r.low_vnd == 10_000
    assert res.report.counts["repaired"] == 1


def test_C06_volume_0_khong_sinh_loi_suat_gia():
    df = make_bars()
    df.loc[(df.symbol == "AAA") & (df.trade_date == SESS[5]), "volume_shares"] = 0
    set_close(df, "AAA", 6, 10_500)
    res = clean_bars(df, **KW)
    r5, r6 = row(res, "AAA", 5), row(res, "AAA", 6)
    assert not r5.is_traded and np.isnan(r5.r)
    assert r6.gap == 2 and r6.r == pytest.approx(np.log(10_500 / 10_000))  # so với phiên khớp gần nhất


def test_C06_don_vi_nghin_dong_bi_chan():
    res = clean_bars(make_bars(price=10), **KW)  # giá 10 = 10 nghìn đồng chưa nhân 1.000
    assert not check(res, "price_unit_vnd").passed
    assert "price_unit_vnd" in str(DQGateError(res.report))  # câu lỗi nêu tên kiểm tra không đạt


def test_du_lieu_sach_qua_gate():
    res = clean_bars(make_bars(), **KW)
    assert res.report.passed
    assert len(res.calendar) == len(SESS)
    assert res.report.counts["breaches"] == 0


# ── C06: vượt biên độ ─────────────────────────────────────────────────────────────────────────────────────────────


def test_bien_do_theo_ngay():
    lim = band_limits(pd.Series(pd.to_datetime(["2012-06-04", "2013-06-03", "2015-06-30", "2015-07-01"])))
    assert lim["HOSE"].tolist() == [0.05, 0.07, 0.07, 0.07]
    assert lim["HNX"].tolist() == [0.07, 0.10, 0.10, 0.10]
    assert lim["UPCoM"].tolist() == [0.10, 0.10, 0.10, 0.15]


def test_hose_trong_va_ngoai_bien_do():
    df = make_bars()
    set_close(df, "AAA", 10, 10_690)  # +6,9 %: hợp lệ
    set_close(df, "BBB", 10, 10_760)  # +7,6 %: vượt 7 % + dung sai 0,5 điểm
    res = clean_bars(df, **KW)
    assert not row(res, "AAA", 10).breach
    b = row(res, "BBB", 10)
    assert b.breach and b.is_jump and not b.bad_return


def test_nhich_mot_buoc_gia_luon_hop_le():
    df = make_bars(price=1_000)
    set_close(df, "AAA", 10, 1_100)  # +10 % nhưng chỉ một bước 100 đồng
    res = clean_bars(df, **KW)
    assert not row(res, "AAA", 10).breach


def test_nen_sai_quay_ve_la_bad_bar():
    df = make_bars()
    set_close(df, "AAA", 10, 15_000)  # nến sai
    set_close(df, "AAA", 11, 10_000)  # phiên sau quay về
    res = clean_bars(df, **KW)
    r10, r11 = row(res, "AAA", 10), row(res, "AAA", 11)
    assert r10.is_bad_bar and r10.bad_return and not r10.is_jump
    assert r11.bad_return and not r11.is_bad_bar
    assert res.report.counts["spike"] == 2


def test_san_tai_ngay_do_thay_san_hien_tai():
    df = make_bars()
    set_close(df, "AAA", 10, 10_900)  # +9 %: vượt biên độ HOSE nhưng hợp lệ ở HNX
    hist = pd.DataFrame(
        {
            "symbol": ["AAA", "AAA"],
            "exchange": ["HNX", "HOSE"],
            "valid_from": [SESS[0], SESS[20]],
            "valid_to": [SESS[19], SESS[-1]],
        }
    )
    assert row(clean_bars(df, **KW), "AAA", 10).breach  # sàn hiện tại (HOSE): vượt
    res = clean_bars(df, exchange_history=hist, **KW)
    r = row(res, "AAA", 10)
    assert r.ex_at == "HNX" and not r.breach
    assert res.report.counts["no_exchange_history"] == (len(SYMS) - 1) * len(SESS)  # 4 mã còn lại không có trong bảng


def test_upcom_so_voi_high_low_phien_truoc_va_nhan_nhieu_san():
    df = make_bars(exchange="UPCoM")
    set_close(df, "AAA", 9, 10_000, high=11_000, low=9_000)
    set_close(df, "AAA", 10, 12_600)  # +26 % so với đóng cửa, nhưng ≤ 1,15 × high hôm trước = 12.650
    set_close(df, "BBB", 9, 10_000, high=11_000, low=9_000)
    set_close(df, "BBB", 10, 12_800)  # vượt
    res = clean_bars(df, **KW)
    assert not row(res, "AAA", 10).breach
    assert row(res, "BBB", 10).breach
    hist = pd.DataFrame({"symbol": ["BBB"], "exchange": ["HNX|UPCoM"], "valid_from": [SESS[0]], "valid_to": [SESS[-1]]})
    set_close(df, "BBB", 10, 11_200)  # +12 %: vượt HNX nhưng hợp lệ ở UPCoM → nhãn nhiều sàn lấy biên rộng nhất
    assert not row(clean_bars(df, exchange_history=hist, **KW), "BBB", 10).breach


def test_nhan_upcom_cua_lake_nhu_nhan_cua_ban_keo():
    """Gold ghi ``UPCOM``, lịch sử sàn ghi ``UPCoM``. Sau ngày cuối của bảng lịch sử, sàn lấy từ nến: hai cách viết phải
    ra cùng cờ, nếu không mọi phiên tăng giảm của mã UPCoM thành vượt biên độ."""
    history = pd.DataFrame({"symbol": ["AAA"], "exchange": ["UPCoM"], "valid_from": [SESS[0]], "valid_to": [SESS[9]]})
    flags = []
    for label in ("UPCoM", "UPCOM"):
        df = make_bars(exchange=label)
        for i in range(12, len(SESS)):
            set_close(df, "AAA", i, 11_200)  # +12 % rồi giữ giá: trong biên độ UPCoM 15 %
        res = clean_bars(df, exchange_history=history, **KW)
        assert set(res.bars["exchange"]) == {"UPCoM"} and not row(res, "AAA", 12).breach
        flags.append(res.bars[["breach", "bad_return", "is_jump", "ex_at"]])
    pd.testing.assert_frame_equal(*flags)


def test_ca_san_hnx_chuyen_sang_hose():
    """23/12/2026 là phiên cuối trên HNX, 28/12 là phiên đầu trên HOSE. Nhãn hiện tại đổi cho cả lịch sử, còn bảng ngành
    chỉ làm lại thứ hai hằng tuần nên nhãn cũ sống thêm vài phiên: hai chiều đều phải ra đúng sàn của ngày đó."""
    history = load_exchange_history(load_config(load_settings("dev", environ={})))
    sess = pd.DatetimeIndex([*pd.bdate_range("2026-11-16", "2026-12-23"), *pd.bdate_range("2026-12-28", "2026-12-31")])
    for label in ("HOSE", "HNX"):
        df = make_bars(sess, ("PVS", "FPT"), exchange=label)
        df.loc[df.symbol == "FPT", "exchange"] = "HOSE"
        for i in range(26, len(sess)):
            set_close(df, "PVS", i, 10_900, d=sess)  # +9 % ngày 22/12: hợp lệ ở HNX
        for i in range(30, len(sess)):
            set_close(df, "PVS", i, 11_900, d=sess)  # +9 % ngày 30/12: vượt biên độ HOSE
        res = clean_bars(df, exchange_history=history, **KW)
        ex = res.bars.pivot(index="trade_date", columns="symbol", values="ex_at")
        assert set(ex.loc[:"2026-12-23", "PVS"]) == {"HNX"} and set(ex.loc["2026-12-28":, "PVS"]) == {"HOSE"}
        assert set(ex["FPT"]) == {"HOSE"}
        assert not row(res, "PVS", 26, sess).breach and row(res, "PVS", 30, sess).breach


def test_het_bang_san_chi_bao_ma_da_doi_san():
    """Bảng sàn dừng ở một ngày, nến thì thêm mỗi phiên: chỉ báo "phải đoán" ở mã có sàn hiện tại khác đoạn cuối."""
    df = make_bars()
    end = {"valid_from": [SESS[0]] * 2, "valid_to": [SESS[9]] * 2}
    history = pd.DataFrame({"symbol": ["AAA", "BBB"], "exchange": ["HOSE", "HNX"], **end})
    res = clean_bars(df[df.symbol.isin(["AAA", "BBB"])], exchange_history=history, **KW)
    assert res.report.counts["no_exchange_history"] == len(SESS) - 10  # BBB sau phiên thứ 10
    assert set(res.bars.loc[res.bars.symbol == "BBB", "ex_at"].iloc[10:]) == {"HOSE"}


def test_bang_san_di_cung_repo():
    """Staging, prod không có thư mục ``data`` của máy DS: bảng sàn phải nằm trong image, qua ``configs/``."""
    h = load_exchange_history(load_config(load_settings("prod", environ={})))
    h = h.sort_values(["symbol", "valid_from"])
    assert h.notna().all(axis=None) and (h["valid_from"] <= h["valid_to"]).all()
    assert not (h["valid_from"] <= h.groupby("symbol")["valid_to"].shift(1)).any()  # các đoạn không chồng nhau
    assert {s for x in h["exchange"] for s in x.split("|")} == {"HOSE", "HNX", "UPCoM"}
    moved = h[h["valid_from"] == "2026-12-28"]
    assert len(moved) == 299 and set(moved["exchange"]) == {"HOSE"}
    assert h.loc[h["exchange"] == "HNX", "valid_to"].max() == pd.Timestamp("2026-12-25")


def test_ma_moi_chua_co_san_khong_lam_hong_gate():
    """Mã vừa lên sàn, bảng ngành chưa có nên ``exchange`` trống: chưa biết biên độ nào thì đạt một sàn là đủ."""
    df = make_bars()
    df.loc[df.symbol == "AAA", "exchange"] = None
    for i in range(12, len(SESS)):
        set_close(df, "AAA", i, 11_200)  # +12 %: trong biên độ UPCoM
    for i in range(20, len(SESS)):
        set_close(df, "AAA", i, 14_000)  # +25 %: ngoài mọi biên độ
    res = clean_bars(df, **KW)
    assert not row(res, "AAA", 12).breach and row(res, "AAA", 20).is_jump
    assert set(res.bars.loc[res.bars.symbol == "AAA", "ex_at"]) == {"HOSE|HNX|UPCoM"}


def test_hose_truoc_2013_bien_do_5_phan_tram():
    d = pd.bdate_range("2012-06-04", periods=30)
    df = make_bars(sessions=d)
    set_close(df, "AAA", 10, 10_600, d=d)  # +6 %: hợp lệ hôm nay (7 %), vượt năm 2012 (5 %)
    assert row(clean_bars(df, **KW), "AAA", 10, d=d).breach


# ── C14 / T034: độ tươi ───────────────────────────────────────────────────────────────────────────────────────────


def test_C14_tre_3_phien_phai_fail():
    cal = TradingCalendar(SESS, "test")
    with pytest.raises(StaleDataError, match="trễ 3 phiên"):
        check_freshness(SESS[-4].date(), cal, SESS[-1].date())


def test_dung_phien_cuoi_thi_qua_va_cuoi_tuan_lay_thu_sau():
    cal = TradingCalendar(SESS, "test")
    assert check_freshness(SESS[-1].date(), cal, SESS[-1].date()) == 0
    friday = SESS[-1]
    assert friday.weekday() == 4
    assert check_freshness(friday.date(), cal, (friday + pd.Timedelta(days=2)).date()) == 0  # asof chủ nhật


def test_ngay_nghi_trong_lich_khong_tinh_la_tre():
    tet = SESS[[i for i in range(len(SESS)) if i not in (20, 21, 22)]]  # 3 ngày thường nghỉ Tết
    cal = TradingCalendar(tet, "test")
    assert cal.sessions_between(SESS[19].date(), SESS[23].date()) == 1
    assert check_freshness(SESS[19].date(), cal, SESS[22].date()) == 0


def test_gate_bao_fail_khi_du_lieu_cu():
    res = clean_bars(make_bars(), asof=(SESS[-1] + pd.Timedelta(days=3)).date(), **KW)  # thứ Hai tuần sau
    c = check(res, "freshness")
    assert not c.passed and c.value == 1
    assert [x.name for x in res.report.failed()] == ["freshness"]


def test_phien_cuoi_thieu_ca_thi_truong():
    df = make_bars()
    df = df[~((df.trade_date == SESS[-1]) & (df.symbol != "AAA"))]  # phiên cuối chỉ 1/5 mã
    res = clean_bars(df, calendar=TradingCalendar(SESS, "dnse_working_dates"), **KW)
    assert not check(res, "last_session_coverage").passed
    # lịch suy từ dữ liệu thì phiên thiếu bị loại khỏi lịch, và kiểm độ tươi bắt được
    res2 = clean_bars(df, asof=SESS[-1].date(), **KW)
    assert SESS[-1] not in res2.calendar.sessions
    assert not res2.report.passed


def test_phien_cuoi_thieu_han_mot_san():
    """24/12/2026: cả sàn HNX nghỉ, tổng số mã còn 76 % nên luật chung vẫn qua. Phải thấy cảnh báo, không chặn."""
    df = make_bars()
    df.loc[df.symbol == "EEE", "exchange"] = "HNX"
    assert check(clean_bars(df, **KW), "last_session_exchanges").passed
    res = clean_bars(df[~((df.trade_date == SESS[-1]) & (df.symbol == "EEE"))], **KW)
    c = check(res, "last_session_exchanges")
    assert not c.passed and "HNX" in c.detail and "HOSE" not in c.detail
    assert check(res, "last_session_coverage").passed and res.report.passed


# ── điểm vào load_checked_bars ────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def cfg(tmp_path):
    base = load_config(load_settings("dev", environ={}))
    return dataclasses.replace(
        base,
        data=dataclasses.replace(
            base.data, last_good=tmp_path / "last_good.json", exchange_history=tmp_path / "khong_co.csv"
        ),
    )


def test_qua_gate_thi_ghi_last_good(tmp_path, cfg):
    p = tmp_path / "bars.parquet"
    make_bars().to_parquet(p, index=False)
    out = load_checked_bars(cfg, source=ParquetSource(p), asof=SESS[-1].date())
    assert out.snapshot.data_version.startswith("sha256:")
    assert load_last_good(cfg.data.last_good) == out.snapshot
    assert out.snapshot.last_date == f"{SESS[-1]:%Y-%m-%d}"


def test_canh_bao_cua_gate_hien_trong_log(tmp_path, cfg, caplog):
    p = tmp_path / "bars.parquet"
    df = make_bars()
    df.loc[df.symbol == "EEE", "exchange"] = "HNX"
    df[~((df.trade_date == SESS[-1]) & (df.symbol == "EEE"))].to_parquet(p, index=False)
    load_checked_bars(cfg, source=ParquetSource(p))
    assert any("last_session_exchanges" in r.getMessage() and r.levelname == "WARNING" for r in caplog.records)


def test_khong_qua_gate_thi_raise_va_giu_last_good(tmp_path, cfg):
    good, bad = tmp_path / "good.parquet", tmp_path / "bad.parquet"
    make_bars().to_parquet(good, index=False)
    make_bars(price=10).to_parquet(bad, index=False)
    first = load_checked_bars(cfg, source=ParquetSource(good))
    with pytest.raises(DQGateError):
        load_checked_bars(cfg, source=ParquetSource(bad))
    assert load_last_good(cfg.data.last_good) == first.snapshot
    assert date.fromisoformat(first.snapshot.last_date) == SESS[-1].date()
