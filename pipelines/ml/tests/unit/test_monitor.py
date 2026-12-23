"""T082 — monitor ``vnstock_ml.monitor`` (log 2026-12-21-ml-monitor-t082).

Tiêu chí xong của T082 trong kế hoạch: C16 — PSI đúng (số tính tay, nhiễu khi cùng phân phối, giá trị ngoài khoảng tham
chiếu, ô NaN, biến rời rạc). Phần còn lại: hiệu năng trên nhãn trễ, luật cảnh báo kết hợp, chất lượng feature, và cả lần
chạy trên nến giả của ``conftest.synth`` với prediction log do chính ``predict.run`` sinh ra từng phiên.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from vnstock_common.contracts import load_registry
from vnstock_common.settings import load_settings
from vnstock_ml import monitor as mo
from vnstock_ml import predict as pr
from vnstock_ml.config import UniverseConfig, load_config
from vnstock_ml.data import CheckedBars, TradingCalendar
from vnstock_ml.data.quality import clean_bars
from vnstock_ml.features import FEATURES_V1, feature_set_version, rules
from vnstock_ml.labels import ANNUAL
from vnstock_ml.modeling.baselines import HarSpec
from vnstock_ml.modeling.har_model import HarModel
from vnstock_ml.monitoring import inputs, layers, live_eval
from vnstock_ml.monitoring.psi import EPS, psi
from vnstock_ml.monitoring.reference import lookback_start
from vnstock_ml.monitoring.report import ALERT, OK, UNKNOWN, WATCH, Metric, grade, to_records
from vnstock_ml.serving import scoring as sc

NAME = "vnstock-volatility"
FSV = feature_set_version()
NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
FLOOR = 0.001
N_DAYS = 26  # phiên được chấm trong prediction log giả: 21 phiên có nhãn ≥ cửa sổ 20


# --- C16: PSI ---------------------------------------------------------------------------------------------------------


def test_c16_psi_khop_so_tinh_tay():
    """12 giá trị, 4 ô phân vị (mép 3,75 / 6,5 / 9,25) → mỗi ô 1/4; hiện tại 5/8 ở ô đầu, 1/8 ở mỗi ô còn lại."""
    r = psi(np.arange(1, 13.0), [1, 1, 1, 1, 1, 5, 8, 20], bins=4)
    want = (0.625 - 0.25) * math.log(0.625 / 0.25) + 3 * (0.125 - 0.25) * math.log(0.125 / 0.25)
    assert r.value == pytest.approx(want, rel=1e-12)
    assert [b["ref"] for b in r.bins] == [0.25] * 4
    assert [b["cur"] for b in r.bins] == [0.625, 0.125, 0.125, 0.125]
    assert r.kind == "continuous" and (r.n_ref, r.n_cur) == (12, 8)


def test_c16_psi_bang_khong_khi_cung_ti_le():
    ref = np.repeat(np.arange(20.0), 5)
    assert psi(ref, np.arange(20.0)).value == pytest.approx(0.0, abs=1e-12)


def test_c16_cung_phan_phoi_chi_con_nhieu_mau():
    """Hai mẫu cùng phân phối: PSI trung bình ≈ (k − 1)(1/n_ref + 1/n_cur); cỡ mẫu thật (268 mã) hiếm khi vượt 0,1."""
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(20_000)
    v = np.array([psi(ref, rng.standard_normal(268)).value for _ in range(300)])
    assert v.mean() == pytest.approx(9 * (1 / 20_000 + 1 / 268), rel=0.1)  # χ² của 10 ô
    assert (v > 0.1).mean() < 0.02


def test_c16_gia_tri_ngoai_khoang_tham_chieu_van_duoc_dem():
    """Ô ngoài cùng mở tới ±∞: bản minh hoạ của notebook (mép = min/max tham chiếu) bỏ sót đúng phần lệch này."""
    ref = np.linspace(0, 1, 1000)
    r = psi(ref, np.full(100, 2.0))
    assert r.bins[-1]["cur"] == 1.0 and sum(b["cur"] for b in r.bins) == pytest.approx(1.0)
    want = 0.9 * math.log(1 / 0.1) + 9 * (EPS - 0.1) * math.log(EPS / 0.1)
    assert r.value == pytest.approx(want, rel=1e-3)
    counts, _ = np.histogram(np.full(100, 2.0), bins=np.quantile(ref, np.linspace(0, 1, 11)))
    assert counts.sum() == 0  # cách chia của notebook: không giá trị nào được đếm


def test_c16_o_nan_rieng():
    rng = np.random.default_rng(1)
    ref = rng.standard_normal(5000)
    cur = rng.standard_normal(1000)
    cur[:500] = np.nan
    r = psi(ref, cur)
    assert r.bins[-1] == {"bin": "NaN", "ref": 0.0, "cur": 0.5}
    assert r.value > 0.25
    assert psi(ref, cur[500:]).value < 0.1  # bỏ NaN thì phần còn lại không lệch


def test_c16_bien_roi_rac_va_gia_tri_moi():
    ref = np.array([0] * 50 + [1] * 30 + [2] * 20, dtype=float)
    same = psi(ref, np.array([0] * 5 + [1] * 3 + [2] * 2, dtype=float))
    assert same.kind == "categorical" and same.value == pytest.approx(0.0, abs=1e-12)
    new = psi(ref, np.array([0] * 5 + [1] * 3 + [3] * 2, dtype=float))
    assert [b["bin"] for b in new.bins] == ["=0", "=1", "=2", "khác"]
    assert new.bins[-1]["cur"] == 0.2 and new.value > 0.25


def test_c16_bat_bien_voi_bien_doi_don_dieu():
    rng = np.random.default_rng(2)
    ref, cur = rng.lognormal(size=3000), rng.lognormal(0.3, size=400)
    assert psi(np.log(ref), np.log(cur)).value == pytest.approx(psi(ref, cur).value, rel=1e-12)


def test_c16_mau_rong():
    assert psi([], [1.0, 2.0]).kind == "empty" and math.isnan(psi([1.0, 2.0], []).value)
    assert math.isnan(psi([np.nan, np.nan], [1.0]).value)


# --- trạng thái, bản ghi ----------------------------------------------------------------------------------------------


def test_grade_vuot_nguong_moi_tinh():
    assert grade(0.1, 0.1, 0.25) == OK and grade(0.11, 0.1, 0.25) == WATCH and grade(0.26, 0.1, 0.25) == ALERT
    assert grade(0.05, 0.1, 0.0, lower_is_worse=True) == WATCH and grade(-0.01, 0.1, 0.0, lower_is_worse=True) == ALERT
    assert grade(None, 0.1, 0.25) == UNKNOWN and grade(float("nan"), 0.1, 0.25) == UNKNOWN
    assert grade(5.0, None, None) == OK


def test_metric_va_ban_ghi():
    with pytest.raises(ValueError):
        Metric("model", "psi", "x", 1.0, OK)
    m = Metric("drift", "psi", "cc5", float("nan"), UNKNOWN, 0.1, 0.25)
    r = to_records([m], run_date=date(2026, 12, 10), model_name=NAME, feature_set_version=None, created_at=NOW)[0]
    assert r["value"] is None and "feature_set_version" not in r and "details" not in r
    assert r["threshold_alert"] == 0.25 and r["created_at"] == "2026-12-21T12:00:00+00:00"


# --- chất lượng feature -----------------------------------------------------------------------------------------------


def _feature_rows(n: int = 6) -> pd.DataFrame:
    df = pd.DataFrame({c: np.full(n, 0.01) for c in FEATURES_V1})
    df["symbol"], df["trade_date"], df["in_universe"] = [f"S{i}" for i in range(n)], pd.Timestamp("2026-12-10"), True
    df["ex_code"] = [0, 1, 2, 0, 1, 2]
    df["hit_up"] = df["hit_dn"] = [0.0, 1.0, np.nan, 0.0, 0.0, np.nan]
    return df


def test_luat_feature_sach(reg):
    res = {r["name"]: r for r in rules.rule_results(reg, _feature_rows())}
    assert set(res) == {"pk_unique", "keys_present", "universe_core_features", "nonnegative", "hit_flags_binary",
                        "ex_code_known", "hit_null_iff_no_band"}  # fmt: skip
    assert all(r["bad"] == 0 for r in res.values())
    assert "feature_set_version" in res["keys_present"]["detail"]  # cột chỉ có ở bảng Delta: chấm phần còn lại


def test_luat_feature_bat_loi(reg):
    df = _feature_rows()
    df.loc[0, "cc5"] = -0.1  # nonnegative
    df.loc[1, "hit_up"] = 2.0  # hit_flags_binary
    df.loc[2, "hit_dn"] = 1.0  # UPCoM có hit → hit_null_iff_no_band
    df.loc[3, "ret5"] = np.nan  # universe_core_features
    res = {r["name"]: r["bad"] for r in rules.rule_results(reg, df)}
    assert res == {"pk_unique": 0, "keys_present": 0, "universe_core_features": 1, "nonnegative": 1,
                   "hit_flags_binary": 1, "ex_code_known": 0, "hit_null_iff_no_band": 1}  # fmt: skip


# --- hiệu năng trên nhãn trễ ------------------------------------------------------------------------------------------


def _log(days: int, symbols: int = 4, champ: float = 1.0, naive: float = 2.0, chal: float | None = None):
    """Log giả: σ̂ champion = y × ``champ``, naive = y × ``naive``; nhãn y = 0,02 cố định theo mã."""
    rows, labels = [], []
    dates = pd.bdate_range("2026-10-01", periods=days)
    for d in dates:
        for i in range(symbols):
            y = 0.01 + 0.005 * i
            labels.append({"symbol": f"S{i}", "trade_date": d, "y": y})
            base = {"symbol": f"S{i}", "prediction_date": d.date(), "feature_date": d.date(), "model_version": "1",
                    "baseline_score": y * naive * ANNUAL, "feature_set_version": FSV}  # fmt: skip
            rows.append({**base, "model_alias": "champion", "sigma_1d": y * champ})
            if chal is not None:
                rows.append({**base, "model_alias": "challenger", "model_version": "2", "sigma_1d": y * chal})
    return pd.DataFrame(rows), pd.DataFrame(labels)


def _get(ms, metric, subject):
    return next(m for m in ms if m.metric == metric and m.subject == subject)


def _q(k: float) -> float:
    """QLIKE khi σ̂ = k·y: (y/σ̂)² = 1/k²."""
    r = 1 / k**2
    return r - math.log(r) - 1


def test_hieu_nang_so_tinh_tay():
    lg, lab = _log(25, champ=1.1, naive=2.0, chal=1.25)
    ms = live_eval.performance(live_eval.attach_labels(lg, lab), 20, min_skill=0.1)
    assert _get(ms, "qlike_20", "champion").value == pytest.approx(_q(1.1))
    assert _get(ms, "qlike_20", "naive").value == pytest.approx(_q(2.0))
    sk = _get(ms, "skill_20", "champion")
    assert sk.value == pytest.approx(1 - _q(1.1) / _q(2.0)) and sk.status == OK and sk.details["n_dates"] == 20
    assert sk.details["first_feature_date"] == "2026-10-08"  # 20 phiên cuối của 25
    assert _get(ms, "mae_20", "naive").value == pytest.approx(lab["y"].iloc[:4].mean() * ANNUAL)  # |y − 2y| = y
    assert _get(ms, "calib_ratio_20", "champion").value == pytest.approx(1 / 1.21)
    assert _get(ms, "calib_ratio_20", "champion").status == OK
    assert _get(ms, "calib_ratio_20", "naive").value == pytest.approx(0.25)
    assert _get(ms, "calib_ratio_20", "naive").status == ALERT  # lệch 4 lần > 2
    vs = _get(ms, "skill_vs_champion_20", "challenger")
    assert vs.value == pytest.approx(1 - _q(1.25) / _q(1.1)) and vs.value < 0 and vs.model_version == "2"


def test_hieu_nang_chua_du_cua_so_van_ghi_so():
    lg, lab = _log(12)
    ms = live_eval.performance(live_eval.attach_labels(lg, lab), 20, min_skill=0.1)
    sk = _get(ms, "skill_20", "champion")
    assert sk.value == pytest.approx(1.0) and sk.status == UNKNOWN and sk.details["complete"] is False


def test_hieu_nang_chi_dung_phien_da_co_nhan():
    lg, lab = _log(25)
    lab.loc[lab["trade_date"] >= "2026-10-29", "y"] = np.nan  # 5 phiên cuối chưa đủ H phiên
    ms = live_eval.performance(live_eval.attach_labels(lg, lab), 20, min_skill=0.1)
    assert _get(ms, "skill_20", "champion").details["last_feature_date"] == "2026-10-28"


def test_hieu_nang_giu_lan_cham_muon_nhat():
    lg, lab = _log(22)
    again = lg[lg["feature_date"] == lg["feature_date"].max()].assign(
        prediction_date=date(2026, 12, 31), sigma_1d=lambda d: d["sigma_1d"] * 2
    )
    j = live_eval.attach_labels(pd.concat([lg, again]), lab)
    last = j[j["feature_date"] == j["feature_date"].max()]
    assert len(last) == 4 and (last["prediction_date"] == pd.Timestamp("2026-12-31")).all()


def test_skill_am_la_alert():
    lg, lab = _log(25, champ=3.0, naive=1.5)
    ms = live_eval.performance(live_eval.attach_labels(lg, lab), 20, min_skill=0.1)
    assert _get(ms, "skill_20", "champion").value < 0 and _get(ms, "skill_20", "champion").status == ALERT


def test_champion_chua_co_dong_nao():
    lg, lab = _log(25)
    lg["model_alias"] = "fallback"
    ms = live_eval.performance(live_eval.attach_labels(lg, lab), 20, min_skill=0.1)
    assert _get(ms, "skill_20", "champion").status == UNKNOWN
    assert _get(ms, "qlike_20", "fallback").value is not None
    assert _get(ms, "qlike_20", "naive").value == pytest.approx(0.25 - math.log(0.25) - 1)


def _alert(skill, psi_score, complete=True):
    ms = [Metric("performance", "skill_20", "champion", skill, OK if complete else UNKNOWN),
          Metric("drift", "psi", "score", psi_score, OK)]  # fmt: skip
    return live_eval.ml_alert(ms, psi_alert=0.25, min_skill=0.1)


@pytest.mark.parametrize(
    ("skill", "psi_score", "want"),
    [
        (-0.01, 0.0, ALERT),  # (1) kém hơn naive, không cần drift
        (0.05, 0.30, ALERT),  # (2) drift điểm + skill dưới KPI
        (0.20, 0.90, OK),  # drift một mình không cảnh báo
        (0.05, 0.10, OK),  # skill thấp nhưng không drift, chưa âm
        (0.05, None, OK),  # PSI score không tính được: chỉ còn luật (1)
    ],
)
def test_luat_ket_hop(skill, psi_score, want):
    assert _alert(skill, psi_score).status == want


def test_luat_ket_hop_chua_du_nhan():
    m = _alert(-0.5, 0.9, complete=False)
    assert m.status == UNKNOWN and m.value is None


# --- cả lần chạy trên nến giả -----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reg():
    return load_registry()


@pytest.fixture(scope="module")
def settings():
    return load_settings("dev", environ={})


@pytest.fixture(scope="module")
def checked(synth):
    res = clean_bars(synth.make_raw(1), **synth.KW)
    return CheckedBars.of(res, "sha256:" + "c" * 64, "test")


@pytest.fixture(scope="module")
def cfg(synth, settings, tmp_path_factory):
    c = load_config(settings)
    root = tmp_path_factory.mktemp("mon")
    return replace(
        c,
        universe=UniverseConfig(**synth.UNIVERSE),
        prediction=replace(c.prediction, out_dir=root / "pred", sinks=("parquet",), sector_map=root / "khong_co"),
        monitor=replace(c.monitor, out_dir=root / "mon", sinks=("parquet",), notify=False),
    )


def har(window: int = 60) -> HarModel:
    return HarModel(HarSpec(window=window), np.array([0.0, 0.3, 0.4, 0.3]), 1.0, FLOOR, "2025-06-01")


def upto(ck: CheckedBars, k: int) -> CheckedBars:
    """Nến tới phiên ``k``: như dữ liệu có vào ngày đó."""
    cal = TradingCalendar(ck.calendar.sessions[: k + 1], ck.calendar.source)
    return CheckedBars(ck.bars[ck.bars["trade_date"] <= cal.last], cal, ck.report, ck.snapshot)


def champion(model) -> dict[str, sc.Candidate]:
    return {"champion": sc.Candidate("champion", "1", "run-1", {"feature_set_version": FSV, "model": "harlog"}, model)}


@pytest.fixture(scope="module")
def history(cfg, reg, checked):
    """Prediction log của ``N_DAYS`` phiên cuối, mỗi phiên chấm trên nến tới đúng phiên đó."""
    n = len(checked.calendar)
    outs = [pr.run(cfg, reg, champion(har()), upto(checked, k), model_name=NAME, now=NOW)
            for k in range(n - N_DAYS, n)]  # fmt: skip
    return pd.DataFrame([r for o in outs for r in o.records]), outs


def run_last(cfg, reg, checked, history, **kw):
    log_df, outs = history
    last = outs[-1]
    args = {"model": har(), "model_error": "", "manifest": last.manifest, "now": NOW} | kw
    return mo.run(cfg, reg, log_df, checked, run_date=last.prediction_date, **args)


def test_ca_lan_chay_du_5_lop_dung_contract(cfg, reg, checked, history):
    res = run_last(cfg, reg, checked, history)
    layers = {r["layer"] for r in res.records}
    assert layers == {"system", "data_quality", "drift", "performance", "business"}
    assert len({(r["layer"], r["metric"], r["subject"]) for r in res.records}) == len(res.records)
    psi_rows = [r for r in res.records if r["metric"] == "psi"]
    assert {r["subject"] for r in psi_rows} == {*FEATURES_V1, "score"}
    assert all(r["status"] != UNKNOWN for r in psi_rows)
    sk = next(m for m in res.metrics if m.metric == "skill_20")
    assert sk.status != UNKNOWN and sk.details["n_dates"] == 20  # 21 phiên có nhãn ≥ cửa sổ
    assert next(m for m in res.metrics if m.metric == "n_scored").status == ALERT  # 5 mã < 150 của contract


def test_tham_chieu_score_dung_he_so_predict_da_dung(cfg, reg, checked, history):
    """Fit HAR tại phiên chấm trong monitor trùng fit predict ghi ở manifest (cùng frame, cùng cửa sổ)."""
    res = run_last(cfg, reg, checked, history)
    fit = next(m for m in res.metrics if m.subject == "score" and m.metric == "psi").details["reference_window"]["fit"]
    want = history[1][-1].manifest["aliases"]["champion"]["info"]["fit"]
    assert fit["n"] == want["n"] and fit["c"] == pytest.approx(want["c"], rel=1e-12)
    assert fit["b"] == pytest.approx([want[k] for k in ("b0", "b1", "b2", "b3")], rel=1e-12)


def test_khong_nap_duoc_model_chi_mat_psi_score(cfg, reg, checked, history):
    res = run_last(cfg, reg, checked, history, model=None, model_error="ConnectionError: registry")
    s = next(m for m in res.metrics if m.subject == "score" and m.metric == "psi")
    assert s.status == UNKNOWN and "registry" in s.details["reason"]
    assert all(m.status != UNKNOWN for m in res.metrics if m.metric == "psi" and m.subject != "score")


def test_ban_fallback_tham_chieu_naive(cfg, reg, checked):
    n = len(checked.calendar)
    out = pr.run(cfg, reg, {}, upto(checked, n - 1), model_name=NAME, now=NOW)
    res = mo.run(cfg, reg, pd.DataFrame(out.records), checked, run_date=out.prediction_date, model=None,
                 model_error="", manifest=out.manifest, now=NOW)  # fmt: skip
    get = {(m.metric, m.subject): m for m in res.metrics}
    assert get[("published_fallback", "all")].status == ALERT
    assert get[("psi", "score")].status != UNKNOWN and "naive" in get[("psi", "score")].reference
    assert get[("ml_alert", "champion")].status == UNKNOWN  # không có dòng champion nào có nhãn
    assert ("system", "published_fallback", "all") in [
        (m.layer, m.metric, m.subject) for m in mo.to_notify(res.metrics)
    ]


def test_mat_phan_theo_nganh_thi_theo_doi():
    def status(manifest):
        return [m.status for m in layers.system(manifest, "champion") if m.metric == "sector_rows"]

    assert status({"sectors": {"rows": 0, "stocks_without_sector": 235}}) == [WATCH]
    assert status({"sectors": {"rows": 11, "stocks_without_sector": 0}}) == [OK]
    assert status({}) == []  # manifest ghi trước khi có bảng theo ngành


def test_do_lai_ngay_cu_khong_nhin_log_sau_do(cfg, reg, checked, history):
    """Đo lại ngày D bỏ qua các dòng log có prediction_date > D (như monitor chạy đúng ngày D)."""
    log_df, outs = history
    mid = outs[-6]
    k = len(checked.calendar) - 6
    res = mo.run(cfg, reg, log_df, upto(checked, k), run_date=mid.prediction_date, model=har(), model_error="",
                 manifest=mid.manifest, now=NOW)  # fmt: skip
    sk = next(m for m in res.metrics if m.metric == "skill_20")
    assert sk.details["n_dates"] == N_DAYS - 5 - 5  # bỏ 5 phiên sau D, và 5 phiên cuối trước D chưa có nhãn
    assert sk.status == UNKNOWN


def test_drift_mot_minh_khong_gui(cfg, reg, checked, history):
    res = run_last(cfg, reg, checked, history)
    fake = [*res.metrics, Metric("drift", "psi", "ret5", 0.9, ALERT)]
    assert all(m.layer != "drift" for m in mo.to_notify(fake))


def test_monitor_ghi_parquet_chay_lai_giong_het(cfg, reg, settings, checked, history, monkeypatch):
    log_df, outs = history
    sent = []
    monkeypatch.setattr("vnstock_common.slack.ops_alert", lambda title, **f: sent.append((title, f)))
    kw = {"settings": settings, "reg": reg, "log_df": log_df, "loader": lambda s, e: checked,
          "model_loader": lambda c, v: har(), "manifest_reader": lambda c, d: outs[-1].manifest}  # fmt: skip
    first = mo.monitor(cfg, **kw)
    path = cfg.monitor.out_dir / f"run_date={first.run_date}" / "monitoring.parquet"

    def stable(df: pd.DataFrame) -> pd.DataFrame:  # bỏ created_at và thời gian chạy của chính monitor
        return df[df["metric"] != "task_seconds"].drop(columns="created_at").reset_index(drop=True)

    a = stable(pd.read_parquet(path))
    second = mo.monitor(cfg, **kw, send=True)
    b = stable(pd.read_parquet(path))
    pd.testing.assert_frame_equal(a, b)
    assert first.notified == [] and len(sent) == 1 and "n_scored" in " ".join(second.notified)


def test_monitor_ghi_delta_merge_khong_nhan_doi(cfg, reg, checked, history, tmp_path):
    from deltalake import DeltaTable

    log_df, outs = history
    settings = load_settings("dev", environ={})
    settings["lake"] = {**settings["lake"], "uri": (tmp_path / "lake").as_posix(), "storage_options": None}
    kw = {"settings": settings, "reg": reg, "log_df": log_df, "loader": lambda s, e: checked,
          "model_loader": lambda c, v: har(), "manifest_reader": lambda c, d: outs[-1].manifest,
          "chosen_sinks": ("delta",)}  # fmt: skip
    first = mo.monitor(cfg, **kw)
    mo.monitor(cfg, **kw)
    t = DeltaTable(first.sinks["delta"]["uri"]).to_pandas()
    assert len(t) == len(first.records)


def test_log_trong_va_ngay_khong_co(cfg, reg, settings, checked, history):
    with pytest.raises(inputs.MonitorError, match="trống"):
        mo.monitor(cfg, settings=settings, reg=reg, log_df=pd.DataFrame(columns=inputs.LOG_READ_COLUMNS))
    with pytest.raises(inputs.MonitorError, match="không có bản phát hành"):
        mo.monitor(cfg, settings=settings, reg=reg, log_df=history[0], run_date=date(2020, 1, 1))


def test_doc_log_parquet_cua_predict(cfg, reg, settings, checked):
    out = pr.run(cfg, reg, champion(har()), checked, model_name=NAME, now=NOW)
    pr.publish(out, cfg, reg, settings, ("parquet",))
    got = inputs.read_log(cfg, settings, reg, "parquet")
    assert set(inputs.LOG_READ_COLUMNS) <= set(got.columns) and len(got) == len(out.records)
    assert inputs.read_manifest(cfg, out.prediction_date)["published"] == "champion"


def test_lookback_it_nhat_bang_predict(cfg):
    d = date(2026, 12, 10)
    assert lookback_start(cfg, har(250), d) <= d.replace(year=2023, month=12, day=6)
    assert lookback_start(cfg, HarModel(HarSpec(window=None), np.zeros(4), 0.0, FLOOR, ""), d) is None


# --- predict --feature-date, cấu hình --------------------------------------------------------------------------------


def test_predict_cham_bu_mot_phien(cfg, reg, settings, checked):
    k = len(checked.calendar) - 3
    d = checked.calendar.sessions[k].date()
    out = pr.predict(cfg, settings=settings, reg=reg, cands=champion(har()), loader=lambda s, e: upto(checked, k),
                     feature_date=d, chosen_sinks=("parquet",))  # fmt: skip
    assert out.feature_date == d and out.manifest["backfill"] is True
    # T083: monitor lấy thời gian của task predict từ manifest đã ghi
    (task,) = [m for m in layers.system(inputs.read_manifest(cfg, d), "champion") if m.metric == "task_seconds"]
    assert task.status == OK and task.value >= task.details["seconds_scoring"] >= 0
    with pytest.raises(pr.PredictError, match="không phải phiên"):
        pr.predict(cfg, settings=settings, reg=reg, cands=champion(har()), loader=lambda s, e: upto(checked, k),
                   feature_date=date(2026, 12, 13), chosen_sinks=("parquet",))  # fmt: skip


@pytest.mark.parametrize(
    "patch",
    [{"reference_sessions": 20}, {"sinks": []}, {"sinks": ["mongo"]}, {"sinks": ["parquet", "parquet"]}],
)
def test_cau_hinh_monitor_sai(patch):
    s = load_settings("dev", environ={})
    s["ml"]["monitor"].update(patch)
    with pytest.raises(ValueError, match="ml.monitor"):
        load_config(s)


def test_cau_hinh_monitor_theo_moi_truong():
    dev = load_config(load_settings("dev", environ={})).monitor
    staging = load_config(load_settings("staging", environ={})).monitor
    assert (dev.sinks, dev.notify) == (("parquet",), False)  # máy dev không gửi kênh chung
    assert (staging.sinks, staging.notify) == (("delta",), True)
    assert dev.reference_sessions == 250
