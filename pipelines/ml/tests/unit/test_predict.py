"""T081 — batch prediction ``vnstock_ml.predict`` (log 2026-12-21-ml-predict-t081).

Dữ liệu: nến giả của ``conftest.synth`` (5 mã HOSE, 160 phiên) qua đúng DQ gate và hàm feature của train. Model: HAR gộp
cửa sổ 60 phiên (fit lại khi chấm, như champion thật) và một LightGBM nhỏ fit trên chính bảng feature. Registry và Mongo
dùng bản giả; Delta ghi vào thư mục tạm bằng delta-rs thật.

Tiêu chí xong của T081 trong kế hoạch: C15 — thiếu model hoặc model hỏng thì vẫn phát hành fallback, job không dừng.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime
from types import SimpleNamespace as Ns

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from vnstock_common.contracts import load_registry
from vnstock_common.settings import load_settings
from vnstock_ml import predict as pr
from vnstock_ml.config import UniverseConfig, load_config
from vnstock_ml.data import CheckedBars
from vnstock_ml.data.quality import clean_bars
from vnstock_ml.features import FEATURES_V1, build_grid, feature_set_version
from vnstock_ml.features.store import as_frame
from vnstock_ml.modeling.baselines import HarSpec, har_forecast
from vnstock_ml.modeling.har_model import HarModel
from vnstock_ml.modeling.lgbm_model import LgbmModel
from vnstock_ml.serving import checks, sinks
from vnstock_ml.serving import records as rec
from vnstock_ml.serving import scoring as sc
from vnstock_ml.serving import sectors as sec
from vnstock_ml.tracking.registry import RegistryView, VersionInfo

NAME = "vnstock-volatility"
FSV = feature_set_version()
NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
FLOOR = 0.001


@pytest.fixture(scope="module")
def reg():
    return load_registry()


@pytest.fixture(scope="module")
def settings():
    return load_settings("dev", environ={})


def checked_from(raw: pd.DataFrame, kw: dict) -> CheckedBars:
    return CheckedBars.of(clean_bars(raw, **kw), "sha256:" + "c" * 64, "test")


@pytest.fixture(scope="module")
def checked(synth):
    return checked_from(synth.make_raw(1), synth.KW)


@pytest.fixture(scope="module")
def base_cfg(synth, settings, tmp_path_factory):
    c = load_config(settings)
    out = tmp_path_factory.mktemp("pred")
    prediction = replace(c.prediction, out_dir=out, sinks=("parquet",), sector_map=out / "sector_map.parquet")
    return replace(c, universe=UniverseConfig(**synth.UNIVERSE), prediction=prediction)


@pytest.fixture
def cfg(base_cfg, tmp_path):
    return replace(base_cfg, prediction=replace(base_cfg.prediction, out_dir=tmp_path / "pred"))


@pytest.fixture(scope="module")
def frame(checked, base_cfg):
    ff = as_frame(checked, base_cfg)
    return ff.frame, len(ff.calendar) - 1


@pytest.fixture(scope="module")
def lgbm(frame):
    f, _ = frame
    tr = f[f["in_universe"] & f["y"].notna()]
    params = {"objective": "gamma", "num_leaves": 4, "min_data_in_leaf": 5, "verbose": -1, "seed": 0, "num_threads": 1}
    booster = lgb.train(params, lgb.Dataset(tr[list(FEATURES_V1)], tr["y"] ** 2), num_boost_round=20)
    return LgbmModel(booster, FEATURES_V1, FLOOR, "f0", "2025-06-01")


def har_model(window: int = 60) -> HarModel:
    return HarModel(HarSpec(window=window), np.array([0.0, 0.3, 0.4, 0.3]), 1.0, FLOOR, "2025-06-01")


def cand(alias: str, model, version: str = "1", fsv: str = FSV, kind: str = "harlog") -> sc.Candidate:
    tags = {"feature_set_version": fsv, "model": kind}
    return sc.Candidate(alias, version, f"run-{version}", tags, model)


def run(cfg, reg, checked, cands, **kw) -> pr.Outcome:
    return pr.run(cfg, reg, cands, checked, model_name=NAME, now=NOW, **kw)


def by_alias(out: pr.Outcome, alias: str) -> pd.DataFrame:
    df = pd.DataFrame(out.records)
    return df[df["model_alias"] == alias].set_index("symbol")


# --- C15: thiếu model, registry chết, model hỏng → fallback -----------------------------------------------------------


def test_registry_khong_doc_duoc_thi_phat_hanh_fallback(cfg, reg, checked):
    """C15: server MLflow không trả lời → không nạp model nào, vẫn phát hành naive cc20 đúng contract."""

    def loader(name, version):  # không được gọi khi không có registry
        raise AssertionError("không được nạp model khi registry chết")

    cands = sc.resolve(None, loader, NAME, view_error="ConnectionError: 127.0.0.1:5000")
    out = run(cfg, reg, checked, cands)
    assert out.published == "fallback"
    df = pd.DataFrame(out.records)
    assert len(df) > 0 and set(df["model_alias"]) == {"fallback"}
    assert set(df["model_name"]) == {"naive_cc20"} and set(df["model_version"]) == {"fallback"}
    assert df["run_id"].isna().all()
    np.testing.assert_allclose(df["score"], df["baseline_score"])  # fallback chính là mốc so
    assert rec.schema_errors(reg.dataset(rec.DATASET), out.records) == []
    ch = out.manifest["aliases"]["champion"]
    assert not ch["ok"] and "không đọc được registry" in ch["reason"]


def test_resolve_ghim_version_va_ghi_ly_do():
    v1 = VersionInfo("1", "run-1", ("champion",), {"model": "harlog", "feature_set_version": FSV})
    calls = []

    def loader(name, version):
        calls.append((name, version))
        return har_model()

    got = sc.resolve(RegistryView(NAME, True, (v1,)), loader, NAME)
    assert got["champion"].model is not None and got["champion"].version == "1"
    assert calls == [(NAME, "1")]  # nạp theo số version đã ghim, không theo alias
    assert "chưa có @challenger" in got["challenger"].error
    assert "chưa có model" in sc.resolve(RegistryView(NAME, False), loader, NAME)["champion"].error

    def broken(name, version):
        raise OSError("artifact mất")

    bad = sc.resolve(RegistryView(NAME, True, (v1,)), broken, NAME)["champion"]
    assert bad.model is None and "không nạp được version 1" in bad.error and "artifact mất" in bad.error


def test_lech_bo_feature_thi_fallback(cfg, reg, checked):
    out = run(cfg, reg, checked, {"champion": cand("champion", har_model(), fsv="v0-deadbeef")})
    assert out.published == "fallback"
    assert "feature_set_version" in out.manifest["aliases"]["champion"]["reason"]


def test_loi_khi_cham_thi_fallback(cfg, reg, checked):
    out = run(cfg, reg, checked, {"champion": cand("champion", object())})
    assert out.published == "fallback"
    assert "lỗi khi chấm" in out.manifest["aliases"]["champion"]["reason"]


def test_dq_feature_truot_thi_model_loi(frame):
    f, t = frame
    at_t = f[f["sess"] == t].copy()
    u = at_t.index[at_t["in_universe"].to_numpy()][0]
    at_t.loc[u, "ewma"] = np.nan
    dq = checks.core_features(at_t, ("cc5", "cc20", "ewma"))
    assert not dq.ok and dq.value == 1 and "ewma: 1" in dq.detail
    r = sc.evaluate(
        cand("champion", har_model()), f, t, [], fsv=FSV, horizon=5, floor=FLOOR, domain=(1.58, 400),
        min_coverage=0.99, max_shift=2.0, dq=dq,
    )  # fmt: skip
    assert not r.ok and "universe_core_features" in r.reason


# --- champion, challenger -----------------------------------------------------------------------------------------


def test_champion_har_fit_lai_dung_har_forecast(cfg, reg, checked, frame):
    """HAR champion: σ̂ phiên cuối bằng đúng ``har_forecast`` của walk-forward trên cửa sổ kết thúc t − H − 1."""
    f, t = frame
    m = har_model()
    out = run(cfg, reg, checked, {"champion": cand("champion", m)})
    assert out.published == "champion"
    ref = har_forecast(f, m.spec, np.array([t]), cfg.horizon_days, FLOOR).pred
    rows = (f["sess"] == t) & f["in_universe"] & ref.notna()
    want = pd.Series(ref[rows].to_numpy(), index=f.loc[rows, "symbol"].to_numpy()).sort_index()
    got = by_alias(out, "champion")["sigma_1d"].sort_index()
    pd.testing.assert_series_equal(got, want, check_names=False)
    info = out.manifest["aliases"]["champion"]
    assert info["ok"] and info["info"]["fit"]["sess"] == t and info["info"]["spec"] == m.spec.name
    assert {k["name"] for k in info["checks"]} >= {"coverage", "score_domain", "median_level", "median_shift"}


def test_challenger_cham_bong_khong_thay_champion(cfg, reg, checked, lgbm):
    cands = {"champion": cand("champion", har_model()), "challenger": cand("challenger", lgbm, "2", kind="lgbm")}
    out = run(cfg, reg, checked, cands)
    assert out.published == "champion"
    champ, chal = by_alias(out, "champion"), by_alias(out, "challenger")
    assert len(chal) > 0 and set(chal["model_version"]) == {"2"} and set(champ["model_version"]) == {"1"}
    assert out.manifest["rows"] == {"total": len(champ) + len(chal), "published": len(champ), "challenger": len(chal)}
    for part in (champ, chal):  # hạng trong nhóm (ngày, alias)
        assert part["score_rank"].between(0, 1).all() and part["score_rank"].max() == 1.0
    assert all(r["ok"] for r in rec.rule_results(reg, out.records) if r["severity"] == "error")


def test_challenger_hong_bi_bo_champion_van_phat_hanh(cfg, reg, checked):
    cands = {"champion": cand("champion", har_model()), "challenger": cand("challenger", object(), "2")}
    out = run(cfg, reg, checked, cands)
    assert out.published == "champion" and set(pd.DataFrame(out.records)["model_alias"]) == {"champion"}
    assert not out.manifest["aliases"]["challenger"]["ok"]


def test_challenger_cung_version_champion_thi_bo(cfg, reg, checked):
    m = har_model()
    out = run(cfg, reg, checked, {"champion": cand("champion", m), "challenger": cand("challenger", m)})
    assert set(pd.DataFrame(out.records)["model_alias"]) == {"champion"}
    assert "cùng version 1" in out.manifest["aliases"]["challenger"]["reason"]


# --- kiểm điểm số -------------------------------------------------------------------------------------------------


def _checks(sigma, naive, ref, eligible=None, ref_sessions=20):
    got = checks.scores(
        sigma, naive, len(sigma) if eligible is None else eligible, pd.Series(ref, dtype="float64"),
        domain=(1.58, 400.0), min_coverage=0.99, max_shift=2.0, ref_sessions=ref_sessions,
    )  # fmt: skip
    return {c.name: c for c in got}


def test_kiem_diem_so():
    naive = pd.Series(np.linspace(0.008, 0.015, 50))  # 12,7–23,8 %/năm, quanh trung vị thật
    ok = _checks(naive * 1.1, naive, [np.log(1.1)] * 20)
    assert all(c.ok for c in ok.values())

    hole = (naive * 1.1).copy()
    hole.iloc[0] = np.nan
    assert not _checks(hole, naive, [np.log(1.1)] * 20)["coverage"].ok  # 49/50 < 0,99

    assert not _checks(naive * 0 + 0.5, naive, [np.log(1.1)] * 20)["score_domain"].ok  # 0,5 → 794 %/năm

    # quên năm hoá: lỗi cố định nên 20 phiên tham chiếu (chấm lại bằng cùng model) lệch y hệt — chỉ median_level bắt
    k = np.sqrt(252)
    unit = _checks(naive * k, naive, [np.log(k)] * 20)
    assert unit["score_domain"].ok and unit["median_shift"].ok and not unit["median_level"].ok

    # hỏng riêng phiên cuối: mức tuyệt đối còn trong ngưỡng, so với 20 phiên trước thì lệch 2,2 lần
    jump = _checks(naive * 1.1, naive, [np.log(0.5)] * 20)
    assert jump["median_level"].ok and not jump["median_shift"].ok

    few = _checks(naive * 1.1, naive, [0.0] * 5)["median_shift"]  # 5 < 20 // 2 phiên tham chiếu
    assert few.ok and few.severity == "warn"


def test_kiem_diem_so_tren_ca_lan_chay_bat_loi_don_vi(cfg, reg, checked, lgbm):
    """Model trả σ̂ nhân √252 (quên chia năm hoá) → median_level trượt → fallback."""

    class Annualised(LgbmModel):
        def predict(self, context, model_input, params=None):
            return super().predict(context, model_input, params) * np.sqrt(252)

    bad = Annualised(lgbm._get(), lgbm.features, FLOOR, "f0", "2025-06-01")
    out = run(cfg, reg, checked, {"champion": cand("champion", bad, kind="lgbm")})
    assert out.published == "fallback"
    assert "median_level" in out.manifest["aliases"]["champion"]["reason"]


# --- ngày, bản ghi, contract --------------------------------------------------------------------------------------


def test_prediction_date(cfg, reg, checked):
    fdate = pd.Timestamp(checked.calendar.sessions[-1]).date()
    with pytest.raises(ValueError, match="point_in_time"):
        run(cfg, reg, checked, {}, prediction_date=date(2000, 1, 3))
    out = run(cfg, reg, checked, {}, prediction_date=date(2026, 12, 31))
    df = pd.DataFrame(out.records)
    assert set(df["prediction_date"]) == {"2026-12-31"} and set(df["feature_date"]) == {fdate.isoformat()}
    assert run(cfg, reg, checked, {}).prediction_date == fdate  # mặc định = feature_date


def test_luat_contract_bat_ban_ghi_sai(reg, cfg, checked):
    good = run(cfg, reg, checked, {}).records
    assert all(r["ok"] for r in rec.rule_results(reg, good) if r["severity"] == "error")
    bad = [dict(r) for r in good]
    bad[0]["score"] *= 2  # không khớp sigma_1d
    bad[1]["feature_date"] = "2999-01-01"  # sau prediction_date
    bad.append(dict(bad[2]))  # trùng khoá chính
    got = {r["name"]: r for r in rec.rule_results(reg, bad)}
    assert (got["score_matches_sigma"]["bad"], got["point_in_time"]["bad"], got["pk_unique"]["bad"]) == (1, 1, 1)
    assert not got["enough_symbols"]["ok"] and got["enough_symbols"]["severity"] == "warn"  # 5 mã < 150
    wrong = dict(good[0], model_alias="shadow", horizon_days="5")
    errs = rec.schema_errors(reg.dataset(rec.DATASET), [wrong])
    assert any("model_alias" in e for e in errs) and any("horizon_days" in e for e in errs)


def test_luat_expression_moi_chua_co_ban_pandas_thi_bao_loi(reg, cfg, checked, monkeypatch):
    monkeypatch.delitem(rec.EXPRESSIONS, "point_in_time")
    with pytest.raises(ValueError, match="point_in_time"):
        rec.rule_results(reg, run(cfg, reg, checked, {}).records)


# --- theo ngành ---------------------------------------------------------------------------------------------------

BANKS = ("AAA", "BBB", "CCC", "DDD", "FAA")
SECTOR_OF = dict.fromkeys(BANKS, "Ngân hàng") | dict.fromkeys(("FBB", "FCC"), "Công nghệ")


@pytest.fixture(scope="module")
def market(synth):
    """8 mã được chấm: Ngân hàng 5 mã (vừa đủ luật ``enough_members``), Công nghệ 2 mã, FDD không có ngành."""
    more = synth.make_raw(2)
    more["symbol"] = "F" + more["symbol"].str[1:]
    return checked_from(pd.concat([synth.make_raw(1), more], ignore_index=True), synth.KW)


def test_nganh_gop_tu_ban_phat_hanh_khong_lay_challenger(cfg, reg, market, lgbm):
    cands = {"champion": cand("champion", har_model()), "challenger": cand("challenger", lgbm, "2", kind="lgbm")}
    out = run(cfg, reg, market, cands, sector_of=SECTOR_OF)
    (row,) = out.sector_records
    champ = by_alias(out, "champion")
    assert len(champ) == 8 and len(by_alias(out, "challenger")) == 8
    assert (row["sector"], row["n_symbols"]) == ("Ngân hàng", 5)
    for name in ("score", "baseline_score"):
        assert row[name] == pytest.approx(champ.loc[list(BANKS), name].mean())
    assert (row["model_alias"], row["model_version"], row["run_id"]) == ("champion", "1", "run-1")
    assert out.manifest["sectors"] == {"rows": 1, "stocks": 5, "stocks_without_sector": 1}


def test_nganh_khi_phat_hanh_fallback_bang_dung_moc_so(cfg, reg, market):
    (row,) = run(cfg, reg, market, {}, sector_of=SECTOR_OF).sector_records
    assert row["model_alias"] == "fallback" and row["score"] == pytest.approx(row["baseline_score"])


def test_mat_bang_nganh_khong_chan_du_bao_theo_ma(cfg, reg, market, settings, tmp_path):
    """Chạy lại trong ngày mà không đọc được bảng ngành: bảng theo mã như cũ, bảng theo ngành của ngày đó thành rỗng."""
    cfg = replace(cfg, prediction=replace(cfg.prediction, sector_map=tmp_path / "sector_map.parquet"))
    pd.DataFrame(SECTOR_OF.items(), columns=["symbol", "sector"]).to_parquet(cfg.prediction.sector_map)

    def daily():
        cands = {"champion": cand("champion", har_model())}
        return pr.predict(cfg, settings=settings, reg=reg, cands=cands, loader=lambda s, e: market)

    day = daily().prediction_date.isoformat()
    stocks, sectors = (sinks.parquet_path(cfg.prediction.out_dir, day, name) for name in ("predictions", "sectors"))
    before = pq.read_table(sectors)
    assert before.num_rows == 1

    cfg.prediction.sector_map.unlink()
    assert daily().published == "champion" and pq.read_table(stocks).num_rows == 8
    after = pq.read_table(sectors)
    assert after.num_rows == 0 and after.schema == before.schema
    man = json.loads(stocks.with_name("manifest.json").read_text(encoding="utf-8"))["sectors"]
    assert man == {"rows": 0, "stocks": 0, "stocks_without_sector": 8, "sinks": {"parquet": str(sectors)}}


def test_publish_ghi_hai_bang_tren_lake(cfg, reg, market, settings, tmp_path, monkeypatch):
    from deltalake import DeltaTable

    monkeypatch.setattr(pr, "lake_table", lambda _s, ds: (str(tmp_path / ds.name), None))
    pr.publish(run(cfg, reg, market, {}, sector_of=SECTOR_OF), cfg, reg, settings, ("delta",))
    rows = {name: DeltaTable(str(tmp_path / name)).count() for name in (rec.DATASET, sec.DATASET)}
    assert rows == {rec.DATASET: 8, sec.DATASET: 1}


def test_ngay_khong_gop_duoc_nganh_thi_xoa_dong_cu_cua_ngay_do(cfg, reg, market, settings, tmp_path):
    from deltalake import DeltaTable

    ds, uri, client = reg.dataset(sec.DATASET), str(tmp_path / "sector_predictions"), FakeMongo()

    def write(day, records):
        sinks.write_delta(ds, records, uri, day)
        return sinks.write_mongo(settings, ds, records, day, client=client)

    today = run(cfg, reg, market, {}, sector_of=SECTOR_OF)
    other = run(cfg, reg, market, {}, sector_of=SECTOR_OF, prediction_date=date(2026, 12, 31))
    for out in (other, today):
        write(out.prediction_date.isoformat(), out.sector_records)
    assert DeltaTable(uri).count() == 2
    assert write(today.prediction_date.isoformat(), []) == {"upserted": 0, "deleted": 1}
    left = DeltaTable(uri).to_pyarrow_table(columns=["prediction_date"]).to_pylist()
    assert left == [{"prediction_date": date(2026, 12, 31)}]
    assert list(client.colls["serving_batch.sector_predictions"].docs) == ["Ngân hàng|2026-12-31"]


# --- lưới phiên cuối, cửa sổ đọc --------------------------------------------------------------------------------


def test_ma_nghi_phien_cuoi_van_duoc_cham(synth, base_cfg, reg):
    """Mã không khớp đúng phiên cuối vẫn thuộc universe (như các phiên giữa lịch sử) nên vẫn có dự báo."""
    raw = synth.make_raw(1)
    last = raw["trade_date"].max()
    raw = raw[~((raw["symbol"] == "BBB") & (raw["trade_date"] == last))]
    ck = checked_from(raw, synth.KW)
    t = len(ck.calendar) - 1
    plain = build_grid(ck.bars, ck.calendar)
    assert not ((plain["symbol"] == "BBB") & (plain["sess"] == t)).any()
    f = as_frame(ck, base_cfg).frame
    row = f[(f["symbol"] == "BBB") & (f["sess"] == t)]
    assert len(row) == 1 and bool(row["in_universe"].iloc[0])
    out = run(base_cfg, reg, ck, {})
    assert "BBB" in {r["symbol"] for r in out.records}


def test_cua_so_doc_theo_model(base_cfg):
    h, ref = base_cfg.horizon_days, base_cfg.prediction.ref_sessions
    today = date(2026, 12, 21)
    lg = {"champion": sc.Candidate("champion", model=object())}
    assert pr.lookback_start(base_cfg, lg, today)[0] == date(2023, 12, 17)  # 1100 ngày của cấu hình
    start, need = pr.lookback_start(base_cfg, {"champion": cand("champion", har_model(1000))}, today)
    assert need == 1000 + h + 1 + sc.WARMUP_SESSIONS + ref and (today - start).days == sc.days_for(need) > 1100
    exp = HarModel(HarSpec(window=None), np.zeros(4), 1.0, FLOOR, "x")
    assert pr.lookback_start(base_cfg, {"champion": cand("champion", exp)}, today) == (None, None)


# --- sink ---------------------------------------------------------------------------------------------------------


def test_parquet_thay_ca_ngay_va_chay_lai_giong_het(cfg, reg, checked, settings, lgbm):
    cands = {"champion": cand("champion", har_model()), "challenger": cand("challenger", lgbm, "2", kind="lgbm")}
    first = pr.predict(cfg, settings=settings, reg=reg, cands=cands, loader=lambda s, e: checked)
    path = sinks.parquet_path(cfg.prediction.out_dir, first.prediction_date.isoformat())
    t1 = pq.read_table(path)
    assert t1.schema.field("prediction_date").type == "date32[day]" and t1.num_rows == len(first.records)
    again = pr.predict(cfg, settings=settings, reg=reg, cands=cands, loader=lambda s, e: checked)
    t2 = pq.read_table(path)
    cols = [c for c in t1.column_names if c != "created_at"]
    assert t1.select(cols).equals(t2.select(cols)) and again.published == "champion"
    pr.predict(cfg, settings=settings, reg=reg, cands={}, loader=lambda s, e: checked)  # lần sau hỏng → fallback
    t3 = pq.read_table(path).to_pandas()
    assert set(t3["model_alias"]) == {"fallback"}  # không còn dòng champion/challenger cũ của cùng ngày
    man = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))
    assert man["published"] == "fallback" and man["sinks"]["parquet"] == str(path)
    assert not list(path.parent.glob("*.tmp"))


def test_delta_thay_ca_ngay_giu_ngay_khac(cfg, reg, checked, tmp_path):
    from deltalake import DeltaTable

    ds = reg.dataset(rec.DATASET)
    uri = str(tmp_path / "price_predictions")
    champ = run(cfg, reg, checked, {"champion": cand("champion", har_model())})
    d = champ.prediction_date.isoformat()
    old = run(cfg, reg, checked, {}, prediction_date=date(2026, 12, 31)).records
    assert sinks.write_delta(ds, old, uri, "2026-12-31") == len(old)
    sinks.write_delta(ds, champ.records, uri, d)
    sinks.write_delta(ds, run(cfg, reg, checked, {}).records, uri, d)  # chạy lại ra fallback
    df = DeltaTable(uri).to_pandas()
    per_day = df.groupby(df["prediction_date"].astype(str))["model_alias"].agg(set).to_dict()
    assert per_day == {d: {"fallback"}, "2026-12-31": {"fallback"}}
    assert len(df) == 2 * len(old)


class FakeColl:
    def __init__(self):
        self.docs: dict[str, dict] = {}

    def bulk_write(self, ops):
        for op in ops:
            self.docs[op._filter["_id"]] = dict(op._doc)

    def delete_many(self, flt):
        keep = set(flt["_id"]["$nin"])
        gone = [k for k, v in self.docs.items() if v["prediction_date"] == flt["prediction_date"] and k not in keep]
        for k in gone:
            del self.docs[k]
        return Ns(deleted_count=len(gone))


class FakeMongo:
    def __init__(self):
        self.colls: dict[str, FakeColl] = {}

    def __getitem__(self, db):
        return _Db(self, db)


class _Db:
    def __init__(self, client, db):
        self.client, self.db = client, db

    def __getitem__(self, coll):
        return self.client.colls.setdefault(f"{self.db}.{coll}", FakeColl())


def test_mongo_upsert_roi_xoa_dong_cu_cung_ngay(cfg, reg, checked, settings, lgbm):
    ds = reg.dataset(rec.DATASET)
    client = FakeMongo()
    cands = {"champion": cand("champion", har_model()), "challenger": cand("challenger", lgbm, "2", kind="lgbm")}
    full = run(cfg, reg, checked, cands)
    d = full.prediction_date.isoformat()
    other = run(cfg, reg, checked, {}, prediction_date=date(2026, 12, 31)).records
    sinks.write_mongo(settings, ds, other, "2026-12-31", client=client)
    n = sinks.write_mongo(settings, ds, full.records, d, client=client)
    assert n == {"upserted": len(full.records), "deleted": 0}
    fb = run(cfg, reg, checked, {}).records
    n = sinks.write_mongo(settings, ds, fb, d, client=client)
    # khoá chính khác (model_version) nên mọi dòng cũ của ngày đó bị xoá
    assert n == {"upserted": len(fb), "deleted": len(full.records)}
    docs = list(client.colls["serving_batch.predictions"].docs.values())
    assert {(x["prediction_date"], x["model_alias"]) for x in docs} == {(d, "fallback"), ("2026-12-31", "fallback")}
    x = docs[0]
    assert isinstance(x["prediction_date"], str) and isinstance(x["created_at"], datetime)
    assert x["_id"] == f"{x['symbol']}|{x['prediction_date']}|fallback"


def test_mongo_khong_co_uri_thi_bo_qua(reg, settings, monkeypatch):
    monkeypatch.delenv(settings["serving"]["mongo"]["uri_env"], raising=False)
    assert sinks.write_mongo(settings, reg.dataset(rec.DATASET), [{"symbol": "AAA"}], "2026-12-21") == {
        "upserted": 0,
        "deleted": 0,
    }


# --- CLI ----------------------------------------------------------------------------------------------------------


def test_cli_ma_thoat(monkeypatch):
    def boom(*a, **k):
        raise pr.PredictError("fallback naive cũng hỏng")

    monkeypatch.setattr(pr, "predict", boom)
    assert pr.main(["--no-registry", "--sink", "parquet"]) == 1
