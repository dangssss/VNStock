"""T072 — vnstock_ml.tracking.registry: alias @challenger / @champion / @previous, promote qua cổng, rollback.

Hai lớp test:

- **Client giả** (:class:`FakeClient`): điều kiện từ chối của từng bước, tag bản ghi duyệt, và thứ tự ghi alias (log
  T072 mục 1.2: promote đặt ``@previous`` trước ``@champion``; rollback chuyển ``@champion`` trước khi xoá
  ``@previous``).
- **MLflow thật** (sqlite tạm, cùng loại backend với server dev), chạy qua CLI ``train registry``: tiêu chí xong của
  T072, "rollback chạy được không train lại". Nạp ``models:/<tên>@champion`` trước và sau rollback, đếm run.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as Ns

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from vnstock_ml.tracking import registry as rg
from vnstock_ml.tracking.registry import GateRecord, RegistryError

NAME = "vnstock-volatility"
DV, FSV = "sha256:" + "a" * 64, "v1-01f8bd04"
SHA = "b" * 40
PR = "https://github.com/sonkd/VNStock/pull/60"


def run_tags(model: str, commit: str = SHA, fold: str = "all") -> dict:
    return {
        "data_version": DV,
        "feature_set_version": FSV,
        "git_commit": commit,
        "fold": fold,
        "model": model,
        "run_kind": "baseline",
        "role": "test",
    }


class FakeClient:
    """Đủ phần API ``MlflowClient`` mà registry.py dùng; ghi lại mọi lệnh ghi theo thứ tự vào ``calls``."""

    def __init__(self, runs: dict[str, dict], logged: dict[str, int] | None = None, artifacts=None):
        self.runs = runs
        self.logged = logged or dict.fromkeys(runs, 1)
        self.artifacts = artifacts or {}
        self.models: dict[str, dict] = {}
        self.calls: list[tuple] = []

    # runs
    def get_run(self, run_id):
        return Ns(info=Ns(run_id=run_id, experiment_id="1"), data=Ns(tags=self.runs[run_id]))

    def search_logged_models(self, experiment_ids, filter_string):
        rid = re.search(r"'(.+)'", filter_string).group(1)
        return [Ns(model_id=f"m-{rid}-{i}") for i in range(self.logged.get(rid, 0))]

    def download_artifacts(self, run_id, path, dst):
        if (run_id, path) not in self.artifacts:
            raise MlflowException(f"không có {path}")
        out = Path(dst) / Path(path).name
        out.write_text(self.artifacts[(run_id, path)], encoding="utf-8")
        return str(out)

    # registry
    def _m(self, name):
        if name not in self.models:
            raise MlflowException("không có", error_code=RESOURCE_DOES_NOT_EXIST)
        return self.models[name]

    def get_registered_model(self, name):
        return Ns(aliases=dict(self._m(name)["aliases"]))

    def search_model_versions(self, filter_string):
        name = re.search(r"'(.+)'", filter_string).group(1)
        vs = self._m(name)["versions"]
        return [Ns(version=v, run_id=d["run_id"], tags=dict(d["tags"])) for v, d in vs.items()]

    def create_registered_model(self, name, description=None):
        self.calls.append(("create_model", name))
        self.models[name] = {"aliases": {}, "versions": {}}

    def create_model_version(self, name, source, run_id, tags, model_id):
        vs = self._m(name)["versions"]
        v = str(len(vs) + 1)
        vs[v] = {"run_id": run_id, "tags": dict(tags), "source": source, "model_id": model_id}
        self.calls.append(("create_version", v))
        return Ns(version=v)

    def set_registered_model_alias(self, name, alias, version):
        self.calls.append(("set_alias", alias, str(version)))
        self._m(name)["aliases"][alias] = str(version)

    def delete_registered_model_alias(self, name, alias):
        self.calls.append(("del_alias", alias))
        del self._m(name)["aliases"][alias]

    def set_model_version_tag(self, name, version, key, value):
        self.calls.append(("tag", str(version), key))
        self._m(name)["versions"][str(version)]["tags"][key] = value

    # tiện cho test
    def aliases(self, name=NAME):
        return dict(self._m(name)["aliases"])

    def tags(self, version, name=NAME):
        return self._m(name)["versions"][str(version)]["tags"]


def gate(cand: str, model: str, *, champion: str | None = None, first: bool = False, allowed: bool = True, **kw):
    base = {
        "run_id": f"gate-{cand}",
        "run_kind": "governance",
        "git_commit": SHA,
        "model": model,
        "candidate_run_id": cand,
        "decision": "cho qua" if allowed else "từ chối",
        "allowed": allowed,
        "first_champion": first,
        "registry_champion": champion,
        "failed": () if allowed else ("G3",),
    }
    return GateRecord(**(base | kw))


@pytest.fixture
def two_runs() -> FakeClient:
    return FakeClient({"r1": run_tags("harlog_pool_wls_w250"), "r2": run_tags("lgbm", commit=SHA + "-dirty")})


def with_champion(c: FakeClient) -> FakeClient:
    """r1 = champion đầu tiên (HAR-log), r2 = challenger."""
    rg.register(c, NAME, "r1")
    rg.promote(c, NAME, "1", gate("r1", "harlog_pool_wls_w250", first=True), "dev: kiểm thử", strict=False)
    rg.register(c, NAME, "r2")
    return c


# --- register -----------------------------------------------------------------------------------------------------


def test_register_tao_model_va_gan_challenger(two_runs):
    c = two_runs
    res = rg.register(c, NAME, "r1")
    assert res == rg.RegisterResult("1", True, ())
    assert c.calls[:2] == [("create_model", NAME), ("create_version", "1")]
    assert c.aliases() == {"challenger": "1"}
    t = c.tags(1)
    assert t["status"] == "candidate" and t["model"] == "harlog_pool_wls_w250"
    assert (t["data_version"], t["feature_set_version"], t["git_commit"]) == (DV, FSV, SHA)
    v = c.models[NAME]["versions"]["1"]
    assert v["source"] == "models:/m-r1-0" and v["model_id"] == "m-r1-0"  # trỏ tới model đã log, không copy


def test_register_lai_cung_run_khong_tao_them(two_runs):
    c = two_runs
    rg.register(c, NAME, "r1")
    n = len(c.calls)
    assert rg.register(c, NAME, "r1") == rg.RegisterResult("1", False)
    assert len(c.calls) == n  # không ghi gì


def test_register_challenger_moi_cho_ban_cu_nghi(two_runs):
    c = two_runs
    rg.register(c, NAME, "r1")
    res = rg.register(c, NAME, "r2")
    assert res == rg.RegisterResult("2", True, ("1",))
    assert c.aliases() == {"challenger": "2"}
    assert c.tags(1)["status"] == "retired" and "challenger mới" in c.tags(1)["retired_reason"]
    assert c.tags(2)["git_commit"].endswith("-dirty")  # challenger được phép dirty; cổng chặn ở promote


# --- T083: train tuần chỉ thay @challenger khi đã chấm bóng đủ ngày ---------------------------------------------------


def _challenger(registered_at: str, **tags) -> rg.RegistryView:
    t = run_tags("lgbm") | {"registered_at": registered_at} | tags
    return rg.RegistryView(NAME, True, (rg.VersionInfo("2", "r2", ("challenger",), t),))


NEW_DATA = run_tags("lgbm") | {"data_version": "delta:gold.bars_1d@v43"}
SUNDAY = datetime(2026, 12, 5, 20, 12, tzinfo=UTC)  # 03:12 Chủ nhật 06/12 giờ Việt Nam


@pytest.mark.parametrize(
    ("now", "held"),
    [
        (SUNDAY + timedelta(days=7), "mới chấm bóng 7 ngày, cần 21"),
        (SUNDAY + timedelta(days=14), "mới chấm bóng 14 ngày, cần 21"),
        (SUNDAY + timedelta(days=21, minutes=-9), None),  # chạy nhanh hơn 9 phút: vẫn là đủ 21 ngày lịch
        (SUNDAY + timedelta(days=28), None),
    ],
)
def test_hold_theo_ngay_lich(now, held):
    reason = rg.hold_reason(_challenger(SUNDAY.isoformat()), NEW_DATA, 21, now)
    assert reason is None if held is None else held in reason


def test_hold_khong_co_challenger_thi_dang_ky():
    empty = rg.RegistryView(NAME, False)
    champion_only = rg.RegistryView(NAME, True, (rg.VersionInfo("1", "r1", ("champion",), run_tags("lgbm")),))
    assert rg.hold_reason(empty, NEW_DATA, 21) is None
    assert rg.hold_reason(champion_only, NEW_DATA, 21) is None


def test_khong_giu_challenger_khac_bo_feature():
    """T080: đổi feature_set_version thì predict thôi chấm challenger cũ (check_fsv) — giữ nó 14 ngày là chờ suông."""
    fresh = _challenger(SUNDAY.isoformat())
    assert "mới chấm bóng 1 ngày" in rg.hold_reason(fresh, NEW_DATA, 21, SUNDAY + timedelta(days=1))
    new_fsv = NEW_DATA | {"feature_set_version": "v1-4c9e186d"}
    assert rg.hold_reason(fresh, new_fsv, 21, SUNDAY + timedelta(days=1)) is None


def test_hold_khi_train_lai_y_het():
    late = SUNDAY + timedelta(days=60)
    same = _challenger(SUNDAY.isoformat())
    assert "cùng dữ liệu, feature và commit" in rg.hold_reason(same, run_tags("lgbm"), 21, late)
    dirty = _challenger(SUNDAY.isoformat(), git_commit=SHA + "-dirty")
    assert rg.hold_reason(dirty, run_tags("lgbm", commit=SHA + "-dirty"), 21, late) is None


def test_register_khong_cho_ban_dang_la_champion_nghi(two_runs):
    c = with_champion(two_runs)  # v1 champion, v2 challenger
    c.runs["r3"], c.logged["r3"] = run_tags("lgbm"), 1
    rg.register(c, NAME, "r3")
    assert c.aliases() == {"champion": "1", "challenger": "3"}
    assert c.tags(1)["status"] == "approved" and c.tags(2)["status"] == "retired"


@pytest.mark.parametrize(
    ("tags", "n_models", "msg"),
    [
        (run_tags("lgbm", fold="0"), 1, "không phải run cha"),
        (run_tags("lgbm", commit="abc"), 1, "git_commit sai định dạng"),
        ({k: v for k, v in run_tags("lgbm").items() if k != "model"}, 1, "thiếu tag model"),
        (run_tags("lgbm"), 0, "cần đúng 1 model"),
        (run_tags("lgbm"), 2, "cần đúng 1 model"),
    ],
)
def test_register_tu_choi(tags, n_models, msg):
    c = FakeClient({"r": tags}, {"r": n_models})
    with pytest.raises(RegistryError, match=msg):
        rg.register(c, NAME, "r")
    assert c.calls == []


# --- promote ------------------------------------------------------------------------------------------------------


def test_promote_champion_dau_tien(two_runs):
    c = two_runs
    rg.register(c, NAME, "r1")
    res = rg.promote(c, NAME, "1", gate("r1", "harlog_pool_wls_w250", first=True), "dev: kiểm thử", strict=False)
    assert res == rg.PromoteResult("1", None, ())
    assert c.aliases() == {"champion": "1"}  # gỡ @challenger, chưa có @previous
    t = c.tags(1)
    assert (t["status"], t["approval"], t["gate_run_id"], t["gate_git_commit"]) == (
        "approved",
        "dev: kiểm thử",
        "gate-r1",
        SHA,
    )
    assert "promoted_at" in t


def test_promote_dat_previous_truoc_champion(two_runs):
    c = with_champion(two_runs)
    c.calls.clear()
    res = rg.promote(c, NAME, "2", gate("r2", "lgbm", champion="harlog_pool_wls_w250"), PR, strict=True)
    assert res == rg.PromoteResult("2", "1", ())
    assert c.aliases() == {"champion": "2", "previous": "1"}
    alias_calls = [x for x in c.calls if x[0] != "tag"]
    assert alias_calls == [("set_alias", "previous", "1"), ("set_alias", "champion", "2"), ("del_alias", "challenger")]
    first_alias = c.calls.index(("set_alias", "previous", "1"))
    assert all(x[0] == "tag" and x[1] == "2" for x in c.calls[:first_alias])  # bản ghi duyệt trước khi dời alias
    assert c.tags(1)["status"] == "approved" and "demoted_at" in c.tags(1)


def test_promote_lan_ba_cho_previous_cu_nghi(two_runs):
    c = with_champion(two_runs)
    rg.promote(c, NAME, "2", gate("r2", "lgbm", champion="harlog_pool_wls_w250"), "dev", strict=False)
    c.runs["r3"], c.logged["r3"] = run_tags("lgbm"), 1
    rg.register(c, NAME, "r3")
    res = rg.promote(c, NAME, "3", gate("r3", "lgbm", champion="lgbm"), "dev", strict=False)
    assert res == rg.PromoteResult("3", "2", ("1",))
    assert c.aliases() == {"champion": "3", "previous": "2"}
    assert c.tags(1)["status"] == "retired" and "hết chỗ @previous" in c.tags(1)["retired_reason"]


@pytest.mark.parametrize(
    ("version", "g", "approval", "strict", "msg"),
    [
        ("9", {}, "dev", False, "không có version 9"),
        ("1", {}, "dev", False, "đang là @champion"),
        ("2", {"run_kind": "baseline"}, "dev", False, "không phải run cổng"),
        ("2", {"allowed": False}, "dev", False, "cổng không cho qua"),
        ("2", {"candidate_run_id": "r9"}, "dev", False, "cổng chạy cho run r9"),
        ("2", {"model": "spark_gbt"}, "dev", False, "cổng chạy cho mô hình 'spark_gbt'"),
        ("2", {"registry_champion": None}, "dev", False, "registry đã đổi từ lúc chạy cổng"),
        ("2", {"first_champion": True}, "dev", False, "chế độ champion đầu tiên nhưng registry đã có @champion"),
        ("2", {}, "  ", False, "thiếu approval"),
        ("2", {}, "dev: kiểm thử", True, "approval phải là URL PR"),
        ("2", {"git_commit": SHA + "-dirty"}, PR, True, "run cổng chạy trên code chưa commit"),
    ],
)
def test_promote_tu_choi(two_runs, version, g, approval, strict, msg):
    c = with_champion(two_runs)
    n = len(c.calls)
    gr = gate("r2", "lgbm", champion="harlog_pool_wls_w250") if version != "1" else gate("r1", "harlog_pool_wls_w250")
    gr = GateRecord(**(gr.__dict__ | g))
    with pytest.raises(RegistryError, match=re.escape(msg)):
        rg.promote(c, NAME, version, gr, approval, strict=strict)
    assert len(c.calls) == n  # từ chối thì không ghi gì
    assert c.aliases() == {"champion": "1", "challenger": "2"}


def test_dev_cho_phep_ghi_chu_va_cong_dirty(two_runs):
    """Log T072 mục 1.3: chỉ hai chỗ này khác giữa dev và staging/prod; cổng vẫn phải cho qua."""
    c = with_champion(two_runs)
    g = gate("r2", "lgbm", champion="harlog_pool_wls_w250", git_commit=SHA + "-dirty")
    assert rg.promote_problems(rg.view(c, NAME), "2", g, "dev: chưa có PR", strict=False) == []
    assert len(rg.promote_problems(rg.view(c, NAME), "2", g, "dev: chưa có PR", strict=True)) == 2


# --- rollback -----------------------------------------------------------------------------------------------------


def test_rollback_khong_co_previous_thi_tu_choi(two_runs):
    c = with_champion(two_runs)
    n = len(c.calls)
    with pytest.raises(RegistryError, match="chưa có @previous"):
        rg.rollback(c, NAME, "QLIKE xấu đi")
    assert len(c.calls) == n


def test_rollback_doi_champion_truoc_roi_xoa_previous(two_runs):
    c = with_champion(two_runs)
    rg.promote(c, NAME, "2", gate("r2", "lgbm", champion="harlog_pool_wls_w250"), "dev", strict=False)
    c.calls.clear()
    res = rg.rollback(c, NAME, "QLIKE trượt 20 phiên xấu đi")
    assert res == rg.RollbackResult("1", "2", False)
    assert c.aliases() == {"champion": "1"}
    assert [x for x in c.calls if x[0] != "tag"] == [("set_alias", "champion", "1"), ("del_alias", "previous")]
    assert c.tags(2)["status"] == "retired" and c.tags(2)["retired_reason"] == "rollback: QLIKE trượt 20 phiên xấu đi"
    assert c.tags(1)["status"] == "approved" and "restored_at" in c.tags(1)
    with pytest.raises(RegistryError, match="chưa có @previous"):  # không rollback được lần hai
        rg.rollback(c, NAME, "lần hai")


def test_rollback_bi_ngat_chay_lai_chi_xoa_previous(two_runs):
    c = with_champion(two_runs)
    rg.promote(c, NAME, "2", gate("r2", "lgbm", champion="harlog_pool_wls_w250"), "dev", strict=False)
    c.set_registered_model_alias(NAME, "champion", "1")  # mô phỏng bị ngắt sau bước đầu của rollback
    c.calls.clear()
    assert rg.rollback(c, NAME, "chạy lại") == rg.RollbackResult("1", None, True)
    assert c.calls == [("del_alias", "previous")]
    assert c.aliases() == {"champion": "1"}


def test_rollback_can_ly_do(two_runs):
    with pytest.raises(RegistryError, match="thiếu lý do"):
        rg.rollback(with_champion(two_runs), NAME, " ")


# --- cho nghỉ version khi đổi bộ feature (T080) -------------------------------------------------------------------

NEW_FSV = "v1-4c9e186d"


def test_retire_stale_bo_moi_alias_cua_bo_feature_cu(two_runs):
    c = with_champion(two_runs)
    c.calls.clear()
    assert rg.retire_stale(c, NAME, NEW_FSV, "đăng ký lại trên bộ mới") == ("1", "2")
    assert c.aliases() == {}
    for v in ("1", "2"):
        assert c.tags(v)["status"] == "retired" and "retired_at" in c.tags(v)
        assert c.tags(v)["retired_reason"] == f"feature_set_version {FSV} ≠ {NEW_FSV}: đăng ký lại trên bộ mới"
    # ghi tag trước, bỏ alias sau (bị ngắt giữa chừng thì không còn alias trỏ vào bản chưa ghi lý do)
    first_del = next(i for i, x in enumerate(c.calls) if x[0] == "del_alias")
    assert all(x[0] == "tag" for x in c.calls[:first_del])
    assert c.tags(1)["approval"]  # bản ghi duyệt cũ còn nguyên


def test_retire_stale_khong_dong_version_cung_bo_feature(two_runs):
    c = with_champion(two_runs)
    before = (c.aliases(), {v: dict(c.tags(v)) for v in ("1", "2")})
    assert rg.retire_stale(c, NAME, FSV, "không có gì để làm") == ()
    assert (c.aliases(), {v: dict(c.tags(v)) for v in ("1", "2")}) == before


def test_retire_stale_bi_ngat_chay_lai_bo_not_alias(two_runs):
    c = with_champion(two_runs)
    rg._retire(c, NAME, "1", "đã ghi trước khi bị ngắt")
    assert rg.retire_stale(c, NAME, NEW_FSV, "chạy lại") == ("1", "2")
    assert c.aliases() == {}
    assert c.tags(1)["retired_reason"] == "đã ghi trước khi bị ngắt"  # không ghi đè lý do đã có
    assert rg.retire_stale(c, NAME, NEW_FSV, "lần ba") == ()


def test_retire_stale_can_ly_do(two_runs):
    with pytest.raises(RegistryError, match="thiếu lý do"):
        rg.retire_stale(with_champion(two_runs), NAME, NEW_FSV, "  ")


def test_sau_retire_stale_har_moi_di_lai_luong_champion_dau_tien(two_runs):
    c = with_champion(two_runs)
    rg.retire_stale(c, NAME, NEW_FSV, "đổi bộ feature")
    c.runs["r3"] = run_tags("harlog_pool_wls_w250") | {"feature_set_version": NEW_FSV}
    c.logged["r3"] = 1
    assert rg.register(c, NAME, "r3") == rg.RegisterResult("3", True, ())
    res = rg.promote(c, NAME, "3", gate("r3", "harlog_pool_wls_w250", first=True), "dev: ghi chú", strict=False)
    assert res == rg.PromoteResult("3", None, ())
    assert c.aliases() == {"champion": "3"}  # không có @previous trỏ về bản không chấm được


# --- đọc cổng, in bảng --------------------------------------------------------------------------------------------


def test_load_gate_doc_tag_va_json():
    tags = run_tags("lgbm") | {"run_kind": "governance", "candidate_run_id": "r2", "gate_decision": "từ chối"}
    payload = {"model": "lgbm", "decision": "từ chối", "allowed": False, "first_champion": False, "failed": ["G3"]}
    payload["registry"] = {"champion": "harlog_pool_wls_w250", "previous": None, "source": "mlflow"}
    c = FakeClient({"g": tags}, artifacts={("g", "governance/gate_lgbm.json"): json.dumps(payload)})
    g = rg.load_gate(c, "g")
    assert (g.run_kind, g.candidate_run_id, g.allowed, g.failed) == ("governance", "r2", False, ("G3",))
    assert g.registry_champion == "harlog_pool_wls_w250"
    payload |= {"allowed": True, "decision": "cho qua"}  # JSON nói cho qua nhưng tag nói từ chối → không tin
    c.artifacts[("g", "governance/gate_lgbm.json")] = json.dumps(payload)
    assert rg.load_gate(c, "g").allowed is False


def test_load_gate_thieu_artifact():
    c = FakeClient({"g": run_tags("lgbm") | {"run_kind": "governance"}})
    with pytest.raises(RegistryError, match="không có governance/gate_lgbm.json"):
        rg.load_gate(c, "g")


def test_view_va_bang(two_runs):
    c = FakeClient({})
    assert rg.view(c, NAME).exists is False
    assert "chưa đăng ký" in rg.format_view(rg.view(c, NAME))
    v = rg.view(with_champion(two_runs), NAME)
    assert (v.by_alias("champion").version, v.by_alias("challenger").version, v.by_alias("previous")) == (
        "1",
        "2",
        None,
    )
    text = rg.format_view(v)
    assert "@champion" in text and "@challenger" in text and "dev: kiểm thử" in text and "-dirty" in text


# --- MLflow thật, qua CLI ----------------------------------------------------------------------------------------


class Const(mlflow.pyfunc.PythonModel):
    """Model trả hằng số: phân biệt bản nào đang được nạp qua alias."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, context, model_input, params=None):  # noqa: ARG002
        return np.full(len(model_input), self.value)


@pytest.fixture
def store(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("VNSTOCK__ML__TRACKING_URI", uri)
    monkeypatch.setenv("VNSTOCK_ENV", "dev")
    mlflow.set_tracking_uri(uri)
    exp = mlflow.create_experiment("t072", artifact_location=(tmp_path / "art").as_uri())
    yield mlflow.MlflowClient(), exp
    mlflow.set_tracking_uri(None)


def _log(exp: str, model: str, value: float) -> str:
    with mlflow.start_run(experiment_id=exp, tags=run_tags(model)) as r:
        mlflow.pyfunc.log_model(name=model, python_model=Const(value))
    return r.info.run_id


def _gate(exp: str, model: str, cand: str, *, champion: str | None, first: bool) -> str:
    tags = run_tags(model) | {"run_kind": "governance", "candidate_run_id": cand, "gate_decision": "cho qua"}
    payload = {"model": model, "decision": "cho qua", "allowed": True, "first_champion": first, "failed": []}
    payload["registry"] = {"champion": champion, "previous": None, "source": "mlflow"}
    with mlflow.start_run(experiment_id=exp, tags=tags) as r:
        mlflow.log_text(json.dumps(payload), f"governance/gate_{model}.json")
    return r.info.run_id


def test_rollback_that_khong_train_lai(store, capsys):
    """Tiêu chí xong của T072: sau rollback, ``@champion`` nạp lại đúng model cũ; không thêm run nào."""
    from vnstock_ml.train import main

    client, exp = store
    r1, r2 = _log(exp, "harlog_pool_wls_w250", 1.0), _log(exp, "lgbm", 2.0)
    g1 = _gate(exp, "harlog_pool_wls_w250", r1, champion=None, first=True)
    g2 = _gate(exp, "lgbm", r2, champion="harlog_pool_wls_w250", first=False)
    x = pd.DataFrame({"cc5": [0.02, 0.03]})

    def champion() -> float:
        return float(mlflow.pyfunc.load_model(f"models:/{NAME}@champion").predict(x)[0])

    def aliases() -> dict[str, str]:  # sqlite trả version dạng int
        return {k: str(v) for k, v in client.get_registered_model(NAME).aliases.items()}

    main(["registry", "register", "--run", r1])
    main(["registry", "promote", "--version", "1", "--gate-run", g1, "--approval", "dev: test"])
    main(["registry", "register", "--run", r2])
    with pytest.raises(SystemExit, match="registry đã đổi từ lúc chạy cổng"):  # dùng nhầm cổng của lần trước
        main(["registry", "promote", "--version", "2", "--gate-run", g1, "--approval", "dev: test"])
    main(["registry", "promote", "--version", "2", "--gate-run", g2, "--approval", "dev: test"])
    assert aliases() == {"champion": "2", "previous": "1"}
    assert champion() == 2.0

    n_runs = len(client.search_runs([exp]))
    main(["registry", "rollback", "--reason", "kiểm thử rollback"])
    assert aliases() == {"champion": "1"}
    assert champion() == 1.0  # đúng model của run r1, nạp từ artifact cũ
    assert len(client.search_runs([exp])) == n_runs  # không train, không ghi run mới
    v2 = client.get_model_version(NAME, "2")
    assert v2.tags["status"] == "retired" and v2.tags["retired_reason"] == "rollback: kiểm thử rollback"
    with pytest.raises(SystemExit, match="chưa có @previous"):
        main(["registry", "rollback", "--reason", "lần hai"])
    out = capsys.readouterr().out
    assert "@champion" in out and "retired" in out


def test_train_tuan_dang_ky_roi_giu_challenger(store, monkeypatch, capsys, tmp_path):
    """T083, CLI ``train challenger``: lần đầu thành ``@challenger``; lần sau có dữ liệu mới nhưng bản cũ chưa đủ 21
    ngày thì chỉ ghi run. ``@champion`` không đổi. Mốc chạy với ``log_mlflow=False``."""
    from vnstock_ml.train import main
    from vnstock_ml.training import challenger

    client, exp = store
    r_har = _log(exp, "harlog_pool_wls_w250", 1.0)
    main(["registry", "register", "--run", r_har])
    g = _gate(exp, "harlog_pool_wls_w250", r_har, champion=None, first=True)
    main(["registry", "promote", "--version", "1", "--gate-run", g, "--approval", "dev: test"])
    calls = []
    monkeypatch.setattr(challenger, "run_baselines", lambda cfg, out, **kw: calls.append((out.name, kw)))

    def fake_lgbm(cfg, out, base):
        run = _log(exp, "lgbm", float(len(calls)))
        client.set_tag(run, "data_version", f"delta:gold.bars_1d@v{len(calls)}")
        calls.append((out.name, base.name))
        return {"run_ids": {"test": run}}

    monkeypatch.setattr(challenger, "run_lgbm", fake_lgbm)

    def aliases() -> dict[str, str]:
        return {k: str(v) for k, v in client.get_registered_model(NAME).aliases.items()}

    main(["challenger", "--work", str(tmp_path / "w")])
    assert calls == [("baselines", {"log_mlflow": False}), ("lgbm", "baselines")]
    assert aliases() == {"champion": "1", "challenger": "2"}
    main(["challenger", "--work", str(tmp_path / "w")])
    assert aliases() == {"champion": "1", "challenger": "2"}
    out = capsys.readouterr().out
    assert "→ đăng ký version 2" in out and "→ giữ challenger cũ: @challenger (version 2) mới chấm bóng 0 ngày" in out
    decided = {r.data.tags.get("challenger_decision", "") for r in client.search_runs([exp])}
    assert "đăng ký version 2" in decided and any("mới chấm bóng 0 ngày" in d for d in decided)


def test_train_tuan_dung_ngay_khi_mlflow_loi(monkeypatch, tmp_path):
    """Server lỗi thì dừng trước khi train, không để train vài phút rồi mới biết."""
    from vnstock_ml.config import load_config
    from vnstock_ml.training import challenger

    monkeypatch.setattr(rg, "view", lambda *a: (_ for _ in ()).throw(ConnectionError("MLflow tắt")))
    monkeypatch.setattr(challenger, "run_baselines", lambda *a, **k: pytest.fail("không được train"))
    with pytest.raises(ConnectionError):
        challenger.run_challenger(load_config(), tmp_path)
