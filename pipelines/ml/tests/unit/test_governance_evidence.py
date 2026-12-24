"""T071 — phần đọc MLflow của vnstock_ml.governance.evidence, bằng client giả (không cần server MLflow).

Hai hàm này quyết định G3 (tìm run ứng viên) và G6/G8 (champion, previous) nên được test riêng; phần đọc bảng CSV
chạy trên dữ liệu thật ở stage ``train governance`` (log T071 mục 2).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as Ns

import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_DOES_NOT_EXIST

from vnstock_ml.governance import RegistryState
from vnstock_ml.governance.evidence import find_run, registry_state, tables_mismatch
from vnstock_ml.governance.evidence_lgbm import LgbmEvidence

DV, FSV = "sha256:" + "a" * 64, "v1-01f8bd04"


def run(rid: str, qlike: float, commit: str = "0" * 40) -> Ns:
    tags = {"git_commit": commit, "data_version": DV, "feature_set_version": FSV}
    return Ns(info=Ns(run_id=rid), data=Ns(metrics={"qlike": qlike}, tags=tags))


class FakeRuns:
    def __init__(self, runs):
        self.runs, self.filters = runs, []

    def search_runs(self, exp_ids, filter_string, order_by, max_results):
        self.filters.append(filter_string)
        return self.runs


def test_find_run_khop_qlike_toi_1e12_va_loc_lineage():
    c = FakeRuns([run("moi_khac_so", 0.57796), run("dung", 0.5843588953383544), run("cu", 0.5843588953383544)])
    got = find_run(
        c,
        "1",
        model="lgbm",
        run_kind="candidate",
        role="test",
        data_version=DV,
        feature_set_version=FSV,
        qlike=0.58435889533835,
    )
    assert got["run_id"] == "dung"  # run mới nhất có đúng QLIKE, bỏ run mới hơn nhưng khác số
    f = c.filters[0]
    for part in (
        "tags.model = 'lgbm'",
        "tags.run_kind = 'candidate'",
        "tags.role = 'test'",
        "tags.fold = 'all'",
        f"tags.data_version = '{DV}'",
        f"tags.feature_set_version = '{FSV}'",
    ):
        assert part in f
    assert (
        find_run(
            c,
            "1",
            model="lgbm",
            run_kind="candidate",
            role="test",
            data_version=DV,
            feature_set_version=FSV,
            qlike=0.5843589,
        )
        is None
    )  # lệch 5e−8: không nhận


def test_find_run_khong_qlike_lay_run_moi_nhat():
    c = FakeRuns([run("a", 1.0, "1" * 40 + "-dirty"), run("b", 2.0)])
    got = find_run(c, "1", model="lgbm", run_kind="stability", role="test", data_version=DV, feature_set_version=FSV)
    assert got == {"run_id": "a", "git_commit": "1" * 40 + "-dirty", "data_version": DV, "feature_set_version": FSV}
    assert (
        find_run(FakeRuns([]), "1", model="lgbm", run_kind="x", role="test", data_version=DV, feature_set_version=FSV)
        is None
    )


class FakeRegistry:
    def __init__(self, aliases=None, err=None):
        self.aliases, self.err = aliases or {}, err

    def get_registered_model(self, name):
        if self.err is not None:
            raise MlflowException("x", error_code=self.err)
        return Ns(aliases=self.aliases)

    def get_model_version(self, name, version):
        tags = {"1": {"model": "harlog_pool_wls_w250"}, "2": {}}[version]
        return Ns(tags=tags, run_id=f"run{version}")

    def get_run(self, run_id):
        return Ns(data=Ns(tags={"model": "lgbm"}))


def test_registry_chua_co_model_la_rong():
    assert registry_state(FakeRegistry(err=RESOURCE_DOES_NOT_EXIST), "m") == RegistryState(None, None)


def test_registry_loi_khac_thi_bao_loi():
    with pytest.raises(MlflowException):
        registry_state(FakeRegistry(err=INTERNAL_ERROR), "m")


def test_registry_doc_ten_mo_hinh_theo_alias():
    st = registry_state(FakeRegistry({"champion": "1", "previous": "2"}), "m")
    assert st == RegistryState("harlog_pool_wls_w250", "lgbm")  # bản 2 không có tag model: lấy từ run nguồn
    assert registry_state(FakeRegistry({"champion": "1"}), "m") == RegistryState("harlog_pool_wls_w250", None)


class FakeArtifacts:
    """``download_artifacts`` ghi bảng giả vào thư mục đích như MLflow thật."""

    def __init__(self, tables: dict[str, pd.DataFrame]):
        self.tables = tables

    def download_artifacts(self, run_id, path, dst):
        name = path.removeprefix("tables/").removesuffix(".csv")
        if name not in self.tables:
            raise MlflowException("không có artifact", error_code=RESOURCE_DOES_NOT_EXIST)
        out = Path(dst) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        self.tables[name].to_csv(out, index=False)
        return str(out)


FOLDS = pd.DataFrame({"frame": ["val", "test", "stress"], "ratio": [0.9, 0.878, 1.494]})


@pytest.mark.parametrize(
    ("art", "local", "bad"),
    [
        (FOLDS[FOLDS["frame"] != "val"], FOLDS, []),  # run test chỉ ghi frame test + stress: so phần đó
        (FOLDS.assign(seconds=[1.0, 2.0, 3.0]), FOLDS.assign(seconds=[9.0, 9.0, 9.0]), []),  # thời gian chạy: bỏ
        (FOLDS.assign(ratio=[0.9, 0.878, 1.4940001]), FOLDS, ["folds.csv"]),  # lệch 1e−7 cũng là khác
        (FOLDS.iloc[[1]], FOLDS.iloc[[1, 1]], ["folds.csv"]),  # thừa dòng trong cùng frame
    ],
)
def test_doi_chieu_file_voi_bang_cua_run(tmp_path, art, local, bad):
    local.to_csv(tmp_path / "folds.csv", index=False)
    c = FakeArtifacts({"folds": art.reset_index(drop=True)})
    assert tables_mismatch(c, "r", tmp_path, {"folds.csv": "folds", "x.json": None}, tmp_path / "dl") == bad


def test_doi_chieu_run_thieu_bang_la_khac(tmp_path):
    FOLDS.to_csv(tmp_path / "folds.csv", index=False)
    got = tables_mismatch(FakeArtifacts({}), "r", tmp_path, {"folds.csv": "folds"}, tmp_path / "dl")
    assert got == ["folds.csv (run không có tables/folds.csv)"]


# --- T072: HAR-log ----------------------------------------------------------------------------------------------------

from vnstock_ml.governance.evidence import EvidenceDirs, Report, gather_reports  # noqa: E402
from vnstock_ml.governance.evidence_har import REPORTS_HAR, fold_skills, worst_fold  # noqa: E402


def test_bo_bao_cao_cua_har_log():
    """Log T072 mục 1.4: T052 + T063 + T065 + T066; run của T063, T065, T066 mang tag model = lgbm."""
    assert {n: r.task for n, r in REPORTS_HAR.items()} == {
        "baseline_val": "T052",
        "baseline_test": "T052",
        "inference_val": "T063",
        "inference_test": "T063",
        "calibration": "T065",
        "ranking": "T066",
    }
    assert {n for n, r in REPORTS_HAR.items() if r.run_model == "lgbm"} == {
        "inference_val",
        "inference_test",
        "calibration",
        "ranking",
    }
    assert REPORTS_HAR["baseline_val"].files["har_grid_val.csv"] == "har_grid_val"
    assert REPORTS_HAR["calibration"].files == {"calibration_mz.csv": "mz", "calibration_folds.csv": "folds"}


class FakeRunsArtifacts(FakeArtifacts):
    def __init__(self, tables):
        super().__init__(tables)
        self.filters = []

    def search_runs(self, exp_ids, filter_string, order_by, max_results):
        self.filters.append(filter_string)
        model = filter_string.split("tags.model = '")[1].split("'")[0]
        return [run(f"run-{model}", 0.6)]


def test_gather_reports_tim_run_theo_tag_cua_bao_cao(tmp_path):
    t = pd.DataFrame({"a": [1.0]})
    for d in ("x", "y"):
        (tmp_path / d).mkdir()
        t.to_csv(tmp_path / d / "t.csv", index=False)
    dirs = EvidenceDirs(baselines=tmp_path / "x", inference=tmp_path / "y")
    reports = {
        "rieng": Report("baselines", {"t.csv": "t"}, "baseline", "test", "T052"),
        "chung": Report("inference", {"t.csv": "t", "khong_co.csv": None}, "inference", "test", "T063", "lgbm"),
    }
    c = FakeRunsArtifacts({"t": t})
    look = {"model": "harlog_pool_wls_w250", "data_version": DV, "feature_set_version": FSV}
    refs, runs, bad = gather_reports(c, "1", dirs, reports, look, tmp_path / "dl")
    assert "tags.model = 'harlog_pool_wls_w250'" in c.filters[0] and "tags.run_kind = 'baseline'" in c.filters[0]
    assert "tags.model = 'lgbm'" in c.filters[1] and "tags.run_kind = 'inference'" in c.filters[1]
    assert runs["rieng"]["run_id"] == "run-harlog_pool_wls_w250" and runs["chung"]["run_id"] == "run-lgbm"
    assert refs["rieng"].files_ok and not refs["chung"].files_ok  # khong_co.csv thiếu trên đĩa
    assert bad == {"rieng": [], "chung": []}
    refs, runs, _ = gather_reports(None, None, dirs, reports, look, tmp_path / "dl2")  # không MLflow
    assert runs == {"rieng": None, "chung": None} and refs["rieng"].run_id is None


BY_FOLD = pd.DataFrame(
    {
        "fold": ["test0", "test0", "test1", "test1", "all", "all"],
        "model": ["har", "naive_cal"] * 3,
        "qlike": [0.6685, 0.7490, 0.5754, 0.6357, 0.62, 0.69],
    }
)


def test_skill_theo_fold_va_kiem_cheo_fold_te_nhat():
    fs = fold_skills(BY_FOLD)
    assert list(fs.index) == ["test0", "test1"]  # bỏ dòng all
    worst = 1 - 0.5754 / 0.6357
    assert fs.loc["test1", "skill"] == pytest.approx(worst, abs=1e-15)
    assert worst_fold(BY_FOLD, worst) == "test1"
    with pytest.raises(ValueError, match="không nhất quán"):  # bảng tổng và bảng theo fold lệch nhau
        worst_fold(BY_FOLD, worst + 1e-9)


@pytest.mark.parametrize(
    ("n_folds_top", "steady"),
    [
        ([6, 6, 6, 2, 1], 3),  # lần chạy 17/12: ba feature đầu nằm trong top 5 ở cả 6 fold
        ([6, 6, 5, 1, 6], 2),  # lần chạy 24/12: feature thứ ba trượt một fold; feature sau có đủ 6 cũng không tính
        ([5, 6, 6, 6, 6], 0),
    ],
)
def test_card_ghi_dung_hang_bat_dau_khong_on_dinh(n_folds_top, steady):
    ev = LgbmEvidence.__new__(LgbmEvidence)  # chỉ thử một câu của card, không cần đủ bảng T060-T067
    ev.src = Ns(csv=lambda *_: pd.DataFrame({"n_folds_top": n_folds_top}))
    ev.rank_stability = pd.DataFrame({"kendall_m": [6], "top": [5], "spearman_pairs_min": [0.3053]}, index=["feature"])
    text = ev._rank_limit()
    assert f"{steady} feature đứng đầu nằm trong top 5 ở mọi fold" in text
    assert f"từ hạng {steady + 1} trở xuống" in text and "0,31" in text
