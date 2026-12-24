"""Khung gom bằng chứng cho cổng duyệt và model card (T071, T072).

Đọc bảng do các bước trước của ``vnstock_ml.train`` ghi, tìm run tương ứng trong MLflow, rồi dựng:

- số cho cổng (:class:`~vnstock_ml.governance.policy.GateInput`, chưa có card);
- nội dung có số của từng mục card (các mục còn lại ở :func:`~vnstock_ml.governance.model_card.fixed_sections`);
- bảng nguồn số liệu (báo cáo → file → run → commit), cách xử lý rủi ro K10 của kế hoạch.

Phần chung ở :class:`ModelEvidence`; mỗi mô hình một lớp con (:mod:`.evidence_lgbm`, :mod:`.evidence_har`) khai báo cáo
bắt buộc, số của cổng và câu chữ từng mục.

- Thiếu file bắt buộc: báo lỗi và liệt kê file. Thiếu báo cáo thì không sinh được card, nên không có gì để duyệt.
- Thiếu run MLflow hoặc không đọc được registry: vẫn sinh card, để trống chỗ đó; cổng (G2, G3, G6, G8) trượt.
- File trên đĩa phải trùng bảng mà run được dẫn đã ghi (:func:`tables_mismatch`); khác thì G2 trượt.
"""

from __future__ import annotations

import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from vnstock_ml import artifacts
from vnstock_ml.config import MLConfig
from vnstock_ml.governance.policy import GateInput, RegistryState, ReportRef
from vnstock_ml.modeling.split import Fold
from vnstock_ml.tracking.registry import CHAMPION, PREVIOUS

#: Cột đo thời gian chạy: chạy lại cùng cấu hình cho kết quả trùng tới từng bit nhưng thời gian khác, nên không so.
TIMING_COLUMNS = ("seconds",)


@dataclass(frozen=True)
class EvidenceDirs:
    lgbm: Path = artifacts.LGBM
    baselines: Path = artifacts.BASELINES
    inference: Path = artifacts.INFERENCE
    stability: Path = artifacts.STABILITY
    calibration: Path = artifacts.CALIBRATION
    ranking: Path = artifacts.RANKING
    importance: Path = artifacts.IMPORTANCE
    ablation: Path = artifacts.ABLATION


@dataclass(frozen=True)
class Report:
    """Một báo cáo kiểm định: thư mục trong :class:`EvidenceDirs`, file bắt buộc → tên bảng run MLflow đã ghi làm
    artifact ``tables/<tên>.csv`` (``None`` = không có bảng tương ứng), và cách tìm run (``run_kind``, vai, task).

    ``run_model``: tag ``model`` của run; ``None`` = cùng mô hình ứng viên. Báo cáo của T063, T065, T066 là run
    ``model = lgbm`` nhưng có dòng của HAR-log (log T072 mục 1.4).
    """

    dir: str
    files: Mapping[str, str | None]
    run_kind: str
    role: str
    task: str
    run_model: str | None = None


@dataclass(frozen=True)
class Source:
    """Nơi lấy bằng chứng: bảng trên đĩa, lịch và fold của lần train, MLflow.

    ``client``: ``MlflowClient``; ``None`` = không đọc MLflow, khi đó G2 và G3 trượt.
    """

    cfg: MLConfig
    calendar: pd.Series  # phiên → ngày
    folds: Sequence[Fold]
    snapshot_version: str  # data_version của nến đang qua DQ gate
    client: Any = None
    registry: RegistryState | None = None
    dirs: EvidenceDirs = field(default_factory=EvidenceDirs)

    def path(self, folder: str, name: str) -> Path:
        return getattr(self.dirs, folder) / name

    def csv(self, folder: str, name: str) -> pd.DataFrame:
        return pd.read_csv(self.path(folder, name))

    def json(self, folder: str, name: str) -> Any:
        return artifacts.read_json(self.path(folder, name))

    def day(self, sess: int) -> str:
        return f"{self.calendar.iloc[int(sess)]:%d/%m/%Y}"

    def experiment_id(self) -> str | None:
        exp = None if self.client is None else self.client.get_experiment_by_name(self.cfg.experiment)
        return exp.experiment_id if exp else None


@dataclass
class Evidence:
    gate: GateInput
    sections: dict[str, str]
    lineage: dict[str, str]
    sources: list[list[str]]
    info: dict = field(default_factory=dict)


# --- MLflow ---------------------------------------------------------------------------------------------------------


def find_run(
    client,
    experiment_id: str,
    *,
    model: str,
    run_kind: str,
    role: str,
    data_version: str,
    feature_set_version: str,
    qlike: float | None = None,
) -> dict | None:
    """Run cha mới nhất khớp lineage; ``qlike``: chỉ nhận run có metric ``qlike`` trùng tới 1e−12 (run ứng viên)."""
    flt = (
        f"tags.model = '{model}' and tags.run_kind = '{run_kind}' and tags.role = '{role}' and tags.fold = 'all'"
        f" and tags.data_version = '{data_version}' and tags.feature_set_version = '{feature_set_version}'"
    )
    runs = client.search_runs(
        [experiment_id], filter_string=flt, order_by=["attributes.start_time DESC"], max_results=200
    )
    for r in runs:
        if qlike is not None and abs(r.data.metrics.get("qlike", float("nan")) - qlike) > 1e-12:
            continue
        tags = r.data.tags
        return {
            "run_id": r.info.run_id,
            "git_commit": tags.get("git_commit"),
            "data_version": tags.get("data_version"),
            "feature_set_version": tags.get("feature_set_version"),
        }
    return None


def registry_state(client, name: str) -> RegistryState:
    """Tên mô hình (tag ``model`` của run nguồn) đang giữ ``@champion`` / ``@previous``; registry rỗng → ``None``."""
    from mlflow.exceptions import MlflowException

    try:
        rm = client.get_registered_model(name)
    except MlflowException as e:
        if getattr(e, "error_code", "") == "RESOURCE_DOES_NOT_EXIST":
            return RegistryState(None, None)
        raise

    def model_of(alias: str) -> str | None:
        v = (rm.aliases or {}).get(alias)
        if v is None:
            return None
        mv = client.get_model_version(name, v)
        return mv.tags.get("model") or client.get_run(mv.run_id).data.tags.get("model")

    return RegistryState(model_of(CHAMPION), model_of(PREVIOUS))


def tables_mismatch(client, run_id: str, folder: Path, files: Mapping[str, str | None], dst: Path) -> list[str]:
    """File trên đĩa khác bảng mà run đã ghi (artifact ``tables/<tên>.csv``): trả tên các file khác; rỗng = khớp.

    Đây là cách xử lý rủi ro K10: số trong card đọc từ file trên đĩa, nên file phải đúng là bảng của run được dẫn.
    - Run vai ``test`` chỉ ghi các frame của nó (``test``, ``stress``); file trên đĩa gộp cả ``val``. Có cột
      ``frame`` thì chỉ so các frame có trong artifact.
    - Bỏ cột thời gian chạy (:data:`TIMING_COLUMNS`). Các cột còn lại so tuyệt đối (``check_exact``).
    """
    from mlflow.exceptions import MlflowException

    bad = []
    for local, art in files.items():
        if art is None:
            continue
        try:
            got = client.download_artifacts(run_id, f"tables/{art}.csv", str(dst))
        except (MlflowException, OSError):
            bad.append(f"{local} (run không có tables/{art}.csv)")
            continue
        a, b = pd.read_csv(folder / local), pd.read_csv(got)
        if "frame" in a.columns and "frame" in b.columns:
            a = a[a["frame"].isin(b["frame"].unique())].reset_index(drop=True)
        a, b = (d.drop(columns=[c for c in TIMING_COLUMNS if c in d.columns]) for d in (a, b))
        try:
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        except AssertionError:
            bad.append(local)
    return bad


def gather_reports(
    client, exp_id: str | None, dirs: EvidenceDirs, reports: Mapping[str, Report], look: Mapping[str, str], tmp: Path
) -> tuple[dict[str, ReportRef], dict[str, dict | None], dict[str, list[str] | None]]:
    """Mỗi báo cáo: file đủ chưa, run MLflow nào ghi nó, file có trùng bảng của run không (G2, rủi ro K10).

    ``look``: ``model``, ``data_version``, ``feature_set_version`` của ứng viên; ``Report.run_model`` thay ``model``.
    """
    refs: dict[str, ReportRef] = {}
    runs: dict[str, dict | None] = {}
    mismatch: dict[str, list[str] | None] = {}
    for name, rep in reports.items():
        folder = getattr(dirs, rep.dir)
        ok = all((folder / f).exists() for f in rep.files)
        run = None
        if exp_id is not None:
            want = {**look, "model": rep.run_model or look["model"]}
            run = find_run(client, exp_id, run_kind=rep.run_kind, role=rep.role, **want)
        runs[name] = run
        bad = None if run is None else tables_mismatch(client, run["run_id"], folder, rep.files, tmp / name)
        mismatch[name] = bad
        refs[name] = ReportRef(
            ok,
            run and run["run_id"],
            run and run["data_version"],
            run and run["feature_set_version"],
            None if bad is None else tuple(bad),
        )
    return refs, runs, mismatch


def _source_row(name: str, task: str, files: str, run: dict | None, bad: list[str] | None) -> list[str]:
    """Một dòng của bảng "Nguồn số liệu" trong card."""
    if run is None:
        return [name, task, files, "không tìm thấy", "–", "–"]
    c = run["git_commit"] or ""
    check = "–" if bad is None else ("khớp" if not bad else "khác: " + ", ".join(bad))
    commit = f"`{c[:8]}`" + ("-dirty" if c.endswith("-dirty") else "")
    return [name, task, files, f"`{run['run_id']}`", commit, check]


# --- khung chung ----------------------------------------------------------------------------------------------------


class ModelEvidence(ABC):
    """Bằng chứng của một mô hình ứng viên. Lớp con khai phần riêng, :meth:`collect` lo phần chung."""

    #: Run của chính mô hình (tìm theo lineage và QLIKE) và file đối chiếu với artifact của run đó.
    candidate: Report
    #: Cột "File" của dòng ứng viên trong bảng nguồn.
    candidate_files: str
    #: Báo cáo bắt buộc (G2).
    reports: Mapping[str, Report]
    #: File cần thêm ngoài báo cáo: (thư mục, tên).
    inputs: tuple[tuple[str, str], ...]

    model: str
    har_model: str  # tên biến thể HAR-log làm mốc
    data_version: str
    feature_set_version: str
    qlike: float  # trên phần chấm, để nhận đúng run ứng viên

    def __init__(self, src: Source) -> None:
        self.src, self.cfg = src, src.cfg
        self.run: dict | None = None  # run ứng viên, có sau khi tìm trong MLflow
        need = [src.path(*f) for f in self.inputs]
        need += [src.path(r.dir, f) for r in self.reports.values() for f in r.files]
        if miss := [str(p) for p in need if not p.exists()]:
            raise FileNotFoundError("thiếu bảng của các stage trước, chạy lại stage tương ứng: " + ", ".join(miss))
        self.load()

    @abstractmethod
    def load(self) -> None:
        """Đọc các bảng dùng ở nhiều mục và điền ``model``, ``har_model``, lineage, ``qlike``."""

    @abstractmethod
    def gate_numbers(self) -> dict[str, Any]:
        """Các trường của :class:`GateInput` riêng cho mô hình: skill, DM, fold tệ nhất."""

    @abstractmethod
    def sections(self) -> dict[str, str]:
        """Mục card có số → nội dung markdown."""

    def extra_lineage(self) -> dict[str, str]:
        return {}

    def extra_info(self) -> dict[str, Any]:
        return {}

    def collect(self) -> Evidence:
        src, look = self.src, {"data_version": self.data_version, "feature_set_version": self.feature_set_version}
        look = {"model": self.model, **look}
        exp_id, own = src.experiment_id(), None
        with tempfile.TemporaryDirectory() as tmp:
            if exp_id is not None:
                cand = self.candidate
                self.run = find_run(
                    src.client, exp_id, run_kind=cand.run_kind, role=cand.role, qlike=self.qlike, **look
                )
            if self.run is not None:
                folder = getattr(src.dirs, self.candidate.dir)
                own = tables_mismatch(src.client, self.run["run_id"], folder, self.candidate.files, Path(tmp, "own"))
            refs, runs, mismatch = gather_reports(src.client, exp_id, src.dirs, self.reports, look, Path(tmp))
        run = self.run
        gate = GateInput(
            model=self.model,
            card_text=None,
            owner=self.cfg.governance.owner,
            data_version=self.data_version,
            feature_set_version=self.feature_set_version,
            reports=refs,
            run_id=run and run["run_id"],
            git_commit=run and run["git_commit"],
            registry=src.registry or RegistryState(None, None, "không đọc được"),
            har_model=self.har_model,
            snapshot_data_version=src.snapshot_version,
            required_reports={name: r.task for name, r in self.reports.items()},
            **self.gate_numbers(),
        )
        sources = [_source_row("candidate", self.candidate.task, self.candidate_files, run, own)]
        for name, r in self.reports.items():
            files = ", ".join(f"`{getattr(src.dirs, r.dir).name}/{f}`" for f in r.files)
            sources.append(_source_row(name, r.task, files, runs[name], mismatch[name]))
        lineage = {
            "Mô hình": f"`{self.model}`",
            "data_version": f"`{self.data_version}`",
            "feature_set_version": f"`{self.feature_set_version}`",
            "Run ứng viên": f"`{run['run_id']}`" if run else "không tìm thấy",
            "git_commit": f"`{run['git_commit']}`" if run else "–",
            **self.extra_lineage(),
        }
        info = {"candidate": run, "reports": runs, "tables_mismatch": {"candidate": own, **mismatch}}
        info |= {"har_spec": self.har_model, **self.extra_info()}
        return Evidence(gate, self.sections(), lineage, sources, info)
