"""Cổng duyệt promote dạng policy-as-code (task T071; ADR-0013 mục 5; notebook MLOps §19, §61).

Hàm thuần: :func:`evaluate` nhận số đo đã tính sẵn (:class:`GateInput`) và ngưỡng trong ``ml.governance``, trả từng
luật G1–G8 với trạng thái, giá trị, ngưỡng và lý do. Một luật trượt là từ chối (``DENY ... IF``, notebook §61). Bảng
luật, căn cứ và lý do chọn ngưỡng: log T071 mục 1.3.

- Số đo đọc trên các fold chấm (log T071 mục 1.2); hàm này không đọc file, không gọi MLflow, nên test được bằng số tự
  đặt (quy ước test ML: không cần registry thật).
- "Không áp dụng" chỉ xuất hiện ở chế độ champion đầu tiên (ADR-0013 mục 5, bổ sung 15/12), cho đúng G5, G6, G8. Mọi
  giá trị thiếu (``None``/NaN) là trượt, để không luật nào bị bỏ qua lặng lẽ.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

from vnstock_ml.config import GovernanceConfig
from vnstock_ml.governance.model_card import missing_sections
from vnstock_ml.tracking.conventions import ALL_FOLDS, validate_tags

PASS, FAIL, NA = "đạt", "trượt", "không áp dụng"

#: Báo cáo kiểm định bắt buộc (G2): tên → task tạo ra nó. Notebook §19 đòi kiểm thống kê, hiệu chuẩn, độ ổn định qua
#: thời gian và giải thích mô hình; T066 là câu hỏi nghiệp vụ Q3.
REQUIRED_REPORTS: dict[str, str] = {
    "inference_val": "T063",
    "inference_test": "T063",
    "stability": "T064",
    "calibration": "T065",
    "ranking": "T066",
    "importance": "T067",
}


@dataclass(frozen=True)
class RegistryState:
    """Trạng thái registry lúc chạy cổng: tên mô hình giữ ``@champion`` / ``@previous`` (``None`` = chưa có)."""

    champion: str | None
    previous: str | None
    source: str = "mlflow"


@dataclass(frozen=True)
class ReportRef:
    """Một báo cáo kiểm định: file kết quả có đủ không, và run MLflow ghi nó (``run_id`` rỗng = không tìm thấy)."""

    files_ok: bool
    run_id: str | None
    data_version: str | None
    feature_set_version: str | None
    #: File trên đĩa khác bảng artifact của run (rủi ro K10); ``None`` = chưa đối chiếu (không có run).
    mismatched: tuple[str, ...] | None = None


@dataclass(frozen=True)
class GateInput:
    """Mọi số cổng cần; stage ``train governance`` gom từ bảng T060–T067, MLflow và registry."""

    model: str
    card_text: str | None
    owner: str
    data_version: str
    feature_set_version: str
    reports: Mapping[str, ReportRef | None]
    run_id: str | None
    git_commit: str | None
    kpi_skill: float | None
    dm_p_vs_har: float | None
    worst_fold: str | None
    worst_fold_skill: float | None
    registry: RegistryState
    har_model: str
    dm_p_vs_champion: Mapping[str, float] = field(default_factory=dict)
    first_champion: bool = False
    #: ``data_version`` của snapshot đang qua DQ gate; khác lineage của ứng viên = dữ liệu đã đổi sau khi train.
    snapshot_data_version: str | None = None
    #: Báo cáo bắt buộc của G2 (tên → task); mặc định của LightGBM, HAR-log có bộ riêng (log T072 mục 1.4).
    required_reports: Mapping[str, str] = field(default_factory=lambda: dict(REQUIRED_REPORTS))


@dataclass(frozen=True)
class Check:
    code: str
    rule: str
    status: str
    value: str
    threshold: str
    detail: str


@dataclass(frozen=True)
class GateResult:
    model: str
    allowed: bool
    first_champion: bool
    checks: tuple[Check, ...]

    @property
    def decision(self) -> str:
        return "cho qua" if self.allowed else "từ chối"

    def failed(self) -> list[str]:
        return [c.code for c in self.checks if c.status == FAIL]

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "decision": self.decision,
            "allowed": self.allowed,
            "first_champion": self.first_champion,
            "failed": self.failed(),
            "checks": [asdict(c) for c in self.checks],
        }


def _missing(x: float | None) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _pct(x: float | None) -> str:
    return "thiếu" if _missing(x) else f"{x * 100:+.2f} %".replace(".", ",").replace("-", "−")


def _p(x: float | None) -> str:
    return "thiếu" if _missing(x) else f"{x:.4f}".replace(".", ",")


def _status(ok: bool) -> str:
    return PASS if ok else FAIL


def _g1(inp: GateInput) -> Check:
    rule = "Model card đủ 19 mục (notebook §52) và có chủ model"
    if not inp.card_text:
        return Check("G1", rule, FAIL, "không có card", "đủ mục", "chưa sinh model card")
    miss = missing_sections(inp.card_text)
    owner_ok = bool(inp.owner.strip())
    detail = "đủ mục" if not miss else "thiếu hoặc rỗng: " + ", ".join(miss)
    if not owner_ok:
        detail += "; chủ model rỗng"
    return Check("G1", rule, _status(not miss and owner_ok), f"thiếu {len(miss)} mục", "0 mục thiếu", detail)


def _tasks(tasks: list[str]) -> str:
    """``T063, T064, …, T067`` → ``T063–T067`` khi liên tiếp; không thì liệt kê."""
    nums = sorted({int(t.removeprefix("T")) for t in tasks})
    if len(nums) > 2 and nums == list(range(nums[0], nums[-1] + 1)):
        return f"T{nums[0]:03d}–T{nums[-1]:03d}"
    return ", ".join(f"T{n:03d}" for n in nums)


def _g2(inp: GateInput) -> Check:
    req = inp.required_reports
    rule = f"Đủ báo cáo kiểm định {_tasks(list(req.values()))}, cùng data_version và feature_set_version, file khớp run"
    problems = []
    snap = inp.snapshot_data_version
    if snap is not None and snap != inp.data_version:
        problems.append(f"snapshot hiện tại {snap} khác data_version của ứng viên")
    if not req:
        problems.append("không khai báo báo cáo bắt buộc nào")
    for name, task in req.items():
        r = inp.reports.get(name)
        if r is None or not r.files_ok:
            problems.append(f"{name} ({task}): thiếu file")
        elif not r.run_id:
            problems.append(f"{name} ({task}): không thấy run MLflow")
        elif (r.data_version, r.feature_set_version) != (inp.data_version, inp.feature_set_version):
            problems.append(f"{name} ({task}): lineage khác ({r.data_version}, {r.feature_set_version})")
        elif r.mismatched:
            problems.append(f"{name} ({task}): file khác bảng của run {r.run_id}: " + ", ".join(r.mismatched))
    n_ok = sum(
        1
        for name in req
        if (r := inp.reports.get(name)) is not None
        and r.files_ok
        and r.run_id
        and (r.data_version, r.feature_set_version) == (inp.data_version, inp.feature_set_version)
        and not r.mismatched
    )
    detail = "; ".join(problems) or "đủ, cùng lineage"
    return Check("G2", rule, _status(not problems), f"{n_ok}/{len(req)}", "đủ cả", detail)


def _g3(inp: GateInput) -> Check:
    rule = "Lineage của run ứng viên đủ: có run, data_version, feature_set_version, git_commit sạch"
    commit = inp.git_commit or ""
    if not inp.run_id:
        return Check("G3", rule, FAIL, "không có run", "có run", "không tìm được run ứng viên trong MLflow")
    tags = {
        "data_version": inp.data_version,
        "feature_set_version": inp.feature_set_version,
        "git_commit": commit,
        "fold": ALL_FOLDS,
    }
    try:
        validate_tags(tags, folds=1)
    except ValueError as e:
        return Check("G3", rule, FAIL, commit or "thiếu", "đúng định dạng", str(e))
    if commit.endswith("-dirty"):
        detail = "run chạy trên code chưa commit (-dirty): không chỉ ra được code đã chạy (ADR-0013 mục 8)"
        return Check("G3", rule, FAIL, commit[:8] + "…-dirty", "commit sạch", detail)
    return Check("G3", rule, PASS, commit[:8], "commit sạch", f"run {inp.run_id}")


def _g4(inp: GateInput, cfg: GovernanceConfig) -> Check:
    rule = "KPI: skill QLIKE so với naive_cal trên phần chấm"
    ok = not _missing(inp.kpi_skill) and inp.kpi_skill >= cfg.min_skill_kpi
    return Check("G4", rule, _status(ok), _pct(inp.kpi_skill), f"≥ {_pct(cfg.min_skill_kpi)}", "problem framing §5")


def _g5(inp: GateInput, cfg: GovernanceConfig) -> Check:
    rule = f"Thắng HAR-log ({inp.har_model}): DM một phía trên QLIKE theo phiên"
    thr = f"p < {_p(cfg.alpha)}"
    if inp.first_champion:
        return Check("G5", rule, NA, "–", thr, "đăng ký champion đầu tiên (ADR-0013 mục 5, bổ sung 15/12)")
    ok = not _missing(inp.dm_p_vs_har) and inp.dm_p_vs_har < cfg.alpha
    return Check("G5", rule, _status(ok), _p(inp.dm_p_vs_har), thr, "ADR-0013 mục 5")


def _g6(inp: GateInput, cfg: GovernanceConfig, g5: Check) -> Check:
    rule = "Thắng champion hiện tại: DM một phía trên QLIKE theo phiên"
    thr = f"p < {_p(cfg.alpha)}"
    champ = inp.registry.champion
    if inp.first_champion:
        return Check("G6", rule, NA, "–", thr, "chưa có champion: đây là lần đăng ký champion đầu tiên")
    if champ is None:
        detail = "registry chưa có @champion; theo ADR-0013 mục 5, HAR-log phải được đăng ký làm champion trước (T072)"
        return Check("G6", rule, FAIL, "không có champion", thr, detail)
    if champ == inp.model:
        return Check("G6", rule, FAIL, champ, thr, "ứng viên đang là champion: không có gì để promote")
    if champ == inp.har_model:
        return Check("G6", rule, g5.status, g5.value, thr, f"champion là HAR-log ({champ}): trùng G5")
    p = inp.dm_p_vs_champion.get(champ)
    ok = not _missing(p) and p < cfg.alpha
    detail = f"champion {champ}" if not _missing(p) else f"chưa có DM so với champion {champ}"
    return Check("G6", rule, _status(ok), _p(p), thr, detail)


def _g7(inp: GateInput, cfg: GovernanceConfig) -> Check:
    rule = "Fold chấm tệ nhất không kém naive_cal"
    ok = not _missing(inp.worst_fold_skill) and inp.worst_fold_skill >= cfg.min_worst_fold_skill
    detail = f"fold tệ nhất: {inp.worst_fold}" if inp.worst_fold else "thiếu bảng theo fold"
    return Check("G7", rule, _status(ok), _pct(inp.worst_fold_skill), f"≥ {_pct(cfg.min_worst_fold_skill)}", detail)


def _g8(inp: GateInput) -> Check:
    rule = "Có chỗ rollback: @champion hiện tại (sẽ thành @previous) hoặc @previous"
    reg = inp.registry
    if inp.first_champion:
        detail = "champion đầu tiên; lỗi thì fallback naive vol_20 (ADR-0013 mục 7)"
        return Check("G8", rule, NA, "–", "có", detail)
    target = reg.champion or reg.previous
    if target is None:
        return Check("G8", rule, FAIL, "không có", "có", "registry chưa có @champion lẫn @previous")
    return Check("G8", rule, PASS, target, "có", f"rollback về {target}")


def evaluate(inp: GateInput, cfg: GovernanceConfig) -> GateResult:
    """Chạy G1–G8; ``allowed`` khi không luật nào trượt. Chế độ champion đầu tiên đòi registry chưa có champion."""
    if inp.first_champion and inp.registry.champion is not None:
        raise ValueError(
            f"chế độ champion đầu tiên chỉ dùng khi registry chưa có @champion (đang là {inp.registry.champion})"
        )
    g5 = _g5(inp, cfg)
    checks = (_g1(inp), _g2(inp), _g3(inp), _g4(inp, cfg), g5, _g6(inp, cfg, g5), _g7(inp, cfg), _g8(inp))
    if any(c.status == NA for c in checks) and not inp.first_champion:  # phòng hờ: NA chỉ hợp lệ ở chế độ trên
        raise AssertionError("luật 'không áp dụng' ngoài chế độ champion đầu tiên")
    return GateResult(inp.model, all(c.status != FAIL for c in checks), inp.first_champion, checks)
