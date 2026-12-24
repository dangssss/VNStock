"""Model Registry: alias ``@challenger`` / ``@champion`` / ``@previous``, tag ``status`` (T072; ADR-0013 mục 4–8).

Vòng đời một version (log T072 mục 1.2):

    register  → version mới giữ @challenger, status = candidate
    promote   → @champion; champion cũ → @previous; @previous cũ → retired      (chỉ khi run cổng cho qua)
    rollback  → @champion về bản @previous; xoá @previous; bản bị hạ → retired  (không train lại)
    retire-stale → version mang feature_set_version cũ: bỏ mọi alias, retired  (sau khi đổi bộ feature, T080)

- Version bất biến (notebook MLOps §45). Rollback chỉ dời alias; artifact của bản cũ còn nguyên trong store.
- MLflow không có giao dịch nhiều bước, nên thứ tự ghi phải chịu được ngắt giữa chừng:
  - promote đặt ``@previous`` trước, rồi mới chuyển ``@champion``;
  - rollback chuyển ``@champion`` trước, rồi xoá ``@previous``. Chạy lại rollback sau khi bị ngắt thì chỉ xoá nốt.
- Bản ghi duyệt là tag của version: ``approval``, ``gate_run_id``, ``promoted_at``, ``retired_reason``…
  :func:`view` và :func:`format_view` in lại các tag này (notebook §67, "audit trail").
- Hàm nhận ``client`` (``MlflowClient``) từ ngoài, nên test được bằng client giả. Test với MLflow thật nằm trong
  ``tests/unit/test_registry.py``.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from vnstock_ml.tracking.conventions import ALIASES, ALL_FOLDS, validate_tags

CHALLENGER, CHAMPION, PREVIOUS = ALIASES
#: Tag chép từ run nguồn sang version, để đọc registry không cần mở run.
COPIED_TAGS: tuple[str, ...] = ("model", "run_kind", "role", "data_version", "feature_set_version", "git_commit")
#: ``strict``: approval phải là URL của một PR GitHub (ADR-0008, ADR-0013 mục 6).
PR_URL = re.compile(r"^https://github\.com/[\w.-]+/[\w.-]+/pull/\d+/?$")
TIME_TAGS = ("registered_at", "promoted_at", "demoted_at", "restored_at", "retired_at")
GATE_ALLOWED = "cho qua"  # GateResult.decision khi cổng cho qua
#: Mô tả của registered model. UI MLflow render markdown và tự biến ``@tên`` thành link tới tài khoản GitHub, nên alias
#: phải nằm trong backtick.
DESCRIPTION = (
    "Dự báo biến động thực hiện 5 phiên của từng mã (ADR-0013). `@champion`: bản đang chấm; `@challenger`: chấm bóng;"
    " `@previous`: chỗ rollback. Promote qua cổng `train governance` và PR (ADR-0008)."
)


class RegistryError(RuntimeError):
    """Điều kiện của một bước không đạt. Bước đó không ghi gì vào registry."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --- đọc --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VersionInfo:
    version: str
    run_id: str
    aliases: tuple[str, ...]
    tags: Mapping[str, str]

    @property
    def model(self) -> str:
        return self.tags.get("model", "")

    @property
    def status(self) -> str:
        return self.tags.get("status", "")


@dataclass(frozen=True)
class RegistryView:
    name: str
    exists: bool
    versions: tuple[VersionInfo, ...] = ()

    def by_alias(self, alias: str) -> VersionInfo | None:
        return next((v for v in self.versions if alias in v.aliases), None)

    def get(self, version: str | int) -> VersionInfo | None:
        return next((v for v in self.versions if v.version == str(version)), None)

    def of_run(self, run_id: str) -> VersionInfo | None:
        return next((v for v in self.versions if v.run_id == run_id), None)


def view(client, name: str) -> RegistryView:
    """Mọi version của ``name`` kèm alias và tag; model chưa đăng ký → ``exists=False``."""
    from mlflow.exceptions import MlflowException

    try:
        rm = client.get_registered_model(name)
    except MlflowException as e:
        if getattr(e, "error_code", "") == "RESOURCE_DOES_NOT_EXIST":
            return RegistryView(name, False)
        raise
    by_version: dict[str, list[str]] = {}
    for alias, v in (rm.aliases or {}).items():
        by_version.setdefault(str(v), []).append(alias)
    out = [
        VersionInfo(str(mv.version), mv.run_id or "", tuple(sorted(by_version.get(str(mv.version), []))), dict(mv.tags))
        for mv in client.search_model_versions(f"name = '{name}'")
    ]
    return RegistryView(name, True, tuple(sorted(out, key=lambda v: int(v.version))))


def load_model(ref: str) -> Any:
    """Đối tượng model (``HarModel``, ``LgbmModel``) của ``<tên>/<version>`` hoặc của id một model đã log."""
    import mlflow

    return mlflow.pyfunc.load_model(f"models:/{ref}").unwrap_python_model()


# --- đăng ký ----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RegisterResult:
    version: str
    created: bool
    retired: tuple[str, ...] = ()


def register(client, name: str, run_id: str) -> RegisterResult:
    """Đăng ký model đã log trong run cha ``run_id`` làm ``@challenger`` (ADR-0013 mục 4).

    - Run phải là run cha (``fold = all``), có tag lineage đúng định dạng và đúng một model đã log.
    - Run đã có version thì trả version đó, không tạo thêm và không dời alias.
    - Challenger cũ không còn alias nào khác thì thành ``retired``.
    - Không đòi commit sạch: challenger chỉ chấm bóng. Cổng (G3) chặn ở bước promote.
    """
    run = client.get_run(run_id)
    tags = dict(run.data.tags)
    if tags.get("fold") != ALL_FOLDS:
        raise RegistryError(f"run {run_id} không phải run cha (fold = {tags.get('fold')!r}, cần {ALL_FOLDS!r})")
    try:
        validate_tags(tags, folds=1)
    except ValueError as e:
        raise RegistryError(str(e)) from e
    if not tags.get("model"):
        raise RegistryError(f"run {run_id} thiếu tag model")
    models = list(client.search_logged_models([run.info.experiment_id], filter_string=f"source_run_id = '{run_id}'"))
    if len(models) != 1:
        raise RegistryError(f"run {run_id} cần đúng 1 model đã log (mlflow.pyfunc.log_model), có {len(models)}")
    lm = models[0]

    cur = view(client, name)
    if (old := cur.of_run(run_id)) is not None:
        return RegisterResult(old.version, False)
    if not cur.exists:
        client.create_registered_model(name, description=DESCRIPTION)
    vtags = {k: tags[k] for k in COPIED_TAGS if k in tags} | {"status": "candidate", "registered_at": _now()}
    mv = client.create_model_version(
        name, source=f"models:/{lm.model_id}", run_id=run_id, tags=vtags, model_id=lm.model_id
    )
    new = str(mv.version)
    prev_ch = cur.by_alias(CHALLENGER)
    client.set_registered_model_alias(name, CHALLENGER, new)
    retired = []
    if prev_ch is not None and set(prev_ch.aliases) == {CHALLENGER}:
        _retire(client, name, prev_ch.version, f"challenger mới: version {new}")
        retired.append(prev_ch.version)
    return RegisterResult(new, True, tuple(retired))


#: Trùng cả bốn thì model train lại sẽ y hệt (seed cố định).
SAME_MODEL_TAGS: tuple[str, ...] = ("model", "data_version", "feature_set_version", "git_commit")
_VN = ZoneInfo("Asia/Ho_Chi_Minh")


def hold_reason(reg: RegistryView, tags: Mapping[str, str], hold_days: int, now: datetime | None = None) -> str | None:
    """Lý do train tuần chưa được thay ``@challenger`` hiện tại; ``None`` = đăng ký được (log T083 mục 1.5).

    - Challenger chấm bóng chưa đủ ``hold_days``: thay mỗi tuần thì không bản nào đạt "≥ 2 tuần" của ADR-0013 mục 11.
      Đếm theo ngày lịch Việt Nam, để hai lần chạy cùng giờ cách nhau đúng ``hold_days`` ngày không bị thiếu vài phút.
    - ``tags`` của run mới trùng :data:`SAME_MODEL_TAGS` với challenger. Commit ``-dirty`` không tính là trùng, vì hai
      lần chạy có thể khác code.
    - Không giữ khi challenger mang ``feature_set_version`` khác run mới (T080): predict chỉ chấm model cùng bộ feature
      với bảng (``check_fsv``), nên từ lúc bộ feature đổi, challenger cũ không còn được chấm bóng ngày nào nữa.

    ``register`` bằng tay không qua luật này.
    """
    ch = reg.by_alias(CHALLENGER)
    if ch is None:
        return None
    commit = tags.get("git_commit", "")
    if not commit.endswith("-dirty") and all(ch.tags.get(k) == tags.get(k) for k in SAME_MODEL_TAGS):
        return f"@challenger (version {ch.version}) đã train trên cùng dữ liệu, feature và commit"
    if ch.tags.get("feature_set_version") != tags.get("feature_set_version"):
        return None
    if not (at := ch.tags.get("registered_at")):
        return None
    today = (now or datetime.now(UTC)).astimezone(_VN).date()
    age = (today - datetime.fromisoformat(at).astimezone(_VN).date()).days
    if age < hold_days:
        return f"@challenger (version {ch.version}) mới chấm bóng {age} ngày, cần {hold_days}"
    return None


def _retire(client, name: str, version: str, reason: str) -> None:
    client.set_model_version_tag(name, version, "status", "retired")
    client.set_model_version_tag(name, version, "retired_reason", reason)
    client.set_model_version_tag(name, version, "retired_at", _now())


# --- promote ----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GateRecord:
    """Kết quả một lần chạy cổng (run ``run_kind = governance`` của stage ``train governance``)."""

    run_id: str
    run_kind: str
    git_commit: str
    model: str
    candidate_run_id: str
    decision: str
    allowed: bool
    first_champion: bool
    #: Tên mô hình giữ ``@champion`` lúc chạy cổng (``None`` = registry chưa có champion).
    registry_champion: str | None
    failed: tuple[str, ...] = field(default_factory=tuple)


def load_gate(client, gate_run_id: str) -> GateRecord:
    """Đọc tag và ``governance/gate_<model>.json`` của run cổng."""
    run = client.get_run(gate_run_id)
    tags = run.data.tags
    model = tags.get("model", "")
    from mlflow.exceptions import MlflowException

    with tempfile.TemporaryDirectory() as tmp:
        try:
            path = client.download_artifacts(gate_run_id, f"governance/gate_{model}.json", tmp)
        except (MlflowException, OSError) as e:
            raise RegistryError(f"run {gate_run_id} không có governance/gate_{model}.json: {e}") from e
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return GateRecord(
        run_id=gate_run_id,
        run_kind=tags.get("run_kind", ""),
        git_commit=tags.get("git_commit", ""),
        model=str(payload.get("model", "")),
        candidate_run_id=tags.get("candidate_run_id", ""),
        decision=str(payload.get("decision", "")),
        allowed=payload.get("allowed") is True and tags.get("gate_decision") == GATE_ALLOWED,
        first_champion=payload.get("first_champion") is True,
        registry_champion=(payload.get("registry") or {}).get("champion"),
        failed=tuple(payload.get("failed") or ()),
    )


@dataclass(frozen=True)
class PromoteResult:
    version: str
    previous: str | None
    retired: tuple[str, ...]


def promote_problems(reg: RegistryView, version: str, gate: GateRecord, approval: str, *, strict: bool) -> list[str]:
    """Lý do từ chối promote (rỗng = được promote). Tách riêng để test và để in hết lý do một lần."""
    v = reg.get(version)
    if v is None:
        return [f"không có version {version} trong {reg.name}"]
    out = []
    champ = reg.by_alias(CHAMPION)
    if champ is not None and champ.version == v.version:
        out.append(f"version {version} đang là @champion")
    if gate.run_kind != "governance":
        out.append(f"run {gate.run_id} không phải run cổng (run_kind = {gate.run_kind!r})")
    if not gate.allowed:
        out.append(f"cổng không cho qua (quyết định: {gate.decision}; luật trượt: {', '.join(gate.failed) or '–'})")
    if gate.candidate_run_id != v.run_id:
        out.append(f"cổng chạy cho run {gate.candidate_run_id}, version {version} lấy từ run {v.run_id}")
    if gate.model != v.model:
        out.append(f"cổng chạy cho mô hình {gate.model!r}, version {version} là {v.model!r}")
    champ_model = champ.model if champ is not None else None
    if gate.first_champion and champ is not None:
        out.append(f"cổng chạy ở chế độ champion đầu tiên nhưng registry đã có @champion (version {champ.version})")
    if gate.registry_champion != champ_model:
        out.append(
            f"registry đã đổi từ lúc chạy cổng: champion lúc đó {gate.registry_champion!r}, nay {champ_model!r};"
            " chạy lại cổng"
        )
    if not approval.strip():
        out.append("thiếu approval (link PR duyệt promote, ADR-0008)")
    elif strict and not PR_URL.match(approval.strip()):
        out.append(f"approval phải là URL PR GitHub (ml.registry.strict_promote): {approval!r}")
    if strict and gate.git_commit.endswith("-dirty"):
        out.append(f"run cổng chạy trên code chưa commit ({gate.git_commit})")
    return out


def promote(client, name: str, version: str | int, gate: GateRecord, approval: str, *, strict: bool) -> PromoteResult:
    """Đưa ``version`` lên ``@champion`` sau khi kiểm :func:`promote_problems` (ADR-0013 mục 6)."""
    version = str(version)
    reg = view(client, name)
    if problems := promote_problems(reg, version, gate, approval, strict=strict):
        raise RegistryError("không promote: " + "; ".join(problems))
    champ, prev = reg.by_alias(CHAMPION), reg.by_alias(PREVIOUS)
    now = _now()
    # bản ghi duyệt trước khi dời alias
    for k, val in {
        "status": "approved",
        "approval": approval.strip(),
        "gate_run_id": gate.run_id,
        "gate_git_commit": gate.git_commit,
        "promoted_at": now,
    }.items():
        client.set_model_version_tag(name, version, k, val)
    if champ is not None:
        client.set_registered_model_alias(name, PREVIOUS, champ.version)  # ngắt sau bước này: @champion vẫn là bản cũ
        client.set_model_version_tag(name, champ.version, "demoted_at", now)
    client.set_registered_model_alias(name, CHAMPION, version)
    if (ch := reg.by_alias(CHALLENGER)) is not None and ch.version == version:
        client.delete_registered_model_alias(name, CHALLENGER)
    retired = []
    if prev is not None and champ is not None and prev.version not in (champ.version, version):
        _retire(client, name, prev.version, f"promote version {version}: hết chỗ @previous")
        retired.append(prev.version)
    return PromoteResult(version, champ.version if champ else None, tuple(retired))


# --- rollback ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RollbackResult:
    champion: str
    demoted: str | None
    resumed: bool  # True: lần rollback trước bị ngắt sau khi dời @champion, lần này chỉ xoá @previous


def rollback(client, name: str, reason: str) -> RollbackResult:
    """``@champion`` về bản ``@previous``, xoá ``@previous``; không train lại (ADR-0013 mục 6, notebook §45)."""
    if not reason.strip():
        raise RegistryError("thiếu lý do rollback")
    reg = view(client, name)
    champ, prev = reg.by_alias(CHAMPION), reg.by_alias(PREVIOUS)
    if prev is None:
        raise RegistryError(
            "chưa có @previous: không có chỗ để rollback. Champion đầu tiên lỗi thì predict dùng fallback naive"
            " vol_20 (ADR-0013 mục 7)"
        )
    if champ is not None and champ.version == prev.version:
        client.delete_registered_model_alias(name, PREVIOUS)
        return RollbackResult(prev.version, None, True)
    now = _now()
    client.set_registered_model_alias(name, CHAMPION, prev.version)  # ngắt sau bước này: champion = previous
    client.delete_registered_model_alias(name, PREVIOUS)
    client.set_model_version_tag(name, prev.version, "restored_at", now)
    client.set_model_version_tag(name, prev.version, "restored_reason", reason.strip())
    if champ is not None:
        _retire(client, name, champ.version, f"rollback: {reason.strip()}")
    return RollbackResult(prev.version, champ.version if champ else None, False)


# --- đổi bộ feature ---------------------------------------------------------------------------------------------------


def retire_stale(client, name: str, fsv: str, reason: str) -> tuple[str, ...]:
    """Cho nghỉ mọi version có ``feature_set_version`` khác ``fsv``: bỏ alias, ``status = retired`` (log T080 mục 2.9).

    - Vì sao cần: đổi mã bộ feature thì predict loại mọi version cũ (``check_fsv``, T081), nên version cũ không chấm
      được nữa dù còn giữ alias. Cổng của HAR-log chỉ chạy ở chế độ champion đầu tiên, và chế độ đó đòi registry chưa có
      ``@champion`` (``policy.evaluate``, :func:`promote_problems`). Lệnh này đưa registry về trạng thái đó, có ghi vết.
    - Không xoá version: artifact, run nguồn và bản ghi duyệt cũ còn nguyên (notebook MLOps §45).
    - Ghi tag trước, bỏ alias sau. Bị ngắt giữa chừng thì chạy lại: version cũ đã ``retired`` mà còn alias vẫn được
      xử lý tiếp.
    """
    if not reason.strip():
        raise RegistryError("thiếu lý do cho nghỉ version")
    reg = view(client, name)
    stale = [
        v for v in reg.versions
        if v.tags.get("feature_set_version") != fsv and (v.status != "retired" or v.aliases)
    ]  # fmt: skip
    for v in stale:
        if v.status != "retired":
            old = v.tags.get("feature_set_version", "–")
            _retire(client, name, v.version, f"feature_set_version {old} ≠ {fsv}: {reason.strip()}")
        for alias in v.aliases:
            client.delete_registered_model_alias(name, alias)
    return tuple(v.version for v in stale)


# --- in ---------------------------------------------------------------------------------------------------------------


def format_view(reg: RegistryView) -> str:
    """Bảng markdown: version, alias, mô hình, status, run, commit, bản ghi duyệt."""
    if not reg.exists:
        return f"`{reg.name}`: chưa đăng ký model nào."
    head = ["Version", "Alias", "Mô hình", "Status", "Run", "git_commit", "Duyệt / cổng", "Mốc thời gian (UTC)"]
    rows = []
    for v in reg.versions:
        t = v.tags
        c = t.get("git_commit", "")
        commit = f"`{c[:8]}`" + ("-dirty" if c.endswith("-dirty") else "") if c else "–"
        duyet = "; ".join(x for x in (t.get("approval", ""), _short("cổng", t.get("gate_run_id", ""))) if x) or "–"
        times = [f"{k.removesuffix('_at')} {t[k]}" for k in TIME_TAGS if t.get(k)]
        note = f" ({t['retired_reason']})" if t.get("retired_reason") else ""
        rows.append(
            [
                v.version,
                ", ".join(f"@{a}" for a in v.aliases) or "–",
                f"`{v.model}`",
                v.status + note,
                f"`{v.run_id[:8]}`",
                commit,
                duyet,
                "<br>".join(times) or "–",
            ]
        )
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _short(label: str, run_id: str) -> str:
    return f"{label} `{run_id[:8]}`" if run_id else ""
