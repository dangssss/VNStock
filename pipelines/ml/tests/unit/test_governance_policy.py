"""T071 — cổng duyệt G1–G8 (vnstock_ml.governance.policy; log T071 mục 1.3, 1.6).

Số đo tự đặt, không đọc file, không cần MLflow hay registry thật. Mỗi luật được cho trượt một mình trên một đầu vào
chuẩn (mọi luật đạt), để chắc từng luật chặn được và không luật nào kéo theo luật khác ngoài chỗ thiết kế ghi rõ
(G6 trùng G5 khi champion là HAR-log; registry rỗng làm trượt cả G6 lẫn G8).
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from vnstock_ml.config import GovernanceConfig, MonitoringConfig
from vnstock_ml.governance import (
    FAIL,
    NA,
    PASS,
    REQUIRED_SECTIONS,
    GateInput,
    RegistryState,
    ReportRef,
    evaluate,
)
from vnstock_ml.governance.evidence_lgbm import REPORTS
from vnstock_ml.governance.model_card import CardContext, render

DV = "sha256:" + "a" * 64
FSV = "v1-01f8bd04"
HAR = "harlog_pool_wls_w250"
LGBM_REPORTS = {name: r.task for name, r in REPORTS.items()}
CLEAN = "0123456789abcdef0123456789abcdef01234567"
CFG = GovernanceConfig("data-science", 0.10, 0.05, 0.0, MonitoringConfig(0.1, 0.25, 20))


def card(skip: tuple[str, ...] = (), empty: tuple[str, ...] = ()) -> str:
    sections = {n: ("" if n in empty else f"nội dung {n}") for n in REQUIRED_SECTIONS if n not in skip}
    return render(CardContext("lgbm", "thử", "20/12/2026", {"data_version": DV}, sections))


def base(**kw) -> GateInput:
    """Đầu vào chuẩn: mọi luật đạt (champion là HAR-log, commit sạch, số giống phần chấm thật)."""
    inp = GateInput(
        model="lgbm",
        card_text=card(),
        owner="data-science",
        data_version=DV,
        feature_set_version=FSV,
        required_reports=LGBM_REPORTS,
        reports={n: ReportRef(True, f"run_{n}", DV, FSV, ()) for n in LGBM_REPORTS},
        run_id="run_cand",
        git_commit=CLEAN,
        kpi_skill=0.2596,
        dm_p_vs_har=0.0011,
        worst_fold="test3",
        worst_fold_skill=0.11,
        registry=RegistryState(HAR, None),
        har_model=HAR,
        dm_p_vs_champion={HAR: 0.0011},
        snapshot_data_version=DV,
    )
    return replace(inp, **kw)


def with_report(name: str, ref: ReportRef | None) -> dict:
    r = dict(base().reports)
    r[name] = ref
    return r


def test_dau_vao_chuan_cho_qua():
    res = evaluate(base(), CFG)
    assert res.allowed and res.decision == "cho qua"
    assert [c.code for c in res.checks] == [f"G{i}" for i in range(1, 9)]
    assert {c.status for c in res.checks} == {PASS}


# champion khác HAR-log (G6 có DM riêng) để G5 trượt một mình được
OTHER = {"registry": RegistryState("lgbm_cu", None), "dm_p_vs_champion": {"lgbm_cu": 0.01}}


@pytest.mark.parametrize(
    ("kw", "failed"),
    [
        ({"card_text": card(skip=("Fairness",))}, ["G1"]),
        ({"card_text": card(empty=("Hạn chế",))}, ["G1"]),
        ({"card_text": None}, ["G1"]),
        ({"owner": "  "}, ["G1"]),
        ({"reports": with_report("calibration", ReportRef(False, "r", DV, FSV))}, ["G2"]),
        ({"reports": with_report("importance", None)}, ["G2"]),
        ({"reports": with_report("ranking", ReportRef(True, None, None, None))}, ["G2"]),
        ({"reports": with_report("stability", ReportRef(True, "r", "sha256:" + "b" * 64, FSV))}, ["G2"]),
        ({"reports": with_report("inference_val", ReportRef(True, "r", DV, "v2-x"))}, ["G2"]),
        ({"snapshot_data_version": "sha256:" + "c" * 64}, ["G2"]),
        ({"reports": with_report("calibration", ReportRef(True, "r", DV, FSV, ("calibration_folds.csv",)))}, ["G2"]),
        ({"run_id": None}, ["G3"]),
        ({"git_commit": CLEAN + "-dirty"}, ["G3"]),
        ({"git_commit": "abc123"}, ["G3"]),
        ({"git_commit": None}, ["G3"]),
        ({"data_version": "f1b50df1"}, ["G2", "G3"]),  # sai định dạng: lệch cả lineage báo cáo lẫn tag
        ({"kpi_skill": 0.0999}, ["G4"]),
        ({"kpi_skill": None}, ["G4"]),
        ({"kpi_skill": math.nan}, ["G4"]),
        ({"dm_p_vs_har": 0.2, **OTHER}, ["G5"]),
        ({"dm_p_vs_har": None, **OTHER}, ["G5"]),
        ({"dm_p_vs_har": 0.2}, ["G5", "G6"]),  # champion là HAR-log: G6 chính là G5
        ({"registry": RegistryState("lgbm_cu", None), "dm_p_vs_champion": {"lgbm_cu": 0.3}}, ["G6"]),
        ({"registry": RegistryState("lgbm_cu", None), "dm_p_vs_champion": {}}, ["G6"]),
        ({"registry": RegistryState("lgbm", HAR)}, ["G6"]),  # ứng viên đã là champion
        ({"registry": RegistryState(None, HAR)}, ["G6"]),  # có @previous nên G8 vẫn đạt
        ({"worst_fold_skill": -0.001}, ["G7"]),
        ({"worst_fold_skill": math.nan, "worst_fold": None}, ["G7"]),
        ({"registry": RegistryState(None, None)}, ["G6", "G8"]),
    ],
)
def test_tung_luat_truot_mot_minh(kw, failed):
    res = evaluate(base(**kw), CFG)
    assert res.failed() == failed
    assert not res.allowed and res.decision == "từ chối"


@pytest.mark.parametrize(
    ("kw", "code", "status"),
    [
        ({"kpi_skill": 0.10}, "G4", PASS),  # đúng ngưỡng 10 % là đạt (≥)
        ({"dm_p_vs_har": 0.05}, "G5", FAIL),  # p = α là trượt (<)
        ({"worst_fold_skill": 0.0}, "G7", PASS),  # hoà naive_cal ở fold tệ nhất vẫn đạt (≥ 0)
    ],
)
def test_bien_nguong(kw, code, status):
    c = {c.code: c for c in evaluate(base(**kw), CFG).checks}[code]
    assert c.status == status


def test_ket_qua_du_kien_cua_lan_chay_t071():
    """Log T071 mục 1.5: run dirty + registry rỗng → trượt G3, G6, G8; các luật số đều đạt."""
    res = evaluate(base(git_commit=CLEAN + "-dirty", registry=RegistryState(None, None)), CFG)
    assert res.failed() == ["G3", "G6", "G8"]
    st = {c.code: c.status for c in res.checks}
    assert st["G4"] == st["G5"] == st["G7"] == PASS


def test_che_do_champion_dau_tien():
    res = evaluate(base(registry=RegistryState(None, None), first_champion=True, dm_p_vs_har=None), CFG)
    st = {c.code: c.status for c in res.checks}
    assert [k for k, v in st.items() if v == NA] == ["G5", "G6", "G8"]
    assert res.allowed and res.first_champion
    # các luật còn lại vẫn chặn như thường
    assert evaluate(base(registry=RegistryState(None, None), first_champion=True, kpi_skill=0.05), CFG).failed() == [
        "G4"
    ]


def test_champion_dau_tien_khi_da_co_champion_thi_bao_loi():
    with pytest.raises(ValueError, match="champion đầu tiên"):
        evaluate(base(first_champion=True), CFG)


def test_nguong_doc_tu_cau_hinh():
    strict = replace(CFG, min_skill_kpi=0.30, alpha=0.001, min_worst_fold_skill=0.2)
    assert evaluate(base(), strict).failed() == ["G4", "G5", "G6", "G7"]


def test_ket_qua_ghi_json_duoc():
    res = evaluate(base(git_commit=CLEAN + "-dirty"), CFG)
    d = json.loads(json.dumps(res.to_dict(), ensure_ascii=False))
    assert d["decision"] == "từ chối" and d["failed"] == ["G3"]
    assert len(d["checks"]) == 8 and {"code", "rule", "status", "value", "threshold", "detail"} <= set(d["checks"][0])


# --- T072: HAR-log, bộ báo cáo riêng ----------------------------------------------------------------------------------

#: Bộ báo cáo của HAR-log (log T072 mục 1.4): T064, T067 chỉ đo LightGBM nên không đòi.
HAR_REPORTS = {
    "baseline_val": "T052",
    "baseline_test": "T052",
    "inference_val": "T063",
    "inference_test": "T063",
    "calibration": "T065",
    "ranking": "T066",
}
EAD6F08 = "ead6f08d186ca60169a727921ab7f0863ad43f5f"  # commit sạch của run HAR-log chính thức (M3)


def har_input(**kw) -> GateInput:
    """Số của bảng T052 (phần chấm), chế độ champion đầu tiên, registry rỗng."""
    reports = {n: ReportRef(True, f"run_{n}", DV, FSV, ()) for n in HAR_REPORTS}
    params = {
        "model": HAR,
        "required_reports": HAR_REPORTS,
        "reports": reports,
        "git_commit": EAD6F08,
        "kpi_skill": 0.202428,
        "dm_p_vs_har": None,
        "worst_fold": "test3",
        "worst_fold_skill": 0.094827,
        "registry": RegistryState(None, None),
        "dm_p_vs_champion": {},
        "first_champion": True,
    }
    return base(**(params | kw))


def test_g2_theo_bo_bao_cao_cua_mo_hinh():
    g2 = {c.code: c for c in evaluate(har_input(), CFG).checks}["G2"]
    assert (g2.status, g2.value) == (PASS, "6/6")
    assert "T052, T063, T065, T066" in g2.rule
    lg = {c.code: c for c in evaluate(base(), CFG).checks}["G2"]
    assert "T063–T067" in lg.rule  # LightGBM giữ nguyên câu chữ của T071
    # thiếu một báo cáo của bộ riêng thì trượt; báo cáo T064, T067 của LightGBM không bị đòi
    r = dict(har_input().reports)
    del r["ranking"]
    g2 = {c.code: c for c in evaluate(har_input(reports=r), CFG).checks}["G2"]
    assert (g2.status, g2.value) == (FAIL, "5/6") and "ranking (T066): thiếu file" in g2.detail
    g2 = {c.code: c for c in evaluate(har_input(required_reports={}), CFG).checks}["G2"]
    assert g2.status == FAIL and "không khai báo" in g2.detail


def test_ket_qua_du_kien_har_log_champion_dau_tien():
    """Log T072 mục 1.6, bước 1: cho qua; G5, G6, G8 không áp dụng."""
    res = evaluate(har_input(), CFG)
    assert res.allowed and res.first_champion and res.failed() == []
    st = {c.code: (c.status, c.value) for c in res.checks}
    assert [k for k, (s, _) in st.items() if s == NA] == ["G5", "G6", "G8"]
    assert st["G3"] == (PASS, "ead6f08d") and st["G4"] == (PASS, "+20,24 %") and st["G7"] == (PASS, "+9,48 %")


def test_ket_qua_du_kien_lgbm_khi_har_log_la_champion():
    """Log T072 mục 1.6, bước 3: chỉ còn G3 (run dirty); G6 trùng G5, G8 rollback về HAR-log."""
    res = evaluate(base(git_commit=CLEAN + "-dirty", registry=RegistryState(HAR, None)), CFG)
    assert res.failed() == ["G3"]
    c = {c.code: c for c in res.checks}
    assert (c["G6"].status, c["G6"].value) == (PASS, c["G5"].value) and "trùng G5" in c["G6"].detail
    assert (c["G8"].status, c["G8"].value) == (PASS, HAR)
