"""T071 — model card (vnstock_ml.governance.model_card; notebook MLOps §52; log T071 mục 1.4, 1.6)."""

from __future__ import annotations

import math
import re

import pytest

from vnstock_common.settings import load_settings
from vnstock_ml.config import load_config
from vnstock_ml.governance import FAIL, PASS, REQUIRED_SECTIONS, Check, GateResult, missing_sections, parse_sections
from vnstock_ml.governance.model_card import CardContext, fixed_sections, num, pct, pval, render, with_gate


@pytest.fixture(scope="module")
def cfg():
    return load_config(load_settings("dev", environ={}))


def ctx(sections: dict[str, str]) -> CardContext:
    return CardContext("lgbm", "thử", "20/12/2026", {"data_version": "sha256:x"}, sections)


def full() -> dict[str, str]:
    return {n: f"nội dung {i}" for i, n in enumerate(REQUIRED_SECTIONS, 1)}


def test_du_19_muc_dung_thu_tu_notebook():
    assert len(REQUIRED_SECTIONS) == 19 and len(set(REQUIRED_SECTIONS)) == 19
    text = render(ctx(full()))
    heads = re.findall(r"^## (\d+)\. (.+)$", text, flags=re.MULTILINE)
    assert [int(k) for k, _ in heads] == list(range(1, 20))
    assert [n for _, n in heads] == list(REQUIRED_SECTIONS)
    assert missing_sections(text) == []


def test_parse_bo_so_thu_tu_va_tach_dung_noi_dung():
    text = render(ctx(full()))
    s = parse_sections(text)
    assert s["Hiệu năng"] == "nội dung 10"
    assert s["Lịch sử duyệt"] == "nội dung 19"
    # heading cấp 3 nằm trong mục, không thành mục mới
    assert parse_sections("## 1. A\n\n### con\nx\n\n## B\ny\n") == {"A": "### con\nx", "B": "y"}


@pytest.mark.parametrize("name", ["Mục tiêu nghiệp vụ", "Fairness", "Lịch sử duyệt"])
def test_muc_thieu_hoac_rong_bi_phat_hien(name):
    s = full()
    s[name] = "   \n"
    assert missing_sections(render(ctx(s))) == [name]
    del s[name]
    text = render(ctx(s))  # render vẫn in heading rỗng
    assert missing_sections(text) == [name]
    assert missing_sections(text.replace(f"## {REQUIRED_SECTIONS.index(name) + 1}. {name}", "")) == [name]


def test_render_tat_dinh():
    assert render(ctx(full())) == render(ctx(dict(reversed(full().items()))))


def test_muc_co_dinh_lay_tu_cau_hinh(cfg):
    s = fixed_sections(cfg, model="lgbm", har_model="harlog_pool_wls_w250")
    assert set(s) <= set(REQUIRED_SECTIONS) and all(v.strip() for v in s.values())
    assert s["Fairness"].startswith("Không áp dụng")
    assert "0,10 theo dõi" in s["Ngưỡng monitoring"] and "0,25 cảnh báo" in s["Ngưỡng monitoring"]
    assert cfg.governance.owner in s["Chủ model"]
    assert "harlog_pool_wls_w250" in s["Fallback và rollback"] and "vol_20" in s["Fallback và rollback"]
    assert "không bao giờ tự promote" in s["Điều kiện train lại"]


def test_noi_ket_qua_cong_khong_lam_hong_19_muc():
    body = render(ctx(full()))
    checks = (
        Check("G1", "card", PASS, "thiếu 0 mục", "0 mục thiếu", "đủ mục"),
        Check("G6", "champion", FAIL, "không có champion", "p < 0,0500", "registry rỗng"),
    )
    gate = GateResult("lgbm", False, False, checks)
    out = with_gate(body, gate, [["candidate", "T060", "`f.csv`", "`run`", "`0123abcd`", "khớp"]])
    assert out.startswith(body.rstrip())
    assert missing_sections(out) == []
    assert "**Quyết định: từ chối**" in out and "| G6 | " in out and "| candidate | T060 |" in out
    assert list(parse_sections(out))[-2:] == ["Kết quả cổng duyệt", "Nguồn số liệu"]


@pytest.mark.parametrize(
    ("got", "want"),
    [
        (num(31950, 0), "31.950"),
        (num(0.5843589, 4), "0,5844"),
        (num(-0.5, 1), "−0,5"),
        (num(math.nan), "–"),
        (pct(0.2596), "+26,0 %"),
        (pct(-0.267), "−26,7 %"),
        (pct(0.9, 0, sign=False), "90 %"),
        (pval(0.0011), "0,0011"),
        (pval(3.2e-6), "3,2 · 10^-6"),
        (pval(None), "–"),
    ],
)
def test_dinh_dang_so_kieu_viet(got, want):
    assert got == want


def test_muc_rollback_cua_champion_dau_tien(cfg):
    """T072: card của HAR-log (champion đầu tiên) không hứa rollback về champion trước."""
    har = "harlog_pool_wls_w250"
    s = fixed_sections(cfg, model=har, har_model=har, first_champion=True)
    fb = s["Fallback và rollback"]
    assert "chưa có `@previous`" in fb and "vol_20" in fb and f"`{har}` thành `@previous`" in fb
    assert "champion đang chạy" not in fb
    assert "registry show" in s["Lịch sử duyệt"] and "`approval`" in s["Lịch sử duyệt"]


def test_ket_qua_cong_che_do_champion_dau_tien_dan_log_t072():
    checks = (Check("G1", "card", PASS, "thiếu 0 mục", "0 mục thiếu", "đủ mục"),)
    out = with_gate(render(ctx(full())), GateResult("harlog_pool_wls_w250", True, True, checks), [])
    assert "**Quyết định: cho qua** (chế độ champion đầu tiên)" in out and "log T072 mục 1.4" in out
    assert "log T072" not in with_gate(render(ctx(full())), GateResult("lgbm", True, False, checks), [])
