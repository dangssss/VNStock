"""Mục card có số dùng chung cho mọi mô hình, và cách viết một dòng số trong bảng (T071, T072)."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.governance.model_card import num, pct, table


def row(df: pd.DataFrame, **eq) -> pd.Series:
    """Dòng duy nhất có các cột bằng ``eq``; không đúng một dòng thì báo lỗi."""
    m = pd.Series(True, index=df.index)
    for k, v in eq.items():
        m &= df[k] == v
    hit = df[m]
    if len(hit) != 1:
        raise ValueError(f"cần đúng 1 dòng {eq}, có {len(hit)}")
    return hit.iloc[0]


def skill_ci(r: pd.Series) -> str:
    """``+7,3 % [4,0 %; 11,0 %]``."""
    return f"{pct(r['skill'])} [{pct(r['ci_lo'], sign=False)}; {pct(r['ci_hi'], sign=False)}]"


def slope_ci(r: pd.Series, name: str = "b") -> str:
    """Hệ số Mincer–Zarnowitz ``name`` kèm khoảng tin cậy."""
    return f"{num(r[name], 3)} [{num(r[f'{name}_ci_lo'], 3)}; {num(r[f'{name}_ci_hi'], 3)}]"


def names(models) -> str:
    return ", ".join(f"`{m}`" for m in models)


def performance(intro: str, val: Mapping[str, str], test: Mapping[str, str]) -> str:
    rows = [[k, val[k], test[k]] for k in test]
    return "\n".join([intro, "", table(["Thước đo", "Validation", "Chấm"], rows, "lrr")])


def label(cfg: MLConfig) -> str:
    h, floor = cfg.horizon_days, cfg.label_floor
    return (
        f"y(i, t) = max(√((1/{h}) · Σ r²(i, t+k), k = 1…{h}), {num(floor, 3)}), với r = ln(C_t / C_{{t−1}}) trên lưới"
        " phiên (phiên không khớp r = 0), trung bình 0. Đơn vị: σ ngày. Nhãn để trống khi chưa đủ"
        f" {h} phiên tương lai, hoặc cửa sổ t+1…t+{h} có nến lỗi (`bad_return`) hay bước nhảy chưa giải thích"
        " (`is_jump`). Dự báo và chấm trên phương sai (y², σ̂²) bằng QLIKE (ADR-0013 mục 1, 2, 3)."
    )


def sampling(cfg: MLConfig, n_obs: float, n_sessions: float) -> str:
    u = cfg.universe
    return (
        f"- Universe tại ngày t: giá trị giao dịch trung vị 20 phiên ≥ {num(u.min_value_vnd / 1e9, 0)} tỷ đồng, khớp"
        f" ≥ {pct(u.min_traded_ratio, 0, sign=False)} số phiên trong 20 phiên, ≥ {u.min_history} phiên đã khớp"
        " (point-in-time, ADR-0013 mục 3).\n"
        f"- Phần chấm: {num(n_obs, 0)} ô mã × phiên trên {num(n_sessions, 0)} phiên (trung bình"
        f" {num(n_obs / n_sessions, 1)} mã mỗi phiên). Không lấy mẫu con, không cân bằng lại."
    )


def preprocessing(cfg: MLConfig, snapshot_version: str, model_note: str) -> str:
    q = cfg.dq
    return (
        f"- DQ gate trước khi tính feature (ADR-0013 mục 2): dung sai giá {pct(q.price_tol, 1, sign=False)}, bước giá"
        f" {q.tick_vnd} đồng, độ phủ tối thiểu {pct(q.min_coverage, 0, sign=False)} số mã, phiên cuối của dữ liệu trễ"
        f" tối đa {q.max_stale_sessions} phiên so với lịch. Snapshot qua gate: `{snapshot_version}`.\n"
        f"- Nguồn nến: `{cfg.data.source}`. Lưới phiên theo lịch giao dịch; phiên không khớp có r = 0, không điền giá"
        " về trước.\n"
        f"- Nhãn chặn dưới ở {num(cfg.label_floor, 3)} (tránh log 0). {model_note}"
    )


def sample_size_limit(n_sessions: float) -> str:
    return (
        f"- **Cỡ mẫu:** {num(n_sessions, 0)} phiên chấm; DM trên chuỗi trung bình theo phiên có thể thiếu lực (ADR-0013"
        " mục 5)."
    )


def data_source_limit(cfg: MLConfig) -> list[str]:
    if cfg.data.source != "dnse_crawl":
        return []
    return [
        "- **Nguồn dữ liệu:** số đo trên bản kéo DNSE của máy DS; chạy lại trên `gold.bars_1d` khi DE kéo lại lịch sử"
        " các mã qua GDKHQ (log 2026-12-17-ml-integration-gap)."
    ]
