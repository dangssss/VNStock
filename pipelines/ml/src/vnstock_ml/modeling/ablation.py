"""T062 — ablation theo nhóm feature: định nghĩa các bộ, chạy LightGBM trên từng bộ, luật đổi bộ feature.

Thiết kế và luật được ghi trước khi chạy (log T062 mục 1):

- 21 bộ, mỗi bộ một run: chuỗi thêm dần nhóm (chỉ báo cáo) và 16 thay đổi so với v1 (thêm/bỏ một nhóm hoặc một feature);
- một thay đổi được nhận khi QLIKE validation thấp hơn v1 **và** p một phía của DM (thay đổi so với v1) qua được
  Holm–Bonferroni (Holm 1979) ở mức 5 % trên cả họ 16 thay đổi, giữ tỉ lệ nhận nhầm của cả họ ≤ 5 % với mọi kiểu phụ
  thuộc giữa các phép so;
- từ hai thay đổi được nhận trở lên: gộp lại thành một bộ, nhận bộ gộp nếu thắng v1 với p < 0,05; nếu không, lấy
  thay đổi đơn có QLIKE validation thấp nhất.

Mọi bộ dùng cùng cấu hình ``ml.lgbm``, cùng seed và cùng ô chấm. Thứ tự cột: feature v1 theo thứ tự ``FEATURES_V1``,
feature thêm nối vào sau, nên bộ ``v1`` trùng tuyệt đối với mô hình chính.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vnstock_ml.config import LgbmConfig
from vnstock_ml.features.candidates import CAND_PARAMS, CANDIDATES, EVENTS, MARKET
from vnstock_ml.features.v1 import FEATURES_V1, PARAMS, feature_set_version
from vnstock_ml.modeling.lgbm import Variant, VariantRun, run_variants
from vnstock_ml.modeling.metrics import compare
from vnstock_ml.modeling.split import Fold

#: Nhóm của 19 feature v1 (log T062 mục 1).
GROUPS_V1: dict[str, tuple[str, ...]] = {
    "har": ("cc5", "cc20", "cc60"),
    "bien_dong": ("ewma", "pk5", "pk20", "range1", "vol_ratio"),
    "thanh_khoan": ("vol_surp", "log_adv", "rel_tick", "ex_code"),
    "chieu_gia": ("r1", "ret5", "ret20", "dist_ma20", "abs_pctb"),
    "tran_san": ("hit_up", "hit_dn"),
}
REF = "v1"
ALPHA = 0.05
RULE = (
    "nhận thay đổi nếu QLIKE val < v1 và p DM một phía (so với v1) qua Holm–Bonferroni 5 % trên họ 16 thay đổi; "
    "≥ 2 thay đổi được nhận → bộ gộp, nhận nếu thắng v1 với p < 0,05, không thì lấy thay đổi đơn QLIKE val nhỏ nhất"
)


@dataclass(frozen=True)
class FeatureSet:
    name: str
    features: tuple[str, ...]
    kind: str  # "ref" (v1), "change" (vào luật chọn), "path" (chỉ báo cáo), "combined" (bộ gộp)

    @property
    def version(self) -> str:
        """``feature_set_version`` của bộ; bộ ``v1`` cho đúng phiên bản của mô hình chính."""
        params = {**PARAMS, **CAND_PARAMS} if any(f in CANDIDATES for f in self.features) else PARAMS
        return feature_set_version(self.features, params)


def _ordered(keep: set[str], extra: Sequence[str] = ()) -> tuple[str, ...]:
    return tuple(f for f in FEATURES_V1 if f in keep) + tuple(extra)


def _v1_minus(*names: str) -> tuple[str, ...]:
    return _ordered(set(FEATURES_V1) - set(names))


def ablation_sets() -> tuple[list[FeatureSet], list[str]]:
    """(các bộ chạy, không trùng nhau; thứ tự các bước của chuỗi thêm dần)."""
    g = GROUPS_V1
    if sorted(f for v in g.values() for f in v) != sorted(FEATURES_V1):
        raise AssertionError("GROUPS_V1 phải chia đúng 19 feature v1, không thiếu không trùng")
    changes: list[tuple[str, tuple[str, ...]]] = [
        ("v1+thi_truong", FEATURES_V1 + MARKET),
        ("v1+su_kien", FEATURES_V1 + EVENTS),
        *[(f"v1-{k}", _v1_minus(*v)) for k, v in g.items()],
        *[(f"v1+{c}", (*FEATURES_V1, c)) for c in ("gk20", "ovn", "log_price", "traded20", "zero20", "bb_width")],
        ("v1-pk5", _v1_minus("pk5")),
        ("v1-ex_code", _v1_minus("ex_code")),
        ("v1-ret20_dist_ma20", _v1_minus("ret20", "dist_ma20")),
    ]
    acc: set[str] = set()
    path_feats = []
    for k in ("har", "bien_dong", "thanh_khoan", "chieu_gia"):
        acc |= set(g[k])
        path_feats.append((f"f{len(path_feats)}_{k}", _ordered(acc)))
    sets = [FeatureSet(REF, FEATURES_V1, "ref"), *[FeatureSet(n, f, "change") for n, f in changes]]
    by_feats = {s.features: s.name for s in sets}
    path = []
    for name, feats in [*path_feats, (REF, FEATURES_V1), ("f5_thi_truong", FEATURES_V1 + MARKET)]:
        path.append(by_feats.get(feats) or name)
        if feats not in by_feats:
            sets.append(FeatureSet(name, feats, "path"))
            by_feats[feats] = name
    last = FEATURES_V1 + MARKET + EVENTS
    sets.append(FeatureSet("f6_su_kien", last, "path"))
    path.append("f6_su_kien")
    if len({s.features for s in sets}) != len(sets) or len({s.name for s in sets}) != len(sets):
        raise AssertionError("hai bộ ablation trùng nhau")
    return sets, path


def combine(sets: Sequence[FeatureSet], names: Sequence[str]) -> FeatureSet:
    """Gộp các thay đổi được nhận: bỏ mọi feature v1 bị bỏ, thêm mọi feature mới (theo thứ tự thay đổi)."""
    by = {s.name: s for s in sets}
    drop: set[str] = set()
    extra: list[str] = []
    for n in names:
        f = by[n].features
        drop |= set(FEATURES_V1) - set(f)
        extra += [x for x in f if x not in FEATURES_V1 and x not in extra]
    return FeatureSet("combined", _ordered(set(FEATURES_V1) - drop, extra), "combined")


def holm(pvals: pd.Series) -> pd.Series:
    """p đã hiệu chỉnh Holm (1979): sắp tăng, p_(i)·(m − i + 1), lấy max tích luỹ, chặn ở 1."""
    p = pvals.astype("float64")
    order = p.sort_values(kind="mergesort")
    m = len(order)
    adj = np.minimum(1.0, np.maximum.accumulate(order.to_numpy() * (m - np.arange(m))))
    return pd.Series(adj, index=order.index).reindex(p.index)


def decide(s: pd.DataFrame, changes: Sequence[str], horizon: int, alpha: float = ALPHA) -> pd.DataFrame:
    """Bảng luật chọn: mỗi thay đổi so với v1, p Holm, có được nhận không."""
    rows = {c: compare(s, c, REF, horizon) for c in changes}
    t = pd.DataFrame.from_dict(rows, orient="index").rename_axis("feature_set")
    t["p_holm"] = holm(t["p_less"])
    t["accepted"] = (t["qlike"] < t["qlike_ref"]) & (t["p_holm"] <= alpha)
    return t.reset_index()


def choose(rule: pd.DataFrame, combined: dict | None) -> str:
    """Bộ được chọn theo :data:`RULE`.

    Không thay đổi nào được nhận → v1; bộ gộp nếu được nhận; không thì thay đổi đơn có QLIKE validation nhỏ nhất.
    """
    ok = rule[rule["accepted"]]
    if ok.empty:
        return REF
    if combined is not None and combined["accepted"]:
        return "combined"
    return str(ok.sort_values(["qlike", "feature_set"]).iloc[0]["feature_set"])


def run_sets(
    panel: pd.DataFrame,
    folds: Sequence[Fold],
    sets: Sequence[FeatureSet],
    base: LgbmConfig,
    seed: int,
    horizon: int,
    floor: float,
) -> VariantRun:
    """LightGBM trên từng bộ, cùng cấu hình/seed/fold. ``folds`` chỉ gồm fold của một vai (val hoặc test)."""
    roles = {fo.role for fo in folds}
    if len(roles) != 1:
        raise ValueError(f"run_sets chạy từng vai một, nhận {sorted(roles)}")
    for fs in sets:
        missing = [f for f in fs.features if f not in panel.columns]
        if missing:
            raise KeyError(f"panel thiếu cột {missing} cho bộ {fs.name}: build_panel(candidates=True)")
    variants = {s.name: Variant(s.features, base) for s in sets}
    run = run_variants(panel, folds, variants, "feature_set", seed, horizon, floor)
    first = ["feature_set", *[c for c in run.folds.columns if c != "feature_set"]]
    return VariantRun(run.preds, run.folds[first], run.seconds)
