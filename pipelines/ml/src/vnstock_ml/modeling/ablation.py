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

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vnstock_ml.config import LgbmConfig
from vnstock_ml.features.candidates import CAND_PARAMS, CANDIDATES, EVENTS, MARKET
from vnstock_ml.features.v1 import FEATURES_V1, PARAMS, feature_set_version
from vnstock_ml.modeling.lgbm import lgbm_forecast
from vnstock_ml.modeling.metrics import compare
from vnstock_ml.modeling.split import Fold

log = logging.getLogger(__name__)

#: Nhóm của 19 feature v1 (log T062 mục 1).
GROUPS_V1: dict[str, tuple[str, ...]] = {
    "har": ("cc5", "cc20", "cc60"),
    "bien_dong": ("ewma", "pk5", "pk20", "range1", "vol_ratio"),
    "thanh_khoan": ("vol_surp", "log_adv", "rel_tick", "ex_code"),
    "chieu_gia": ("r1", "ret5", "ret20", "dist_ma20", "abs_pctb"),
    "tran_san": ("hit_up", "hit_dn"),
}
#: Nhóm ứng viên thêm nguyên nhóm.
GROUPS_NEW: dict[str, tuple[str, ...]] = {"thi_truong": MARKET, "su_kien": EVENTS}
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


@dataclass
class AblationRun:
    preds: pd.DataFrame  # cột = tên bộ, index = dòng panel thuộc cửa sổ chấm của các fold đã chạy
    folds: pd.DataFrame  # feature_set, fold, best_iter, es_qlike, n_train, seconds
    seconds: dict[str, float]


def run_sets(
    panel: pd.DataFrame,
    folds: Sequence[Fold],
    sets: Sequence[FeatureSet],
    base: LgbmConfig,
    seed: int,
    horizon: int,
    floor: float,
) -> AblationRun:
    """LightGBM trên từng bộ, cùng cấu hình/seed/fold. ``folds`` chỉ gồm fold của một vai (val hoặc test)."""
    roles = {fo.role for fo in folds}
    if len(roles) != 1:
        raise ValueError(f"run_sets chạy từng vai một, nhận {sorted(roles)}")
    sess = panel["sess"].to_numpy()
    rows = np.zeros(len(panel), bool)
    for fo in folds:
        rows |= (sess >= fo.test_start) & (sess <= fo.test_end)
    idx = np.flatnonzero(rows)
    preds: dict[str, np.ndarray] = {}
    infos: list[pd.DataFrame] = []
    secs: dict[str, float] = {}
    for fs in sets:
        missing = [f for f in fs.features if f not in panel.columns]
        if missing:
            raise KeyError(f"panel thiếu cột {missing} cho bộ {fs.name}: build_panel(candidates=True)")
        t0 = time.time()
        res = lgbm_forecast(panel, folds, fs.features, base, seed, horizon, floor)
        secs[fs.name] = time.time() - t0
        preds[fs.name] = res.pred[idx]
        infos.append(res.fold_table().assign(feature_set=fs.name))
        log.info("%-20s %2d feature: %.0fs", fs.name, len(fs.features), secs[fs.name])
    fold_tab = pd.concat(infos, ignore_index=True)
    fold_tab = fold_tab[["feature_set", *[c for c in fold_tab.columns if c != "feature_set"]]]
    return AblationRun(pd.DataFrame(preds, index=panel.index[idx]), fold_tab, secs)
