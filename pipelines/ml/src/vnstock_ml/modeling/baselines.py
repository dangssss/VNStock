"""Mô hình mốc: naive, EWMA, HAR (task T052; ADR-0013 mục 1, 5).

Mọi dự báo là **σ ngày của 5 phiên tới** (cùng đơn vị với nhãn ``y``), tính tại phiên t chỉ từ dữ liệu ≤ t.

- ``naive``: σ̂ = ``cc20`` (biến động close-to-close 20 phiên, trung bình 0). Mốc của KPI (skill QLIKE ≥ 10 %).
- ``ewma``: σ̂ = ``ewma`` (RiskMetrics λ = 0,94).
- ``*_cal``: mốc nhân thêm một hằng số ``c`` fit lại mỗi phiên trên cửa sổ train: ``σ̂² = c · h²`` với
  ``c = mean(y² / h²)`` — chính là hằng số làm QLIKE trên train nhỏ nhất (đạo hàm của QLIKE theo ``c`` bằng 0 tại đó).
  EDA chấm naive theo cách này ("naive cc20 hiệu chỉnh", skill EWMA 11,2 %), nên ngưỡng của cổng so được với EDA.
- **HAR** (Corsi 2009) với ba tầng biến động ``cc5, cc20, cc60`` (tuần, tháng, quý — cùng đầu vào HAR-log của EDA;
  không dùng tầng 1 phiên vì |r| ngày bằng 0 ở phiên không khớp, log không xác định):

      log-HAR:   ln y = b0 + b1·ln cc5 + b2·ln cc20 + b3·ln cc60 + e
      HAR mức:   y²   = b0 + b1·cc5²  + b2·cc20² + b3·cc60² + e     (đơn vị %², chỉ để so, không vào lựa chọn)

  Fit lại **mỗi phiên** t trên ``window`` phiên kết thúc tại t − H − 1
  (:func:`~vnstock_ml.modeling.split.rolling_window`),
  chỉ trên ô thuộc universe và có nhãn. Bốn biến thể (ADR-0013 mục 5, theo Audrino & Chassot 2024, bảng 5):

  - ``pooled``: một bộ hệ số cho mọi mã; ``per-symbol``: hệ số riêng từng mã (mã có < ``min_obs`` quan sát trong cửa
    sổ, hoặc ma trận suy biến, thì dùng dự báo của bản gộp cùng cửa sổ — số ô phải dùng được trả về để báo cáo);
  - ``ols`` hoặc ``wls``. A&C chỉ ghi WLS theo Clements & Preve (2021) mà không nêu trọng số, nên ở đây dùng WLS khả
    thi (FGLS, Wooldridge, *Introductory Econometrics*, mục 8.4): fit OLS → hồi quy ``ln(e²)`` lên cùng biến → trọng
    số ``1 / exp(ln ê²)``, tức quan sát có phần dư dự kiến lớn (mã nhỏ, biến động cao) bị giảm trọng số.

  Đổi ngược log-HAR về phương sai: ``σ̂² = c · exp(2·x'b)`` với ``c = mean(exp(2e))`` trên cửa sổ train (smearing của
  Duan 1983). Đây cũng là hằng số làm QLIKE trên train nhỏ nhất cho dạng ``c · exp(2x'b)``, nên không cần giả định
  phần dư chuẩn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vnstock_ml.modeling.split import rolling_window

#: Cột dự báo của các mốc, theo thứ tự trong mọi bảng kết quả (``har_lvl``: HAR mức, chỉ để so).
BASES: tuple[str, ...] = ("naive", "naive_cal", "ewma", "ewma_cal", "har", "har_lvl")
#: Mốc của KPI (skill QLIKE ≥ 10 %): naive hiệu chỉnh, cùng cách EDA chấm khi đặt ngưỡng (log 11/12/2026).
KPI_BASE = "naive_cal"
HAR_REGRESSORS: tuple[str, ...] = ("cc5", "cc20", "cc60")
_K = len(HAR_REGRESSORS) + 1  # + hệ số chặn
_IU = np.triu_indices(_K)
_E2_MIN = 1e-6  # chặn dưới e² trước khi lấy log ở bước phụ của FGLS (|e| = 0,001 trên thang log)
_COND_MAX = 1e10


@dataclass(frozen=True)
class HarSpec:
    form: str = "log"  # "log" | "level"
    pooled: bool = True
    wls: bool = False
    window: int | None = 1000  # số phiên; None = expanding (mọi phiên từ đầu dữ liệu)

    def __post_init__(self) -> None:
        if self.form not in ("log", "level"):
            raise ValueError(f"form phải là 'log' hoặc 'level': {self.form!r}")
        if self.window is not None and self.window <= _K:
            raise ValueError("window phải lớn hơn số hệ số")

    @property
    def name(self) -> str:
        w = "exp" if self.window is None else f"w{self.window}"
        form = "log" if self.form == "log" else "lvl"
        return f"har{form}_{'pool' if self.pooled else 'sym'}_{'wls' if self.wls else 'ols'}_{w}"

    def params(self) -> dict[str, str]:
        return {
            "har.form": self.form,
            "har.pooled": str(self.pooled),
            "har.wls": str(self.wls),
            "har.window": "expanding" if self.window is None else str(self.window),
            "har.regressors": ",".join(HAR_REGRESSORS),
        }


# ------------------------------------------------------------------------------------------------- mốc đơn giản


def naive(panel: pd.DataFrame, floor: float) -> pd.Series:
    return panel["cc20"].clip(lower=floor)


def ewma(panel: pd.DataFrame, floor: float) -> pd.Series:
    return panel["ewma"].clip(lower=floor)


def calibrated(
    panel: pd.DataFrame, base: pd.Series, eval_sess: np.ndarray, window: int | None, horizon: int, floor: float
) -> pd.Series:
    """``σ̂ = sqrt(c_t) · base`` với ``c_t = mean(y²/base²)`` trên cửa sổ train của phiên t (ô universe có nhãn)."""
    ok = panel["in_universe"].to_numpy() & panel["y"].notna().to_numpy() & base.notna().to_numpy()
    sess = panel["sess"].to_numpy()
    ratio = (panel["y"].to_numpy() / base.to_numpy()) ** 2
    order = np.argsort(sess[ok], kind="stable")
    s_ok, r_ok = sess[ok][order], ratio[ok][order]
    csum = np.concatenate([[0.0], np.cumsum(r_ok)])
    out = np.full(len(panel), np.nan)
    base_v = base.to_numpy("float64")
    for t, rows in _rows_by_session(sess, np.ones(len(panel), dtype=bool), eval_sess):
        lo, hi = rolling_window(t, window, horizon)
        a, b = np.searchsorted(s_ok, lo, "left"), np.searchsorted(s_ok, hi, "right")
        if b <= a:
            continue
        c = (csum[b] - csum[a]) / (b - a)
        out[rows] = np.sqrt(c) * base_v[rows]
    return pd.Series(out, index=panel.index).clip(lower=floor)


def _rows_by_session(sess: np.ndarray, mask: np.ndarray, eval_sess: np.ndarray):
    """``(t, chỉ số dòng)`` cho từng phiên chấm, chỉ lấy dòng thoả ``mask`` (một lần sắp xếp, không quét lại bảng)."""
    ev = np.unique(np.asarray(eval_sess, dtype=int))
    idx = np.flatnonzero(mask & np.isin(sess, ev))
    idx = idx[np.argsort(sess[idx], kind="stable")]
    s = sess[idx]
    for t in ev:
        a, b = np.searchsorted(s, t, "left"), np.searchsorted(s, t, "right")
        yield int(t), idx[a:b]


# ------------------------------------------------------------------------------------------------------------ HAR


def har_design(panel: pd.DataFrame, form: str, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """(X không có hằng số, z) theo dạng HAR. Mức: đơn vị %² để ma trận X'X không quá lệch thang."""
    cc = panel[list(HAR_REGRESSORS)].to_numpy("float64")
    y = panel["y"].to_numpy("float64")
    if form == "log":
        return np.log(np.clip(cc, floor, None)), np.log(np.clip(y, floor, None))
    return (100 * cc) ** 2, (100 * y) ** 2


def _with_const(x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), x])


def group_ols(
    x1: np.ndarray, z: np.ndarray, codes: np.ndarray, n_groups: int, w: np.ndarray | None = None, min_obs: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """(Hệ số ``(G, K)``, cờ hợp lệ ``(G,)``) của OLS/WLS riêng từng nhóm, giải phương trình chuẩn theo lô.

    ``x1`` đã có cột hằng số. Nhóm có < ``min_obs`` dòng hoặc X'WX gần suy biến (cond > 1e10) là không hợp lệ.
    """
    ww = np.ones(len(z)) if w is None else w
    xtx = np.zeros((n_groups, _K, _K))
    for i, j in zip(*_IU, strict=True):
        v = np.bincount(codes, weights=ww * x1[:, i] * x1[:, j], minlength=n_groups)
        xtx[:, i, j] = v
        xtx[:, j, i] = v
    xty = np.stack([np.bincount(codes, weights=ww * x1[:, i] * z, minlength=n_groups) for i in range(_K)], axis=1)
    cnt = np.bincount(codes, minlength=n_groups)
    ok = cnt >= max(min_obs, _K)
    beta = np.full((n_groups, _K), np.nan)
    if ok.any():
        idx = np.flatnonzero(ok)
        cond = np.linalg.cond(xtx[idx])
        idx = idx[np.isfinite(cond) & (cond < _COND_MAX)]
        if len(idx):
            beta[idx] = np.linalg.solve(xtx[idx], xty[idx][..., None])[..., 0]
        ok = np.zeros(n_groups, dtype=bool)
        ok[idx] = True
    return beta, ok


def fit_har(
    x: np.ndarray,
    z: np.ndarray,
    codes: np.ndarray,
    n_groups: int,
    *,
    wls: bool,
    form: str,
    min_obs: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit một cửa sổ: (hệ số ``(G, K)``, smearing ``c`` ``(G,)``, cờ hợp lệ ``(G,)``). ``codes`` = 0 cho bản gộp."""
    x1 = _with_const(x)
    beta, ok = group_ols(x1, z, codes, n_groups, min_obs=min_obs)
    if wls:
        use = ok[codes]
        e = z - np.einsum("nk,nk->n", x1, beta[codes])
        le2 = np.log(np.clip(np.where(use, e, 1.0) ** 2, _E2_MIN, None))
        aux, ok_aux = group_ols(x1[use], le2[use], codes[use], n_groups, min_obs=min_obs)
        ok &= ok_aux
        use = ok[codes]
        w = np.exp(-np.einsum("nk,nk->n", x1[use], aux[codes[use]]))
        beta_w, ok_w = group_ols(x1[use], z[use], codes[use], n_groups, w=w, min_obs=min_obs)
        ok &= ok_w
        beta = np.where(ok[:, None], beta_w, np.nan)
    c = np.ones(n_groups)
    if form == "log":
        use = ok[codes]
        e = z[use] - np.einsum("nk,nk->n", x1[use], beta[codes[use]])
        cnt = np.bincount(codes[use], minlength=n_groups)
        c = np.bincount(codes[use], weights=np.exp(2 * e), minlength=n_groups) / np.maximum(cnt, 1)
    return beta, c, ok


def har_predict(x: np.ndarray, beta: np.ndarray, c: np.ndarray, form: str, floor: float) -> np.ndarray:
    """σ̂ từ ma trận ``x`` (:func:`har_design`), hệ số và hằng số smearing của từng dòng."""
    lin = np.einsum("nk,nk->n", _with_const(x), beta)
    if form == "log":
        return np.sqrt(c) * np.exp(lin)
    return np.sqrt(np.clip(lin, (100 * floor) ** 2, None)) / 100


@dataclass
class HarResult:
    pred: pd.Series  # σ̂ cho các ô universe của phiên chấm (index theo panel)
    fallback_share: float  # tỉ lệ ô của bản per-symbol phải dùng dự báo gộp
    coef: pd.DataFrame  # hệ số bản gộp theo phiên (để báo cáo / kiểm tra ổn định)


def har_forecast(
    panel: pd.DataFrame,
    spec: HarSpec,
    eval_sess: np.ndarray,
    horizon: int,
    floor: float,
    min_obs: int = 100,
    shuffle: np.random.Generator | None = None,
) -> HarResult:
    """Dự báo HAR fit lại mỗi phiên trong ``eval_sess`` cho mọi ô universe của phiên đó.

    ``min_obs`` (per-symbol): 100 quan sát ≈ 25 quan sát cho mỗi hệ số; dưới mức đó dùng bản gộp.
    ``shuffle``: chỉ cho sanity C09 — hoán vị nhãn trong cửa sổ train của từng lần fit (giữ phân phối nhãn của cửa sổ,
    phá mọi liên hệ feature → nhãn, không đưa nhãn tương lai vào).
    """
    x_all, z_all = har_design(panel, spec.form, floor)
    sess = panel["sess"].to_numpy()
    inu = panel["in_universe"].to_numpy(bool)
    x_ok = np.isfinite(x_all).all(axis=1)
    train = inu & x_ok & np.isfinite(z_all)
    codes_all, _ = pd.factorize(panel["symbol"])
    n_sym = int(codes_all.max()) + 1

    tr = np.flatnonzero(train)
    tr = tr[np.argsort(sess[tr], kind="stable")]
    s_tr = sess[tr]
    out = np.full(len(panel), np.nan)
    n_eval = n_fallback = 0
    coef_rows = []
    for t, rows_t in _rows_by_session(sess, inu & x_ok, eval_sess):
        lo, hi = rolling_window(t, spec.window, horizon)
        a, b = np.searchsorted(s_tr, lo, "left"), np.searchsorted(s_tr, hi, "right")
        if b - a <= _K or not len(rows_t):
            continue
        w_idx = tr[a:b]
        xw, zw = x_all[w_idx], z_all[w_idx]
        if shuffle is not None:
            zw = shuffle.permutation(zw)
        bp, cp, okp = fit_har(xw, zw, np.zeros(len(w_idx), dtype=int), 1, wls=spec.wls, form=spec.form)
        if not okp[0]:
            continue
        coef_rows.append({"sess": t, "n": b - a, "c": cp[0], **{f"b{i}": bp[0, i] for i in range(_K)}})
        xt = x_all[rows_t]
        pred = har_predict(xt, np.repeat(bp, len(rows_t), 0), np.repeat(cp, len(rows_t)), spec.form, floor)
        if not spec.pooled:
            bs, cs, oks = fit_har(xw, zw, codes_all[w_idx], n_sym, wls=spec.wls, form=spec.form, min_obs=min_obs)
            ct = codes_all[rows_t]
            has = oks[ct]
            if has.any():
                pred[has] = har_predict(xt[has], bs[ct[has]], cs[ct[has]], spec.form, floor)
            n_fallback += int((~has).sum())
        n_eval += len(rows_t)
        out[rows_t] = pred
    res = pd.Series(np.clip(out, floor, None), index=panel.index).where(~np.isnan(out))
    return HarResult(res, n_fallback / n_eval if n_eval else float("nan"), pd.DataFrame(coef_rows))
