"""GARCH(1,1) và GJR-GARCH trên top mã thanh khoản (task T053; mốc kinh tế lượng kinh điển, plan M-03, M-04).

    GARCH(1,1):  σ²_t = ω + α·r²_{t−1} + β·σ²_{t−1}
    GJR:         σ²_t = ω + (α + γ·1[r_{t−1} < 0])·r²_{t−1} + β·σ²_{t−1}       (Glosten, Jagannathan & Runkle 1993)

- Ước lượng riêng từng mã bằng QMLE (phân phối chuẩn, trung bình 0 — cùng giả định trung bình 0 với nhãn), thư viện
  ``arch``; lợi suất nhân 100 (%) để bộ tối ưu ổn định.
- Mỗi fold walk-forward: fit **một lần** trên cửa sổ train của fold (cùng mốc ``train_end = test_start − H − 1`` với
  mọi mô hình), rồi giữ tham số và **lọc** σ² qua từng phiên của fold: dự báo tại t dùng lợi suất ≤ t
  (``ARCHModelResult.forecast(start=t)``). Fit lại mỗi phiên cho ~50 mã × 252 phiên quá đắt và không phải cách dùng
  GARCH thông thường.
- Dự báo 5 phiên: ``σ̂ = sqrt( (1/5) · Σ_{h=1..5} E_t[σ²_{t+h}] ) / 100`` — cùng định nghĩa với nhãn y.
- Lợi suất là ``r_use`` trên lưới phiên (phiên không khớp r = 0, lợi suất lỗi = 0), giống feature và nhãn.
- Mã có cờ hội tụ ≠ 0 hoặc tham số ngoài miền dừng (α + β + γ/2 ≥ 1) được đếm và bỏ khỏi bảng so sánh của fold đó.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vnstock_ml.modeling.split import Fold


@dataclass
class GarchFit:
    symbol: str
    fold: str
    kind: str
    converged: bool
    stationary: bool
    params: dict[str, float]
    loglik: float


def top_symbols(panel: pd.DataFrame, n: int, at_sess: int, min_history: int) -> list[str]:
    """``n`` mã có ADV20 lớn nhất trong universe tại phiên ``at_sess`` (point-in-time), có đủ ``min_history`` phiên
    trên lưới trước đó (để fold đầu có cửa sổ train đầy đủ)."""
    day = panel[(panel["sess"] == at_sess) & panel["in_universe"]]
    first = panel.groupby("symbol")["sess"].min()
    ok = day[day["symbol"].map(first) <= at_sess - min_history]
    return ok.sort_values("log_adv", ascending=False)["symbol"].head(n).tolist()


def _model(r100: pd.Series, kind: str):
    from arch import arch_model

    o = 1 if kind == "gjr" else 0
    return arch_model(r100, mean="Zero", vol="GARCH", p=1, o=o, q=1, dist="normal", rescale=False)


def fit_forecast(
    returns: pd.Series, fold: Fold, horizon: int, kind: str = "garch", symbol: str = ""
) -> tuple[pd.Series, GarchFit]:
    """``returns``: lợi suất log của một mã, index = ``sess`` liên tục.

    Trả (σ̂ theo phiên chấm của fold, thông tin fit).
    """
    r = returns.loc[fold.train_start : fold.test_end].astype("float64") * 100.0
    am = _model(r, kind)
    last = int(np.searchsorted(r.index.to_numpy(), fold.train_end, "right"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(last_obs=last, disp="off", show_warning=False)
    p = res.params
    gamma = float(p.get("gamma[1]", 0.0))
    persist = float(p["alpha[1]"] + p["beta[1]"] + gamma / 2)
    info = GarchFit(
        symbol,
        fold.name,
        kind,
        converged=int(res.convergence_flag) == 0,
        stationary=persist < 1,
        params={k: float(v) for k, v in p.items()} | {"persistence": persist},
        loglik=float(res.loglikelihood),
    )
    start = int(np.searchsorted(r.index.to_numpy(), fold.test_start, "left"))
    fc = res.forecast(horizon=horizon, start=start, reindex=False)
    var = fc.variance  # dòng = phiên dự báo t (dữ liệu ≤ t), cột h.1 … h.H
    sig = np.sqrt(var.mean(axis=1)) / 100.0
    sig.index = r.index[start : start + len(sig)]
    return sig.loc[fold.test_start : fold.test_end], info


def fit_full(returns: pd.Series, kind: str = "gjr"):
    """Fit một lần trên cả chuỗi (để đối chiếu tham số với NYU V-Lab, R46)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _model(returns.astype("float64") * 100.0, kind).fit(disp="off", show_warning=False)


def garch_predictions(
    frame: pd.DataFrame, folds: list[Fold], horizon: int, top: int, min_history: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dự báo ``garch``, ``gjr`` (σ̂) cho ``top`` mã chọn tại phiên chấm đầu tiên.

    Trả (bảng 2 cột ``garch``, ``gjr`` cùng index với ``frame``, bảng fit từng mã × fold). Không chép ``frame``: panel
    4,2 triệu dòng nặng ~1 GB, chép thêm một bản làm job ml-train vượt trần RAM của container.

    Ô ngoài top mã, hoặc fit không hội tụ / không dừng, để NaN (không vào bảng so sánh GARCH).
    """
    syms = top_symbols(frame, top, folds[0].test_start - 1, min_history)
    symbol, sess = frame["symbol"], frame["sess"]
    out = pd.DataFrame(np.nan, index=frame.index, columns=["garch", "gjr"])
    fits: list[GarchFit] = []
    for sym in syms:
        rows = symbol == sym
        r = frame.loc[rows, ["sess", "r_use"]].set_index("sess")["r_use"].fillna(0.0)
        for fold in folds:
            for kind in ("garch", "gjr"):
                sig, info = fit_forecast(r, fold, horizon, kind, sym)
                fits.append(info)
                if info.converged and info.stationary:
                    m = rows & sess.between(fold.test_start, fold.test_end)
                    out.loc[m, kind] = sess[m].map(sig).to_numpy()
    tab = pd.DataFrame(
        [
            {
                "symbol": x.symbol,
                "fold": x.fold,
                "kind": x.kind,
                "converged": x.converged,
                "stationary": x.stationary,
                "loglik": x.loglik,
                **x.params,
            }
            for x in fits
        ]
    )
    return out, tab
