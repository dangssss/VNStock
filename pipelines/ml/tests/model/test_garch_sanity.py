"""C10 — phục hồi tham số trên dữ liệu mô phỏng (T055): GARCH ước lượng đúng tham số đã biết; HAR thắng naive.

Dữ liệu mô phỏng có tham số biết trước là cách duy nhất kiểm được "bộ ước lượng + đường dự báo" đúng mà không phụ thuộc
dữ liệu thật: nếu GARCH không tìm lại được (ω, α, β) đã dùng để sinh, hoặc HAR không thắng naive trên một quá trình mà
biến động có trí nhớ, thì lỗi nằm ở code chứ không ở thị trường.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.modeling import baselines as bl
from vnstock_ml.modeling.garch import fit_forecast, garch_model
from vnstock_ml.modeling.metrics import qlike
from vnstock_ml.modeling.split import Fold

pytest.importorskip("arch")
H = 5


def simulate_garch(n: int, omega: float, alpha: float, beta: float, gamma: float = 0.0, seed: int = 0) -> np.ndarray:
    """Lợi suất (đơn vị 1, không phải %) của GJR-GARCH với tham số theo %² như ``arch``."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n + 500)
    r = np.zeros(n + 500)
    s2 = omega / (1 - alpha - beta - gamma / 2)
    for t in range(1, n + 500):
        s2 = omega + (alpha + gamma * (r[t - 1] < 0)) * r[t - 1] ** 2 + beta * s2
        r[t] = np.sqrt(s2) * z[t]
    return r[500:] / 100.0


@pytest.mark.parametrize(
    ("kind", "true"),
    [
        ("garch", {"omega": 0.05, "alpha[1]": 0.10, "beta[1]": 0.85}),
        ("gjr", {"omega": 0.05, "alpha[1]": 0.06, "gamma[1]": 0.08, "beta[1]": 0.85}),
    ],
)
def test_C10_garch_phuc_hoi_tham_so(kind, true):
    r = simulate_garch(4000, true["omega"], true["alpha[1]"], true["beta[1]"], true.get("gamma[1]", 0.0), seed=11)
    res = garch_model(pd.Series(r) * 100.0, kind).fit(disp="off", show_warning=False)
    for name, value in true.items():
        lo = res.params[name] - 1.96 * res.std_err[name]
        hi = res.params[name] + 1.96 * res.std_err[name]
        assert lo <= value <= hi, f"{name}: {value} ngoài khoảng tin cậy 95 % [{lo:.4f}; {hi:.4f}]"


def test_C10_du_bao_garch_point_in_time():
    r = pd.Series(simulate_garch(1500, 0.05, 0.1, 0.85, seed=3))
    fold = Fold("test", 0, 0, 1200, 1206, 1226)
    sig, info = fit_forecast(r, fold, H, "garch")
    assert info.converged and info.stationary
    assert list(sig.index) == list(range(1206, 1227))
    # đổi lợi suất sau phiên t: dự báo tại ≤ t không đổi
    t = 1215
    r2 = r.copy()
    r2.loc[t + 1 :] *= 5
    sig2, _ = fit_forecast(r2, fold, H, "garch")
    pd.testing.assert_series_equal(sig.loc[:t], sig2.loc[:t], check_exact=True)
    assert not np.allclose(sig.loc[t + 1 :], sig2.loc[t + 1 :])


def test_C10_har_thang_naive_tren_du_lieu_mo_phong():
    """Panel 20 mã GARCH (bền 0,98): HAR-log fit lại mỗi phiên phải thắng naive cc20 theo QLIKE."""
    rows = []
    for k in range(20):
        r = simulate_garch(1300, 0.04, 0.08, 0.90, seed=100 + k)
        s = pd.Series(r)
        r2 = s**2
        f = pd.DataFrame({"symbol": f"S{k}", "sess": np.arange(len(r))})
        for n in (5, 20, 60):
            f[f"cc{n}"] = np.sqrt(r2.rolling(n).mean())
        f["ewma"] = np.sqrt(r2.ewm(alpha=0.06, adjust=False).mean())
        fwd = sum(r2.shift(-k) for k in range(1, H + 1))
        f["y"] = np.sqrt(fwd / H).clip(lower=1e-3)
        f["in_universe"] = f["cc60"].notna()
        rows.append(f)
    p = pd.concat(rows, ignore_index=True)
    ev = np.arange(1000, 1290)
    p["har"] = bl.har_forecast(p, bl.HarSpec("log", True, False, 500), ev, H, 1e-3).pred
    p["naive"] = bl.naive(p, 1e-3)
    s = p[p.sess.isin(ev) & p.y.notna()]
    q_har, q_naive = qlike(s.y, s.har).mean(), qlike(s.y, s.naive).mean()
    assert q_har < q_naive * 0.95, (q_har, q_naive)
