"""C05: các ước lượng biến động ngày không lệch khi σ biết trước.

Giá đi theo chuyển động Brown không trôi, giá mở cửa = giá đóng cửa hôm trước. Theo lý thuyết, kỳ vọng của r²,
Parkinson (1980) và Garman–Klass (1980) đều bằng σ². Nến mô phỏng đi qua DQ gate, lưới phiên và hàm feature thật.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.features import build_features
from vnstock_ml.features.candidates import build_candidates

SIGMA, N_SYMBOLS, N_DAYS, STEPS = 0.01, 100, 1_000, 64  # 10⁵ ngày; biên độ 7 % = 7σ nên không ngày nào bị cắt


def brownian_bars() -> pd.DataFrame:
    """Đỉnh và đáy của từng bước lấy từ phân phối đúng của cầu Brown: P(max > m) = exp(−2(m − a)(m − b)/s²).

    Chỉ nhìn giá ở cuối mỗi bước thì đỉnh–đáy hẹp hơn thật: với 64 bước, Parkinson thấp đi 15,5 %.
    """
    s2, days, out = SIGMA**2 / STEPS, pd.bdate_range("2019-01-01", periods=N_DAYS), []
    for k in range(N_SYMBOLS):
        rng = np.random.default_rng([5, k])
        step = rng.normal(0, np.sqrt(s2), (N_DAYS, STEPS))
        end = step.cumsum(axis=1)
        middle = end - step / 2
        up, down = (np.sqrt(step**2 - 2 * s2 * np.log(1 - rng.random(step.shape))) / 2 for _ in range(2))
        r = end[:, -1]
        first = r.cumsum() - r
        paths = {"open": first, "high": first + (middle + up).max(1), "low": first + (middle - down).min(1)}
        bars = {f"{name}_vnd": np.round(200_000 * np.exp(x)) for name, x in (paths | {"close": first + r}).items()}
        out.append(pd.DataFrame({"symbol": f"B{k:02d}", "trade_date": days, "exchange": "HOSE", **bars}))
    return pd.concat(out, ignore_index=True).assign(volume_shares=100_000, bar_time="09:00")


@pytest.fixture(scope="module")
def estimates(synth) -> pd.DataFrame:
    grid = synth.make_grid(brownian_bars())
    feats = build_features(grid)
    return feats.assign(gk20=build_candidates(grid, feats)["gk20"])


@pytest.mark.parametrize("name", ["cc20", "pk20", "gk20"])
def test_khong_lech(estimates, name):
    assert (estimates[name] ** 2).mean() == pytest.approx(SIGMA**2, rel=0.02)
