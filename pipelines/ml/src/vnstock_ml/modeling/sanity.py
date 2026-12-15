"""Sanity check chống rò rỉ trên dữ liệu thật (task T055; giả thuyết H16, test C09).

Ba phép thử, đều chạy trên fold validation với HAR đã chọn (M4 chạy lại với LightGBM):

1. **Xáo nhãn trong cửa sổ train** (C09): mỗi lần fit, hoán vị nhãn của cửa sổ train → mô hình không còn học được gì
   từ feature, chỉ còn mức trung bình của cửa sổ. So với dự báo hằng số ``sqrt(mean y²)`` của cùng cửa sổ, skill QLIKE
   phải ≈ 0 (|skill| < 1 %). Nếu skill vẫn dương, pipeline đang lấy thông tin nhãn qua đường khác (feature, chấm điểm).
2. **Xáo nhãn trong từng ngày** (cách ghi trong kế hoạch): giữ mức trung bình của từng ngày, chỉ phá thứ tự giữa các
   mã. HAR gộp vẫn học được hệ số dương từ biến động theo thời gian (ngày biến động cao → mọi mã cao), nên phép thử này
   **không** kỳ vọng skill ≈ 0; báo cáo để giải thích vì sao C09 dùng cách 1.
3. **Bỏ gap**: train trên mọi phiên s ≤ t − 1 (nhãn của s = t − 1 … t − 4 trùm t+1 … t+4, tức tương lai) → skill phải
   **tăng giả**, cho thấy gap H phiên là cần thiết và test C03 chặn đúng chỗ.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vnstock_ml.modeling import baselines as bl
from vnstock_ml.modeling.metrics import score, skill

_COLS = ("symbol", "sess", "in_universe", "y", *bl.HAR_REGRESSORS)


def shuffle_within_day(frame: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Nhãn hoán vị giữa các ô universe có nhãn của cùng một phiên."""
    y = frame["y"].copy()
    ok = frame["in_universe"] & y.notna()
    sub = frame.loc[ok, ["sess"]].assign(y=y[ok])
    sub["y"] = sub.groupby("sess")["y"].transform(lambda s: rng.permutation(s.to_numpy()))
    y.loc[ok] = sub["y"]
    return y


def run_sanity(
    frame: pd.DataFrame, spec: bl.HarSpec, eval_sess: np.ndarray, horizon: int, floor: float, seed: int
) -> pd.DataFrame:
    """Bảng kết quả 3 phép thử; cột ``ok`` là kết luận theo tiêu chí của từng phép."""
    rng = np.random.default_rng(seed)
    # chỉ các cột HAR, hiệu chỉnh và chấm điểm đọc: chép cả panel (~1 GB mỗi bản, ở đây 2 bản) làm job vượt trần RAM
    f = frame[list(_COLS)].copy()
    window = spec.window
    f["const"] = bl.calibrated(f, pd.Series(1.0, index=f.index), eval_sess, window, horizon, floor)
    f["har"] = bl.har_forecast(f, spec, eval_sess, horizon, floor).pred
    f["har_shuf"] = bl.har_forecast(f, spec, eval_sess, horizon, floor, shuffle=rng).pred
    fd = f.copy()
    fd["y"] = shuffle_within_day(f, rng)
    f["har_dayshuf"] = bl.har_forecast(fd, spec, eval_sess, horizon, floor).pred
    f["har_nogap"] = bl.har_forecast(f, spec, eval_sess, 0, floor).pred
    cols = ["const", "har", "har_shuf", "har_dayshuf", "har_nogap"]
    s = f[f["sess"].isin(eval_sess) & f["in_universe"] & f["y"].notna()].dropna(subset=cols)
    sc = {c: score(s, c) for c in cols}
    q = {c: sc[c]["qlike"] for c in cols}
    rows = [
        {
            "test": "C09 xáo nhãn trong cửa sổ train",
            "model": "har_shuf",
            "ref": "const",
            "skill_qlike": skill(q["har_shuf"], q["const"]),
            "criterion": "|skill| < 1 %",
        },
        {
            "test": "xáo nhãn trong từng ngày (kế hoạch)",
            "model": "har_dayshuf",
            "ref": "const",
            "skill_qlike": skill(q["har_dayshuf"], q["const"]),
            "criterion": "không kỳ vọng ≈ 0 (giữ biến động theo ngày)",
        },
        {
            "test": "bỏ gap (train tới t − 1)",
            "model": "har_nogap",
            "ref": "har",
            "skill_qlike": skill(q["har_nogap"], q["har"]),
            "criterion": "> 0 (tăng giả)",
        },
        {
            "test": "tham chiếu: HAR thật",
            "model": "har",
            "ref": "const",
            "skill_qlike": skill(q["har"], q["const"]),
            "criterion": "> 0",
        },
    ]
    out = pd.DataFrame(rows)
    out["qlike_model"] = [q[r["model"]] for r in rows]
    out["qlike_ref"] = [q[r["ref"]] for r in rows]
    out["spearman_daily"] = [sc[r["model"]]["spearman_daily"] for r in rows]
    out["ok"] = [
        abs(out.loc[0, "skill_qlike"]) < 0.01,
        True,
        out.loc[2, "skill_qlike"] > 0,
        out.loc[3, "skill_qlike"] > 0,
    ]
    out["n_obs"] = len(s)
    return out
