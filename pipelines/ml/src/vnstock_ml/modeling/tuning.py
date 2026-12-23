"""T061 — tìm tham số cây LightGBM chỉ trên các fold validation (ADR-0013 mục 4).

**Cách rút cấu hình.** Latin hypercube rời rạc (McKay, Beckman & Conover 1979) trên lưới ``ml.lgbm_tuning``.
- Mỗi tham số: các mức của nó được lặp cho đủ số cấu hình rồi xáo độc lập với tham số khác. Mỗi mức vì vậy xuất hiện gần
  đều nhau, và bảng kết quả đọc được ảnh hưởng riêng của từng tham số.
- Lý do không dùng lưới đầy đủ: 4 tham số × 4–6 mức là 480 điểm, quá trần 30 cấu hình của kế hoạch. Tìm ngẫu nhiên hiệu
  quả hơn lưới khi chỉ vài tham số thật sự quan trọng (Bergstra & Bengio 2012, JMLR 13).
- Cấu hình 0 luôn là cấu hình đang dùng (``ml.lgbm``), để mọi cấu hình khác được so với nó trên cùng ô chấm.
- Có cấu hình trùng (với cấu hình 0 hoặc với nhau) thì rút lại **cả bộ**. Rút lại riêng dòng trùng làm lệch độ phủ đều
  của từng mức (``test_lhs_tai_lap_dung_luoi_va_phu_deu`` bắt được lỗi này ở bản đầu).

**Luật chọn** (khai trước khi chạy, giống luật chọn HAR ở T052): QLIKE gộp trên các ô validation nhỏ nhất. Bằng nhau thì
lấy số thứ tự nhỏ hơn, tức ưu tiên cấu hình đang dùng.

**Fold chấm không chạy ở đây.** :func:`tune_lgbm` chỉ giữ ``role == "val"`` trước khi fit, nên dữ liệu sau phiên cuối
của fold validation cuối không được đọc (``test_khong_doc_fold_cham``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from vnstock_ml.config import TUNED_PARAMS, LgbmConfig
from vnstock_ml.modeling.lgbm import lgbm_forecast
from vnstock_ml.modeling.split import Fold

log = logging.getLogger(__name__)

#: Số lần rút lại cả bộ tối đa khi có cấu hình trùng. Với lưới 480 điểm và 29 cấu hình, đo trên 20.000 lần rút: 43 %
#: số lần có trùng; seed của cấu hình (20261210) được bộ không trùng ở lần rút thứ 6.
MAX_DRAWS = 1000


def config_name(i: int) -> str:
    """``cfg00`` … ``cfg29``: hai chữ số để thứ tự chữ trùng thứ tự số."""
    return f"cfg{i:02d}"


def lhs_configs(space: Mapping[str, Sequence], n: int, seed: int, incumbent: Mapping[str, object]) -> list[dict]:
    """``n`` cấu hình: cấu hình 0 = ``incumbent``, ``n − 1`` cấu hình rút kiểu Latin hypercube rời rạc."""
    keys = list(space)
    if set(incumbent) != set(keys):
        raise ValueError(f"incumbent phải có đúng các khoá {keys}")
    if n - 1 > int(np.prod([len(space[k]) for k in keys])):
        raise ValueError("lưới nhỏ hơn số cấu hình cần rút")
    rng = np.random.default_rng(seed)
    m = n - 1
    first = {k: incumbent[k] for k in keys}
    for _ in range(MAX_DRAWS):
        cols = {k: rng.permutation(np.resize(np.arange(len(space[k])), m)) for k in keys}
        rows = [{k: space[k][int(cols[k][i])] for k in keys} for i in range(m)]
        seen = {tuple(c[k] for k in keys) for c in [first, *rows]}
        if len(seen) == n:
            return [first, *rows]
    raise ValueError(f"sau {MAX_DRAWS} lần rút vẫn trùng cấu hình: lưới quá nhỏ so với số cấu hình")


@dataclass
class TuneResult:
    preds: pd.DataFrame  # index = index dòng của panel thuộc phần chấm của fold validation; mỗi cột một cấu hình
    folds: pd.DataFrame  # một dòng mỗi (cấu hình, fold): số cây, QLIKE đoạn early stopping, số dòng, thời gian
    seconds: dict[str, float]  # thời gian fit + dự báo của mỗi cấu hình (6 fold)


def tune_lgbm(
    panel: pd.DataFrame,
    folds: list[Fold],
    features: tuple[str, ...],
    base: LgbmConfig,
    configs: list[dict],
    seed: int,
    horizon: int,
    floor: float,
) -> TuneResult:
    """Chạy :func:`~vnstock_ml.modeling.lgbm.lgbm_forecast` cho từng cấu hình trên các fold validation của ``folds``.

    ``base`` giữ các tham số không tinh chỉnh (bagging, lambda_l2, early stopping, refit_full); mỗi cấu hình chỉ thay
    các khoá trong :data:`~vnstock_ml.config.TUNED_PARAMS`.
    """
    val = [fo for fo in folds if fo.role == "val"]
    if not val:
        raise ValueError("không có fold validation")
    for c in configs:
        extra = set(c) - set(TUNED_PARAMS)
        if extra:
            raise ValueError(f"cấu hình có khoá ngoài TUNED_PARAMS: {sorted(extra)}")
    sess = panel["sess"].to_numpy()
    rows = np.zeros(len(panel), bool)
    for fo in val:
        rows |= (sess >= fo.test_start) & (sess <= fo.test_end)
    idx = np.flatnonzero(rows)
    preds: dict[str, np.ndarray] = {}
    infos: list[pd.DataFrame] = []
    seconds: dict[str, float] = {}
    for i, c in enumerate(configs):
        name, t0 = config_name(i), time.time()
        r = lgbm_forecast(panel, val, features, replace(base, **c), seed, horizon, floor)
        preds[name] = r.pred[idx]
        seconds[name] = time.time() - t0
        infos.append(r.fold_table().assign(config=name))
        trees = [fi.best_iter for fi in r.folds]
        log.info("%s %s: %.0fs, số cây %s", name, c, seconds[name], trees)
    info = pd.concat(infos, ignore_index=True)
    return TuneResult(pd.DataFrame(preds, index=panel.index[idx]), info, seconds)


def select_config(table: pd.DataFrame, names: Sequence[str]) -> str:
    """Luật chọn đã khai: QLIKE nhỏ nhất trong ``names``; bằng nhau thì lấy tên nhỏ hơn (cấu hình 0 trước)."""
    t = table[table["model"].isin(names)].sort_values(["qlike", "model"])
    if t.empty:
        raise ValueError("bảng không có cấu hình nào trong danh sách")
    return str(t.iloc[0]["model"])
