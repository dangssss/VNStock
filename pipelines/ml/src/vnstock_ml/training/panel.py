"""Panel walk-forward: khung feature + nhãn của mọi (mã, phiên) và fold của từng ô (ADR-0013 mục 4)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.data import load_checked_bars
from vnstock_ml.features import feature_set_version
from vnstock_ml.features.store import from_bars, load_frame
from vnstock_ml.modeling.split import Fold, assign_folds, walk_forward
from vnstock_ml.tracking import git_commit
from vnstock_ml.tracking.mlflow_io import Lineage

log = logging.getLogger(__name__)

#: Cột của một ô, để ghép dự báo vào rồi chấm.
CELL_COLUMNS = ["symbol", "sess", "trade_date", "fold", "in_universe", "y"]


@dataclass
class Panel:
    frame: pd.DataFrame  # symbol, sess, trade_date, in_universe, 19 feature, y, r_use, fold
    folds: list[Fold]
    data_version: str
    calendar: pd.Series
    features_table: str = ""  # delta:gold.ml_features@v<n>; "" = tính bằng pandas (T080)

    def lineage(self) -> Lineage:
        """Lineage của mọi run fit trên panel này."""
        return Lineage(self.data_version, feature_set_version(), git_commit(), self.features_table)


def training_folds(cfg: MLConfig, n_sessions: int) -> list[Fold]:
    """Fold validation rồi fold chấm của ``ml.training`` trên lịch ``n_sessions`` phiên."""
    t = cfg.training
    return walk_forward(n_sessions, cfg.horizon_days, t.folds, t.fold_days, t.train_sessions, t.val_folds)


def build_panel(cfg: MLConfig, *, candidates: bool = False) -> Panel:
    """Panel theo ``ml.features.source``: đọc ``gold.ml_features`` hoặc tính bằng pandas; bỏ dòng kéo sau nến cuối.

    ``candidates``: thêm cột feature ứng viên của ablation T062 (``features.candidates``). Chúng cần các cột của lưới
    không có trong bảng nên luôn tính bằng pandas; phép so C11 giữ hai đường khớp nhau (log
    2026-12-22-ml-features-spark-t080).
    """
    if candidates:
        ff = from_bars(load_checked_bars(cfg), cfg, extend=False, candidates=True)
    else:
        ff = load_frame(cfg, training=True)
    f = ff.frame.drop(columns="after_last_bar")
    folds = training_folds(cfg, len(ff.calendar))
    f["fold"] = assign_folds(f["sess"], folds)
    log.info("panel từ %s: %d dòng, %d phiên", ff.table or "nến (pandas)", len(f), len(ff.calendar))
    return Panel(f, folds, ff.snapshot.data_version, pd.Series(ff.calendar.sessions), ff.table or "")
