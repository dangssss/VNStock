"""C03 — walk-forward không chồng lấn, đúng gap; mọi mã cùng phiên cùng fold (T050)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.config import SESSIONS_PER_YEAR
from vnstock_ml.modeling.split import (
    assign_folds,
    eval_sessions,
    last_labeled_session,
    rolling_window,
    walk_forward,
)

H, FOLDS, DAYS, VAL = 5, 6, 21, 6
N = 3677  # số phiên của lịch thật (bản kéo DNSE 10/12/2026)


@pytest.fixture
def folds():
    return walk_forward(N, H, FOLDS, DAYS, 4 * SESSIONS_PER_YEAR, VAL)


def test_C03_khong_chong_lan_dung_gap(folds):
    assert len(folds) == FOLDS + VAL
    for f in folds:
        # tiêu chí C03: max(phiên train) + 5 phiên < min(phiên test)
        assert f.train_end + H < f.test_start
        assert f.train_end + H == f.test_start - 1  # gap đúng H, không thừa
        assert f.test_end - f.test_start + 1 == DAYS
        assert f.train_end - f.train_start + 1 == 4 * SESSIONS_PER_YEAR
    tests = [set(range(f.test_start, f.test_end + 1)) for f in folds]
    for i in range(len(tests)):
        for j in range(i + 1, len(tests)):
            assert not tests[i] & tests[j]
    # liền nhau, theo thời gian, kết thúc ở phiên cuối còn đủ nhãn
    for a, b in zip(folds, folds[1:], strict=False):
        assert b.test_start == a.test_end + 1
    assert folds[-1].test_end == last_labeled_session(N, H) == N - 1 - H
    assert [f.role for f in folds] == ["val"] * VAL + ["test"] * FOLDS
    assert [f.k for f in folds] == list(range(VAL)) + list(range(FOLDS))


def test_C03_nhan_train_khong_cham_phien_test(folds):
    # nhãn tại s dùng s+1..s+H: cửa sổ nhãn của phiên train cuối phải kết thúc trước phiên test đầu
    for f in folds:
        assert f.train_end + H <= f.test_start - 1


def test_C03_moi_ma_cung_phien_cung_fold(folds):
    sess = np.arange(folds[0].test_start - 30, N)
    df = pd.DataFrame({"sess": np.repeat(sess, 3), "symbol": np.tile(["AAA", "BBB", "CCC"], len(sess))})
    df["fold"] = assign_folds(df["sess"], folds)
    per_day = df.groupby("sess")["fold"].nunique(dropna=False)
    assert (per_day == 1).all()
    assert df.loc[df.sess < folds[0].test_start, "fold"].isna().all()
    assert df.loc[df.sess > folds[-1].test_end, "fold"].isna().all()
    assert len(eval_sessions(folds)) == (FOLDS + VAL) * DAYS
    assert len(eval_sessions(folds, "test")) == FOLDS * DAYS


def test_C03_cua_so_cuon_dung_gap():
    for w in (250, 1000, None):
        for t in range(2000, 2050):
            lo, hi = rolling_window(t, w, H)
            assert hi + H < t  # cùng luật với fold
            assert hi == t - H - 1
            assert lo == (0 if w is None else hi - w + 1)
    assert rolling_window(10, 1000, H) == (0, 4)  # đầu dữ liệu: cửa sổ bị cắt ở phiên 0


def test_lich_qua_ngan_bao_loi():
    with pytest.raises(ValueError):
        walk_forward(100, H, FOLDS, DAYS, 1000, VAL)
