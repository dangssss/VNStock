"""T067: permutation importance, Kendall W, tiêu chí "top feature ổn định" (log T067 mục 1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vnstock_ml.modeling import importance as imp


def _toy(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    x = pd.DataFrame({"a": a, "b": a.copy(), "c": rng.normal(size=n), "noise": rng.normal(size=n)})
    sigma = np.exp(0.5 * x["c"].to_numpy())
    y = sigma * np.abs(rng.normal(size=n)) + 1e-3
    return x, y


def _predict(z: pd.DataFrame) -> np.ndarray:
    # chỉ dùng c và hiệu a − b (bằng 0 khi a, b đi cùng nhau)
    return np.exp(0.5 * z["c"].to_numpy() + 0.8 * (z["a"] - z["b"]).to_numpy())


def test_permutation_unused_feature_is_zero_used_is_positive() -> None:
    x, y = _toy()
    items = {"c": ("c",), "noise": ("noise",), "a": ("a",)}
    base, tab = imp.permutation_importance(_predict, x, y, items, repeats=5, seed=[1])
    assert base == pytest.approx(float(np.mean(y**2 / _predict(x) ** 2 - np.log(y**2 / _predict(x) ** 2) - 1)))
    d = tab.groupby("name")["delta"].mean()
    assert (tab.loc[tab["name"] == "noise", "delta"] == 0).all()
    assert d["c"] > 0.05 and d["a"] > 0.05
    assert len(tab) == 3 * 5 and set(tab["r"]) == set(range(5))


def test_group_shares_one_permutation() -> None:
    x, y = _toy()
    # xáo a, b cùng một hoán vị dòng thì a − b vẫn bằng 0: dự báo không đổi, importance đúng bằng 0
    _, tab = imp.permutation_importance(_predict, x, y, {"ab": ("a", "b"), "a": ("a",)}, repeats=3, seed=[2])
    assert (tab.loc[tab["name"] == "ab", "delta"] == 0).all()
    assert (tab.loc[tab["name"] == "a", "delta"] > 0).all()


def test_permutation_reproducible_and_order_free() -> None:
    x, y = _toy()
    items = {"a": ("a",), "c": ("c",)}
    _, t1 = imp.permutation_importance(_predict, x, y, items, repeats=4, seed=[7, 0])
    _, t2 = imp.permutation_importance(_predict, x, y, items, repeats=4, seed=[7, 0])
    pd.testing.assert_frame_equal(t1, t2)
    _, t3 = imp.permutation_importance(_predict, x, y, items, repeats=4, seed=[7, 1])
    assert not np.allclose(t1["delta"], t3["delta"])
    # mục thứ j dùng SeedSequence([*seed, j]): thêm mục ở sau không đổi kết quả của mục trước
    _, t4 = imp.permutation_importance(_predict, x, y, {**items, "noise": ("noise",)}, repeats=4, seed=[7, 0])
    pd.testing.assert_frame_equal(t4[t4["name"] != "noise"].reset_index(drop=True), t1)
    with pytest.raises(KeyError):
        imp.permutation_importance(_predict, x, y, {"z": ("zz",)}, repeats=1, seed=[0])


def test_kendall_w_textbook_and_extremes() -> None:
    r = pd.DataFrame([[1, 2, 3, 4], [2, 1, 3, 4], [1, 3, 2, 4]], dtype=float)
    kw = imp.kendall_w(r)
    assert kw["w"] == pytest.approx(12 * 35 / (9 * (4**3 - 4)))  # S = 35 (tính tay)
    assert kw["chi2"] == pytest.approx(stats.friedmanchisquare(*[r[c] for c in r]).statistic)
    same = pd.DataFrame([[1, 2, 3, 4, 5]] * 6, dtype=float)
    assert imp.kendall_w(same)["w"] == pytest.approx(1.0)
    rev = pd.DataFrame([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=float)
    assert imp.kendall_w(rev)["w"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        imp.kendall_w(same.iloc[:1])


def test_kendall_w_ties_match_friedman() -> None:
    rng = np.random.default_rng(3)
    vals = pd.DataFrame(rng.integers(0, 4, size=(6, 8)).astype(float))  # nhiều giá trị bằng nhau
    ranks = imp.rank_desc(vals)
    kw = imp.kendall_w(ranks)
    assert kw["chi2"] == pytest.approx(stats.friedmanchisquare(*[ranks[c] for c in ranks]).statistic)
    assert 0 <= kw["w"] <= 1


def test_rank_stability_rule() -> None:
    rng = np.random.default_rng(4)
    names = [f"f{i}" for i in range(10)]
    level = np.linspace(1.0, 0.1, 10)  # f0 lớn nhất
    by = pd.DataFrame(level + rng.normal(0, 0.01, size=(6, 10)), columns=names, index=[f"t{i}" for i in range(6)])
    s, tab = imp.rank_stability(by, top=5, lead=3)
    assert s["leaders"] == "f0,f1,f2" and s["leaders_in_top_all_folds"] and s["stable"]
    assert s["kendall_p"] < 0.05 and s["kendall_w"] > 0.9
    assert list(tab["feature"][:3]) == ["f0", "f1", "f2"] and (tab["n_folds_top"][:3] == 6).all()
    # một fold f2 rơi khỏi top 5 thì không còn "ổn định"
    by2 = by.copy()
    by2.loc["t3", "f2"] = 0.45  # hạng 6 ở fold t3 (giữa f5 0,5 và f6 0,4); trung bình vẫn trên f3
    s2, tab2 = imp.rank_stability(by2, top=5, lead=3)
    assert "f2" in s2["leaders"].split(",") and not s2["stable"]
    assert int(tab2.set_index("feature").loc["f2", "n_folds_top"]) == 5


def test_plot_importance_writes_file(tmp_path) -> None:
    d = pd.DataFrame({"name": ["a", "b"] * 3, "fold": np.repeat(["t0", "t1", "t2"], 2), "delta": [3.0, 1.0] * 3})
    path = tmp_path / "f6.png"
    imp.plot_importance({"feature": d, "group": d}, path, titles={"feature": "x", "group": "y"}, xlabel="z")
    assert path.stat().st_size > 1000
