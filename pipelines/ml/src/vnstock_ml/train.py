"""Training pipeline. Chạy: ``python -m vnstock_ml.train baselines`` (M3: T050–T055) rồi ``… lgbm`` (M4: T060);
``… lgbm-tune`` (T061) tìm tham số cây chỉ trên fold validation; ``… lgbm-ablation --role val`` rồi ``--role test``
(T062) chạy 21 bộ feature, chốt bộ feature trên validation trước khi chấm; ``… inference`` (T063) kiểm định trên dự
báo đã chấm (DM gộp và từng mã, bootstrap khối cho skill, MCS 90 %); ``… stability`` (T064) chia skill theo fold, sàn,
nhóm thanh khoản, chế độ biến động và chạy thêm một cửa sổ stress; ``… calibration`` (T065) hồi quy Mincer–Zarnowitz
trên phương sai để kiểm dự báo có lệch hệ thống không; ``… ranking`` (T066) đo năng lực xếp hạng mã theo phiên;
``… importance`` (T067) fit lại 6 fold chấm rồi đo permutation importance theo fold và độ ổn định thứ hạng (hình F6);
``… governance`` (T071) gom bằng chứng T060–T067, sinh model card và chạy cổng duyệt G1–G8 (không promote).
``… spark-prepare`` rồi job ``vnstock_ml.modeling.spark_gbt`` trong image ``vnstock/spark`` và ``… spark-compare``
(T068) so Spark ML GBT với LightGBM về QLIKE, thời gian và RAM.

Luồng (ADR-0013 mục 4): DQ gate → lưới phiên + universe → nhãn + feature v1 → walk-forward (6 fold validation + 6
fold chấm, gap 5) → mốc naive / EWMA (thô và hiệu chỉnh) → HAR fit lại mỗi phiên, **chọn biến thể trên fold
validation** → (tuỳ chọn) GARCH/GJR trên top 50 mã → chấm cùng một tập ô → ghi MLflow + bảng kết quả.

Mọi mô hình được chấm trên **cùng một tập ô** (mã thuộc universe tại t, có nhãn, mọi dự báo đều có), để so sánh
công bằng. Giai đoạn ``lgbm`` đọc dự báo của các mốc từ ``predictions.parquet`` mà ``baselines`` ghi (kèm
``predictions.meta.json``: ``data_version``, ``feature_set_version``, biến thể HAR đã chọn), kiểm cùng dữ liệu rồi chấm
LightGBM trên đúng các ô đó.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from vnstock_ml.config import MLConfig, load_config
from vnstock_ml.data import load_checked_bars
from vnstock_ml.features import add_universe, build_features, build_grid, feature_set_version
from vnstock_ml.labels import make_labels
from vnstock_ml.modeling import baselines as bl
from vnstock_ml.modeling.metrics import by_fold, daily_loss, diebold_mariano, qlike, skill
from vnstock_ml.modeling.split import SESSIONS_PER_YEAR, Fold, assign_folds, eval_sessions, walk_forward

log = logging.getLogger("vnstock_ml.train")

#: Mốc của KPI (skill QLIKE ≥ 10 %): naive hiệu chỉnh — cùng cách EDA chấm khi đặt ngưỡng (log 11/12/2026).
KPI_BASE = "naive_cal"


@dataclass
class Panel:
    frame: pd.DataFrame  # symbol, sess, trade_date, in_universe, 19 feature, y, r_use, fold
    folds: list[Fold]
    data_version: str
    calendar: pd.Series
    features_table: str = ""  # delta:gold.ml_features@v<n>; "" = tính bằng pandas (T080)


def build_panel(cfg: MLConfig, *, candidates: bool = False) -> Panel:
    """Panel cho walk-forward. ``candidates``: thêm cột feature ứng viên của ablation T062 (``features.candidates``).

    T080: ``ml.features.source: table`` đọc ``gold.ml_features`` (bỏ dòng kéo sau nến cuối của mã, như lưới không kéo
    dưới đây). Ablation cần các cột của lưới không có trong bảng nên vẫn tính bằng pandas; phép so C11 giữ hai đường
    khớp nhau (log 2026-12-22-ml-features-spark-t080).
    """
    t = cfg.training
    if cfg.features.source == "table" and not candidates:
        from vnstock_common.settings import load_settings
        from vnstock_ml.features.store import read_table

        ff = read_table(cfg, load_settings(), training=True)
        f = ff.frame.drop(columns="after_last_bar")
        folds = walk_forward(
            len(ff.calendar), cfg.horizon_days, t.folds, t.fold_days, t.years * SESSIONS_PER_YEAR, t.val_folds
        )
        f["fold"] = assign_folds(f["sess"], folds)
        log.info("panel từ %s: %d dòng, %d phiên", ff.table, len(f), len(ff.calendar))
        return Panel(f, folds, ff.snapshot.data_version, pd.Series(ff.calendar.sessions), ff.table or "")
    checked = load_checked_bars(cfg)
    grid = build_grid(checked.bars, checked.calendar)
    u = cfg.universe
    grid = add_universe(grid, u.min_value_vnd, u.min_traded_ratio, u.min_history)
    lab = make_labels(grid, cfg.horizon_days, cfg.label_floor)
    f = build_features(grid, cfg.label_floor)
    if candidates:
        from vnstock_ml.features.candidates import build_candidates

        f = pd.concat([f, build_candidates(grid, f).set_axis(f.index)], axis=1)
    f["y"] = lab["y"].to_numpy()
    f["r_use"] = grid["r_use"].to_numpy()
    folds = walk_forward(
        len(checked.calendar), cfg.horizon_days, t.folds, t.fold_days, t.years * SESSIONS_PER_YEAR, t.val_folds
    )
    f["fold"] = assign_folds(f["sess"], folds)
    return Panel(f, folds, checked.snapshot.data_version, pd.Series(checked.calendar.sessions))


def har_specs(cfg: MLConfig) -> list[bl.HarSpec]:
    """Lưới HAR-log của ADR-0013 mục 5: {gộp, từng mã} × {OLS, WLS} × cửa sổ ``ml.training.har_windows``."""
    return [
        bl.HarSpec("log", pooled, wls, w)
        for pooled in (True, False)
        for wls in (False, True)
        for w in cfg.training.har_windows
    ]


def scored_rows(frame: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Ô dùng để chấm: thuộc fold, universe, có nhãn, mọi mô hình đều có dự báo."""
    s = frame[frame["fold"].notna() & frame["in_universe"] & frame["y"].notna()]
    return s.dropna(subset=models)


def summarize(
    s: pd.DataFrame, models: list[str], base: str = KPI_BASE, horizon: int = 5, refs: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Bảng gộp theo mô hình: thước đo, skill so với ``base`` và naive thô, DM so với ``base``, fold tệ nhất.

    ``refs``: mốc so sánh thêm (vd. ``("har",)`` cho H7) — thêm cột skill QLIKE/MAE, thống kê và p một phía của DM.
    """
    t = by_fold(s, models)
    allr = t[t.fold == "all"].set_index("model")
    folds = t[t.fold != "all"]
    out = allr.copy()
    for ref in (base, "naive"):
        out[f"skill_qlike_vs_{ref}"] = [skill(allr.loc[m, "qlike"], allr.loc[ref, "qlike"]) for m in models]
        out[f"skill_mae_vs_{ref}"] = [skill(allr.loc[m, "mae"], allr.loc[ref, "mae"]) for m in models]
    piv = folds.pivot(index="fold", columns="model", values="qlike")
    out["worst_fold_skill_vs_base"] = [float((1 - piv[m] / piv[base]).min()) for m in models]
    lb = daily_loss(s, base)
    out["dm_p_vs_base"] = [
        np.nan if m == base else diebold_mariano(daily_loss(s, m), lb, horizon).p_less for m in models
    ]
    for ref in refs:
        lr = daily_loss(s, ref)
        dm = {m: diebold_mariano(daily_loss(s, m), lr, horizon) for m in models if m != ref}
        out[f"skill_qlike_vs_{ref}"] = [skill(allr.loc[m, "qlike"], allr.loc[ref, "qlike"]) for m in models]
        out[f"skill_mae_vs_{ref}"] = [skill(allr.loc[m, "mae"], allr.loc[ref, "mae"]) for m in models]
        out[f"worst_fold_skill_vs_{ref}"] = [float((1 - piv[m] / piv[ref]).min()) for m in models]
        out[f"dm_stat_vs_{ref}"] = [dm[m].stat if m in dm else np.nan for m in models]
        out[f"dm_p_vs_{ref}"] = [dm[m].p_less if m in dm else np.nan for m in models]
    return out.reset_index()


def run_baselines(
    cfg: MLConfig, out_dir: Path, *, log_mlflow: bool = True, garch_top: int = 0, sanity: bool = False
) -> dict:
    t0 = time.time()
    p = build_panel(cfg)
    f, h, fl = p.frame, cfg.horizon_days, cfg.label_floor
    ev_val, ev_all = eval_sessions(p.folds, "val"), eval_sessions(p.folds)
    train_w = cfg.training.years * SESSIONS_PER_YEAR
    f["naive"], f["ewma"] = bl.naive(f, fl), bl.ewma(f, fl)
    f["naive_cal"] = bl.calibrated(f, f["naive"], ev_all, train_w, h, fl)
    f["ewma_cal"] = bl.calibrated(f, f["ewma"], ev_all, train_w, h, fl)
    log.info("panel + mốc đơn giản: %.0fs", time.time() - t0)

    # — chọn HAR trên fold validation
    fallback = {}
    for spec in har_specs(cfg):
        r = bl.har_forecast(f, spec, ev_val, h, fl)
        f[spec.name] = r.pred
        fallback[spec.name] = r.fallback_share
        log.info("%s: %.0fs", spec.name, time.time() - t0)
    names = [s.name for s in har_specs(cfg)]
    sv = scored_rows(f[f["fold"].str.startswith("val", na=False)], ["naive", "ewma", KPI_BASE, *names])
    val_tab = summarize(sv, ["naive", "ewma", "ewma_cal", KPI_BASE, *names], horizon=h)
    val_tab["fallback_share"] = val_tab["model"].map(fallback)
    best = val_tab[val_tab["model"].isin(names)].sort_values("qlike").iloc[0]["model"]
    spec = next(s for s in har_specs(cfg) if s.name == best)
    log.info("HAR chọn trên validation: %s", best)
    f.drop(columns=names, inplace=True)  # 16 cột × 4,2 triệu dòng chỉ dùng cho bảng chọn ở trên

    # — chấm: HAR đã chọn trên cả fold validation và fold chấm
    r = bl.har_forecast(f, spec, ev_all, h, fl)
    f["har"] = r.pred
    # HAR mức cùng cửa sổ: chỉ để so (không thuộc lưới chọn của ADR-0013 mục 5), báo cáo vì có thể là mốc mạnh hơn
    f["har_lvl"] = bl.har_forecast(f, bl.HarSpec("level", True, False, spec.window), ev_all, h, fl).pred
    models = ["naive", "naive_cal", "ewma", "ewma_cal", "har", "har_lvl"]
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"har_spec": best, "data_version": p.data_version, "val_grid": val_tab, "tables": {}}
    scopes = {"universe": models}
    if garch_top:
        from vnstock_ml.modeling.garch import garch_predictions

        g, fits = garch_predictions(f, p.folds, h, garch_top, train_w + h + 1)
        f["garch"], f["gjr"] = g["garch"], g["gjr"]
        fits.to_csv(out_dir / "garch_fits.csv", index=False)
        result["garch_fits"] = fits
        scopes[f"top{garch_top}"] = [*models, "garch", "gjr"]
        log.info("GARCH/GJR top %d: %.0fs", garch_top, time.time() - t0)
    for scope, cols in scopes.items():
        for role in ("val", "test"):
            sc = scored_rows(f[f["fold"].str.startswith(role, na=False)], cols)
            tab, folds_tab = summarize(sc, cols, horizon=h), by_fold(sc, cols)
            result["tables"][(scope, role)] = (tab, folds_tab)
            tab.to_csv(out_dir / f"baselines_{scope}_{role}.csv", index=False)
            folds_tab.to_csv(out_dir / f"baselines_{scope}_{role}_by_fold.csv", index=False)
    val_tab.to_csv(out_dir / "har_grid_val.csv", index=False)
    # dự báo từng ô (cho DM theo mã, MCS ở T063 và đối chiếu với ứng viên M4)
    keep = ["symbol", "sess", "trade_date", "fold", "y", *scopes[list(scopes)[-1]]]
    f.loc[f["fold"].notna() & f["in_universe"], keep].to_parquet(out_dir / "predictions.parquet", index=False)
    meta = {"data_version": p.data_version, "feature_set_version": feature_set_version(), "har_spec": best}
    (out_dir / "predictions.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if sanity:
        from vnstock_ml.modeling.sanity import run_sanity

        result["sanity"] = run_sanity(f, spec, ev_val, h, fl, cfg.seed)
        result["sanity"].to_csv(out_dir / "sanity_val.csv", index=False)
        log.info("sanity: %.0fs", time.time() - t0)
    if log_mlflow:
        result["run_ids"] = _log(cfg, p, f, spec, r, result)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log(cfg: MLConfig, p: Panel, f: pd.DataFrame, spec: bl.HarSpec, r: bl.HarResult, result: dict) -> dict:
    """Một run cha + 6 run con cho mỗi (mô hình, vai). GARCH/GJR lấy số trên tập top mã (tag ``scope``)."""
    import mlflow

    from vnstock_ml.modeling.har_model import HarModel
    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_walk_forward

    mlflow.set_tracking_uri(cfg.tracking_uri)
    lin = Lineage(p.data_version, feature_set_version(), git_commit(), p.features_table)
    params = cfg.as_params()
    last = r.coef.iloc[-1]
    har_model = HarModel(
        spec,
        np.array([last[f"b{i}"] for i in range(4)]),
        float(last["c"]),
        cfg.label_floor,
        f"{p.calendar.iloc[int(last['sess'])]:%Y-%m-%d}",
    )
    example = f.loc[f["in_universe"], ["cc5", "cc20", "cc60"]].dropna().head(20)
    run_ids = {}
    for (scope, role), (tab, folds_tab) in result["tables"].items():
        tab = tab.set_index("model")
        own = [m for m in tab.index if (scope == "universe") != (m in ("garch", "gjr"))]
        for m in own:
            ft = folds_tab[(folds_tab.model == m) & (folds_tab.fold != "all")].copy()
            ft["k"] = ft["fold"].str.removeprefix(role).astype(int)
            ft = ft.sort_values("k").drop(columns=["fold", "model"])
            is_har = m == "har"
            name = spec.name if is_har else m
            tables = {"summary": tab.reset_index()}
            if is_har:
                tables["har_grid_val"] = result["val_grid"]
            if m in ("garch", "gjr"):
                tables["garch_fits"] = result["garch_fits"]
            run_ids[(name, role)] = log_walk_forward(
                experiment=cfg.experiment,
                model=name,
                role=role,
                lineage=lin,
                params={**params, **(spec.params() if is_har else {}), "kpi_base": KPI_BASE},
                fold_metrics=ft,
                summary=tab.loc[m].drop(labels=["fold"], errors="ignore").to_dict(),
                tables=tables,
                python_model=har_model if (is_har and role == "test" and spec.pooled) else None,
                input_example=example if (is_har and role == "test" and spec.pooled) else None,
                extra_tags={"scope": scope},
            )
    return run_ids


LGBM_BASES = ["naive", "naive_cal", "ewma", "ewma_cal", "har", "har_lvl"]


def load_baseline_predictions(base_dir: Path, data_version: str) -> tuple[pd.DataFrame, dict]:
    """Dự báo của các mốc (M3) + meta; dừng nếu khác ``data_version`` hoặc bộ feature của lần chạy này."""
    meta_path, pred_path = base_dir / "predictions.meta.json", base_dir / "predictions.parquet"
    if not meta_path.exists() or not pred_path.exists():
        raise FileNotFoundError(f"thiếu {pred_path} hoặc {meta_path.name}: chạy `python -m vnstock_ml.train baselines`")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    want = {"data_version": data_version, "feature_set_version": feature_set_version()}
    diff = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    if diff:
        raise ValueError(f"dự báo mốc ở {base_dir} lệch lần chạy này {diff}: chạy lại baselines")
    return pd.read_parquet(pred_path), meta


def run_lgbm(cfg: MLConfig, out_dir: Path, base_dir: Path, *, log_mlflow: bool = True, sanity: bool = False) -> dict:
    """T060: LightGBM walk-forward trên 12 fold, chấm cùng tập ô với các mốc, DM so với HAR-log đã chọn (H7).

    ``sanity``: thêm C09 và phép bỏ gap trên fold validation (H16, :func:`~vnstock_ml.modeling.sanity.run_lgbm_sanity`).
    """
    from vnstock_ml.features.v1 import FEATURES_V1
    from vnstock_ml.modeling.lgbm import lgbm_forecast

    t0 = time.time()
    p = build_panel(cfg)
    base, meta = load_baseline_predictions(base_dir, p.data_version)
    log.info("panel + dự báo mốc (HAR = %s): %.0fs", meta["har_spec"], time.time() - t0)
    last_test = [fo.name for fo in p.folds if fo.role == "test"][-1]
    res = lgbm_forecast(
        p.frame,
        p.folds,
        FEATURES_V1,
        cfg.lgbm,
        cfg.seed,
        cfg.horizon_days,
        cfg.label_floor,
        keep_boosters=(last_test,),
    )
    log.info("LightGBM 12 fold: %.0fs", time.time() - t0)
    f = p.frame[["symbol", "sess", "trade_date", "fold", "in_universe", "y"]].assign(lgbm=res.pred)
    f = f.merge(base[["symbol", "sess", "y", *LGBM_BASES]], on=["symbol", "sess"], suffixes=("", "_base"))
    if not np.allclose(f["y"], f["y_base"], rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("nhãn ở panel và ở dự báo mốc khác nhau dù cùng data_version")
    models = [*LGBM_BASES, "lgbm"]
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"har_spec": meta["har_spec"], "data_version": p.data_version, "tables": {}, "lgbm": res}
    for role in ("val", "test"):
        sc = scored_rows(f[f["fold"].str.startswith(role, na=False)], models)
        tab, folds_tab = summarize(sc, models, horizon=cfg.horizon_days, refs=("har",)), by_fold(sc, models)
        result["tables"][role] = (tab, folds_tab)
        tab.to_csv(out_dir / f"lgbm_{role}.csv", index=False)
        folds_tab.to_csv(out_dir / f"lgbm_{role}_by_fold.csv", index=False)
    res.fold_table().to_csv(out_dir / "lgbm_folds.csv", index=False)
    keep = ["symbol", "sess", "trade_date", "fold", "y", "lgbm"]
    f[keep].to_parquet(out_dir / "predictions_lgbm.parquet", index=False)
    from vnstock_ml.modeling.lgbm import lgbm_params

    lgbm_meta = {
        "data_version": p.data_version,
        "feature_set_version": feature_set_version(),
        "har_spec": meta["har_spec"],
        "features": list(res.features),
        "lgbm": {k: str(v) for k, v in lgbm_params(cfg.lgbm, cfg.seed).items()},
    }
    (out_dir / "predictions_lgbm.meta.json").write_text(json.dumps(lgbm_meta, indent=2), encoding="utf-8")
    if sanity:
        from vnstock_ml.modeling.sanity import run_lgbm_sanity

        val = [fo for fo in p.folds if fo.role == "val"]
        h, fl = cfg.horizon_days, cfg.label_floor
        result["sanity"] = run_lgbm_sanity(p.frame, val, FEATURES_V1, cfg.lgbm, cfg.seed, h, fl, res.pred)
        result["sanity"].to_csv(out_dir / "lgbm_sanity_val.csv", index=False)
        log.info("sanity: %.0fs", time.time() - t0)
    if log_mlflow:
        result["run_ids"] = _log_lgbm(cfg, p, res, result, last_test)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_lgbm(cfg: MLConfig, p: Panel, res, result: dict, last_test: str) -> dict:
    """Run cha + 6 run con cho mỗi vai; run vai ``test`` mang model pyfunc (Booster của fold chấm cuối)."""
    import mlflow

    from vnstock_ml.modeling.lgbm import lgbm_params
    from vnstock_ml.modeling.lgbm_model import LgbmModel
    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_walk_forward

    mlflow.set_tracking_uri(cfg.tracking_uri)
    lin = Lineage(p.data_version, feature_set_version(), git_commit(), p.features_table)
    fit = next(fo for fo in p.folds if fo.name == last_test)
    model = LgbmModel(
        res.boosters[last_test], res.features, cfg.label_floor, last_test, f"{p.calendar.iloc[fit.train_end]:%Y-%m-%d}"
    )
    example = p.frame.loc[p.frame["in_universe"], list(res.features)].dropna().head(20)
    fixed = {f"lgbm.{k}": str(v) for k, v in lgbm_params(cfg.lgbm, cfg.seed).items()}
    params = {**cfg.as_params(), **fixed, "features": ",".join(res.features), "kpi_base": KPI_BASE}
    params["har_ref"] = result["har_spec"]
    run_ids = {}
    folds_info = res.fold_table()
    for role, (tab, folds_tab) in result["tables"].items():
        tab = tab.set_index("model")
        ft = folds_tab[(folds_tab.model == "lgbm") & (folds_tab.fold != "all")].copy()
        ft["k"] = ft["fold"].str.removeprefix(role).astype(int)
        info = folds_info[folds_info.fold.str.startswith(role)].set_index("fold")
        ft = ft.join(info[["best_iter", "es_qlike", "n_train"]], on="fold")
        ft = ft.sort_values("k").drop(columns=["fold", "model"])
        is_test = role == "test"
        run_ids[role] = log_walk_forward(
            experiment=cfg.experiment,
            model="lgbm",
            role=role,
            lineage=lin,
            params=params,
            fold_metrics=ft,
            summary=tab.loc["lgbm"].drop(labels=["fold"], errors="ignore").to_dict(),
            run_kind="candidate",
            tables={
                "summary": tab.reset_index(),
                "lgbm_folds": folds_info,
                **({"sanity_val": result["sanity"]} if role == "val" and "sanity" in result else {}),
            },
            python_model=model if is_test else None,
            input_example=example if is_test else None,
            extra_tags={"scope": "universe", "har_ref": result["har_spec"]},
        )
    return run_ids


#: Mốc chấm kèm khi tinh chỉnh (``naive`` cần cho cột skill so với naive thô của :func:`summarize`).
TUNE_BASES = ["naive", KPI_BASE, "har"]
TUNE_RULE = "QLIKE gộp trên ô validation nhỏ nhất; bằng nhau thì lấy số thứ tự nhỏ hơn (cfg00 = ml.lgbm đang dùng)"


def run_lgbm_tune(cfg: MLConfig, out_dir: Path, base_dir: Path, *, log_mlflow: bool = True) -> dict:
    """T061: ``ml.lgbm_tuning.n_configs`` cấu hình LightGBM trên 6 fold validation, chấm cùng ô với các mốc.

    Không chạy fold chấm, không sửa cấu hình: cấu hình được chọn ghi ở ``selected.json``; đưa vào ``ml.lgbm`` bằng tay
    (kèm log), rồi ``train lgbm`` chấm nó trên cả 12 fold.
    """
    from vnstock_ml.config import TUNED_PARAMS
    from vnstock_ml.features.v1 import FEATURES_V1
    from vnstock_ml.modeling.tuning import lhs_configs, select_config, tune_lgbm

    t0 = time.time()
    p = build_panel(cfg)
    base, meta = load_baseline_predictions(base_dir, p.data_version)
    incumbent = {k: getattr(cfg.lgbm, k) for k in TUNED_PARAMS}
    configs = lhs_configs(cfg.lgbm_tuning.space(), cfg.lgbm_tuning.n_configs, cfg.seed, incumbent)
    res = tune_lgbm(p.frame, p.folds, FEATURES_V1, cfg.lgbm, configs, cfg.seed, cfg.horizon_days, cfg.label_floor)
    log.info("%d cấu hình: %.0fs", len(configs), time.time() - t0)
    names = list(res.preds.columns)
    f = p.frame.loc[res.preds.index, ["symbol", "sess", "trade_date", "fold", "in_universe", "y"]].join(res.preds)
    f = f.merge(base[["symbol", "sess", "y", *TUNE_BASES]], on=["symbol", "sess"], suffixes=("", "_base"))
    if not np.allclose(f["y"], f["y_base"], rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("nhãn ở panel và ở dự báo mốc khác nhau dù cùng data_version")
    models = [*TUNE_BASES, *names]
    sc = scored_rows(f, models)
    if not sc["fold"].str.startswith("val").all():
        raise AssertionError("tinh chỉnh chấm phải ô ngoài fold validation")
    tab = summarize(sc, models, horizon=cfg.horizon_days, refs=("har", names[0]))
    tab.columns = [c.replace(f"_vs_{names[0]}", "_vs_incumbent") for c in tab.columns]
    chosen = select_config(tab, names)
    trees = res.folds.groupby("config")["best_iter"].agg(trees_min="min", trees_median="median", trees_max="max")
    keep = ["qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "worst_fold_skill_vs_base", "skill_qlike_vs_har"]
    keep += ["dm_stat_vs_har", "dm_p_vs_har", "worst_fold_skill_vs_har", "skill_qlike_vs_incumbent"]
    keep += ["dm_stat_vs_incumbent", "dm_p_vs_incumbent", "worst_fold_skill_vs_incumbent"]
    params = pd.DataFrame(configs, index=names).add_prefix("param.lgbm.")
    trials = (
        tab.set_index("model")
        .loc[names, keep]
        .join(params)
        .join(trees)
        .assign(es_qlike_mean=res.folds.groupby("config")["es_qlike"].mean(), seconds=pd.Series(res.seconds))
        .rename_axis("config")
        .reset_index()
    )
    trials.insert(1, "rank", trials["qlike"].rank(method="first").astype(int))
    fb = by_fold(sc, ["har", *names])
    fq = fb[(fb.fold != "all") & fb.model.isin(names)].rename(columns={"model": "config"})
    fq = fq.assign(k=fq["fold"].str.removeprefix("val").astype(int))
    row = trials.set_index("config").loc[chosen]
    selected = {
        "selected": chosen,
        "params": configs[names.index(chosen)],
        "incumbent": names[0],
        "incumbent_params": incumbent,
        "rule": TUNE_RULE,
        "val_qlike": float(row["qlike"]),
        "val_qlike_incumbent": float(trials.loc[0, "qlike"]),
        "skill_vs_incumbent": float(row["skill_qlike_vs_incumbent"]),
        "dm_stat_vs_incumbent": None if chosen == names[0] else float(row["dm_stat_vs_incumbent"]),
        "dm_p_vs_incumbent": None if chosen == names[0] else float(row["dm_p_vs_incumbent"]),
        "skill_vs_har": float(row["skill_qlike_vs_har"]),
        "n_configs": len(configs),
        "space": {k: list(v) for k, v in cfg.lgbm_tuning.space().items()},
        "seed": cfg.seed,
        "features": list(FEATURES_V1),
        "folds": sorted(sc["fold"].unique()),
        "n_cells": int(len(sc)),
        "data_version": p.data_version,
        "feature_set_version": feature_set_version(),
        "har_spec": meta["har_spec"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    trials.sort_values("rank").to_csv(out_dir / "tuning_val.csv", index=False)
    fb.to_csv(out_dir / "tuning_val_by_fold.csv", index=False)
    res.folds.to_csv(out_dir / "tuning_folds.csv", index=False)
    (out_dir / "selected.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("chọn %s %s: QLIKE val %.4f (cfg00 %.4f)", chosen, selected["params"], row["qlike"], trials["qlike"][0])
    result = {"trials": trials, "by_fold": fb, "fold_qlike": fq, "selected": selected, "tune": res}
    if log_mlflow:
        result["run_id"] = _log_tune(cfg, p, result, meta["har_spec"], time.time() - t0)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_tune(cfg: MLConfig, p: Panel, result: dict, har_spec: str, seconds: float) -> str:
    """Run cha (cấu hình chung + luật chọn + kết quả chọn) + một run con mỗi cấu hình."""
    import mlflow

    from vnstock_ml.config import TUNED_PARAMS
    from vnstock_ml.modeling.lgbm import lgbm_params
    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_tuning

    mlflow.set_tracking_uri(cfg.tracking_uri)
    sel, trials = result["selected"], result["trials"]
    fixed = {f"lgbm.{k}": str(v) for k, v in lgbm_params(cfg.lgbm, cfg.seed).items() if k not in TUNED_PARAMS}
    params = {**cfg.as_params(), **fixed, "features": ",".join(sel["features"]), "kpi_base": KPI_BASE}
    params |= {"har_ref": har_spec, "tuning.rule": TUNE_RULE, "tuning.selected": sel["selected"]}
    params |= {f"tuning.selected.{k}": str(v) for k, v in sel["params"].items()}
    best = trials.set_index("config").loc[sel["selected"]]
    summary = {
        "best_qlike": sel["val_qlike"],
        "incumbent_qlike": sel["val_qlike_incumbent"],
        "best_skill_vs_incumbent": sel["skill_vs_incumbent"],
        "best_skill_vs_har": sel["skill_vs_har"],
        "best_worst_fold_skill_vs_har": float(best["worst_fold_skill_vs_har"]),
        "n_configs": float(sel["n_configs"]),
        "n_cells": float(sel["n_cells"]),
        "seconds": seconds,
    }
    return log_tuning(
        experiment=cfg.experiment,
        model="lgbm",
        lineage=Lineage(p.data_version, feature_set_version(), git_commit(), p.features_table),
        params=params,
        trials=trials,
        fold_qlike=result["fold_qlike"][["config", "k", "qlike"]],
        summary=summary,
        n_folds=cfg.training.val_folds,
        tables={"tuning_val": trials, "tuning_folds": result["tune"].folds},
        extra_tags={"scope": "universe", "har_ref": har_spec, "selected_config": sel["selected"]},
    )


#: Mốc chấm kèm khi chạy ablation (giống tinh chỉnh).
ABL_BASES = TUNE_BASES


def _assemble(p: Panel, base: pd.DataFrame, preds: pd.DataFrame, role: str) -> tuple[pd.DataFrame, list[str]]:
    """Ghép dự báo các bộ feature với mốc, kiểm nhãn trùng, giữ ô chấm của vai ``role``."""
    f = p.frame.loc[preds.index, ["symbol", "sess", "trade_date", "fold", "in_universe", "y"]].join(preds)
    f = f.merge(base[["symbol", "sess", "y", *ABL_BASES]], on=["symbol", "sess"], suffixes=("", "_base"))
    if not np.allclose(f["y"], f["y_base"], rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("nhãn ở panel và ở dự báo mốc khác nhau dù cùng data_version")
    models = [*ABL_BASES, *preds.columns]
    sc = scored_rows(f, models)
    if not sc["fold"].str.startswith(role).all():
        raise AssertionError(f"ablation vai {role} chấm phải ô ngoài fold {role}")
    return sc, models


def _ablation_tables(sc: pd.DataFrame, models: list[str], sets, path: list[str], horizon: int) -> dict:
    """Bảng cho mọi vai: mỗi bộ một dòng, chuỗi thêm dần (so với bước trước), giả thuyết H11–H13."""
    from vnstock_ml.modeling.ablation import REF, compare

    names = [s.name for s in sets]
    tab = summarize(sc, models, horizon=horizon, refs=("har", REF)).set_index("model")
    keep = ["qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "worst_fold_skill_vs_base", "skill_qlike_vs_har"]
    keep += ["dm_p_vs_har", "worst_fold_skill_vs_har", f"skill_qlike_vs_{REF}", f"dm_stat_vs_{REF}"]
    keep += [f"dm_p_vs_{REF}", f"worst_fold_skill_vs_{REF}"]
    trials = tab.loc[names, keep].rename_axis("feature_set").reset_index()
    trials.insert(1, "rank", trials["qlike"].rank(method="first").astype(int))
    trials.insert(2, "n_features", [len(s.features) for s in sets])
    trials["param.features"] = [",".join(s.features) for s in sets]
    trials["tag.kind"] = [s.kind for s in sets]
    trials["tag.feature_set_version"] = [s.version for s in sets]
    steps = []
    for i, name in enumerate(path):
        row = {"step": i, "feature_set": name, "n_features": len(next(s for s in sets if s.name == name).features)}
        row |= {"qlike": float(tab.loc[name, "qlike"]), "skill_vs_har": float(tab.loc[name, "skill_qlike_vs_har"])}
        if i:
            c = compare(sc, name, path[i - 1], horizon)
            row |= {"vs": path[i - 1], "skill_vs_prev": c["skill"], "dm_stat": c["dm_stat"]}
            row |= {"p_less": c["p_less"], "p_two": c["p_two"]}
        steps.append(row)
    hyp = []
    for h, a, b, crit in (
        ("H11", "v1+bb_width", REF, "|skill| < 0,5 % → bandwidth thừa"),
        ("H12", REF, "v1-chieu_gia", "QLIKE thấp hơn và p một phía < 0,05 → nhóm chiều giá giúp dự báo"),
        ("H13", "v1+su_kien", REF, "QLIKE thấp hơn và p một phía < 0,05 → sự kiện có lịch giúp dự báo"),
    ):
        c = compare(sc, a, b, horizon)
        ok = abs(c["skill"]) < 0.005 if h == "H11" else (c["qlike"] < c["qlike_ref"] and c["p_less"] < 0.05)
        hyp.append({"hypothesis": h, "model": a, "vs": b, **c, "criterion": crit, "supported": bool(ok)})
    return {"trials": trials, "steps": pd.DataFrame(steps), "hypotheses": pd.DataFrame(hyp)}


def run_lgbm_ablation(
    cfg: MLConfig, out_dir: Path, base_dir: Path, *, role: str = "val", log_mlflow: bool = True
) -> dict:
    """T062: LightGBM trên 21 bộ feature, chấm cùng ô với các mốc (log T062 mục 1).

    ``role="val"``: 6 fold validation, áp luật đổi bộ feature (:data:`~vnstock_ml.modeling.ablation.RULE`), ghi
    ``decision.json``. ``role="test"``: chỉ chạy khi đã có ``decision.json`` khớp dữ liệu, cấu hình và định nghĩa bộ;
    chấm cả 21 bộ (+ bộ gộp nếu có) một lần để báo cáo. Không sửa cấu hình hay bộ feature của mô hình chính.
    """
    from vnstock_ml.modeling.ablation import (
        ALPHA,
        REF,
        RULE,
        FeatureSet,
        ablation_sets,
        combine,
        compare,
        decide,
        run_sets,
    )
    from vnstock_ml.modeling.lgbm import lgbm_params

    if role not in ("val", "test"):
        raise ValueError(f"role phải là val hoặc test, nhận {role!r}")
    t0 = time.time()
    p = build_panel(cfg, candidates=True)
    base, meta = load_baseline_predictions(base_dir, p.data_version)
    sets, path = ablation_sets()
    changes = [s.name for s in sets if s.kind == "change"]
    lgbm_fixed = {k: str(v) for k, v in lgbm_params(cfg.lgbm, cfg.seed).items()}
    defs = {s.name: list(s.features) for s in sets}
    dec_path = out_dir / "decision.json"
    decision: dict | None = None
    if role == "test":
        if not dec_path.exists():
            raise FileNotFoundError(f"chưa có {dec_path}: chạy `lgbm-ablation --role val` trước (luật chốt trên val)")
        decision = json.loads(dec_path.read_text(encoding="utf-8"))
        want = {"data_version": p.data_version, "lgbm": lgbm_fixed, "sets": defs, "har_spec": meta["har_spec"]}
        diff = [k for k, v in want.items() if decision.get(k) != v]
        if diff:
            raise ValueError(f"decision.json lệch lần chạy này ở {diff}: chạy lại `lgbm-ablation --role val`")
        if decision["combined"]:
            sets.append(FeatureSet("combined", tuple(decision["combined"]["features"]), "combined"))
    folds = [fo for fo in p.folds if fo.role == role]
    h, fl = cfg.horizon_days, cfg.label_floor
    run = run_sets(p.frame, folds, sets, cfg.lgbm, cfg.seed, h, fl)
    log.info("%d bộ × %d fold %s: %.0fs", len(sets), len(folds), role, time.time() - t0)
    preds, fold_info, seconds = run.preds, run.folds, dict(run.seconds)
    sc, models = _assemble(p, base, preds, role)
    result: dict = {"role": role, "har_spec": meta["har_spec"], "data_version": p.data_version}
    if role == "val":
        rule = decide(sc, changes, h)
        accepted = rule.loc[rule["accepted"], "feature_set"].tolist()
        chosen, comb = (accepted[0] if len(accepted) == 1 else REF), None
        if len(accepted) >= 2:
            cs = combine(sets, accepted)
            r2 = run_sets(p.frame, folds, [cs], cfg.lgbm, cfg.seed, h, fl)
            preds, seconds = preds.join(r2.preds), seconds | r2.seconds
            fold_info = pd.concat([fold_info, r2.folds], ignore_index=True)
            sets.append(cs)
            sc, models = _assemble(p, base, preds, role)
            c = compare(sc, "combined", REF, h)
            comb = {
                "features": list(cs.features),
                **c,
                "accepted": bool(c["qlike"] < c["qlike_ref"] and c["p_less"] < ALPHA),
            }
            single = rule[rule["accepted"]].sort_values(["qlike", "feature_set"]).iloc[0]["feature_set"]
            chosen = "combined" if comb["accepted"] else single
        fs = next(s for s in sets if s.name == chosen)
        decision = {
            "rule": RULE,
            "alpha": ALPHA,
            "family": len(changes),
            "accepted": accepted,
            "combined": comb,
            "chosen": chosen,
            "change_feature_set": chosen != REF,
            "chosen_features": list(fs.features),
            "chosen_feature_set_version": fs.version,
            "table": rule.to_dict(orient="records"),
            "data_version": p.data_version,
            "feature_set_version_ref": feature_set_version(),
            "har_spec": meta["har_spec"],
            "lgbm": lgbm_fixed,
            "seed": cfg.seed,
            "sets": defs,
            "path": path,
            "folds": sorted(sc["fold"].unique()),
            "n_cells": int(len(sc)),
        }
        result["rule"] = rule
    tabs = _ablation_tables(sc, models, sets, path, h)
    trials = tabs["trials"]
    trees = fold_info.groupby("feature_set")["best_iter"].agg(trees_min="min", trees_median="median", trees_max="max")
    trials = trials.join(trees, on="feature_set").assign(seconds=trials["feature_set"].map(seconds))
    if role == "val":
        trials = trials.merge(result["rule"][["feature_set", "p_holm", "accepted"]], on="feature_set", how="left")
        trials["accepted"] = trials["accepted"].astype("float64")
    names = [s.name for s in sets]
    fb = by_fold(sc, ["har", *names])
    fq = fb[(fb.fold != "all") & fb.model.isin(names)].rename(columns={"model": "feature_set"})
    fq = fq.assign(k=fq["fold"].str.removeprefix(role).astype(int))
    out_dir.mkdir(parents=True, exist_ok=True)
    trials.sort_values("rank").to_csv(out_dir / f"ablation_{role}.csv", index=False)
    fb.to_csv(out_dir / f"ablation_{role}_by_fold.csv", index=False)
    fold_info.to_csv(out_dir / f"ablation_{role}_folds.csv", index=False)
    tabs["steps"].to_csv(out_dir / f"ablation_{role}_steps.csv", index=False)
    tabs["hypotheses"].to_csv(out_dir / f"ablation_{role}_hypotheses.csv", index=False)
    sc[["symbol", "sess", "trade_date", "fold", "y", *names]].to_parquet(out_dir / f"predictions_{role}.parquet")
    if role == "val":
        result["rule"].to_csv(out_dir / "ablation_val_rule.csv", index=False)
        dec_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("quyết định: %s (nhận %s)", decision["chosen"], decision["accepted"])
    result["n_cells"] = int(len(sc))
    result |= {**tabs, "trials": trials, "by_fold": fb, "fold_qlike": fq, "folds": fold_info, "decision": decision}
    if log_mlflow:
        result["run_id"] = _log_ablation(cfg, p, result, len(folds), time.time() - t0)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_ablation(cfg: MLConfig, p: Panel, result: dict, n_folds: int, seconds: float) -> str:
    """Run cha (cấu hình chung + luật + quyết định) + một run con mỗi bộ feature, cho một vai."""
    import mlflow

    from vnstock_ml.modeling.ablation import ALPHA, REF, RULE
    from vnstock_ml.modeling.lgbm import lgbm_params
    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_tuning

    mlflow.set_tracking_uri(cfg.tracking_uri)
    role, dec, trials = result["role"], result["decision"], result["trials"]
    fixed = {f"lgbm.{k}": str(v) for k, v in lgbm_params(cfg.lgbm, cfg.seed).items()}
    params = {**cfg.as_params(), **fixed, "kpi_base": KPI_BASE, "har_ref": result["har_spec"]}
    params |= {"ablation.rule": RULE, "ablation.alpha": str(ALPHA), "ablation.chosen": dec["chosen"]}
    params |= {"ablation.accepted": ",".join(dec["accepted"]) or "-", "ablation.path": ",".join(dec["path"])}
    t = trials.set_index("feature_set")
    summary = {
        "ref_qlike": float(t.loc[REF, "qlike"]),
        "best_qlike": float(t["qlike"].min()),
        "n_sets": float(len(t)),
        "n_accepted": float(len(dec["accepted"])),
        "n_cells": float(result["n_cells"]),
        "seconds": seconds,
    }
    return log_tuning(
        experiment=cfg.experiment,
        model="lgbm",
        lineage=Lineage(p.data_version, feature_set_version(), git_commit(), p.features_table),
        params=params,
        trials=trials,
        fold_qlike=result["fold_qlike"][["feature_set", "k", "qlike"]],
        summary=summary,
        n_folds=n_folds,
        tables={
            f"ablation_{role}": trials,
            f"ablation_{role}_steps": result["steps"],
            f"ablation_{role}_hypotheses": result["hypotheses"],
        },
        extra_tags={"scope": "universe", "har_ref": result["har_spec"], "chosen_feature_set": dec["chosen"]},
        role=role,
        run_kind="ablation",
        suffix=f"ablation-{role}",
        key="feature_set",
    )


#: T063: mô hình đưa vào kiểm định (cùng tập ô; GARCH/GJR chỉ có ở top 50 mã nên không đưa vào).
INF_BASES = ["naive", KPI_BASE, "ewma", "ewma_cal", "har", "har_lvl"]
INF_MODELS = [*INF_BASES, "lgbm"]
INF_DM_PAIRS = [("lgbm", m) for m in ("har", "har_lvl", KPI_BASE, "naive", "ewma_cal", "ewma")]
INF_DM_PAIRS += [("har", m) for m in ("naive", KPI_BASE, "ewma", "ewma_cal")]
INF_CI_PAIRS = [("lgbm", "har"), ("lgbm", KPI_BASE), ("har", KPI_BASE), ("har", "ewma_cal")]
INF_STOCK_PAIRS = [("lgbm", "har"), ("lgbm", KPI_BASE), ("har", "ewma"), ("har", "ewma_cal"), ("har", KPI_BASE)]
INF_SENS_BLOCKS = (5, 10, 21)
INF_MIN_OBS = 63  # nửa số phiên của một vai (126)
INF_REPS = 10_000
MCS_SIZE = 0.10
KPI_MIN_SKILL = 0.10  # problem framing §5, ADR-0013 mục 5


def load_lgbm_predictions(lgbm_dir: Path, base_meta: dict) -> tuple[pd.DataFrame, dict]:
    """Dự báo LightGBM + meta của ``train lgbm``; dừng nếu khác dữ liệu, bộ feature hay HAR của dự báo mốc."""
    meta_path, pred_path = lgbm_dir / "predictions_lgbm.meta.json", lgbm_dir / "predictions_lgbm.parquet"
    if not meta_path.exists() or not pred_path.exists():
        raise FileNotFoundError(f"thiếu {pred_path} hoặc {meta_path.name}: chạy `python -m vnstock_ml.train lgbm`")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    keys = ("data_version", "feature_set_version", "har_spec")
    diff = {k: (meta.get(k), base_meta.get(k)) for k in keys if meta.get(k) != base_meta.get(k)}
    if diff:
        raise ValueError(f"dự báo LightGBM và dự báo mốc lệch nhau {diff}: chạy lại `train lgbm`")
    return pd.read_parquet(pred_path), meta


def _inference_role(sc: pd.DataFrame, cfg: MLConfig) -> dict:
    """Mọi phép kiểm của T063 trên một vai (log T063 mục 1)."""
    from vnstock_ml.modeling import inference as inf
    from vnstock_ml.modeling.metrics import compare

    h, seed = cfg.horizon_days, cfg.seed
    sums = inf.daily_sums(sc, INF_MODELS)
    diff = (sums["lgbm"] - sums["har"]) / sums["n"]
    block = inf.block_length(diff, minimum=h)
    dm = pd.DataFrame([{"model": a, "ref": b, **compare(sc, a, b, h)} for a, b in INF_DM_PAIRS])
    ci = pd.DataFrame([inf.skill_ci(sums, a, b, block, INF_REPS, seed) for a, b in INF_CI_PAIRS])
    sens = pd.DataFrame([inf.skill_ci(sums, a, b, k, INF_REPS, seed) for k in INF_SENS_BLOCKS for a, b in INF_CI_PAIRS])
    stock_rows, stock_sum = [], []
    for a, b in INF_STOCK_PAIRS:
        t, summ = inf.per_stock_dm(sc, a, b, h, INF_MIN_OBS)
        stock_rows.append(t)
        stock_sum.append(summ)
    mcs_all = inf.model_confidence_set(sums, INF_MODELS, MCS_SIZE, block, INF_REPS, seed).assign(set="all")
    mcs_base = inf.model_confidence_set(sums, INF_BASES, MCS_SIZE, block, INF_REPS, seed).assign(set="baselines")
    return {
        "block": block,
        "n_cells": int(len(sc)),
        "n_sessions": int(sc["sess"].nunique()),
        "dm": dm,
        "ci": ci,
        "ci_sensitivity": sens,
        "stocks": pd.concat(stock_rows, ignore_index=True),
        "stocks_summary": pd.DataFrame(stock_sum),
        "mcs": pd.concat([mcs_all, mcs_base], ignore_index=True),
    }


def _hypotheses(r: dict) -> pd.DataFrame:
    """H6, H7 theo luật ghi trước (log T063 mục 1); đọc trên vai được đưa vào (phần chấm)."""
    dm = r["dm"].set_index(["model", "ref"])
    ci = r["ci"].set_index(["model", "ref"])
    mcs = r["mcs"][r["mcs"]["set"] == "all"].set_index("model")
    st = r["stocks_summary"].set_index(["model", "ref"])
    kpi = float(dm.loc[("lgbm", KPI_BASE), "skill"])
    p_har = float(dm.loc[("lgbm", "har"), "p_less"])
    h7 = kpi >= KPI_MIN_SKILL and p_har < 0.05
    solid = bool(ci.loc[("lgbm", "har"), "ci_lo"] > 0 and mcs["in_mcs"].sum() == 1 and mcs.loc["lgbm", "in_mcs"])
    h6_p = {b: float(dm.loc[("har", b), "p_less"]) for b in ("naive", KPI_BASE, "ewma", "ewma_cal")}
    return pd.DataFrame(
        [
            {
                "hypothesis": "H7",
                "criterion": f"skill lgbm so với {KPI_BASE} ≥ 10 % và DM một phía so với har p < 0,05",
                "skill_vs_kpi_base": kpi,
                "dm_p_vs_har": p_har,
                "skill_vs_har": float(ci.loc[("lgbm", "har"), "skill"]),
                "skill_vs_har_ci_lo": float(ci.loc[("lgbm", "har"), "ci_lo"]),
                "skill_vs_har_ci_hi": float(ci.loc[("lgbm", "har"), "ci_hi"]),
                "mcs90": ",".join(mcs.index[mcs["in_mcs"]]),
                "share_stocks_win_sig": float(st.loc[("lgbm", "har"), "share_win_sig"]),
                "share_stocks_loss_sig": float(st.loc[("lgbm", "har"), "share_loss_sig"]),
                "accepted": bool(h7),
                "solid": solid,
            },
            {
                "hypothesis": "H6",
                "criterion": "DM một phía har so với naive, naive_cal, ewma, ewma_cal đều p < 0,05",
                **{f"dm_p_har_vs_{b}": p for b, p in h6_p.items()},
                "accepted": bool(all(p < 0.05 for p in h6_p.values())),
            },
        ]
    )


def run_inference(cfg: MLConfig, out_dir: Path, base_dir: Path, lgbm_dir: Path, *, log_mlflow: bool = True) -> dict:
    """T063: DM gộp, DM từng mã, bootstrap khối cho skill, MCS 90 % trên dự báo đã chấm của M3 và M4.

    Không fit mô hình nào: đọc ``predictions.parquet`` (mốc, chỉ gồm ô thuộc fold và universe) và
    ``predictions_lgbm.parquet``, kiểm meta khớp nhau, chấm trên cùng tập ô. Kết luận H6/H7 đọc trên phần chấm.
    """
    t0 = time.time()
    meta_path = base_dir / "predictions.meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"thiếu {meta_path}: chạy `python -m vnstock_ml.train baselines`")
    base_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    base = pd.read_parquet(base_dir / "predictions.parquet")
    lg, lmeta = load_lgbm_predictions(lgbm_dir, base_meta)
    f = base.merge(lg[["symbol", "sess", "y", "lgbm"]], on=["symbol", "sess"], suffixes=("", "_lgbm"))
    if len(f) != len(base) or not np.allclose(f["y"], f["y_lgbm"], rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("dự báo LightGBM không phủ đúng các ô của dự báo mốc, hoặc nhãn khác nhau")
    f["in_universe"] = True  # cả hai file chỉ chứa ô thuộc fold và universe
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"data_version": base_meta["data_version"], "har_spec": base_meta["har_spec"], "lgbm": lmeta}
    for role in ("val", "test"):
        sc = scored_rows(f[f["fold"].str.startswith(role, na=False)], INF_MODELS)
        r = _inference_role(sc, cfg)
        r["hypotheses"] = _hypotheses(r)
        result[role] = r
        for k in ("dm", "ci", "ci_sensitivity", "stocks", "stocks_summary", "mcs", "hypotheses"):
            r[k].to_csv(out_dir / f"inference_{role}_{k}.csv", index=False)
        log.info(
            "%s: %d ô, %d phiên, khối %d: %.0fs", role, r["n_cells"], r["n_sessions"], r["block"], time.time() - t0
        )
    if log_mlflow:
        result["run_ids"] = {role: _log_inference(cfg, result, role) for role in ("val", "test")}
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_inference(cfg: MLConfig, result: dict, role: str) -> str:
    """Một run mỗi vai: số đo chính của H6/H7 + mọi bảng làm artifact."""
    import mlflow

    from vnstock_ml.modeling import inference as inf
    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_report

    mlflow.set_tracking_uri(cfg.tracking_uri)
    r = result[role]
    params = {**cfg.as_params(), **{f"lgbm.{k}": v for k, v in result["lgbm"]["lgbm"].items()}}
    params |= {"kpi_base": KPI_BASE, "har_ref": result["har_spec"], "inference.models": ",".join(INF_MODELS)}
    params |= {"inference.reps": str(INF_REPS), "inference.block": str(r["block"]), "inference.mcs_size": str(MCS_SIZE)}
    params |= {"inference.min_obs_stock": str(INF_MIN_OBS), "inference.alpha": str(inf.ALPHA)}
    h7 = r["hypotheses"].set_index("hypothesis").loc["H7"]
    metrics = {k: h7[k] for k in ("skill_vs_kpi_base", "dm_p_vs_har", "skill_vs_har", "skill_vs_har_ci_lo")}
    metrics |= {k: h7[k] for k in ("skill_vs_har_ci_hi", "share_stocks_win_sig", "share_stocks_loss_sig")}
    metrics |= {"h7_accepted": float(h7["accepted"]), "h7_solid": float(h7["solid"]), "block": float(r["block"])}
    metrics |= {"n_cells": float(r["n_cells"]), "n_sessions": float(r["n_sessions"])}
    h6 = r["hypotheses"].set_index("hypothesis").loc["H6"]
    metrics["h6_accepted"] = float(h6["accepted"])
    mcs = r["mcs"][r["mcs"]["set"] == "all"]
    return log_report(
        experiment=cfg.experiment,
        model="lgbm",
        role=role,
        lineage=Lineage(result["data_version"], result["lgbm"]["feature_set_version"], git_commit()),
        params=params,
        metrics=metrics,
        n_folds=cfg.training.val_folds if role == "val" else cfg.training.folds,
        run_kind="inference",
        suffix=f"inference-{role}",
        tables={k: r[k] for k in ("dm", "ci", "ci_sensitivity", "stocks", "stocks_summary", "mcs", "hypotheses")},
        extra_tags={"scope": "universe", "har_ref": result["har_spec"], "mcs90": ",".join(mcs["model"][mcs["in_mcs"]])},
    )


#: T064 (log T064 mục 1): mốc so sánh, khối bootstrap, cách chia nhóm.
STAB_REFS = (KPI_BASE, "har")
STAB_BLOCK = (
    5  # Politis–White ở T063: 4,79 (val) và 4,96 (chấm), làm tròn lên; ước lượng lại trên nhóm 21 phiên không ổn
)
STAB_SPLITS = ("fold", "exchange", "liquidity", "regime")
STAB_FIG = Path("docs/log/2026-12-17-ml-stability-t064/f5-on-dinh.png")


def _stability_groups(sc: pd.DataFrame) -> pd.DataFrame:
    """Gắn nhóm cho từng ô được chấm của một khung (vai hoặc cửa sổ stress)."""
    from vnstock_ml.modeling.stability import EX_NAMES, EX_UNKNOWN, liquidity_tercile, vol_regime

    out = sc.copy()
    out["exchange"] = out["ex_code"].map(EX_NAMES).fillna(EX_UNKNOWN)
    out["liquidity"] = liquidity_tercile(out)
    out["regime"] = vol_regime(out)
    return out


def _stability_tables(sc: pd.DataFrame, cfg: MLConfig) -> pd.DataFrame:
    from vnstock_ml.modeling.stability import EX_NAMES, EX_UNKNOWN, LIQ_NAMES, REGIME_NAMES, group_table

    orders = {
        "fold": sorted(sc["fold"].unique()),
        "exchange": [*EX_NAMES.values(), EX_UNKNOWN],
        "liquidity": list(LIQ_NAMES),
        "regime": list(REGIME_NAMES),
    }
    parts = [
        group_table(sc, "lgbm", ref, by, orders[by], block=STAB_BLOCK, reps=INF_REPS, seed=cfg.seed)
        for ref in STAB_REFS
        for by in STAB_SPLITS
    ]
    return pd.concat(parts, ignore_index=True)


def _worst_fold(sc: pd.DataFrame, ref: str) -> tuple[str, float]:
    """Fold có skill QLIKE của LightGBM so với ``ref`` thấp nhất (điều kiện gate ADR-0013 mục 5)."""
    t = by_fold(sc, ["lgbm", ref])
    t = t[t["fold"] != "all"].pivot(index="fold", columns="model", values="qlike")
    s = 1 - t["lgbm"] / t[ref]
    return str(s.idxmin()), float(s.min())


def _stress_scored(cfg: MLConfig, p: Panel, har_name: str) -> tuple[pd.DataFrame, dict]:
    """Cửa sổ stress (log T064 mục 1.4): chọn theo ``mkt_cc20``, fit lại mốc và LightGBM với cấu hình đã chốt."""
    from vnstock_ml.features.v1 import FEATURES_V1
    from vnstock_ml.modeling.lgbm import lgbm_forecast
    from vnstock_ml.modeling.stability import stress_window

    t, h, fl = cfg.training, cfg.horizon_days, cfg.label_floor
    train_w = t.years * SESSIONS_PER_YEAR
    mkt = p.frame.groupby("sess")["mkt_cc20"].first()
    first_eval = min(fo.test_start for fo in p.folds)
    first_ok, last_ok = train_w + h + cfg.universe.min_history, first_eval - h - 1
    start, end = stress_window(mkt, t.folds * t.fold_days, first_ok, last_ok)
    folds = walk_forward(len(p.calendar), h, t.folds, t.fold_days, train_w, 0, last_test_session=end)
    if folds[0].test_start != start or folds[0].train_start < cfg.universe.min_history:
        raise ValueError(f"fold stress không khớp cửa sổ đã chọn: {folds[0]}")
    f, ev = p.frame, eval_sessions(folds)  # stage này sở hữu panel nên thêm cột tại chỗ (tránh chép 4 triệu dòng)
    f["naive"], f["ewma"] = bl.naive(f, fl), bl.ewma(f, fl)
    f["naive_cal"] = bl.calibrated(f, f["naive"], ev, train_w, h, fl)
    f["ewma_cal"] = bl.calibrated(f, f["ewma"], ev, train_w, h, fl)
    spec = next(s for s in har_specs(cfg) if s.name == har_name)
    f["har"] = bl.har_forecast(f, spec, ev, h, fl).pred
    f["har_lvl"] = bl.har_forecast(f, bl.HarSpec("level", True, False, spec.window), ev, h, fl).pred
    res = lgbm_forecast(f, folds, FEATURES_V1, cfg.lgbm, cfg.seed, h, fl)
    f["lgbm"] = res.pred
    fold = assign_folds(f["sess"], folds).str.replace("test", "stress", regex=False)
    part = f[fold.notna()].assign(fold=fold[fold.notna()])
    keep = ["symbol", "sess", "trade_date", "fold", "in_universe", "y", "ex_code", "log_adv", "mkt_cc20", *INF_MODELS]
    sc = scored_rows(part[keep], INF_MODELS)
    cal = p.calendar
    info = {
        "rule": "khối 126 phiên có mkt_cc20 trung bình lớn nhất; phiên đầu ≥ first_ok, phiên cuối ≤ last_ok",
        "first_ok": int(first_ok),
        "last_ok": int(last_ok),
        "start_sess": int(start),
        "end_sess": int(end),
        "start_date": str(pd.Timestamp(cal.iloc[start]).date()),
        "end_date": str(pd.Timestamp(cal.iloc[end]).date()),
        "train_start_date": str(pd.Timestamp(cal.iloc[folds[0].train_start]).date()),
        "mkt_cc20_ann_mean": float(mkt.loc[start:end].mean() * np.sqrt(SESSIONS_PER_YEAR)),
        "mkt_cc20_ann_hist_p67": float(mkt.quantile(2 / 3) * np.sqrt(SESSIONS_PER_YEAR)),
        "share_sessions_above_hist_p67": float((mkt.loc[start:end] > mkt.quantile(2 / 3)).mean()),
        "har_spec": har_name,
        "lgbm_folds": [{**r, "fold": r["fold"].replace("test", "stress")} for r in res.fold_table().to_dict("records")],
    }
    return sc, info


def _h8(test: pd.DataFrame, stress: pd.DataFrame, gate: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Luật H8 (log T064 mục 1.6) + bảng chi tiết: skill tệ nhất, số nhóm dương, số nhóm có cận dưới > 0."""
    detail = []
    for frame_name, tab in (("test", test), ("stress", stress)):
        g = tab[tab["group"] != "all"]
        for (ref, by), part in g.groupby(["ref", "by"], sort=False):
            w = part.loc[part["skill"].idxmin()]
            detail.append(
                {
                    "frame": frame_name,
                    "ref": ref,
                    "by": by,
                    "n_groups": len(part),
                    "n_positive": int((part["skill"] > 0).sum()),
                    "n_ci_lo_positive": int((part["ci_lo"] > 0).sum()),
                    "worst_group": w["group"],
                    "worst_skill": float(w["skill"]),
                    "worst_ci_lo": float(w["ci_lo"]),
                    "worst_ci_hi": float(w["ci_hi"]),
                }
            )
    detail = pd.DataFrame(detail)
    d = detail[detail["frame"] == "test"]
    kpi = d[(d["ref"] == KPI_BASE) & d["by"].isin(["fold", "exchange"])]
    accepted = bool((kpi["n_positive"] == kpi["n_groups"]).all())
    har = d[d["ref"] == "har"]
    st = stress[(stress["ref"] == "har") & (stress["group"] == "all")].iloc[0]
    solid = accepted and bool((har["n_positive"] == har["n_groups"]).all()) and float(st["skill"]) > 0
    hyp = pd.DataFrame(
        [
            {
                "hypothesis": "H8",
                "criterion": f"skill lgbm so với {KPI_BASE} > 0 ở cả 6 fold chấm và cả 3 sàn",
                "worst_skill_vs_kpi_fold_exchange": float(kpi["worst_skill"].min()),
                "worst_skill_vs_har_all_splits": float(har["worst_skill"].min()),
                "worst_group_vs_har": har.loc[har["worst_skill"].idxmin(), "by"]
                + "="
                + str(har.loc[har["worst_skill"].idxmin(), "worst_group"]),
                "stress_skill_vs_har": float(st["skill"]),
                "stress_skill_vs_har_ci_lo": float(st["ci_lo"]),
                "stress_skill_vs_har_ci_hi": float(st["ci_hi"]),
                **gate,
                "accepted": accepted,
                "solid": solid,
            }
        ]
    )
    return hyp, detail


def _forest_rows(test: pd.DataFrame, stress: pd.DataFrame, info: dict, cal_dates: dict, st_dates: dict) -> pd.DataFrame:
    """Hàng của hình F5, từ trên xuống: cả phần chấm, fold, sàn, thanh khoản, chế độ biến động, cửa sổ stress (cả cửa
    sổ rồi từng fold: vẽ cả fold thua, không chỉ dòng tổng)."""
    names = {"liquidity": "thanh khoản", "regime": "biến động thị trường"}
    rows = []
    for ref in STAB_REFS:
        t = test[test["ref"] == ref]
        rows.append({"ref": ref, "section": "all", "label": "Cả phần chấm", "kind": "test", **_ci(t, "fold", "all")})
        for _, r in t[(t["by"] == "fold") & (t["group"] != "all")].iterrows():
            rows.append(
                {"ref": ref, "section": "fold", "label": f"Fold {cal_dates[r['group']]}", "kind": "test", **_ci(r)}
            )
        for by in ("exchange", "liquidity", "regime"):
            for _, r in t[(t["by"] == by) & (t["group"] != "all")].iterrows():
                lab = r["group"] if by == "exchange" else f"{names[by].capitalize()} {r['group']}"
                rows.append({"ref": ref, "section": by, "label": lab, "kind": "test", **_ci(r)})
        s = stress[stress["ref"] == ref]
        lab = f"Stress {info['start_date'][:7]} – {info['end_date'][:7]}"
        rows.append({"ref": ref, "section": "stress", "label": lab, "kind": "stress", **_ci(s, "fold", "all")})
        for _, r in s[(s["by"] == "fold") & (s["group"] != "all")].iterrows():
            lab = f"Stress {st_dates[r['group']]}"
            rows.append({"ref": ref, "section": "stress_fold", "label": lab, "kind": "stress", **_ci(r)})
    return pd.DataFrame(rows)


def _ci(r, by: str | None = None, group: str | None = None) -> dict:
    if by is not None:
        r = r[(r["by"] == by) & (r["group"] == group)].iloc[0]
    return {"skill": float(r["skill"]), "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"])}


def run_stability(
    cfg: MLConfig, out_dir: Path, base_dir: Path, lgbm_dir: Path, fig_path: Path | None, *, log_mlflow: bool = True
) -> dict:
    """T064: skill của LightGBM theo fold, sàn, nhóm thanh khoản, chế độ biến động; cửa sổ stress; luật H8.

    Đọc dự báo đã chấm (như T063) và gắn nhóm từ panel (``ex_code``, ``log_adv``, ``mkt_cc20`` tại t). Cửa sổ stress
    fit lại mốc và LightGBM với cấu hình đã chốt, không chọn lại gì.
    """
    from vnstock_ml.modeling.stability import plot_forest

    t0 = time.time()
    p = build_panel(cfg, candidates=True)
    base, base_meta = load_baseline_predictions(base_dir, p.data_version)
    lg, lmeta = load_lgbm_predictions(lgbm_dir, base_meta)
    f = base.merge(lg[["symbol", "sess", "y", "lgbm"]], on=["symbol", "sess"], suffixes=("", "_lgbm"))
    if len(f) != len(base) or not np.allclose(f["y"], f["y_lgbm"], rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("dự báo LightGBM không phủ đúng các ô của dự báo mốc, hoặc nhãn khác nhau")
    grp = p.frame[["symbol", "sess", "ex_code", "log_adv", "mkt_cc20"]]
    f = f.merge(grp, on=["symbol", "sess"], how="left", validate="one_to_one")
    f["in_universe"] = True  # cả hai file chỉ chứa ô thuộc fold và universe
    log.info("panel + dự báo đã chấm: %.0fs", time.time() - t0)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"data_version": p.data_version, "har_spec": base_meta["har_spec"], "lgbm": lmeta, "tables": {}}
    gate: dict = {}
    for role in ("val", "test"):
        sc = _stability_groups(scored_rows(f[f["fold"].str.startswith(role, na=False)], INF_MODELS))
        tab = _stability_tables(sc, cfg)
        result["tables"][role] = tab
        tab.to_csv(out_dir / f"stability_{role}_groups.csv", index=False)
        if role == "test":
            for ref in ("naive", KPI_BASE):
                fold_name, s = _worst_fold(sc, ref)
                gate |= {f"gate_worst_fold_vs_{ref}": fold_name, f"gate_worst_fold_skill_vs_{ref}": s}
            result["fold_dates"] = {
                k: f"{g['trade_date'].min():%d/%m}–{g['trade_date'].max():%d/%m}" for k, g in sc.groupby("fold")
            }
        log.info("%s: %d ô: %.0fs", role, len(sc), time.time() - t0)
    del f, grp
    ssc, info = _stress_scored(cfg, p, base_meta["har_spec"])
    ssc = _stability_groups(ssc)
    stress = _stability_tables(ssc, cfg)
    for ref in ("naive", KPI_BASE):  # chỉ báo cáo; thêm sau khi thấy fold stress1 (log T064 mục 4)
        fold_name, s = _worst_fold(ssc, ref)
        gate |= {f"stress_worst_fold_vs_{ref}": fold_name, f"stress_worst_fold_skill_vs_{ref}": s}
    st_dates = {k: f"{g['trade_date'].min():%d/%m/%y}–{g['trade_date'].max():%d/%m/%y}" for k, g in ssc.groupby("fold")}
    result["tables"]["stress"], result["stress"] = stress, info
    stress.to_csv(out_dir / "stability_stress_groups.csv", index=False)
    ssc[["symbol", "sess", "trade_date", "fold", "y", *INF_MODELS]].to_parquet(
        out_dir / "predictions_stress.parquet", index=False
    )
    (out_dir / "stress_window.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("stress %s → %s, %d ô: %.0fs", info["start_date"], info["end_date"], len(ssc), time.time() - t0)
    hyp, detail = _h8(result["tables"]["test"], stress, gate)
    result["hypotheses"], result["detail"] = hyp, detail
    hyp.to_csv(out_dir / "stability_hypotheses.csv", index=False)
    detail.to_csv(out_dir / "stability_detail.csv", index=False)
    rows = _forest_rows(result["tables"]["test"], stress, info, result["fold_dates"], st_dates)
    rows.to_csv(out_dir / "f5_rows.csv", index=False)
    if fig_path is not None:
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plot_forest(
            rows,
            fig_path,
            titles={KPI_BASE: f"So với {KPI_BASE} (mốc KPI)", "har": "So với HAR-log (harlog_pool_wls_w250)"},
            legend={"test": "Phần chấm 06–12/2026", "stress": "Cửa sổ stress (backtest, cấu hình cố định)"},
        )
        result["figure"] = str(fig_path)
    if log_mlflow:
        result["run_ids"] = {role: _log_stability(cfg, result, role) for role in ("val", "test")}
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_stability(cfg: MLConfig, result: dict, role: str) -> str:
    """Một run mỗi vai; run của phần chấm mang thêm bảng stress, luật H8 và hình F5."""
    import mlflow

    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_report

    mlflow.set_tracking_uri(cfg.tracking_uri)
    tab = result["tables"][role]
    g = tab[tab["group"] != "all"]
    params = {**cfg.as_params(), **{f"lgbm.{k}": v for k, v in result["lgbm"]["lgbm"].items()}}
    params |= {"kpi_base": KPI_BASE, "har_ref": result["har_spec"], "stability.splits": ",".join(STAB_SPLITS)}
    params |= {"stability.block": str(STAB_BLOCK), "stability.reps": str(INF_REPS)}
    metrics = {f"worst_skill_vs_{ref}_{by}": float(part["skill"].min()) for (ref, by), part in g.groupby(["ref", "by"])}
    tables = {"groups": tab}
    tags = {"scope": "universe", "har_ref": result["har_spec"]}
    if role == "test":
        h = result["hypotheses"].iloc[0]
        metrics |= {"h8_accepted": float(h["accepted"]), "h8_solid": float(h["solid"])}
        metrics |= {"stress_skill_vs_har": float(h["stress_skill_vs_har"])}
        tables |= {"stress_groups": result["tables"]["stress"], "detail": result["detail"]}
        tables |= {"hypotheses": result["hypotheses"]}
        tags |= {"stress_window": f"{result['stress']['start_date']}..{result['stress']['end_date']}"}
    run_id = log_report(
        experiment=cfg.experiment,
        model="lgbm",
        role=role,
        lineage=Lineage(result["data_version"], result["lgbm"]["feature_set_version"], git_commit()),
        params=params,
        metrics=metrics,
        n_folds=cfg.training.val_folds if role == "val" else cfg.training.folds,
        run_kind="stability",
        suffix=f"stability-{role}",
        tables=tables,
        extra_tags=tags,
    )
    if role == "test" and result.get("figure"):
        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifact(result["figure"], artifact_path="figures")
    return run_id


#: T065 (log T065 mục 1): mô hình, trễ Driscoll–Kraay (trùng khối bootstrap T063/T064), độ nhạy, hình.
CAL_MODELS = INF_MODELS
CAL_LAGS = STAB_BLOCK
CAL_SENS_LAGS = (10, 21)
CAL_FIG = Path("docs/log/2026-12-17-ml-calibration-t065/hieu-chuan.png")
CAL_STRESS = Path("data/processed/ml_stability/predictions_stress.parquet")


def _calibration_tables(sc: pd.DataFrame, frame_name: str) -> dict[str, pd.DataFrame]:
    """MZ-OLS + MZ-GLS cho mọi mô hình trên cả khung, theo fold, độ nhạy trễ; bảng decile."""
    from vnstock_ml.modeling.calibration import decile_table, mz

    def rows(part: pd.DataFrame, lags: int) -> list[dict]:
        return [mz(part, m, maxlags=lags, gls=g) for m in CAL_MODELS for g in (False, True)]

    folds = [r | {"fold": k} for k, part in sc.groupby("fold", sort=True) for r in rows(part, CAL_LAGS)]
    return {
        "mz": pd.DataFrame(rows(sc, CAL_LAGS)).assign(frame=frame_name),
        "folds": pd.DataFrame(folds).assign(frame=frame_name),
        "lags": pd.DataFrame([r for k in (CAL_LAGS, *CAL_SENS_LAGS) for r in rows(sc, k)]).assign(frame=frame_name),
        "deciles": pd.concat([decile_table(sc, m) for m in CAL_MODELS], ignore_index=True).assign(frame=frame_name),
    }


def _h9(mz_tab: pd.DataFrame) -> pd.DataFrame:
    """Luật H9 (log T065 mục 1.6), đọc trên phần chấm, LightGBM, trễ ``CAL_LAGS``."""
    from vnstock_ml.modeling.calibration import BAND

    r = mz_tab[(mz_tab["frame"] == "test") & (mz_tab["model"] == "lgbm")].set_index("method")
    ols, gls = r.loc["ols"], r.loc["gls"]
    lo, hi = BAND
    accepted = bool(lo <= ols["b"] <= hi)
    solid = accepted and bool(lo <= ols["b_ci_lo"] and ols["b_ci_hi"] <= hi and lo <= gls["b"] <= hi)
    return pd.DataFrame(
        [
            {
                "hypothesis": "H9",
                "criterion": f"b của MZ-OLS (LightGBM, phần chấm) ∈ [{lo}; {hi}]",
                **{k: float(ols[k]) for k in ("b", "b_ci_lo", "b_ci_hi", "a", "a_rel", "wald_p", "r2", "ratio")},
                **{f"gls_{k}": float(gls[k]) for k in ("b", "b_ci_lo", "b_ci_hi", "a", "wald_p")},
                "accepted": accepted,
                "solid": solid,
            }
        ]
    )


def _file_sha256(path: Path) -> str:
    import hashlib

    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def run_calibration(
    cfg: MLConfig,
    out_dir: Path,
    base_dir: Path,
    lgbm_dir: Path,
    stress_path: Path | None,
    fig_path: Path | None,
    *,
    log_mlflow: bool = True,
) -> dict:
    """T065: hồi quy Mincer–Zarnowitz trên phương sai (OLS + GLS, sai số Driscoll–Kraay), bảng decile, luật H9.

    Không fit mô hình nào: đọc dự báo đã chấm như T063 (cùng ô), và dự báo cửa sổ stress mà ``train stability``
    ghi (chỉ báo cáo; kiểm biến thể HAR khớp, ghi lại sha256 của file).
    """
    from vnstock_ml.modeling.calibration import plot_reliability

    t0 = time.time()
    meta_path = base_dir / "predictions.meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"thiếu {meta_path}: chạy `python -m vnstock_ml.train baselines`")
    base_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    base = pd.read_parquet(base_dir / "predictions.parquet")
    lg, lmeta = load_lgbm_predictions(lgbm_dir, base_meta)
    f = base.merge(lg[["symbol", "sess", "y", "lgbm"]], on=["symbol", "sess"], suffixes=("", "_lgbm"))
    if len(f) != len(base) or not np.allclose(f["y"], f["y_lgbm"], rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("dự báo LightGBM không phủ đúng các ô của dự báo mốc, hoặc nhãn khác nhau")
    f["in_universe"] = True  # cả hai file chỉ chứa ô thuộc fold và universe
    frames = {role: scored_rows(f[f["fold"].str.startswith(role, na=False)], CAL_MODELS) for role in ("val", "test")}
    info: dict = {"stress": None}
    if stress_path is not None and stress_path.exists():
        win = json.loads((stress_path.parent / "stress_window.json").read_text(encoding="utf-8"))
        if win.get("har_spec") != base_meta["har_spec"]:
            raise ValueError(f"dự báo stress dùng HAR {win.get('har_spec')}, khác {base_meta['har_spec']}")
        st = pd.read_parquet(stress_path).assign(in_universe=True)
        frames["stress"] = scored_rows(st, CAL_MODELS)
        info["stress"] = {"path": str(stress_path), "sha256": _file_sha256(stress_path)}
        info["stress"] |= {k: win[k] for k in ("start_date", "end_date", "har_spec")}
    elif stress_path is not None:
        log.warning("không thấy %s: bỏ cửa sổ stress (chạy `train stability` trước)", stress_path)
    info["fold_dates"] = {
        k: f"{g['trade_date'].min():%d/%m/%y}–{g['trade_date'].max():%d/%m/%y}"
        for sc in frames.values()
        for k, g in sc.groupby("fold", sort=True)
    }
    info["n_cells"] = {k: int(len(sc)) for k, sc in frames.items()}
    parts = {k: _calibration_tables(sc, k) for k, sc in frames.items()}
    tables = {name: pd.concat([p[name] for p in parts.values()], ignore_index=True) for name in parts["test"]}
    tables["hypotheses"] = _h9(tables["mz"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, tab in tables.items():
        tab.to_csv(out_dir / f"calibration_{name}.csv", index=False)
    (out_dir / "calibration_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    result: dict = {"data_version": base_meta["data_version"], "har_spec": base_meta["har_spec"], "lgbm": lmeta}
    result |= {"tables": tables, "info": info}
    log.info("MZ trên %s: %.0fs", info["n_cells"], time.time() - t0)
    if fig_path is not None:
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        panels = {"val": "Validation 11/2025 – 06/2026", "test": "Phần chấm 06 – 12/2026"}
        if "stress" in frames:
            panels["stress"] = "Cửa sổ stress 09/2022 – 03/2023 (backtest)"
        labels = {"lgbm": "LightGBM (cfg12)", "har": "HAR-log", KPI_BASE: KPI_BASE}
        plot_reliability(tables["deciles"], fig_path, panels=panels, labels=labels, per_year=SESSIONS_PER_YEAR)
        result["figure"] = str(fig_path)
    if log_mlflow:
        result["run_ids"] = {role: _log_calibration(cfg, result, role) for role in ("val", "test")}
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_calibration(cfg: MLConfig, result: dict, role: str) -> str:
    """Một run mỗi vai; run của phần chấm mang thêm bảng stress, luật H9 và hình hiệu chuẩn."""
    import mlflow

    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_report

    mlflow.set_tracking_uri(cfg.tracking_uri)
    frames = [role, "stress"] if role == "test" else [role]
    tables = {k: t[t["frame"].isin(frames)] for k, t in result["tables"].items() if k != "hypotheses"}
    mz_tab = tables["mz"][tables["mz"]["frame"] == role].set_index(["model", "method"])
    params = {**cfg.as_params(), **{f"lgbm.{k}": v for k, v in result["lgbm"]["lgbm"].items()}}
    params |= {"kpi_base": KPI_BASE, "har_ref": result["har_spec"], "calibration.models": ",".join(CAL_MODELS)}
    params |= {"calibration.maxlags": str(CAL_LAGS), "calibration.sens_lags": ",".join(map(str, CAL_SENS_LAGS))}
    metrics = {
        f"{m}_{meth}_{k}": float(mz_tab.loc[(m, meth), k])
        for m in ("lgbm", "har", KPI_BASE)
        for meth in ("ols", "gls")
        for k in ("b", "a_rel", "wald_p")
    }
    metrics |= {f"{m}_ratio": float(mz_tab.loc[(m, "ols"), "ratio"]) for m in ("lgbm", "har", KPI_BASE)}
    metrics |= {f"{m}_r2": float(mz_tab.loc[(m, "ols"), "r2"]) for m in ("lgbm", "har", KPI_BASE)}
    tags = {"scope": "universe", "har_ref": result["har_spec"]}
    if role == "test":
        h = result["tables"]["hypotheses"].iloc[0]
        metrics |= {"h9_accepted": float(h["accepted"]), "h9_solid": float(h["solid"])}
        tables["hypotheses"] = result["tables"]["hypotheses"]
        if result["info"]["stress"]:
            s = result["info"]["stress"]
            tags |= {"stress_window": f"{s['start_date']}..{s['end_date']}", "stress_sha256": s["sha256"]}
    run_id = log_report(
        experiment=cfg.experiment,
        model="lgbm",
        role=role,
        lineage=Lineage(result["data_version"], result["lgbm"]["feature_set_version"], git_commit()),
        params=params,
        metrics=metrics,
        n_folds=cfg.training.val_folds if role == "val" else cfg.training.folds,
        run_kind="calibration",
        suffix=f"calibration-{role}",
        tables=tables,
        extra_tags=tags,
    )
    if role == "test" and result.get("figure"):
        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifact(result["figure"], artifact_path="figures")
    return run_id


#: T066 (log T066 mục 1): mô hình (bản ``_cal`` trùng thứ hạng với bản thô), cặp so sánh, ngưỡng H10.
RANK_MODELS = ["naive", "ewma", "har", "har_lvl", "lgbm"]
RANK_SAME = {"naive_cal": "naive", "ewma_cal": "ewma"}
RANK_PAIRS = [("lgbm", "har"), ("lgbm", "ewma"), ("lgbm", "naive"), ("lgbm", "har_lvl"), ("har", "naive")]
RANK_PAIRS += [("ewma", "naive")]
RANK_EX_PAIRS = [("lgbm", "har"), ("lgbm", "naive")]
RANK_TOP = 0.10
RANK_MIN_SPEARMAN = 0.30
RANK_MIN_PRECISION = 0.20
RANK_MIN_GROUP = 10


def _ranking_tables(sc: pd.DataFrame, frame_name: str, cfg: MLConfig) -> dict[str, pd.DataFrame]:
    """Bảng của một khung: theo mô hình (trung bình + khoảng tin cậy), theo cặp, theo fold, theo sàn."""
    from vnstock_ml.modeling.ranking import METRICS, daily_ranks, mean_ci, paired

    kw = {"block": STAB_BLOCK, "reps": INF_REPS, "seed": cfg.seed}
    daily = daily_ranks(sc, [*RANK_MODELS, *RANK_SAME], top=RANK_TOP, min_n=RANK_MIN_GROUP)
    wide = {m: daily.pivot(index="sess", columns="model", values=m) for m in METRICS}
    for dup, base in RANK_SAME.items():  # hằng số hiệu chỉnh chung của phiên không đổi thứ hạng (log T066 mục 1.2)
        if not np.allclose(wide["spearman"][dup], wide["spearman"][base], rtol=0, atol=1e-12):
            raise ValueError(f"{dup} không cùng thứ hạng với {base}")
    rand = daily[daily["model"] == "lgbm"].set_index("sess")["random"]
    models = [
        {"model": m, "metric": met, **mean_ci(wide[met][m], **kw)} | {"random": float(rand.mean())}
        for m in RANK_MODELS
        for met in METRICS
    ]
    pairs = [
        {"a": a, "b": b, "metric": met, **paired(wide[met][a], wide[met][b], horizon=cfg.horizon_days, **kw)}
        for a, b in RANK_PAIRS
        for met in METRICS
    ]
    fold = sc.groupby("sess")["fold"].first()
    folds = daily[daily["model"].isin(RANK_MODELS)].assign(fold=lambda t: t["sess"].map(fold))
    folds = folds.groupby(["fold", "model"], sort=True)[list(METRICS)].mean().reset_index()
    ex = daily_ranks(sc.dropna(subset=["exchange"]), RANK_MODELS, by="exchange", top=RANK_TOP, min_n=RANK_MIN_GROUP)
    ex_rows, ex_pairs = [], []
    for name, part in ex.groupby("exchange", sort=False):
        w = part.pivot(index="sess", columns="model", values="spearman")
        if w.isna().any().any():
            raise ValueError(f"sàn {name}: Spearman NaN ở một số phiên")
        n_cells = float(part[part["model"] == "lgbm"]["n"].mean())
        ex_rows += [{"exchange": name, "model": m, "mean_cells": n_cells, **mean_ci(w[m], **kw)} for m in RANK_MODELS]
        ex_pairs += [
            {"exchange": name, "a": a, "b": b, **paired(w[a], w[b], horizon=cfg.horizon_days, **kw)}
            for a, b in RANK_EX_PAIRS
        ]
    tag = {"frame": frame_name}
    return {
        "models": pd.DataFrame(models).assign(**tag),
        "pairs": pd.DataFrame(pairs).assign(**tag),
        "folds": folds.assign(**tag),
        "exchange": pd.DataFrame(ex_rows).assign(**tag),
        "exchange_pairs": pd.DataFrame(ex_pairs).assign(**tag),
        "daily": daily.assign(**tag),
    }


def _h10(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Luật H10 (log T066 mục 1.6), đọc trên phần chấm, LightGBM."""
    m = tables["models"]
    m = m[(m["frame"] == "test") & (m["model"] == "lgbm")].set_index("metric")
    f = tables["folds"]
    f = f[(f["frame"] == "test") & (f["model"] == "lgbm")]
    p = tables["pairs"]
    p = p[(p["frame"] == "test") & (p["a"] == "lgbm") & (p["b"] == "har")].set_index("metric")
    sp, pr = m.loc["spearman"], m.loc["precision"]
    accepted = bool(sp["mean"] > RANK_MIN_SPEARMAN and pr["mean"] > RANK_MIN_PRECISION)
    ci_ok = bool(sp["ci_lo"] > RANK_MIN_SPEARMAN and pr["ci_lo"] > RANK_MIN_PRECISION)
    folds_ok = bool((f["spearman"] > RANK_MIN_SPEARMAN).all() and (f["precision"] > RANK_MIN_PRECISION).all())
    beats_har = bool(p.loc["spearman", "p_greater"] < 0.05)
    return pd.DataFrame(
        [
            {
                "hypothesis": "H10",
                "criterion": f"Spearman/ngày > {RANK_MIN_SPEARMAN} và precision@top10 % > {RANK_MIN_PRECISION}",
                "spearman": float(sp["mean"]),
                "spearman_ci_lo": float(sp["ci_lo"]),
                "spearman_ci_hi": float(sp["ci_hi"]),
                "precision": float(pr["mean"]),
                "precision_ci_lo": float(pr["ci_lo"]),
                "precision_ci_hi": float(pr["ci_hi"]),
                "random": float(pr["random"]),
                "worst_fold_spearman": float(f["spearman"].min()),
                "worst_fold_precision": float(f["precision"].min()),
                "spearman_diff_vs_har": float(p.loc["spearman", "diff"]),
                "spearman_p_vs_har": float(p.loc["spearman", "p_greater"]),
                "precision_diff_vs_har": float(p.loc["precision", "diff"]),
                "precision_p_vs_har": float(p.loc["precision", "p_greater"]),
                "ci_above": ci_ok,
                "all_folds_above": folds_ok,
                "beats_har": beats_har,
                "accepted": accepted,
                "solid": accepted and ci_ok and folds_ok and beats_har,
            }
        ]
    )


def run_ranking(
    cfg: MLConfig, out_dir: Path, base_dir: Path, lgbm_dir: Path, stress_path: Path | None, *, log_mlflow: bool = True
) -> dict:
    """T066: Spearman và precision@top 10 % theo phiên, khoảng tin cậy, so sánh cặp, xếp hạng trong từng sàn; luật H10.

    Không fit mô hình nào: đọc dự báo đã chấm như T063 và dự báo cửa sổ stress của ``train stability``; sàn tại t lấy
    từ panel (``ex_code``).
    """
    from vnstock_ml.modeling.stability import EX_NAMES

    t0 = time.time()
    p = build_panel(cfg)
    base, base_meta = load_baseline_predictions(base_dir, p.data_version)
    lg, lmeta = load_lgbm_predictions(lgbm_dir, base_meta)
    f = base.merge(lg[["symbol", "sess", "y", "lgbm"]], on=["symbol", "sess"], suffixes=("", "_lgbm"))
    if len(f) != len(base) or not np.allclose(f["y"], f["y_lgbm"], rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("dự báo LightGBM không phủ đúng các ô của dự báo mốc, hoặc nhãn khác nhau")
    ex, data_version = p.frame[["symbol", "sess", "ex_code"]], p.data_version
    del p  # panel 4 triệu dòng: chỉ cần sàn tại t
    f = f.merge(ex, on=["symbol", "sess"], how="left", validate="one_to_one")
    f["in_universe"] = True  # cả hai file chỉ chứa ô thuộc fold và universe
    models = [*RANK_MODELS, *RANK_SAME]
    frames = {role: scored_rows(f[f["fold"].str.startswith(role, na=False)], models) for role in ("val", "test")}
    info: dict = {"stress": None}
    if stress_path is not None and stress_path.exists():
        win = json.loads((stress_path.parent / "stress_window.json").read_text(encoding="utf-8"))
        if win.get("har_spec") != base_meta["har_spec"]:
            raise ValueError(f"dự báo stress dùng HAR {win.get('har_spec')}, khác {base_meta['har_spec']}")
        st = pd.read_parquet(stress_path).merge(ex, on=["symbol", "sess"], how="left", validate="one_to_one")
        frames["stress"] = scored_rows(st.assign(in_universe=True), models)
        info["stress"] = {"path": str(stress_path), "sha256": _file_sha256(stress_path)}
        info["stress"] |= {k: win[k] for k in ("start_date", "end_date", "har_spec")}
    elif stress_path is not None:
        log.warning("không thấy %s: bỏ cửa sổ stress (chạy `train stability` trước)", stress_path)
    for sc in frames.values():
        sc["exchange"] = sc["ex_code"].map(EX_NAMES)  # ô không rõ sàn để NaN: không vào bảng theo sàn
    info["unknown_exchange_cells"] = {k: int(sc["exchange"].isna().sum()) for k, sc in frames.items()}
    info["n_cells"] = {k: int(len(sc)) for k, sc in frames.items()}
    log.info("panel + dự báo đã chấm: %.0fs", time.time() - t0)
    parts = {k: _ranking_tables(sc, k, cfg) for k, sc in frames.items()}
    tables = {name: pd.concat([q[name] for q in parts.values()], ignore_index=True) for name in parts["test"]}
    tables["hypotheses"] = _h10(tables)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables["daily"].to_parquet(out_dir / "ranking_daily.parquet", index=False)
    for name, tab in tables.items():
        if name != "daily":
            tab.to_csv(out_dir / f"ranking_{name}.csv", index=False)
    (out_dir / "ranking_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    result: dict = {"data_version": data_version, "har_spec": base_meta["har_spec"], "lgbm": lmeta}
    result |= {"tables": tables, "info": info}
    if log_mlflow:
        result["run_ids"] = {role: _log_ranking(cfg, result, role) for role in ("val", "test")}
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_ranking(cfg: MLConfig, result: dict, role: str) -> str:
    """Một run mỗi vai; run của phần chấm mang thêm bảng stress và luật H10."""
    import mlflow

    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_report

    mlflow.set_tracking_uri(cfg.tracking_uri)
    frames = [role, "stress"] if role == "test" else [role]
    names = ("models", "pairs", "folds", "exchange", "exchange_pairs")
    tables = {k: result["tables"][k][result["tables"][k]["frame"].isin(frames)] for k in names}
    m = tables["models"][tables["models"]["frame"] == role].set_index(["model", "metric"])
    pr = tables["pairs"][tables["pairs"]["frame"] == role].set_index(["a", "b", "metric"])
    params = {**cfg.as_params(), **{f"lgbm.{k}": v for k, v in result["lgbm"]["lgbm"].items()}}
    params |= {"har_ref": result["har_spec"], "ranking.models": ",".join(RANK_MODELS), "ranking.top": str(RANK_TOP)}
    params |= {
        "ranking.block": str(STAB_BLOCK),
        "ranking.reps": str(INF_REPS),
        "ranking.min_group": str(RANK_MIN_GROUP),
    }
    metrics = {
        f"{mo}_{met}": float(m.loc[(mo, met), "mean"]) for mo in RANK_MODELS for met in ("spearman", "precision")
    }
    metrics |= {f"lgbm_{met}_ci_lo": float(m.loc[("lgbm", met), "ci_lo"]) for met in ("spearman", "precision")}
    metrics |= {
        f"{a}_vs_{b}_{met}_p": float(pr.loc[(a, b, met), "p_greater"])
        for a, b in (("lgbm", "har"), ("lgbm", "naive"))
        for met in ("spearman", "precision")
    }
    tags = {"scope": "universe", "har_ref": result["har_spec"]}
    if role == "test":
        h = result["tables"]["hypotheses"].iloc[0]
        metrics |= {"h10_accepted": float(h["accepted"]), "h10_solid": float(h["solid"])}
        tables["hypotheses"] = result["tables"]["hypotheses"]
        if result["info"]["stress"]:
            s = result["info"]["stress"]
            tags |= {"stress_window": f"{s['start_date']}..{s['end_date']}", "stress_sha256": s["sha256"]}
    return log_report(
        experiment=cfg.experiment,
        model="lgbm",
        role=role,
        lineage=Lineage(result["data_version"], result["lgbm"]["feature_set_version"], git_commit()),
        params=params,
        metrics=metrics,
        n_folds=cfg.training.val_folds if role == "val" else cfg.training.folds,
        run_kind="ranking",
        suffix=f"ranking-{role}",
        tables=tables,
        extra_tags=tags,
    )


IMP_REPEATS = 10
IMP_TOP = 5
IMP_LEAD = 3
IMP_FIG = Path("docs/log/2026-12-17-ml-importance-t067/f6-importance.png")
#: Nhóm thêm ngoài 5 nhóm của T062: 8 feature biến động quá khứ, tương quan mạnh với nhau (log T067 mục 1.4).
IMP_EXTRA_GROUPS = {"bien_dong_qua_khu": ("cc5", "cc20", "cc60", "ewma", "pk5", "pk20", "range1", "vol_ratio")}
#: Phép bỏ rồi fit lại của T062 để đối chiếu: tên mục ở T067 → bộ feature trong ``ablation_test.csv``.
IMP_REFIT = {g: f"v1-{g}" for g in ("har", "bien_dong", "thanh_khoan", "chieu_gia", "tran_san")}
IMP_REFIT |= {"pk5": "v1-pk5", "ex_code": "v1-ex_code"}


def run_importance(
    cfg: MLConfig,
    out_dir: Path,
    base_dir: Path,
    lgbm_dir: Path,
    ablation_dir: Path,
    fig_path: Path | None,
    *,
    log_mlflow: bool = True,
) -> dict:
    """T067: permutation importance theo từng fold chấm, độ ổn định thứ hạng, hình F6 (log T067 mục 1).

    Fit lại LightGBM cho 6 fold chấm với cấu hình đã chốt; dừng nếu dự báo không trùng tuyệt đối với
    ``predictions_lgbm.parquet``. Ô đo = ô chấm của T063 (mọi mô hình đều có dự báo).
    """
    from vnstock_ml.features.v1 import FEATURES_V1
    from vnstock_ml.modeling import importance as imp
    from vnstock_ml.modeling.ablation import GROUPS_V1
    from vnstock_ml.modeling.lgbm import lgbm_forecast, lgbm_params

    t0 = time.time()
    p = build_panel(cfg)
    base, base_meta = load_baseline_predictions(base_dir, p.data_version)
    lg, lmeta = load_lgbm_predictions(lgbm_dir, base_meta)
    want = {k: str(v) for k, v in lgbm_params(cfg.lgbm, cfg.seed).items()}
    if tuple(lmeta["features"]) != FEATURES_V1 or lmeta["lgbm"] != want:
        raise ValueError("cấu hình hoặc bộ feature khác lần chạy `train lgbm`: không giải thích được mô hình đó")
    test = [fo for fo in p.folds if fo.role == "test"]
    fl = cfg.label_floor
    keep = tuple(fo.name for fo in test)
    res = lgbm_forecast(p.frame, test, FEATURES_V1, cfg.lgbm, cfg.seed, cfg.horizon_days, fl, keep_boosters=keep)
    log.info("panel + fit lại 6 fold chấm: %.0fs", time.time() - t0)
    f = p.frame[["symbol", "sess", "fold", "in_universe", "y", *FEATURES_V1]].assign(refit=res.pred)
    data_version = p.data_version
    del p  # panel 4 triệu dòng: chỉ cần feature của ô chấm
    # Tên mô hình nền trùng tên feature (``ewma``): đổi tên cột dự báo trước khi ghép.
    pm = {m: f"pred_{m}" for m in INF_MODELS}
    f = f.merge(base[["symbol", "sess", *INF_BASES]].rename(columns=pm), on=["symbol", "sess"], validate="one_to_one")
    f = f.merge(lg[["symbol", "sess", "lgbm"]].rename(columns=pm), on=["symbol", "sess"], validate="one_to_one")
    sc = scored_rows(f[f["fold"].str.startswith("test", na=False)], list(pm.values()))
    max_diff = float(np.abs(sc["refit"] - sc["pred_lgbm"]).max())
    if max_diff != 0.0:
        raise ValueError(f"dự báo fit lại khác predictions_lgbm.parquet (chênh lớn nhất {max_diff:.3g}): dừng")
    items = {
        "feature": {c: (c,) for c in FEATURES_V1},
        "group": {**GROUPS_V1, **IMP_EXTRA_GROUPS},
    }
    best = {fi.fold: fi.best_iter for fi in res.folds}
    rows, gains, bases = [], [], []
    for k, fo in enumerate(test):
        part = sc[sc["fold"] == fo.name]
        x, y = part[list(FEATURES_V1)], part["y"].to_numpy("float64")
        bst, it = res.boosters[fo.name], best[fo.name]

        def predict(z: pd.DataFrame, bst=bst, it=it) -> np.ndarray:
            return np.sqrt(np.clip(bst.predict(z, num_iteration=it), fl**2, None))

        d0 = float(np.abs(predict(x) - part["pred_lgbm"].to_numpy("float64")).max())
        if d0 != 0.0:
            raise ValueError(f"{fo.name}: hàm dự báo dùng để xáo khác predictions_lgbm.parquet ({d0:.3g}): dừng")
        for j, (kind, its) in enumerate(items.items()):
            q0, tab = imp.permutation_importance(predict, x, y, its, repeats=IMP_REPEATS, seed=[cfg.seed, k, j])
            rows.append(tab.assign(fold=fo.name, kind=kind))
        bases.append({"fold": fo.name, "n_cells": len(part), "qlike": q0, "best_iter": it})
        g = pd.Series(bst.feature_importance(importance_type="gain"), index=bst.feature_name())
        gains.append((g / g.sum()).rename(fo.name))
        log.info("%s: %d ô, %.0fs", fo.name, len(part), time.time() - t0)
    reps = pd.concat(rows, ignore_index=True)
    base_tab = pd.DataFrame(bases)
    by = reps.groupby(["kind", "name", "fold"], sort=False)["delta"].agg(["mean", "std"]).reset_index()
    n, q = base_tab.set_index("fold")["n_cells"], base_tab.set_index("fold")["qlike"]
    qp = reps.groupby(["kind", "name", "fold"])["qlike"].mean().unstack("fold")[n.index]
    pooled = qp.mul(n, axis=1).sum(axis=1) / float((q * n).sum()) - 1.0  # QLIKE gộp mọi ô chấm, như T062
    abl = ablation_dir / "ablation_test.csv"
    refit = pd.Series(dtype="float64")
    if abl.exists():
        a = pd.read_csv(abl).set_index("feature_set")["qlike"]
        refit = pd.Series({k: a[v] / a["v1"] - 1.0 for k, v in IMP_REFIT.items() if v in a.index})
    tables: dict[str, pd.DataFrame] = {"base": base_tab, "by_fold": by}
    summaries = []
    for kind in items:
        wide = by[by["kind"] == kind].pivot(index="fold", columns="name", values="mean").loc[n.index]
        s, tab = imp.rank_stability(wide, IMP_TOP, IMP_LEAD)
        tab["pooled"] = tab["feature"].map(pooled.loc[kind])
        tab["refit_drop"] = tab["feature"].map(refit)
        if kind == "feature":
            gain = pd.concat(gains, axis=1)
            tab["gain_share"] = tab["feature"].map(gain.mean(axis=1))
            tables["gain"] = gain.rename_axis("feature").reset_index()
        tables[kind] = tab.rename(columns={"feature": "name"})
        summaries.append({"kind": kind, **s})
    tables["stability"] = pd.DataFrame(summaries)
    out_dir.mkdir(parents=True, exist_ok=True)
    reps.to_parquet(out_dir / "importance_repeats.parquet", index=False)
    for name, tab in tables.items():
        tab.to_csv(out_dir / f"importance_{name}.csv", index=False)
    info = {"max_abs_diff_vs_predictions_lgbm": max_diff, "n_cells": int(len(sc)), "repeats": IMP_REPEATS}
    info |= {"groups": {k: list(v) for k, v in items["group"].items()}}
    info |= {"refit_source": str(abl) if abl.exists() else None, "folds": res.fold_table().to_dict("records")}
    (out_dir / "importance_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    result: dict = {"data_version": data_version, "har_spec": base_meta["har_spec"], "lgbm": lmeta}
    result |= {"tables": tables, "info": info, "figure": None}
    if fig_path is not None:
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        panels = {k: by[by["kind"] == k].assign(delta=lambda d: d["mean"] * 100) for k in items}
        titles = {"feature": "(a) Xáo từng feature", "group": "(b) Xáo cả nhóm, cùng một hoán vị dòng"}
        imp.plot_importance(panels, fig_path, titles=titles, xlabel="QLIKE tăng khi xáo (%), phần chấm, LightGBM")
        result["figure"] = str(fig_path)
    if log_mlflow:
        result["run_id"] = _log_importance(cfg, result)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_importance(cfg: MLConfig, result: dict) -> str:
    """Một run vai ``test``: importance trung bình, Kendall W, cờ "ổn định"; bảng và hình F6 là artifact."""
    import mlflow

    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_report

    mlflow.set_tracking_uri(cfg.tracking_uri)
    t = result["tables"]
    st = t["stability"].set_index("kind")
    params = {**cfg.as_params(), **{f"lgbm.{k}": v for k, v in result["lgbm"]["lgbm"].items()}}
    params |= {"importance.repeats": str(IMP_REPEATS), "importance.top": str(IMP_TOP), "importance.lead": str(IMP_LEAD)}
    params |= {"importance.groups": json.dumps(result["info"]["groups"])}
    metrics = {f"imp_{r['name']}": float(r["mean"]) for _, r in t["feature"].iterrows()}
    metrics |= {f"imp_group_{r['name']}": float(r["mean"]) for _, r in t["group"].iterrows()}
    for kind in ("feature", "group"):
        metrics |= {f"{kind}_kendall_{k}": float(st.loc[kind, f"kendall_{k}"]) for k in ("w", "p")}
    metrics["feature_stable"] = float(st.loc["feature", "stable"])
    tags = {"scope": "universe", "har_ref": result["har_spec"], "leaders": str(st.loc["feature", "leaders"])}
    run_id = log_report(
        experiment=cfg.experiment,
        model="lgbm",
        role="test",
        lineage=Lineage(result["data_version"], result["lgbm"]["feature_set_version"], git_commit()),
        params=params,
        metrics=metrics,
        n_folds=cfg.training.folds,
        run_kind="importance",
        suffix="importance-test",
        tables=dict(t),
        extra_tags=tags,
    )
    if result.get("figure"):
        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifact(result["figure"], artifact_path="figures")
    return run_id


GOV_MODELS = ("lgbm", "har")


def run_governance(
    cfg: MLConfig,
    out_dir: Path,
    sample_path: Path | None,
    *,
    use_mlflow: bool = True,
    model: str = "lgbm",
) -> dict:
    """Gom bằng chứng, sinh model card, chạy cổng G1–G8. Không promote.

    - ``model = "lgbm"`` (T071): bằng chứng T060–T067 (log T071 mục 1).
    - ``model = "har"`` (T072): HAR-log ở chế độ champion đầu tiên, bằng chứng T052, T063, T065, T066 (log T072 mục
      1.4). Registry đã có ``@champion`` thì báo lỗi.

    ``use_mlflow``: đọc run và registry trong MLflow, ghi một run ``run_kind=governance``. Tắt thì cổng trượt G2, G3
    (và G6, G8 với LightGBM) vì không kiểm được lineage và registry.
    """
    from dataclasses import asdict, replace
    from datetime import date

    from vnstock_ml.governance import evaluate
    from vnstock_ml.governance.evidence import EvidenceDirs, collect, registry_state
    from vnstock_ml.governance.evidence_har import collect_har, har_snapshot
    from vnstock_ml.governance.model_card import CardContext, fixed_sections, render, with_gate

    if model not in GOV_MODELS:
        raise ValueError(f"model phải thuộc {GOV_MODELS}: {model!r}")

    t0 = time.time()
    checked = load_checked_bars(cfg)
    cal = pd.Series(checked.calendar.sessions)
    t = cfg.training
    folds = walk_forward(
        len(checked.calendar), cfg.horizon_days, t.folds, t.fold_days, t.years * SESSIONS_PER_YEAR, t.val_folds
    )
    client = reg = None
    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri(cfg.tracking_uri)
        client = mlflow.MlflowClient()
        reg = registry_state(client, cfg.registered_model)
    common = {"snapshot_version": checked.snapshot.data_version, "client": client, "registry": reg}
    if model == "har":
        snap = (lambda rid: har_snapshot(client, rid)) if client is not None else None
        ev = collect_har(cfg, EvidenceDirs(), cal, folds, snapshot=snap, **common)
        title = f"HAR-log dự báo biến động {cfg.horizon_days} phiên (`{ev.gate.model}`), champion đầu tiên"
    else:
        ev = collect(cfg, EvidenceDirs(), cal, folds, **common)
        title = (
            f"LightGBM dự báo biến động {cfg.horizon_days} phiên (`{ev.gate.model}`, `{ev.gate.feature_set_version}`)"
        )
    g = ev.gate
    fixed = fixed_sections(cfg, model=g.model, har_model=g.har_model, first_champion=g.first_champion)
    sections = {**fixed, **ev.sections}
    body = render(CardContext(g.model, title, f"{date.today():%d/%m/%Y}", ev.lineage, sections))
    gate = evaluate(replace(g, card_text=body), cfg.governance)
    card = with_gate(body, gate, ev.sources)
    out_dir.mkdir(parents=True, exist_ok=True)
    card_path, gate_path = out_dir / f"model_card_{g.model}.md", out_dir / f"gate_{g.model}.json"
    card_path.write_text(card, encoding="utf-8")
    payload = {**gate.to_dict(), "registry": asdict(g.registry), **ev.info}
    gate_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if sample_path is not None:
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_text(card, encoding="utf-8")
    result = {"gate": gate, "card": str(card_path), "gate_path": str(gate_path), "sample": sample_path}
    if use_mlflow:
        result["run_id"] = _log_governance(cfg, g, gate, card_path, gate_path)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_governance(cfg: MLConfig, g, gate, card_path: Path, gate_path: Path) -> str:
    """Một run vai ``test``, ``run_kind=governance``: kết quả cổng là metric/tag, card và JSON là artifact."""
    import mlflow

    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_report

    gv = cfg.governance
    params = {**cfg.as_params(), "governance.first_champion": str(gate.first_champion)}
    params |= {"governance.min_skill_kpi": str(gv.min_skill_kpi), "governance.alpha": str(gv.alpha)}
    checks = pd.DataFrame([c.__dict__ for c in gate.checks])
    tags = {
        "gate_decision": gate.decision,
        "gate_failed": ",".join(gate.failed()) or "none",
        "candidate_run_id": g.run_id or "none",
        "har_ref": g.har_model,
    }
    run_id = log_report(
        experiment=cfg.experiment,
        model=g.model,
        role="test",
        lineage=Lineage(g.data_version, g.feature_set_version, git_commit()),
        params=params,
        metrics={"gate_allowed": float(gate.allowed), "gate_n_failed": float(len(gate.failed()))},
        n_folds=cfg.training.folds,
        run_kind="governance",
        suffix="governance-test",
        tables={"gate": checks},
        extra_tags=tags,
    )
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(str(card_path), artifact_path="governance")
        mlflow.log_artifact(str(gate_path), artifact_path="governance")
    return run_id


def run_registry(
    cfg: MLConfig,
    action: str,
    *,
    run_id: str | None = None,
    version: str | None = None,
    gate_run: str | None = None,
    approval: str = "",
    reason: str = "",
    out: Path | None = None,
) -> dict:
    """T072: một bước của Model Registry (log T072 mục 1.2) rồi in trạng thái registry.

    ``action``: ``show`` | ``register`` (``run_id``) | ``promote`` (``version``, ``gate_run``, ``approval``) |
    ``rollback`` (``reason``) | ``retire-stale`` (``reason``; T080). Điều kiện không đạt →
    :class:`~vnstock_ml.tracking.registry.RegistryError`, registry không đổi.
    """
    import mlflow

    from vnstock_ml.tracking import registry as rg

    mlflow.set_tracking_uri(cfg.tracking_uri)
    client = mlflow.MlflowClient()
    name = cfg.registered_model
    result: object = None
    if action == "register":
        result = rg.register(client, name, str(run_id))
    elif action == "promote":
        gate = rg.load_gate(client, str(gate_run))
        result = rg.promote(client, name, str(version), gate, approval, strict=cfg.strict_promote)
    elif action == "rollback":
        result = rg.rollback(client, name, reason)
    elif action == "retire-stale":
        result = {"retired": rg.retire_stale(client, name, feature_set_version(), reason), "fsv": feature_set_version()}
    elif action != "show":
        raise ValueError(f"action không hợp lệ: {action!r}")
    reg = rg.view(client, name)
    text = rg.format_view(reg)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"# Registry `{name}` ({cfg.tracking_uri})\n\n{text}\n", encoding="utf-8")
    return {"result": result, "view": reg, "table": text}


def run_challenger(cfg: MLConfig, work_dir: Path) -> dict:
    """T083: train tuần (DAG ``vnstock_ml_training``; ADR-0013 mục 11): mốc → LightGBM → ``@challenger``.

    - Mốc không có GARCH, sanity và không ghi MLflow: chỉ cần file dự báo để chấm LightGBM. Bảng ``summary`` của run
      LightGBM đã có số của các mốc.
    - Đăng ký qua :func:`~vnstock_ml.tracking.registry.hold_reason`; chưa được thay challenger thì run vẫn nằm trong
      MLflow, đăng ký tay được bằng ``train registry register --run``. Không bao giờ đụng ``@champion``.
    """
    import gc

    import mlflow
    import pyarrow as pa

    from vnstock_ml.tracking import registry as rg

    mlflow.set_tracking_uri(cfg.tracking_uri)
    client = mlflow.MlflowClient()
    rg.view(client, cfg.registered_model)  # server hoặc tài khoản lỗi thì dừng ngay, không train rồi mới biết
    run_baselines(cfg, work_dir / "baselines", log_mlflow=False)
    gc.collect()
    pa.default_memory_pool().release_unused()  # trả RAM của panel thứ nhất trước khi dựng panel cho LightGBM
    run_id = run_lgbm(cfg, work_dir / "lgbm", work_dir / "baselines")["run_ids"]["test"]
    before = rg.view(client, cfg.registered_model)
    reason = rg.hold_reason(before, client.get_run(run_id).data.tags, cfg.challenger_hold_days)
    result = None if reason else rg.register(client, cfg.registered_model, run_id)
    client.set_tag(run_id, "challenger_decision", reason or f"đăng ký version {result.version}")
    after = rg.view(client, cfg.registered_model)
    return {"run_id": run_id, "held": reason, "result": result, "view": after, "table": rg.format_view(after)}


# --- T068: Spark ML GBT so với LightGBM ------------------------------------------------------------------------------

SPARK_DIR = Path("data/processed/ml_spark")
#: Mô hình chấm trong bảng T068: KPI, HAR-log tham chiếu, LightGBM của T060 và Spark GBT.
SPARK_MODELS = ["naive", KPI_BASE, "har", "lgbm", "spark_gbt"]
#: Số ô chấm của T060–T067 (log T068 mục 1.2): Spark GBT phải có dự báo cho đúng các ô này.
SCORED_CELLS = {"val": 37_431, "test": 31_950}


def run_spark_prepare(cfg: MLConfig, out_dir: Path) -> dict:
    """T068: panel + ``job.json`` cho job Spark GBT và runner LightGBM trong container (log T068 mục 1.2).

    Panel = dòng thuộc universe, có nhãn, phiên nằm trong cửa sổ train hoặc chấm của 12 fold, giữ nguyên thứ tự của
    :func:`build_panel` (LightGBM trong container fit trên đúng các dòng, đúng thứ tự như T060).
    """
    from dataclasses import asdict

    from vnstock_ml.features.v1 import CATEGORICAL, FEATURES_V1

    t0 = time.time()
    p = build_panel(cfg)
    f = p.frame
    lo, hi = min(fo.train_start for fo in p.folds), max(fo.test_end for fo in p.folds)
    keep = f["in_universe"].to_numpy(bool) & f["y"].notna().to_numpy() & f["sess"].between(lo, hi).to_numpy()
    panel = f.loc[keep, ["symbol", "sess", "in_universe", "y", *FEATURES_V1]].reset_index(drop=True)
    # Spark (OneHotEncoder) không nhận NaN ở biến phân loại; LightGBM coi NaN là nhánh "thiếu" riêng. Job Spark thay
    # NaN bằng mã riêng = mã lớn nhất + 1 (log T068 mục 1.7: ACG có sàn lịch sử "HNX|UPCoM").
    cat_missing, cat_nan = {}, {}
    for c in CATEGORICAL:
        v = panel[c].dropna()
        if not (v >= 0).all() or not (v == v.round()).all():
            raise ValueError(f"{c}: mã phân loại phải là số nguyên ≥ 0 (OneHotEncoder)")
        cat_missing[c], cat_nan[c] = float(v.max() + 1), int(panel[c].isna().sum())
    if not (panel["y"] > 0).all():
        raise ValueError("nhãn y phải > 0 (ln y²)")
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_path = out_dir / "panel.parquet"
    panel.to_parquet(panel_path, index=False)
    nan = panel[list(FEATURES_V1)].isna().mean().rename("nan_share").rename_axis("feature").reset_index()
    nan.to_csv(out_dir / "panel_nan.csv", index=False)
    last_test = [fo.name for fo in p.folds if fo.role == "test"][-1]
    job = {
        "panel": panel_path.name,
        "panel_sha256": _file_sha256(panel_path),
        "data_version": p.data_version,
        "feature_set_version": feature_set_version(),
        "n_rows": len(panel),
        "label_floor_share": float((panel["y"] <= cfg.label_floor).mean()),
        "folds": [asdict(fo) for fo in p.folds],
        "features": list(FEATURES_V1),
        "categorical": list(CATEGORICAL),
        "categorical_missing": cat_missing,
        "categorical_nan_rows": cat_nan,
        "horizon": cfg.horizon_days,
        "label_floor": cfg.label_floor,
        "seed": cfg.seed,
        "keep_model": last_test,
        "lgbm": asdict(cfg.lgbm),
        "spark_gbt": asdict(cfg.spark_gbt),
    }
    (out_dir / "job.json").write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("panel %d dòng, phiên %d–%d: %.0fs", len(panel), lo, hi, time.time() - t0)
    return {"job": job, "nan": nan}


def _spark_outputs(spark_dir: Path, job: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """(dự báo, bảng fold, các lần chạy) của job Spark; thiếu fold nào thì dừng và nêu tên."""
    out = spark_dir / "spark_gbt"
    names = [f"{d['role']}{d['k']}" for d in job["folds"]]
    missing = [n for n in names if not (out / f"pred_{n}.parquet").exists() or not (out / f"fold_{n}.json").exists()]
    if missing:
        raise FileNotFoundError(
            f"job Spark chưa chạy xong các fold {missing} (python -m vnstock_ml.modeling.spark_gbt)"
        )
    pred = pd.concat([pd.read_parquet(out / f"pred_{n}.parquet") for n in names], ignore_index=True)
    infos = [json.loads((out / f"fold_{n}.json").read_text(encoding="utf-8")) for n in names]
    runs = json.loads((out / "run.json").read_text(encoding="utf-8"))
    wrong = [r["started"] for r in runs if r["panel_sha256"] != job["panel_sha256"]]
    if wrong:
        raise ValueError(f"lần chạy Spark {wrong} đọc panel khác job hiện tại: xoá spark_gbt/ rồi chạy lại")
    return pred, pd.DataFrame(infos), runs


def _resources(
    job: dict, gbt_folds: pd.DataFrame, runs: list[dict], lgbm_folds: pd.DataFrame, lrun: dict
) -> pd.DataFrame:
    """Bảng thời gian, số cây, RAM của hai mô hình (log T068 mục 1.4)."""
    mib = 2**20
    used = [r for r in runs if r["folds_done"]]
    rss = [r["memory"]["rss_peak_sum_bytes"] for r in used if r["memory"]["rss_peak_sum_bytes"]]
    cg = [r["memory"]["cgroup_peak_bytes"] for r in used if r["memory"]["cgroup_peak_bytes"]]
    lm = lrun["memory"]
    rows = [
        ("giây fit 12 fold", lgbm_folds["seconds"].sum(), gbt_folds["seconds"].sum()),
        ("giây cả job (gồm khởi động, đọc panel)", lrun["seconds_total"], sum(r["seconds_total"] for r in used)),
        ("số lần chạy job", 1, len(used)),
        ("số cây tốt nhất: nhỏ nhất", lgbm_folds["best_iter"].min(), gbt_folds["best_iter"].min()),
        ("số cây tốt nhất: trung vị", lgbm_folds["best_iter"].median(), gbt_folds["best_iter"].median()),
        ("số cây tốt nhất: lớn nhất", lgbm_folds["best_iter"].max(), gbt_folds["best_iter"].max()),
        (
            "fold chạm trần số cây",
            int((lgbm_folds["best_iter"] >= job["lgbm"]["max_rounds"]).sum()),
            int(gbt_folds["hit_cap"].sum()),
        ),
        (
            "giây mỗi cây (fit có early stopping + fit lại)",
            lgbm_folds["seconds"].sum() / (lgbm_folds["best_iter"].sum() * 2 + 100 * len(lgbm_folds)),
            gbt_folds["seconds"].sum() / (gbt_folds["best_iter"].sum() * 2 + len(gbt_folds)),
        ),
        (
            "RSS đỉnh, MiB (cộng các tiến trình)",
            (lm["rss_peak_sum_bytes"] or np.nan) / mib,
            max(rss) / mib if rss else np.nan,
        ),
        (
            "memory.peak cgroup, MiB (gồm page cache)",
            (lm["cgroup_peak_bytes"] or np.nan) / mib,
            max(cg) / mib if cg else np.nan,
        ),
    ]
    return pd.DataFrame(rows, columns=["đo", "lgbm", "spark_gbt"])


def run_spark_compare(
    cfg: MLConfig,
    spark_dir: Path,
    base_dir: Path,
    lgbm_dir: Path,
    *,
    log_mlflow: bool = True,
    cells: dict[str, int] | None = None,
) -> dict:
    """T068: chấm Spark GBT trên cùng ô với T060, kiểm LightGBM trong container tái lập T060, bảng so sánh → MLflow.

    ``cells``: số ô chấm phải có của từng vai (mặc định :data:`SCORED_CELLS` của T060–T067; test truyền số riêng).
    """
    cells = SCORED_CELLS if cells is None else cells
    job = json.loads((spark_dir / "job.json").read_text(encoding="utf-8"))
    if job["panel_sha256"] != _file_sha256(spark_dir / job["panel"]):
        raise ValueError("panel.parquet khác sha256 ghi trong job.json")
    base, meta = load_baseline_predictions(base_dir, job["data_version"])
    t060, _ = load_lgbm_predictions(lgbm_dir, meta)
    gpred, gbt_folds, runs = _spark_outputs(spark_dir, job)
    bench = spark_dir / "lgbm_bench"
    lrun = json.loads((bench / "run.json").read_text(encoding="utf-8"))
    if lrun["panel_sha256"] != job["panel_sha256"]:
        raise ValueError("LightGBM trong container đọc panel khác job hiện tại: chạy lại bench")
    lpred = pd.read_parquet(bench / "predictions.parquet").rename(columns={"lgbm": "lgbm_bench"})
    lgbm_folds = pd.read_csv(bench / "folds.csv")
    panel = pd.read_parquet(spark_dir / job["panel"], columns=["symbol", "sess", "y"])
    f = base[["symbol", "sess", "fold", "y", "naive", KPI_BASE, "har"]]
    f = f.merge(t060[["symbol", "sess", "lgbm"]], on=["symbol", "sess"], how="left")
    f = f.merge(lpred, on=["symbol", "sess"], how="left")
    f = f.merge(
        gpred[["symbol", "sess", "sigma"]].rename(columns={"sigma": "spark_gbt"}), on=["symbol", "sess"], how="left"
    )
    f = f.merge(panel.rename(columns={"y": "y_panel"}), on=["symbol", "sess"], how="left")
    f["in_universe"] = f["y_panel"].notna()
    both = f["in_universe"]
    if not np.allclose(f.loc[both, "y"], f.loc[both, "y_panel"], rtol=0, atol=1e-12):
        raise ValueError("nhãn trong panel của job khác nhãn của dự báo mốc")
    # E6: LightGBM trong container tái lập T060 (log T068 mục 1.5)
    rep = f.dropna(subset=["lgbm", "lgbm_bench"])
    rel = float((rep["lgbm_bench"] / rep["lgbm"] - 1).abs().max())
    reproduce = {"rows": len(rep), "max_rel_diff": rel}
    if rel > 1e-6:
        raise ValueError(
            f"LightGBM trong container lệch T060 tới {rel:.2e} (> 1e−6): panel xuất ra khác panel của T060"
        )
    result: dict = {"job": job, "har_spec": meta["har_spec"], "reproduce": reproduce, "tables": {}}
    for role in ("val", "test"):
        part = f[f["fold"].str.startswith(role, na=False)]
        ref = scored_rows(part, ["naive", KPI_BASE, "har", "lgbm"])
        sc = scored_rows(part, SPARK_MODELS)
        if len(sc) != len(ref) or len(sc) != cells[role]:
            raise ValueError(f"{role}: Spark GBT chấm {len(sc)} ô, tập ô chuẩn {len(ref)} (kỳ vọng {cells[role]})")
        tab = summarize(sc, SPARK_MODELS, horizon=cfg.horizon_days, refs=("har", "lgbm"))
        bench_q = float(qlike(sc["y"], sc["lgbm_bench"]).mean())  # cùng ô với T060
        result["tables"][role] = (tab, by_fold(sc, SPARK_MODELS))
        reproduce[f"qlike_{role}_t060"] = float(tab.set_index("model").loc["lgbm", "qlike"])
        reproduce[f"qlike_{role}_bench"] = bench_q
    result["folds"] = gbt_folds
    result["resources"] = _resources(job, gbt_folds, runs, lgbm_folds, lrun)
    imp = pd.DataFrame({r["fold"]: r["importance"] for r in gbt_folds.to_dict("records")})
    result["importance"] = imp.rename_axis("feature").reset_index()
    result["runs"] = runs
    result["lgbm_run"] = lrun
    out = spark_dir / "compare"
    out.mkdir(parents=True, exist_ok=True)
    for role, (tab, ft) in result["tables"].items():
        tab.to_csv(out / f"spark_gbt_{role}.csv", index=False)
        ft.to_csv(out / f"spark_gbt_{role}_by_fold.csv", index=False)
    gbt_folds.drop(columns=["importance"]).to_csv(out / "spark_gbt_folds.csv", index=False)
    result["resources"].to_csv(out / "spark_vs_lgbm_resources.csv", index=False)
    result["importance"].to_csv(out / "spark_gbt_importance.csv", index=False)
    (out / "reproduce.json").write_text(json.dumps(reproduce, indent=2), encoding="utf-8")
    if log_mlflow:
        result["run_ids"] = _log_spark(cfg, job, result, spark_dir)
    return result


def _log_spark(cfg: MLConfig, job: dict, result: dict, spark_dir: Path) -> dict:
    """Run cha + 6 run con cho mỗi vai, ``model = spark_gbt``, ``run_kind = candidate``; run ``test`` mang model Spark
    của fold chấm cuối (thư mục PipelineModel, nạp bằng pyspark trong image ``vnstock/spark``) và ``job.json``."""
    import mlflow

    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_walk_forward

    mlflow.set_tracking_uri(cfg.tracking_uri)
    lin = Lineage(job["data_version"], job["feature_set_version"], git_commit())
    params = {**cfg.as_params(), "features": ",".join(job["features"]), "kpi_base": KPI_BASE}
    params |= {"har_ref": result["har_spec"], "panel_sha256": job["panel_sha256"], "label": "ln(y^2)"}
    params |= {"bias_correction": "smearing c = mean(y^2/exp(m)) trên đoạn early stopping"}
    folds = result["folds"].drop(columns=["importance"]).set_index("fold")
    shared = {"spark_vs_lgbm_resources": result["resources"], "spark_gbt_folds": folds.reset_index()}
    shared["spark_gbt_importance"] = result["importance"]
    env = result["runs"][-1]["env"]
    tags = {"scope": "universe", "har_ref": result["har_spec"], "runtime": f"spark {env['spark']}, java {env['java']}"}
    run_ids = {}
    for role, (tab, ft) in result["tables"].items():
        t = tab.set_index("model")
        x = ft[(ft.model == "spark_gbt") & (ft.fold != "all")].copy()
        x["k"] = x["fold"].str.removeprefix(role).astype(int)
        x = x.join(folds[["best_iter", "smear", "es_qlike", "seconds"]], on="fold").sort_values("k")
        run_ids[role] = log_walk_forward(
            experiment=cfg.experiment,
            model="spark_gbt",
            role=role,
            lineage=lin,
            params=params,
            fold_metrics=x.drop(columns=["fold", "model"]),
            summary=t.loc["spark_gbt"].drop(labels=["fold"], errors="ignore").to_dict(),
            run_kind="candidate",
            tables={"summary": tab, **shared},
            extra_tags=tags,
        )
    client = mlflow.MlflowClient()
    client.log_artifact(run_ids["test"], str(spark_dir / "job.json"))
    model_dir = spark_dir / "spark_gbt" / f"model_{job['keep_model']}"
    if model_dir.exists():
        client.log_artifacts(run_ids["test"], str(model_dir), artifact_path=f"spark_model_{job['keep_model']}")
    return run_ids


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m vnstock_ml.train")
    sub = ap.add_subparsers(dest="stage", required=True)
    b = sub.add_parser("baselines", help="walk-forward + mốc naive/EWMA/HAR (+ GARCH) → MLflow")
    b.add_argument("--out", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục bảng kết quả")
    b.add_argument("--no-mlflow", action="store_true")
    b.add_argument("--garch-top", type=int, default=0, help="số mã cho GARCH/GJR (0 = bỏ qua; kế hoạch: 50)")
    b.add_argument("--sanity", action="store_true", help="chạy sanity T055 (C09, xáo theo ngày, bỏ gap) trên fold val")
    g = sub.add_parser("lgbm", help="T060: LightGBM walk-forward, chấm cùng ô với các mốc của `baselines` → MLflow")
    g.add_argument("--base", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục kết quả baselines")
    g.add_argument("--out", type=Path, default=Path("data/processed/ml_lgbm"), help="thư mục bảng kết quả")
    g.add_argument("--no-mlflow", action="store_true")
    g.add_argument("--sanity", action="store_true", help="C09 + bỏ gap với LightGBM trên fold val (H16)")
    tu = sub.add_parser("lgbm-tune", help="T061: tìm tham số cây trên 6 fold validation → selected.json + MLflow")
    tu.add_argument("--base", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục kết quả baselines")
    tu.add_argument("--out", type=Path, default=Path("data/processed/ml_lgbm_tune"), help="thư mục bảng kết quả")
    tu.add_argument("--no-mlflow", action="store_true")
    ab = sub.add_parser("lgbm-ablation", help="T062: LightGBM trên 21 bộ feature; val → decision.json, test → báo cáo")
    ab.add_argument("--role", choices=["val", "test"], default="val", help="val: áp luật; test: chấm sau khi đã chốt")
    ab.add_argument("--base", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục kết quả baselines")
    ab.add_argument("--out", type=Path, default=Path("data/processed/ml_ablation"), help="thư mục bảng kết quả")
    ab.add_argument("--no-mlflow", action="store_true")
    inf_p = sub.add_parser("inference", help="T063: DM gộp + từng mã, bootstrap skill, MCS 90 % trên dự báo đã chấm")
    inf_p.add_argument(
        "--base", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục kết quả baselines"
    )
    inf_p.add_argument("--lgbm", type=Path, default=Path("data/processed/ml_lgbm"), help="thư mục kết quả lgbm")
    inf_p.add_argument("--out", type=Path, default=Path("data/processed/ml_inference"), help="thư mục bảng kết quả")
    inf_p.add_argument("--no-mlflow", action="store_true")
    st = sub.add_parser(
        "stability", help="T064: skill theo fold, sàn, thanh khoản, chế độ biến động + cửa sổ stress (H8)"
    )
    st.add_argument("--base", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục kết quả baselines")
    st.add_argument("--lgbm", type=Path, default=Path("data/processed/ml_lgbm"), help="thư mục kết quả lgbm")
    st.add_argument("--out", type=Path, default=Path("data/processed/ml_stability"), help="thư mục bảng kết quả")
    st.add_argument("--fig", type=Path, default=STAB_FIG, help="đường dẫn hình F5")
    st.add_argument("--no-mlflow", action="store_true")
    ca = sub.add_parser("calibration", help="T065: Mincer–Zarnowitz trên phương sai (OLS + GLS, Driscoll–Kraay), H9")
    ca.add_argument("--base", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục kết quả baselines")
    ca.add_argument("--lgbm", type=Path, default=Path("data/processed/ml_lgbm"), help="thư mục kết quả lgbm")
    ca.add_argument("--stress", type=Path, default=CAL_STRESS, help="dự báo cửa sổ stress của `train stability`")
    ca.add_argument("--out", type=Path, default=Path("data/processed/ml_calibration"), help="thư mục bảng kết quả")
    ca.add_argument("--fig", type=Path, default=CAL_FIG, help="đường dẫn hình hiệu chuẩn")
    ca.add_argument("--no-mlflow", action="store_true")
    rk = sub.add_parser("ranking", help="T066: Spearman và precision@top 10 % theo phiên, so sánh cặp, theo sàn (H10)")
    rk.add_argument("--base", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục kết quả baselines")
    rk.add_argument("--lgbm", type=Path, default=Path("data/processed/ml_lgbm"), help="thư mục kết quả lgbm")
    rk.add_argument("--stress", type=Path, default=CAL_STRESS, help="dự báo cửa sổ stress của `train stability`")
    rk.add_argument("--out", type=Path, default=Path("data/processed/ml_ranking"), help="thư mục bảng kết quả")
    rk.add_argument("--no-mlflow", action="store_true")
    im = sub.add_parser("importance", help="T067: permutation importance theo fold chấm, Kendall W, hình F6")
    im.add_argument("--base", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục kết quả baselines")
    im.add_argument("--lgbm", type=Path, default=Path("data/processed/ml_lgbm"), help="thư mục kết quả lgbm")
    im.add_argument("--ablation", type=Path, default=Path("data/processed/ml_ablation"), help="bảng T062")
    im.add_argument("--out", type=Path, default=Path("data/processed/ml_importance"), help="thư mục bảng kết quả")
    im.add_argument("--fig", type=Path, default=IMP_FIG, help="đường dẫn hình F6")
    im.add_argument("--no-mlflow", action="store_true")
    gv = sub.add_parser("governance", help="T071/T072: cổng duyệt G1–G8 + model card (không promote)")
    gv.add_argument(
        "--model", choices=GOV_MODELS, default="lgbm", help="lgbm (T071) | har: HAR-log, champion đầu tiên (T072)"
    )
    gv.add_argument("--out", type=Path, default=Path("data/processed/ml_governance"), help="thư mục card + kết quả")
    gv.add_argument("--sample", type=Path, default=None, help="ghi thêm bản mẫu của card (vd. vào docs/log)")
    gv.add_argument("--no-mlflow", action="store_true", help="không đọc/ghi MLflow: G2, G3 (và G6, G8) sẽ trượt")
    sp = sub.add_parser("spark-prepare", help="T068: panel + job.json cho Spark GBT và LightGBM chạy trong container")
    sp.add_argument("--out", type=Path, default=SPARK_DIR, help="thư mục panel, job.json và đầu ra của hai job")
    sc = sub.add_parser("spark-compare", help="T068: chấm Spark GBT, so với LightGBM (QLIKE, thời gian, RAM) → MLflow")
    sc.add_argument("--spark", type=Path, default=SPARK_DIR, help="thư mục của spark-prepare")
    sc.add_argument("--base", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục kết quả baselines")
    sc.add_argument("--lgbm", type=Path, default=Path("data/processed/ml_lgbm"), help="thư mục kết quả lgbm")
    sc.add_argument("--no-mlflow", action="store_true")
    ch = sub.add_parser("challenger", help="T083: train tuần: mốc → LightGBM → @challenger (không promote)")
    ch.add_argument("--work", type=Path, default=Path("data/processed/ml_training"), help="thư mục bảng trung gian")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=None, help="ghi bảng trạng thái registry (markdown)")
    rg = sub.add_parser("registry", help="T072: Model Registry @challenger/@champion/@previous")
    ra = rg.add_subparsers(dest="action", required=True)
    ra.add_parser("show", parents=[common], help="in version, alias, status, bản ghi duyệt")
    r1 = ra.add_parser("register", parents=[common], help="đăng ký model của một run cha làm @challenger")
    r1.add_argument("--run", required=True, help="run id (run cha, fold = all, có model đã log)")
    r2 = ra.add_parser("promote", parents=[common], help="đưa version lên @champion; cần run cổng cho qua + approval")
    r2.add_argument("--version", required=True)
    r2.add_argument("--gate-run", required=True, help="run id của `train governance` cho version này")
    r2.add_argument("--approval", required=True, help="URL PR duyệt promote (dev: ghi chú, xem ml.registry)")
    r3 = ra.add_parser("rollback", parents=[common], help="@champion về @previous, không train lại")
    r3.add_argument("--reason", required=True)
    r4 = ra.add_parser("retire-stale", parents=[common], help="T080: cho nghỉ version mang feature_set_version cũ")
    r4.add_argument("--reason", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    if a.stage == "challenger":
        res = run_challenger(cfg, a.work)
        done = f"giữ challenger cũ: {res['held']}" if res["held"] else f"đăng ký version {res['result'].version}"
        print(f"run {res['run_id']} → {done}")
        print(res["table"])
        return
    if a.stage == "registry":
        from vnstock_ml.tracking.registry import RegistryError

        try:
            res = run_registry(
                cfg,
                a.action,
                run_id=getattr(a, "run", None),
                version=getattr(a, "version", None),
                gate_run=getattr(a, "gate_run", None),
                approval=getattr(a, "approval", ""),
                reason=getattr(a, "reason", ""),
                out=a.out,
            )
        except RegistryError as e:
            raise SystemExit(f"registry {a.action}: {e}") from e
        if res["result"] is not None:
            print(res["result"])
        print(res["table"])
        return
    if a.stage == "spark-prepare":
        res = run_spark_prepare(cfg, a.out)
        j = res["job"]
        print(f"panel {j['n_rows']} dòng → {a.out / j['panel']} ({j['panel_sha256'][:19]}…); job: {a.out / 'job.json'}")
        print("NaN theo feature:\n" + res["nan"][res["nan"].nan_share > 0].round(5).to_string(index=False))
        return
    if a.stage == "spark-compare":
        res = run_spark_compare(cfg, a.spark, a.base, a.lgbm, log_mlflow=not a.no_mlflow)
        cols = ["model", "qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "skill_qlike_vs_lgbm", "dm_p_vs_lgbm"]
        cols += ["skill_qlike_vs_har", "dm_p_vs_har", "worst_fold_skill_vs_base"]
        for role, (tab, _) in res["tables"].items():
            print(f"\n== spark_gbt · {role} ==\n" + tab[cols].round(4).to_string(index=False))
        print("\n== tài nguyên ==\n" + res["resources"].round(3).to_string(index=False))
        print("\n== LightGBM trong container so với T060 ==\n" + json.dumps(res["reproduce"], indent=2))
        return
    if a.stage == "governance":
        res = run_governance(cfg, a.out, a.sample, use_mlflow=not a.no_mlflow, model=a.model)
        gate = res["gate"]
        for c in gate.checks:
            print(f"{c.code} {c.status:>13}  {c.value:>16}  {c.threshold:>12}  {c.detail}")
        print(f"quyết định: {gate.decision}; card: {res['card']}; run: {res.get('run_id', '-')}")
        return
    if a.stage == "importance":
        res = run_importance(cfg, a.out, a.base, a.lgbm, a.ablation, a.fig, log_mlflow=not a.no_mlflow)
        t = res["tables"]
        for name in ("base", "feature", "group", "stability"):
            print(f"\n== {name} ==\n" + t[name].round(5).to_string(index=False))
        print(json.dumps({k: v for k, v in res["info"].items() if k != "folds"}, indent=1, ensure_ascii=False))
        return
    if a.stage == "ranking":
        res = run_ranking(cfg, a.out, a.base, a.lgbm, a.stress, log_mlflow=not a.no_mlflow)
        t = res["tables"]
        for name in ("models", "pairs", "exchange", "exchange_pairs"):
            print(f"\n== {name} ==\n" + t[name].round(4).to_string(index=False))
        print("\n== theo fold ==\n" + t["folds"].round(4).to_string(index=False))
        print("\n== H10 ==\n" + t["hypotheses"].T.to_string())
        print(json.dumps(res["info"], indent=1, ensure_ascii=False))
        return
    if a.stage == "calibration":
        res = run_calibration(cfg, a.out, a.base, a.lgbm, a.stress, a.fig, log_mlflow=not a.no_mlflow)
        t = res["tables"]
        cols = ["frame", "model", "method", "n_cells", "a", "a_rel", "b", "b_ci_lo", "b_ci_hi", "wald_p", "r2", "ratio"]
        print("\n== MZ ==\n" + t["mz"][cols].round(4).to_string(index=False))
        cols = ["frame", "fold", "model", "method", "b", "b_ci_lo", "b_ci_hi", "wald_p", "ratio"]
        f = t["folds"][t["folds"]["model"].isin(["lgbm", "har", KPI_BASE])]
        print("\n== theo fold ==\n" + f[cols].round(4).to_string(index=False))
        cols = ["frame", "model", "method", "maxlags", "b", "se_b", "b_ci_lo", "b_ci_hi", "wald_p"]
        g = t["lags"][t["lags"]["model"].isin(["lgbm", "har"])]
        print("\n== độ nhạy trễ ==\n" + g[cols].round(4).to_string(index=False))
        d = t["deciles"][t["deciles"]["model"].isin(["lgbm", "har", KPI_BASE])]
        print("\n== decile ==\n" + d.round(4).to_string(index=False))
        print("\n== H9 ==\n" + t["hypotheses"].T.to_string())
        print(json.dumps(res["info"], indent=1, ensure_ascii=False))
        return
    if a.stage == "stability":
        res = run_stability(cfg, a.out, a.base, a.lgbm, a.fig, log_mlflow=not a.no_mlflow)
        cols = ["ref", "by", "group", "n_cells", "skill", "ci_lo", "ci_hi", "skill_mae"]
        for k in ("val", "test", "stress"):
            print(f"\n== {k} ==")
            print(res["tables"][k][cols].round(4).to_string(index=False))
        print(json.dumps({k: v for k, v in res["stress"].items() if k != "lgbm_folds"}, indent=1, ensure_ascii=False))
        print(res["detail"].round(4).to_string(index=False))
        print(res["hypotheses"].T.to_string())
        return
    if a.stage == "inference":
        res = run_inference(cfg, a.out, a.base, a.lgbm, log_mlflow=not a.no_mlflow)
        for role in ("val", "test"):
            r = res[role]
            print(f"\n== {role}: {r['n_cells']} ô, {r['n_sessions']} phiên, khối {r['block']} ==")
            print(r["dm"].round(4).to_string(index=False))
            print(r["ci"].round(4).to_string(index=False))
            print(r["stocks_summary"].round(4).to_string(index=False))
            print(r["mcs"].round(4).to_string(index=False))
            print(r["hypotheses"].T.to_string())
        return
    if a.stage == "lgbm-ablation":
        res = run_lgbm_ablation(cfg, a.out, a.base, role=a.role, log_mlflow=not a.no_mlflow)
        cols = ["feature_set", "rank", "n_features", "qlike", "skill_qlike_vs_v1", "dm_p_vs_v1", "skill_qlike_vs_har"]
        cols += ["worst_fold_skill_vs_har", "trees_median", "seconds"] + (
            ["p_holm", "accepted"] if a.role == "val" else []
        )
        print(
            f"\n== ablation · {a.role} ==\n" + res["trials"].sort_values("rank")[cols].round(4).to_string(index=False)
        )
        print("\n== thêm dần ==\n" + res["steps"].round(4).to_string(index=False))
        print("\n== giả thuyết ==\n" + res["hypotheses"].drop(columns=["criterion"]).round(4).to_string(index=False))
        d = res["decision"]
        print(f"\n== quyết định (val) ==\nnhận: {d['accepted']} · bộ gộp: {d['combined']} · chọn: {d['chosen']}")
        return
    if a.stage == "lgbm-tune":
        res = run_lgbm_tune(cfg, a.out, a.base, log_mlflow=not a.no_mlflow)
        cols = ["config", "rank", *[c for c in res["trials"].columns if c.startswith("param.")], "qlike"]
        cols += ["skill_qlike_vs_incumbent", "dm_p_vs_incumbent", "skill_qlike_vs_har", "worst_fold_skill_vs_har"]
        cols += ["trees_min", "trees_max", "seconds"]
        t = res["trials"].sort_values("rank")[cols]
        print("\n== tinh chỉnh · val ==\n" + t.round(4).to_string(index=False))
        print("\n== chọn ==\n" + json.dumps(res["selected"], ensure_ascii=False, indent=2))
        return
    if a.stage == "lgbm":
        res = run_lgbm(cfg, a.out, a.base, log_mlflow=not a.no_mlflow, sanity=a.sanity)
        cols = ["model", "qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "skill_qlike_vs_har", "dm_p_vs_har"]
        cols += ["worst_fold_skill_vs_base", "worst_fold_skill_vs_har"]
        for role, (tab, _) in res["tables"].items():
            print(f"\n== lgbm · {role} (HAR = {res['har_spec']}) ==\n" + tab[cols].round(4).to_string(index=False))
        print("\n== fold ==\n" + res["lgbm"].fold_table().round(4).to_string(index=False))
        if "sanity" in res:
            print("\n== sanity (val) ==\n" + res["sanity"].round(4).to_string(index=False))
        return
    res = run_baselines(cfg, a.out, log_mlflow=not a.no_mlflow, garch_top=a.garch_top, sanity=a.sanity)
    cols = ["model", "qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "dm_p_vs_base", "worst_fold_skill_vs_base"]
    for (scope, role), (tab, _) in res["tables"].items():
        print(f"\n== {scope} · {role} (HAR = {res['har_spec']}) ==\n" + tab[cols].round(4).to_string(index=False))
    if "sanity" in res:
        print("\n== sanity (val) ==\n" + res["sanity"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
