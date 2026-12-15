"""Training pipeline — giai đoạn mốc (M3: T050–T054). Chạy: ``python -m vnstock_ml.train baselines``.

Luồng (ADR-0013 mục 4): DQ gate → lưới phiên + universe → nhãn + feature v1 → walk-forward (6 fold validation + 6
fold chấm, gap 5) → mốc naive / EWMA (thô và hiệu chỉnh) → HAR fit lại mỗi phiên, **chọn biến thể trên fold
validation** → (tuỳ chọn) GARCH/GJR trên top 50 mã → chấm cùng một tập ô → ghi MLflow + bảng kết quả.

Mọi mô hình được chấm trên **cùng một tập ô** (mã thuộc universe tại t, có nhãn, mọi dự báo đều có), để so sánh
công bằng. M4 thêm giai đoạn ``candidates`` (LightGBM, Spark GBT) vào cùng file.
"""

from __future__ import annotations

import argparse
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
from vnstock_ml.modeling.metrics import by_fold, daily_loss, diebold_mariano, skill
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


def build_panel(cfg: MLConfig) -> Panel:
    checked = load_checked_bars(cfg)
    grid = build_grid(checked.bars, checked.calendar)
    u = cfg.universe
    grid = add_universe(grid, u.min_value_vnd, u.min_traded_ratio, u.min_history)
    lab = make_labels(grid, cfg.horizon_days, cfg.label_floor)
    f = build_features(grid, cfg.label_floor)
    f["y"] = lab["y"].to_numpy()
    f["r_use"] = grid["r_use"].to_numpy()
    t = cfg.training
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


def summarize(s: pd.DataFrame, models: list[str], base: str = KPI_BASE, horizon: int = 5) -> pd.DataFrame:
    """Bảng gộp theo mô hình: thước đo, skill so với ``base`` và naive thô, DM so với ``base``, fold tệ nhất."""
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
    lin = Lineage(p.data_version, feature_set_version(), git_commit())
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m vnstock_ml.train")
    sub = ap.add_subparsers(dest="stage", required=True)
    b = sub.add_parser("baselines", help="walk-forward + mốc naive/EWMA/HAR (+ GARCH) → MLflow")
    b.add_argument("--out", type=Path, default=Path("data/processed/ml_baselines"), help="thư mục bảng kết quả")
    b.add_argument("--no-mlflow", action="store_true")
    b.add_argument("--garch-top", type=int, default=0, help="số mã cho GARCH/GJR (0 = bỏ qua; kế hoạch: 50)")
    b.add_argument("--sanity", action="store_true", help="chạy sanity T055 (C09, xáo theo ngày, bỏ gap) trên fold val")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    res = run_baselines(cfg, a.out, log_mlflow=not a.no_mlflow, garch_top=a.garch_top, sanity=a.sanity)
    cols = ["model", "qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "dm_p_vs_base", "worst_fold_skill_vs_base"]
    for (scope, role), (tab, _) in res["tables"].items():
        print(f"\n== {scope} · {role} (HAR = {res['har_spec']}) ==\n" + tab[cols].round(4).to_string(index=False))
    if "sanity" in res:
        print("\n== sanity (val) ==\n" + res["sanity"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
