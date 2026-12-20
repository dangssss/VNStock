"""Bằng chứng và model card của HAR-log, champion đầu tiên (task T072; ADR-0013 mục 5, phần bổ sung 15/12).

HAR-log qua cùng cổng G1–G8 với LightGBM, ở chế độ champion đầu tiên: G5, G6, G8 không áp dụng. Khác LightGBM ở nguồn
số (log T072 mục 1.4):

- **Ứng viên:** run baseline vai ``test`` của T052, tìm theo lineage, QLIKE trùng bảng T052 tới 1e−12.
- **Báo cáo bắt buộc** (:data:`REPORTS_HAR`):
  - baseline val và test (T052);
  - inference val và test (T063);
  - calibration (T065);
  - ranking (T066).

  T064 và T067 chỉ đo LightGBM nên không đòi. Thay vào đó:
  - độ bền theo fold lấy từ bảng theo fold của T052;
  - giải thích lấy từ hệ số của model đã log (hồi quy tuyến tính).
- **G4 và G7** đọc thẳng bảng T052 (``skill_qlike_vs_naive_cal``, ``worst_fold_skill_vs_base``). Tên fold tệ nhất
  tìm lại từ bảng theo fold, và skill tính lại phải trùng bảng tới 1e−12.

Không tính lại số đo nào ngoài tỉ số skill theo fold (1 − QLIKE / QLIKE mốc) để in bảng độ bền; tỉ số đó được kiểm
chéo với cột ``worst_fold_skill_vs_base`` của bảng T052.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.governance.evidence import (
    KPI_BASE,
    REPORTS,
    Evidence,
    EvidenceDirs,
    Report,
    _ci,
    _date,
    _row,
    data_source_limitation,
    find_run,
    gather_reports,
    label_section,
    preprocessing_section,
    report_sources,
    required_files,
    sampling_section,
    source_row,
)
from vnstock_ml.governance.model_card import num, pct, pval, table
from vnstock_ml.governance.policy import GateInput, RegistryState
from vnstock_ml.modeling.baselines import HAR_REGRESSORS
from vnstock_ml.modeling.split import Fold

#: Nhãn của HAR-log trong bảng T052, T063, T065, T066 (tên biến thể nằm ở ``predictions.meta.json``).
HAR = "har"

REPORTS_HAR: dict[str, Report] = {
    "baseline_val": Report(
        "baselines",
        {
            "baselines_universe_val.csv": "summary",
            "baselines_universe_val_by_fold.csv": None,
            "har_grid_val.csv": "har_grid_val",
        },
        "baseline",
        "val",
        "T052",
    ),
    "baseline_test": Report(
        "baselines",
        {"baselines_universe_test.csv": "summary", "baselines_universe_test_by_fold.csv": None},
        "baseline",
        "test",
        "T052",
    ),
    "inference_val": replace(REPORTS["inference_val"], run_model="lgbm"),
    "inference_test": replace(REPORTS["inference_test"], run_model="lgbm"),
    "calibration": Report(
        "calibration",
        {"calibration_mz.csv": "mz", "calibration_folds.csv": "folds"},
        "calibration",
        "test",
        "T065",
        "lgbm",
    ),
    "ranking": replace(REPORTS["ranking"], run_model="lgbm"),
}


def har_snapshot(client, run_id: str) -> dict | None:
    """Hệ số của lần fit cuối, đọc từ model pyfunc đã log trong run (``HarModel``); không có model → ``None``."""
    import mlflow

    exp_id = client.get_run(run_id).info.experiment_id
    models = list(client.search_logged_models([exp_id], filter_string=f"source_run_id = '{run_id}'"))
    if len(models) != 1:
        return None
    m = mlflow.pyfunc.load_model(f"models:/{models[0].model_id}").unwrap_python_model()
    return {
        "beta": [float(b) for b in m.beta],
        "c": float(m.c),
        "fit_session": f"{pd.Timestamp(m.fit_session):%d/%m/%Y}",
        "model_id": models[0].model_id,
    }


def fold_skills(by_fold: pd.DataFrame, ref: str = KPI_BASE) -> pd.DataFrame:
    """Bảng theo fold của T052 → QLIKE của HAR-log, của mốc và skill ``1 − q / q_mốc`` cho từng fold (bỏ ``all``)."""
    q = by_fold[by_fold["fold"] != "all"].pivot(index="fold", columns="model", values="qlike")
    out = pd.DataFrame({"qlike": q[HAR], "qlike_ref": q[ref]})
    out["skill"] = 1 - out["qlike"] / out["qlike_ref"]
    return out


def worst_fold(by_fold_test: pd.DataFrame, table_value: float) -> str:
    """Tên fold chấm tệ nhất. Skill tính lại từ bảng theo fold phải trùng ``worst_fold_skill_vs_base`` của bảng tổng
    tới 1e−12; khác là hai bảng T052 không cùng một lần chạy (rủi ro K10), báo lỗi."""
    fs = fold_skills(by_fold_test)
    if abs(float(fs["skill"].min()) - table_value) > 1e-12:
        raise ValueError(
            f"bảng T052 không nhất quán: skill fold tệ nhất tính lại {fs['skill'].min()!r} khác"
            f" worst_fold_skill_vs_base {table_value!r}"
        )
    return str(fs["skill"].idxmin())


def collect_har(
    cfg: MLConfig,
    dirs: EvidenceDirs,
    calendar: pd.Series,
    folds: Sequence[Fold],
    *,
    snapshot_version: str,
    client=None,
    registry: RegistryState | None = None,
    snapshot: Callable[[str], Mapping | None] | None = None,
) -> Evidence:
    """Gom số + nội dung card cho HAR-log ở chế độ champion đầu tiên.

    ``client``: ``MlflowClient``; ``None`` = không đọc MLflow (G2, G3 trượt). ``snapshot``: hàm run id → hệ số của lần
    fit cuối (:func:`har_snapshot`); ``None`` hoặc trả ``None`` thì mục Thuật toán và Giải thích ghi là không đọc được.
    """
    meta_path = dirs.baselines / "predictions.meta.json"
    need = [meta_path] + [p for ps in required_files(dirs, REPORTS_HAR).values() for p in ps]
    if miss := [str(p) for p in need if not p.exists()]:
        raise FileNotFoundError("thiếu bảng của các stage trước, chạy lại stage tương ứng: " + ", ".join(miss))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dv, fsv, spec_name = meta["data_version"], meta["feature_set_version"], meta["har_spec"]
    perf = {r: pd.read_csv(dirs.baselines / f"baselines_universe_{r}.csv") for r in ("val", "test")}
    by_fold = {r: pd.read_csv(dirs.baselines / f"baselines_universe_{r}_by_fold.csv") for r in ("val", "test")}
    test = _row(perf["test"], model=HAR, fold="all")

    exp_id = None
    if client is not None:
        exp = client.get_experiment_by_name(cfg.experiment)
        exp_id = exp.experiment_id if exp else None
    look = {"model": spec_name, "data_version": dv, "feature_set_version": fsv}
    cand = None
    if exp_id is not None:
        cand = find_run(client, exp_id, run_kind="baseline", role="test", qlike=float(test["qlike"]), **look)
    with tempfile.TemporaryDirectory() as tmp:
        reports, runs, mismatch = gather_reports(client, exp_id, dirs, REPORTS_HAR, look, Path(tmp))
    snap = snapshot(cand["run_id"]) if (snapshot is not None and cand is not None) else None

    # --- số của cổng: đọc thẳng bảng T052, kiểm chéo fold tệ nhất ---
    worst = worst_fold(by_fold["test"], float(test["worst_fold_skill_vs_base"]))
    gate = GateInput(
        model=spec_name,
        card_text=None,
        owner=cfg.governance.owner,
        data_version=dv,
        feature_set_version=fsv,
        reports=reports,
        run_id=cand and cand["run_id"],
        git_commit=cand and cand["git_commit"],
        kpi_skill=float(test[f"skill_qlike_vs_{KPI_BASE}"]),
        dm_p_vs_har=None,
        worst_fold=worst,
        worst_fold_skill=float(test["worst_fold_skill_vs_base"]),
        registry=registry or RegistryState(None, None, "không đọc được"),
        har_model=spec_name,
        first_champion=True,
        snapshot_data_version=snapshot_version,
        required_reports={name: r.task for name, r in REPORTS_HAR.items()},
    )

    s: dict[str, str] = {}
    h, t = cfg.horizon_days, cfg.training
    window = int(m.group(1)) if (m := re.search(r"_w(\d+)$", spec_name)) else None
    wtxt = f"{window} phiên" if window else "mở rộng từ đầu dữ liệu"
    rows = []
    for fo in folds:
        lo = max(0, fo.test_start - h - window) if window else 0
        hi = fo.test_start - h - 1
        rows.append(
            [
                fo.name,
                f"{_date(calendar, fo.test_start)} – {_date(calendar, fo.test_end)}",
                f"{_date(calendar, lo)} – {_date(calendar, hi)}",
            ]
        )
    snap_line = (
        f"Model ghi trong run ứng viên là ảnh chụp hệ số của lần fit tại phiên {snap['fit_session']} (phiên chấm"
        " cuối). Job hằng ngày (M5) fit lại trên cửa sổ mới rồi chấm, như cách chấm walk-forward."
        if snap
        else "Không đọc được model đã log trong run (chạy không MLflow): thiếu ảnh chụp hệ số."
    )
    s["Giai đoạn dữ liệu train"] = "\n".join(
        [
            f"HAR-log fit lại **mỗi phiên** t trên cửa sổ cuộn {wtxt} kết thúc tại t − {h} − 1 (bỏ {h} phiên cuối vì"
            " nhãn của chúng chưa biết lúc t), chỉ trên ô thuộc universe và có nhãn (ADR-0013 mục 5). Walk-forward"
            f" {t.val_folds} fold validation + {t.folds} fold chấm, mỗi fold {t.fold_days} phiên. Lịch có dữ liệu từ"
            f" {_date(calendar, 0)} tới {_date(calendar, len(calendar) - 1)}.",
            "",
            table(["Fold", "Phiên chấm", "Cửa sổ fit của phiên chấm đầu tiên"], rows, "lll"),
            "",
            snap_line,
        ]
    )
    s["Định nghĩa nhãn"] = label_section(cfg)
    s["Lấy mẫu"] = sampling_section(cfg, test["n_obs"], test["n_sessions"])
    s["Tiền xử lý"] = preprocessing_section(
        cfg,
        snapshot_version,
        f"Đầu vào HAR chặn dưới ở {num(cfg.label_floor, 3)} rồi lấy log. Không chuẩn hoá: hệ số tự co giãn theo đơn"
        " vị.",
    )
    regs = ", ".join(f"`{c}`" for c in HAR_REGRESSORS)
    s["Feature"] = (
        f"HAR-log dùng 3 trong các feature của bộ `{fsv}`: {regs}, tức biến động close-to-close 5, 20, 60 phiên"
        " (tầng tuần, tháng, quý của Corsi 2009), lấy log. Không dùng tầng 1 phiên: |r| ngày bằng 0 ở phiên không khớp"
        " nên log không xác định (T052)."
    )

    grid = pd.read_csv(dirs.baselines / "har_grid_val.csv")
    grid = grid[grid["model"].str.startswith("harlog_")].sort_values("qlike")
    top = [
        [f"`{r['model']}`" + (" ← chọn" if r["model"] == spec_name else ""), num(r["qlike"], 4)]
        for _, r in grid.head(5).iterrows()
    ]
    params = [
        ["Biến thể", f"`{spec_name}`"],
        ["Gộp mọi mã", "có" if "_pool_" in spec_name else "không (từng mã)"],
        ["Ước lượng", "WLS khả thi (FGLS, Wooldridge mục 8.4)" if "_wls_" in spec_name else "OLS"],
        ["Cửa sổ", wtxt],
        ["Fit lại", "mỗi phiên"],
    ]
    algo = [
        "Hồi quy log-HAR (Corsi 2009): ln y = b0 + b1 · ln cc5 + b2 · ln cc20 + b3 · ln cc60 + e. Đổi về phương sai:"
        " σ̂² = c · exp(2 · x'b), với c = mean(exp(2e)) trên cửa sổ fit (smearing, Duan 1983).",
        "",
        table(["Tham số", "Giá trị"], params, "ll"),
        "",
        f"Chọn biến thể (T052): lưới {len(grid)} biến thể {{gộp, từng mã}} × {{OLS, WLS}} × cửa sổ"
        f" {', '.join(map(str, t.har_windows))} phiên, trên {t.val_folds} fold validation, luật QLIKE nhỏ nhất ghi"
        " trước (ADR-0013 mục 5). Năm biến thể tốt nhất:",
        "",
        table(["Biến thể", "QLIKE validation"], top, "lr"),
    ]
    if snap:
        b = snap["beta"]
        algo += [
            "",
            f"Hệ số của lần fit cuối (phiên {snap['fit_session']}):",
            "",
            table(
                ["b0", "b1 (cc5)", "b2 (cc20)", "b3 (cc60)", "c"],
                [[num(b[0], 4), num(b[1], 4), num(b[2], 4), num(b[3], 4), num(snap["c"], 4)]],
                "rrrrr",
            ),
        ]
    s["Thuật toán và tham số"] = "\n".join(algo)

    inf = {r: pd.read_csv(dirs.inference / f"inference_{r}_dm.csv") for r in ("val", "test")}
    ci = {r: pd.read_csv(dirs.inference / f"inference_{r}_ci.csv") for r in ("val", "test")}

    def perf_rows(role: str) -> dict[str, str]:
        p = _row(perf[role], model=HAR, fold="all")
        st = _row(pd.read_csv(dirs.inference / f"inference_{role}_stocks_summary.csv"), model=HAR, ref=KPI_BASE)
        mcs = pd.read_csv(dirs.inference / f"inference_{role}_mcs.csv")
        inm = mcs[(mcs["set"] == "baselines") & mcs["in_mcs"]]["model"].tolist()
        q_ref = _row(perf[role], model=KPI_BASE, fold="all")["qlike"]
        q_lvl_role = _row(perf[role], model="har_lvl", fold="all")["qlike"]
        return {
            "Ô / phiên": f"{num(p['n_obs'], 0)} / {num(p['n_sessions'], 0)}",
            "QLIKE": num(p["qlike"], 4),
            f"QLIKE `{KPI_BASE}` / HAR mức (chỉ để so)": f"{num(q_ref, 4)} / {num(q_lvl_role, 4)}",
            f"Skill so với `{KPI_BASE}` [KTC 95 %]": _ci(_row(ci[role], model=HAR, ref=KPI_BASE)),
            f"DM một phía so với `{KPI_BASE}`, p": pval(_row(inf[role], model=HAR, ref=KPI_BASE)["p_less"]),
            "Skill so với naive thô": pct(p["skill_qlike_vs_naive"]),
            "Skill so với `ewma_cal` [KTC 95 %]": _ci(_row(ci[role], model=HAR, ref="ewma_cal")),
            f"MAE (σ ngày); skill MAE so với `{KPI_BASE}`": f"{num(p['mae'], 5)}; {pct(p[f'skill_mae_vs_{KPI_BASE}'])}",
            "Spearman theo ngày / precision@top 10 %": (
                f"{num(p['spearman_daily'], 3)} / {num(p['precision_top10'], 3)}"
            ),
            f"Mã thắng / thua `{KPI_BASE}` có ý nghĩa": f"{pct(st['share_win_sig'], 1, sign=False)} /"
            f" {pct(st['share_loss_sig'], 1, sign=False)} trên {num(st['n_stocks'], 0)} mã",
            "Model Confidence Set 90 % trong nhóm mốc": ", ".join(f"`{m}`" for m in inm) or "–",
        }

    pv, pt = perf_rows("val"), perf_rows("test")
    s["Hiệu năng"] = "\n".join(
        [
            "Cổng đọc trên phần chấm; biến thể HAR được chọn trên validation (log T071 mục 1.2). Khoảng tin cậy:"
            " stationary bootstrap khối 5 phiên, 10.000 lần (T063). HAR mức không thuộc lưới chọn của ADR-0013 mục"
            " 5, in để so.",
            "",
            table(["Thước đo", "Validation", "Chấm"], [[k, pv[k], pt[k]] for k in pt], "lrr"),
        ]
    )

    mz = pd.read_csv(dirs.calibration / "calibration_mz.csv")
    mz_rows = []
    for frame, label in (("val", "Validation"), ("test", "Chấm"), ("stress", "Cửa sổ stress")):
        o = _row(mz, model=HAR, method="ols", frame=frame)
        g = _row(mz, model=HAR, method="gls", frame=frame)
        mz_rows.append(
            [
                label,
                f"{num(o['b'], 3)} [{num(o['b_ci_lo'], 3)}; {num(o['b_ci_hi'], 3)}]",
                f"{num(g['b'], 3)} [{num(g['b_ci_lo'], 3)}; {num(g['b_ci_hi'], 3)}]",
                pval(o["wald_p"]),
                num(o["ratio"], 3),
            ]
        )
    cf = pd.read_csv(dirs.calibration / "calibration_folds.csv")
    cf = cf[(cf["model"] == HAR) & (cf["method"] == "ols") & (cf["frame"] == "test")]
    mz_test = _row(mz, model=HAR, method="ols", frame="test")
    alpha = cfg.governance.alpha
    verdict = "không bác bỏ" if mz_test["wald_p"] >= alpha else "bác bỏ"
    s["Hiệu chuẩn"] = "\n".join(
        [
            "Hồi quy Mincer–Zarnowitz trên phương sai, y² = a + b · σ̂² (T065; OLS sai số Driscoll–Kraay, và GLS):",
            "",
            table(
                ["Phần", "b (OLS) [KTC 95 %]", "b (GLS) [KTC 95 %]", "Wald a = 0, b = 1, p", "mean(y²)/mean(σ̂²)"],
                mz_rows,
                "lrrrr",
            ),
            "",
            f"Trên phần chấm, Wald {verdict} hiệu chuẩn đúng ở mức {pct(alpha, 0, sign=False)}. Tỉ số theo fold chấm:"
            f" {num(cf['ratio'].min(), 3)} – {num(cf['ratio'].max(), 3)}; b theo fold {num(cf['b'].min(), 3)} –"
            f" {num(cf['b'].max(), 3)}.",
        ]
    )

    if snap:
        b = snap["beta"]
        tot = b[1] + b[2] + b[3]
        expl = [
            "Mô hình tuyến tính trên log nên hệ số là độ co giãn: ∂ ln σ̂ / ∂ ln cc = b. Tại lần fit cuối"
            f" ({snap['fit_session']}):",
            "",
            table(
                ["Tầng", "Hệ số", "Phần trong tổng b1 + b2 + b3"],
                [
                    ["tuần (`cc5`)", num(b[1], 4), pct(b[1] / tot, 1, sign=False)],
                    ["tháng (`cc20`)", num(b[2], 4), pct(b[2] / tot, 1, sign=False)],
                    ["quý (`cc60`)", num(b[3], 4), pct(b[3] / tot, 1, sign=False)],
                ],
                "lrr",
            ),
            "",
            f"Tổng b1 + b2 + b3 = {num(tot, 3)}: σ̂ tăng khoảng {num(tot, 2)} % khi cả ba tầng cùng tăng 1 %"
            " (dưới 1 là biến động quay về mức dài hạn).",
        ]
    else:
        expl = ["Mô hình tuyến tính trên log; không đọc được hệ số (chạy không MLflow)."]
    s["Giải thích mô hình"] = "\n".join(expl)

    def fold_tab(role: str) -> list[list[str]]:
        f = fold_skills(by_fold[role])
        return [[k, num(r["qlike"], 4), num(r["qlike_ref"], 4), pct(r["skill"])] for k, r in f.iterrows()]

    rp = pd.read_csv(dirs.ranking / "ranking_pairs.csv")
    rk_stress = _row(rp, a=HAR, b="naive", metric="spearman", frame="stress")
    mz_stress = _row(mz, model=HAR, method="ols", frame="stress")
    s["Độ bền"] = "\n".join(
        [
            f"Theo fold (bảng theo fold của T052; skill = 1 − QLIKE / QLIKE `{KPI_BASE}`):",
            "",
            table(
                ["Fold", "QLIKE HAR-log", f"QLIKE `{KPI_BASE}`", "Skill"], fold_tab("val") + fold_tab("test"), "lrrr"
            ),
            "",
            f"Cửa sổ stress (T064 chọn, chỉ báo cáo): xếp hạng so với naive, Spearman theo phiên"
            f" {num(rk_stress['mean_a'], 3)} so với {num(rk_stress['mean_b'], 3)} (p một phía"
            f" {pval(rk_stress['p_greater'])}); Mincer–Zarnowitz b {num(mz_stress['b'], 3)}, Wald p"
            f" {pval(mz_stress['wald_p'])}. Theo sàn: chưa đo cho HAR-log (T064 chỉ đo LightGBM).",
        ]
    )

    # hạn chế
    lim = []
    dm_lgbm = _row(inf["test"], model="lgbm", ref=HAR)
    if dm_lgbm["p_less"] < alpha:
        mcs_all = pd.read_csv(dirs.inference / "inference_test_mcs.csv")
        keep = mcs_all[(mcs_all["set"] == "all") & mcs_all["in_mcs"]]["model"].tolist()
        lim.append(
            f"- **Thua ứng viên ML trên phần chấm:** LightGBM tốt hơn"
            f" {_ci(_row(ci['test'], model='lgbm', ref=HAR))} (DM p {pval(dm_lgbm['p_less'])}); Model Confidence Set"
            f" 90 % trên mọi mô hình chỉ giữ {', '.join(f'`{m}`' for m in keep)}. HAR-log giữ champion tới khi"
            " ứng viên qua cổng và chấm bóng (ADR-0013 mục 5, 11)."
        )
    q_lvl = float(_row(perf["test"], model="har_lvl", fold="all")["qlike"])
    if q_lvl < float(test["qlike"]):
        mcs_b = pd.read_csv(dirs.inference / "inference_test_mcs.csv")
        p_har = float(_row(mcs_b, model=HAR, set="baselines")["mcs_pvalue"])
        q_val = {m: float(_row(perf["val"], model=m, fold="all")["qlike"]) for m in (HAR, "har_lvl")}
        lim.append(
            f"- **HAR mức thấp hơn trên phần chấm:** QLIKE {num(q_lvl, 4)} so với {num(test['qlike'], 4)}; Model"
            f" Confidence Set 90 % của nhóm mốc giữ cả hai (p của HAR-log {pval(p_har)}). Trên validation, nơi"
            f" chọn mô hình, HAR-log tốt hơn ({num(q_val[HAR], 4)} so với {num(q_val['har_lvl'], 4)}); HAR mức không"
            " thuộc lưới chọn của ADR-0013 mục 5."
        )
    shock = []
    if rk_stress["p_greater"] >= alpha:
        shock.append(f"xếp hạng không hơn naive có ý nghĩa (Spearman, p {pval(rk_stress['p_greater'])})")
    if mz_stress["wald_p"] < alpha:
        shock.append(f"hiệu chuẩn lệch (b {num(mz_stress['b'], 3)}, Wald p {pval(mz_stress['wald_p'])})")
    if shock:
        lim.append("- **Tháng sốc:** trong cửa sổ stress, " + "; ".join(shock) + ".")
    st_test = _row(pd.read_csv(dirs.inference / "inference_test_stocks_summary.csv"), model=HAR, ref=KPI_BASE)
    lim += [
        f"- **Từng mã:** {pct(st_test['share_loss_sig'], 1, sign=False)} số mã thua `{KPI_BASE}` có ý nghĩa"
        f" (mức nền của kiểm định {pct(st_test['alpha'], 0, sign=False)}).",
        "- **Hệ số theo thời gian chưa lưu vào run:** run chỉ giữ ảnh chụp hệ số của lần fit cuối; độ ổn định hệ số"
        " giữa các phiên chưa có trong báo cáo.",
        "- **Theo sàn:** chưa đo cho HAR-log.",
        f"- **Cỡ mẫu:** {num(test['n_sessions'], 0)} phiên chấm; DM trên chuỗi trung bình theo phiên có thể thiếu lực"
        " (ADR-0013 mục 5).",
    ]
    lim += data_source_limitation(cfg)
    s["Hạn chế"] = "\n".join(lim)

    # ứng viên chính là run của báo cáo baseline_test (cùng run cha vai test), nên dùng lại phép đối chiếu file của nó
    bt = runs.get("baseline_test")
    same = cand is not None and bt is not None and bt["run_id"] == cand["run_id"]
    files = "`ml_baselines/baselines_universe_{val,test}.csv`, `…_by_fold.csv`, `har_grid_val.csv`"
    sources = [source_row("candidate", "T052", files, cand, {"candidate": mismatch["baseline_test"] if same else None})]
    sources += report_sources(dirs, REPORTS_HAR, runs, mismatch)
    lineage = {
        "Mô hình": f"`{spec_name}`",
        "data_version": f"`{dv}`",
        "feature_set_version": f"`{fsv}`",
        "Run ứng viên": f"`{cand['run_id']}`" if cand else "không tìm thấy",
        "git_commit": f"`{cand['git_commit']}`" if cand else "–",
        "Model đã log": f"`{snap['model_id']}`" if snap else "–",
    }
    info = {
        "candidate": cand,
        "reports": runs,
        "tables_mismatch": mismatch,
        "har_spec": spec_name,
        "snapshot": snap,
    }
    return Evidence(gate, s, lineage, sources, info)
