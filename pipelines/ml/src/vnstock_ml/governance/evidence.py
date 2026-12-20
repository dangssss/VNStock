"""Gom bằng chứng cho cổng duyệt và model card (task T071).

Đọc bảng do các stage trước ghi (T060 ``train lgbm``, T063 ``inference``, T064 ``stability``, T065 ``calibration``, T066
``ranking``, T067 ``importance``), tìm run tương ứng trong MLflow và đọc registry. Trả về:

- số cho cổng (:class:`~vnstock_ml.governance.policy.GateInput`, chưa có card);
- nội dung có số của từng mục card (các mục còn lại ở :func:`~vnstock_ml.governance.model_card.fixed_sections`);
- bảng nguồn số liệu (báo cáo → file → run → commit), cách xử lý rủi ro K10 của kế hoạch.

Không tính lại số đo nào: mọi con số đã có trong bảng của task tạo ra nó.

- Thiếu file bắt buộc: báo lỗi và liệt kê file. Thiếu báo cáo thì không sinh được card, nên không có gì để duyệt.
- Thiếu run MLflow hoặc không đọc được registry: vẫn sinh card, để trống chỗ đó; cổng (G2, G3, G6, G8) trượt.
- File trên đĩa phải trùng bảng mà run được dẫn đã ghi (:func:`tables_mismatch`); khác thì G2 trượt.
"""

from __future__ import annotations

import ast
import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.governance.model_card import num, pct, pval, table
from vnstock_ml.governance.policy import GateInput, RegistryState, ReportRef
from vnstock_ml.modeling.split import Fold

#: Mốc của KPI (log M3 mục 3), như ``train.KPI_BASE``.
KPI_BASE = "naive_cal"


@dataclass(frozen=True)
class EvidenceDirs:
    lgbm: Path = Path("data/processed/ml_lgbm")
    baselines: Path = Path("data/processed/ml_baselines")
    inference: Path = Path("data/processed/ml_inference")
    stability: Path = Path("data/processed/ml_stability")
    calibration: Path = Path("data/processed/ml_calibration")
    ranking: Path = Path("data/processed/ml_ranking")
    importance: Path = Path("data/processed/ml_importance")
    ablation: Path = Path("data/processed/ml_ablation")


@dataclass(frozen=True)
class Report:
    """Một báo cáo kiểm định: thư mục trong :class:`EvidenceDirs`, file bắt buộc → tên bảng run MLflow đã ghi làm
    artifact ``tables/<tên>.csv`` (``None`` = không có bảng tương ứng), và cách tìm run (``run_kind``, vai, task).

    ``run_model``: tag ``model`` của run; ``None`` = cùng mô hình ứng viên. Báo cáo của T063, T065, T066 là run
    ``model = lgbm`` nhưng có dòng của HAR-log (log T072 mục 1.4).
    """

    dir: str
    files: Mapping[str, str | None]
    run_kind: str
    role: str
    task: str
    run_model: str | None = None


#: Báo cáo bắt buộc của LightGBM (T071).
REPORTS: dict[str, Report] = {
    "inference_val": Report(
        "inference",
        {
            "inference_val_dm.csv": "dm",
            "inference_val_ci.csv": "ci",
            "inference_val_mcs.csv": "mcs",
            "inference_val_stocks_summary.csv": "stocks_summary",
        },
        "inference",
        "val",
        "T063",
    ),
    "inference_test": Report(
        "inference",
        {
            "inference_test_dm.csv": "dm",
            "inference_test_ci.csv": "ci",
            "inference_test_mcs.csv": "mcs",
            "inference_test_stocks_summary.csv": "stocks_summary",
            "inference_test_hypotheses.csv": "hypotheses",
        },
        "inference",
        "test",
        "T063",
    ),
    "stability": Report(
        "stability",
        {
            "stability_test_groups.csv": "groups",
            "stability_stress_groups.csv": "stress_groups",
            "stability_hypotheses.csv": "hypotheses",
            "stress_window.json": None,
        },
        "stability",
        "test",
        "T064",
    ),
    "calibration": Report(
        "calibration",
        {"calibration_hypotheses.csv": "hypotheses", "calibration_folds.csv": "folds"},
        "calibration",
        "test",
        "T065",
    ),
    "ranking": Report(
        "ranking", {"ranking_hypotheses.csv": "hypotheses", "ranking_pairs.csv": "pairs"}, "ranking", "test", "T066"
    ),
    "importance": Report(
        "importance",
        {"importance_feature.csv": "feature", "importance_group.csv": "group", "importance_stability.csv": "stability"},
        "importance",
        "test",
        "T067",
    ),
}
#: Cột đo thời gian chạy: chạy lại cùng cấu hình cho kết quả trùng tới từng bit nhưng thời gian khác, nên không so.
TIMING_COLUMNS = ("seconds",)


@dataclass
class Evidence:
    gate: GateInput
    sections: dict[str, str]
    lineage: dict[str, str]
    sources: list[list[str]]
    info: dict = field(default_factory=dict)


# --- MLflow ---------------------------------------------------------------------------------------------------------


def find_run(
    client,
    experiment_id: str,
    *,
    model: str,
    run_kind: str,
    role: str,
    data_version: str,
    feature_set_version: str,
    qlike: float | None = None,
) -> dict | None:
    """Run cha mới nhất khớp lineage; ``qlike``: chỉ nhận run có metric ``qlike`` trùng tới 1e−12 (run ứng viên)."""
    flt = (
        f"tags.model = '{model}' and tags.run_kind = '{run_kind}' and tags.role = '{role}' and tags.fold = 'all'"
        f" and tags.data_version = '{data_version}' and tags.feature_set_version = '{feature_set_version}'"
    )
    runs = client.search_runs(
        [experiment_id], filter_string=flt, order_by=["attributes.start_time DESC"], max_results=200
    )
    for r in runs:
        if qlike is not None and abs(r.data.metrics.get("qlike", float("nan")) - qlike) > 1e-12:
            continue
        t = r.data.tags
        return {
            "run_id": r.info.run_id,
            "git_commit": t.get("git_commit"),
            "data_version": t.get("data_version"),
            "feature_set_version": t.get("feature_set_version"),
        }
    return None


def registry_state(
    client, name: str, champion_alias: str = "champion", previous_alias: str = "previous"
) -> RegistryState:
    """Tên mô hình (tag ``model`` của run nguồn) đang giữ ``@champion`` / ``@previous``; registry rỗng → ``None``."""
    from mlflow.exceptions import MlflowException

    try:
        rm = client.get_registered_model(name)
    except MlflowException as e:
        if getattr(e, "error_code", "") == "RESOURCE_DOES_NOT_EXIST":
            return RegistryState(None, None)
        raise

    def model_of(alias: str) -> str | None:
        v = (rm.aliases or {}).get(alias)
        if v is None:
            return None
        mv = client.get_model_version(name, v)
        return mv.tags.get("model") or client.get_run(mv.run_id).data.tags.get("model")

    return RegistryState(model_of(champion_alias), model_of(previous_alias))


def tables_mismatch(client, run_id: str, folder: Path, files: Mapping[str, str | None], dst: Path) -> list[str]:
    """File trên đĩa khác bảng mà run đã ghi (artifact ``tables/<tên>.csv``): trả tên các file khác; rỗng = khớp.

    Đây là cách xử lý rủi ro K10: số trong card đọc từ file trên đĩa, nên file phải đúng là bảng của run được dẫn.
    - Run vai ``test`` chỉ ghi các frame của nó (``test``, ``stress``); file trên đĩa gộp cả ``val``. Có cột
      ``frame`` thì chỉ so các frame có trong artifact.
    - Bỏ cột thời gian chạy (:data:`TIMING_COLUMNS`). Các cột còn lại so tuyệt đối (``check_exact``).
    """
    from mlflow.exceptions import MlflowException

    bad = []
    for local, art in files.items():
        if art is None:
            continue
        try:
            got = client.download_artifacts(run_id, f"tables/{art}.csv", str(dst))
        except (MlflowException, OSError):
            bad.append(f"{local} (run không có tables/{art}.csv)")
            continue
        a, b = pd.read_csv(folder / local), pd.read_csv(got)
        if "frame" in a.columns and "frame" in b.columns:
            a = a[a["frame"].isin(b["frame"].unique())].reset_index(drop=True)
        a = a.drop(columns=[c for c in TIMING_COLUMNS if c in a.columns])
        b = b.drop(columns=[c for c in TIMING_COLUMNS if c in b.columns])
        try:
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        except AssertionError:
            bad.append(local)
    return bad


# --- đọc bảng -------------------------------------------------------------------------------------------------------


def _row(df: pd.DataFrame, **eq) -> pd.Series:
    m = pd.Series(True, index=df.index)
    for k, v in eq.items():
        m &= df[k] == v
    hit = df[m]
    if len(hit) != 1:
        raise ValueError(f"cần đúng 1 dòng {eq}, có {len(hit)}")
    return hit.iloc[0]


def _ci(r: pd.Series) -> str:
    return f"{pct(r['skill'])} [{pct(r['ci_lo'], sign=False)}; {pct(r['ci_hi'], sign=False)}]"


def _date(cal: pd.Series, s: int) -> str:
    return f"{cal.iloc[int(s)]:%d/%m/%Y}"


def collect(
    cfg: MLConfig,
    dirs: EvidenceDirs,
    calendar: pd.Series,
    folds: Sequence[Fold],
    *,
    snapshot_version: str,
    client=None,
    registry: RegistryState | None = None,
    first_champion: bool = False,
) -> Evidence:
    """Gom số + nội dung card cho ``lgbm``.

    ``client``: ``MlflowClient``; ``None`` = không đọc MLflow, khi đó G2 và G3 trượt.
    """
    from vnstock_ml.modeling.ablation import GROUPS_V1

    model = "lgbm"
    need = [
        dirs.lgbm / "predictions_lgbm.meta.json",
        dirs.lgbm / "lgbm_val.csv",
        dirs.lgbm / "lgbm_test.csv",
        dirs.lgbm / "lgbm_folds.csv",
        dirs.ablation / "decision.json",
    ]
    need += [p for ps in required_files(dirs).values() for p in ps]
    if miss := [str(p) for p in need if not p.exists()]:
        raise FileNotFoundError("thiếu bảng của các stage trước, chạy lại stage tương ứng: " + ", ".join(miss))
    lmeta = json.loads((dirs.lgbm / "predictions_lgbm.meta.json").read_text(encoding="utf-8"))
    dv, fsv, har = lmeta["data_version"], lmeta["feature_set_version"], lmeta["har_spec"]
    perf = {role: pd.read_csv(dirs.lgbm / f"lgbm_{role}.csv") for role in ("val", "test")}
    q_test = float(_row(perf["test"], model=model, fold="all")["qlike"])

    exp_id = None
    if client is not None:
        exp = client.get_experiment_by_name(cfg.experiment)
        exp_id = exp.experiment_id if exp else None
    look = dict(model=model, data_version=dv, feature_set_version=fsv)
    cand = None
    if exp_id is not None:
        cand = find_run(client, exp_id, run_kind="candidate", role="test", qlike=q_test, **look)
    mismatch: dict[str, list[str] | None] = {}
    with tempfile.TemporaryDirectory() as tmp:
        if cand is not None:
            mismatch["candidate"] = tables_mismatch(
                client, cand["run_id"], dirs.lgbm, {"lgbm_folds.csv": "lgbm_folds"}, Path(tmp, "candidate")
            )
        reports, runs, more = gather_reports(client, exp_id, dirs, REPORTS, look, Path(tmp))
    mismatch |= more

    # --- số của cổng ---
    inf = {r: pd.read_csv(dirs.inference / f"inference_{r}_dm.csv") for r in ("val", "test")}
    ci = {r: pd.read_csv(dirs.inference / f"inference_{r}_ci.csv") for r in ("val", "test")}
    hyp = pd.read_csv(dirs.inference / "inference_test_hypotheses.csv")
    kpi = float(_row(hyp, hypothesis="H7")["skill_vs_kpi_base"])
    p_har = float(_row(inf["test"], model=model, ref="har")["p_less"])
    grp = pd.read_csv(dirs.stability / "stability_test_groups.csv")
    by_fold = grp[(grp["by"] == "fold") & (grp["model"] == model) & (grp["group"] != "all")]
    fk = by_fold[by_fold["ref"] == KPI_BASE].set_index("group")["skill"]
    gate = GateInput(
        model=model,
        card_text=None,
        owner=cfg.governance.owner,
        data_version=dv,
        feature_set_version=fsv,
        reports=reports,
        run_id=cand and cand["run_id"],
        git_commit=cand and cand["git_commit"],
        kpi_skill=kpi,
        dm_p_vs_har=p_har,
        worst_fold=str(fk.idxmin()),
        worst_fold_skill=float(fk.min()),
        registry=registry or RegistryState(None, None, "không đọc được"),
        har_model=har,
        dm_p_vs_champion={har: p_har},
        first_champion=first_champion,
        snapshot_data_version=snapshot_version,
        required_reports={name: r.task for name, r in REPORTS.items()},
    )

    # --- mục có số ---
    s: dict[str, str] = {}
    by_role = {f.name: f for f in folds}
    lf = pd.read_csv(dirs.lgbm / "lgbm_folds.csv")
    rows = []
    for _, r in lf.iterrows():
        fo = by_role[r["fold"]]
        rows.append(
            [
                r["fold"],
                f"{_date(calendar, fo.train_start)} – {_date(calendar, fo.train_end)}",
                f"{_date(calendar, fo.test_start)} – {_date(calendar, fo.test_end)}",
                num(r["n_train"], 0),
                num(r["best_iter"], 0),
            ]
        )
    last = [f for f in folds if f.role == "test"][-1]
    s["Giai đoạn dữ liệu train"] = "\n".join(
        [
            f"Walk-forward {cfg.training.val_folds} fold validation + {cfg.training.folds} fold chấm, mỗi fold"
            f" {cfg.training.fold_days} phiên; cửa sổ train cuộn {cfg.training.years} năm, cách phần chấm"
            f" {cfg.horizon_days} phiên. Lịch có dữ liệu từ {_date(calendar, 0)} tới"
            f" {_date(calendar, len(calendar) - 1)}.",
            "",
            table(["Fold", "Train", "Chấm", "Ô train", "Số cây"], rows, "lllrr"),
            "",
            f"Model ghi trong run ứng viên là bản fit ở fold chấm cuối ({last.name}): train"
            f" {_date(calendar, last.train_start)} – {_date(calendar, last.train_end)}.",
        ]
    )
    n_cells = _row(perf["test"], model=model, fold="all")
    s["Định nghĩa nhãn"] = label_section(cfg)
    s["Lấy mẫu"] = sampling_section(cfg, n_cells["n_obs"], n_cells["n_sessions"])
    s["Tiền xử lý"] = preprocessing_section(cfg, snapshot_version, "Feature không chuẩn hoá: cây quyết định không cần.")
    dec = json.loads((dirs.ablation / "decision.json").read_text(encoding="utf-8"))
    grows = [[f"`{g}`", ", ".join(f"`{c}`" for c in cols)] for g, cols in GROUPS_V1.items()]
    s["Feature"] = "\n".join(
        [
            f"Bộ `{fsv}`: {len(lmeta['features'])} feature, tính point-in-time từ nến ngày (ADR-0013 mục 4).",
            "",
            table(["Nhóm", "Feature"], grows, "ll"),
            "",
            f"Chọn bộ feature (T062): thử {dec['family']} thay đổi trên 6 fold validation, luật ghi trước"
            f" (Holm–Bonferroni {pct(dec['alpha'], 0, sign=False)}); {len(dec['accepted'])} thay đổi được nhận, giữ"
            f" `{dec['chosen']}`.",
        ]
    )
    lg = ast.literal_eval(lmeta["lgbm"]) if isinstance(lmeta["lgbm"], str) else lmeta["lgbm"]  # meta ghi str(dict)
    prow = [[f"`{k}`", f"`{v}`"] for k, v in lg.items() if k not in ("verbose",)]
    tf = lf[lf["fold"].str.startswith("test")]
    s["Thuật toán và tham số"] = "\n".join(
        [
            "LightGBM, `objective = gamma` trên y² (½ deviance Gamma = QLIKE, ADR-0013 mục 1). Tham số cây chọn ở"
            " T061 trên"
            " 6 fold validation; early stopping trên"
            f" {cfg.lgbm.es_sessions} phiên cuối cửa sổ train (dừng sau {cfg.lgbm.early_stopping_rounds} vòng không cải"
            f" thiện, trần {cfg.lgbm.max_rounds} cây), rồi fit lại cả cửa sổ với số cây tốt nhất. Số cây ở 6 fold chấm:"
            f" {num(tf['best_iter'].min(), 0)}–{num(tf['best_iter'].max(), 0)}.",
            "",
            table(["Tham số", "Giá trị"], prow, "ll"),
        ]
    )

    # hiệu năng
    def perf_rows(role: str) -> dict[str, str]:
        p = _row(perf[role], model=model, fold="all")
        c = ci[role]
        st = pd.read_csv(dirs.inference / f"inference_{role}_stocks_summary.csv")
        sh = _row(st, model=model, ref="har")
        mcs = pd.read_csv(dirs.inference / f"inference_{role}_mcs.csv")
        inm = mcs[(mcs["set"] == "all") & mcs["in_mcs"]]["model"].tolist()
        return {
            "Ô / phiên": f"{num(p['n_obs'], 0)} / {num(p['n_sessions'], 0)}",
            "QLIKE": num(p["qlike"], 4),
            f"QLIKE `{KPI_BASE}` / HAR-log": f"{num(_row(perf[role], model=KPI_BASE, fold='all')['qlike'], 4)} /"
            f" {num(_row(perf[role], model='har', fold='all')['qlike'], 4)}",
            f"Skill so với `{KPI_BASE}` [KTC 95 %]": _ci(_row(c, model=model, ref=KPI_BASE)),
            "Skill so với naive thô": pct(p["skill_qlike_vs_naive"]),
            "Skill so với HAR-log [KTC 95 %]": _ci(_row(c, model=model, ref="har")),
            "DM một phía so với HAR-log, p": pval(_row(inf[role], model=model, ref="har")["p_less"]),
            "MAE (σ ngày); skill MAE so với `naive_cal`": f"{num(p['mae'], 5)}; {pct(p['skill_mae_vs_naive_cal'])}",
            "Spearman theo ngày / precision@top 10 %": (
                f"{num(p['spearman_daily'], 3)} / {num(p['precision_top10'], 3)}"
            ),
            "Mã thắng / thua HAR-log có ý nghĩa": f"{pct(sh['share_win_sig'], 1, sign=False)} /"
            f" {pct(sh['share_loss_sig'], 1, sign=False)} trên {num(sh['n_stocks'], 0)} mã",
            "Model Confidence Set 90 %": ", ".join(f"`{m}`" for m in inm) or "–",
        }

    pv, pt = perf_rows("val"), perf_rows("test")
    s["Hiệu năng"] = "\n".join(
        [
            "Cổng đọc trên phần chấm; validation lạc quan vì tham số và feature được chọn trên đó (log T071 mục"
            " 1.2). Khoảng"
            " tin cậy: stationary bootstrap khối 5 phiên, 10.000 lần (T063).",
            "",
            table(["Thước đo", "Validation", "Chấm"], [[k, pv[k], pt[k]] for k in pt], "lrr"),
        ]
    )
    cal = _row(pd.read_csv(dirs.calibration / "calibration_hypotheses.csv"), hypothesis="H9")
    cf = pd.read_csv(dirs.calibration / "calibration_folds.csv")
    cf = cf[(cf["model"] == model) & (cf["method"] == "ols")]
    s["Hiệu chuẩn"] = "\n".join(
        [
            "Hồi quy Mincer–Zarnowitz trên phương sai, y² = a + b · σ̂² (T065, phần chấm):",
            "",
            table(
                ["Thước đo", "Giá trị"],
                [
                    [
                        "b (OLS, Driscoll–Kraay) [KTC 95 %]",
                        f"{num(cal['b'], 3)} [{num(cal['b_ci_lo'], 3)}; {num(cal['b_ci_hi'], 3)}]",
                    ],
                    [
                        "b (GLS) [KTC 95 %]",
                        f"{num(cal['gls_b'], 3)} [{num(cal['gls_b_ci_lo'], 3)}; {num(cal['gls_b_ci_hi'], 3)}]",
                    ],
                    ["Wald a = 0, b = 1 (OLS), p", pval(cal["wald_p"])],
                    ["mean(y²) / mean(σ̂²)", num(cal["ratio"], 3)],
                    [
                        "Tỉ số theo fold chấm",
                        f"{num(cf[cf['frame'] == 'test']['ratio'].min(), 3)} –"
                        f" {num(cf[cf['frame'] == 'test']['ratio'].max(), 3)}",
                    ],
                ],
                "lr",
            ),
            "",
            f"H9: {'chấp nhận' if cal['accepted'] else 'bác bỏ'}{', vững' if cal['solid'] else ', không vững'}. Tỉ"
            " số dưới 1 nghĩa là trung bình dự báo cao hơn biến động thực hiện. Thước đo xếp hạng (Spearman theo phiên,"
            " mục Hiệu năng) không đổi khi dự báo bị nhân với một hằng số.",
        ]
    )
    fi = pd.read_csv(dirs.importance / "importance_feature.csv").head(5)
    gi = pd.read_csv(dirs.importance / "importance_group.csv")
    ist = pd.read_csv(dirs.importance / "importance_stability.csv").set_index("kind")
    s["Giải thích mô hình"] = "\n".join(
        [
            "Permutation importance trên mô hình đã fit, đo trên 6 fold chấm: QLIKE tăng bao nhiêu % khi xáo một"
            " feature"
            " (hoặc cả nhóm, cùng một hoán vị dòng), 10 lần xáo mỗi fold (T067).",
            "",
            table(
                ["Feature", "TB 6 fold", "Fold thấp nhất", "Số fold trong top 5"],
                [
                    [f"`{r['name']}`", pct(r["mean"], 2), pct(r["min_fold"], 2), f"{int(r['n_folds_top'])}/6"]
                    for _, r in fi.iterrows()
                ],
                "lrrr",
            ),
            "",
            table(
                ["Nhóm", "TB 6 fold", "Bỏ rồi fit lại (T062)"],
                [[f"`{r['name']}`", pct(r["mean"], 1), pct(r["refit_drop"], 2)] for _, r in gi.iterrows()],
                "lrr",
            ),
            "",
            f"- Thứ hạng giữa fold: Kendall W {num(ist.loc['feature', 'kendall_w'], 3)} (p"
            f" {pval(ist.loc['feature', 'kendall_p'])}); theo nhóm W {num(ist.loc['group', 'kendall_w'], 3)}.",
            "- Importance xáo đo mức mô hình **dựa vào** feature, không phải nhân quả hay mức cần thiết; feature"
            " biến động"
            " tương quan mạnh nên đọc theo nhóm và đối chiếu cột bỏ rồi fit lại (Hooker, Mentch & Zhou 2021).",
        ]
    )

    # độ bền
    def skill_tab(by: str) -> list[list[str]]:
        g = grp[(grp["by"] == by) & (grp["model"] == model)]
        out = []
        for name in g["group"].drop_duplicates():
            a = _row(g, group=name, ref=KPI_BASE)
            b = _row(g, group=name, ref="har")
            out.append(["gộp" if name == "all" else name, _ci(a), _ci(b)])
        return out

    stress = json.loads((dirs.stability / "stress_window.json").read_text(encoding="utf-8"))
    sg = pd.read_csv(dirs.stability / "stability_stress_groups.csv")
    sg = sg[(sg["by"] == "fold") & (sg["model"] == model)]
    s_all = {ref: _row(sg, group="all", ref=ref) for ref in (KPI_BASE, "har")}
    s["Độ bền"] = "\n".join(
        [
            "Theo fold chấm (skill QLIKE [KTC 95 %], T064):",
            "",
            table(["Fold", f"So với `{KPI_BASE}`", "So với HAR-log"], skill_tab("fold"), "lrr"),
            "",
            "Theo sàn:",
            "",
            table(["Sàn", f"So với `{KPI_BASE}`", "So với HAR-log"], skill_tab("exchange"), "lrr"),
            "",
            f"Cửa sổ stress {_date(calendar, stress['start_sess'])} – {_date(calendar, stress['end_sess'])}: khối"
            f" {int(stress['end_sess']) - int(stress['start_sess']) + 1} phiên có biến động thị trường 20 phiên"
            " (`mkt_cc20`) trung bình cao nhất, cấu hình giữ cố định, chỉ để báo cáo (T064):"
            f" so với `{KPI_BASE}` {_ci(s_all[KPI_BASE])}, so với HAR-log {_ci(s_all['har'])}.",
        ]
    )

    # hạn chế
    sh = _row(pd.read_csv(dirs.stability / "stability_hypotheses.csv"), hypothesis="H8")
    worst_stress = str(sh["stress_worst_fold_vs_naive_cal"])
    k = int(worst_stress.removeprefix("stress"))
    s0 = int(stress["start_sess"]) + k * cfg.training.fold_days
    s1 = s0 + cfg.training.fold_days - 1
    ratio_ws = float(_row(cf, fold=worst_stress)["ratio"])
    rp = pd.read_csv(dirs.ranking / "ranking_pairs.csv")
    ewma_p = float(_row(rp, a=model, b="ewma", metric="spearman", frame="test")["p_greater"])
    st_test = _row(pd.read_csv(dirs.inference / "inference_test_stocks_summary.csv"), model=model, ref="har")
    lim = [
        f"- **Tháng sốc.** Fold stress tệ nhất ({_date(calendar, s0)} – {_date(calendar, s1)}): skill so với"
        f" `{KPI_BASE}` {pct(sh['stress_worst_fold_skill_vs_naive_cal'])}, so với naive thô"
        f" {pct(sh['stress_worst_fold_skill_vs_naive'])}; biến động thực hiện gấp {num(ratio_ws, 2)} lần dự báo"
        " (mean(y²)/mean(σ̂²)). Cổng không xét cửa sổ này (ghi trước ở T064).",
    ]
    if not bool(cal["solid"]):
        lim.append(
            f"- **Mức dự báo trôi.** H9 không vững: KTC của b tới {num(cal['b_ci_hi'], 3)}, Wald p"
            f" {pval(cal['wald_p'])};"
            f" tỉ số mean(y²)/mean(σ̂²) trên phần chấm {num(cal['ratio'], 3)}. Dùng cho xếp hạng tin cậy hơn dùng mức."
        )
    if ewma_p >= cfg.governance.alpha:
        lim.append(f"- **Xếp hạng so với EWMA:** hơn chưa có ý nghĩa (Spearman, p một phía {pval(ewma_p)}; T066).")
    lim += [
        f"- **Giải thích:** thứ hạng feature từ hạng 4 trở xuống không ổn định giữa fold (Spearman cặp nhỏ nhất"
        f" {num(ist.loc['feature', 'spearman_pairs_min'], 2)}).",
        f"- **Từng mã:** {pct(st_test['share_loss_sig'], 1, sign=False)} số mã thua HAR-log có ý nghĩa, ngang mức nền"
        f" {pct(st_test['alpha'], 0, sign=False)} của kiểm định.",
        f"- **Cỡ mẫu:** {num(n_cells['n_sessions'], 0)} phiên chấm; DM trên chuỗi trung bình theo phiên có thể thiếu"
        " lực (ADR-0013 mục 5).",
    ]
    lim += data_source_limitation(cfg)
    s["Hạn chế"] = "\n".join(lim)

    files = "`ml_lgbm/lgbm_{val,test}.csv`, `ml_lgbm/lgbm_folds.csv`"
    sources = [source_row("candidate", "T060", files, cand, mismatch)]
    sources += report_sources(dirs, REPORTS, runs, mismatch)
    lineage = {
        "Mô hình": f"`{model}`",
        "data_version": f"`{dv}`",
        "feature_set_version": f"`{fsv}`",
        "Run ứng viên": f"`{cand['run_id']}`" if cand else "không tìm thấy",
        "git_commit": f"`{cand['git_commit']}`" if cand else "–",
        "Mốc HAR-log": f"`{har}`",
    }
    info = {"candidate": cand, "reports": runs, "tables_mismatch": mismatch, "har_spec": har}
    return Evidence(gate, s, lineage, sources, info)


def required_files(dirs: EvidenceDirs, reports: Mapping[str, Report] | None = None) -> Mapping[str, list[Path]]:
    """File bắt buộc theo báo cáo (dùng cho thông báo lỗi khi thiếu)."""
    reports = REPORTS if reports is None else reports
    return {n: [getattr(dirs, r.dir) / f for f in r.files] for n, r in reports.items()}


# --- phần dùng chung với HAR-log (T072) -----------------------------------------------------------------------------


def gather_reports(
    client, exp_id: str | None, dirs: EvidenceDirs, reports: Mapping[str, Report], look: Mapping[str, str], tmp: Path
) -> tuple[dict[str, ReportRef], dict[str, dict | None], dict[str, list[str] | None]]:
    """Mỗi báo cáo: file đủ chưa, run MLflow nào ghi nó, file có trùng bảng của run không (G2, rủi ro K10).

    ``look``: ``model``, ``data_version``, ``feature_set_version`` của ứng viên; ``Report.run_model`` thay ``model``.
    """
    refs: dict[str, ReportRef] = {}
    runs: dict[str, dict | None] = {}
    mismatch: dict[str, list[str] | None] = {}
    for name, rep in reports.items():
        folder = getattr(dirs, rep.dir)
        ok = all((folder / f).exists() for f in rep.files)
        run = None
        if exp_id is not None:
            want = {**look, "model": rep.run_model or look["model"]}
            run = find_run(client, exp_id, run_kind=rep.run_kind, role=rep.role, **want)
        runs[name] = run
        bad = None if run is None else tables_mismatch(client, run["run_id"], folder, rep.files, tmp / name)
        mismatch[name] = bad
        refs[name] = ReportRef(
            ok,
            run and run["run_id"],
            run and run["data_version"],
            run and run["feature_set_version"],
            None if bad is None else tuple(bad),
        )
    return refs, runs, mismatch


def source_row(
    name: str, task: str, files: str, run: dict | None, mismatch: Mapping[str, list[str] | None]
) -> list[str]:
    """Một dòng của bảng "Nguồn số liệu" trong card."""
    if run is None:
        return [name, task, files, "không tìm thấy", "–", "–"]
    c = run["git_commit"] or ""
    bad = mismatch.get(name)
    check = "–" if bad is None else ("khớp" if not bad else "khác: " + ", ".join(bad))
    commit = f"`{c[:8]}`" + ("-dirty" if c.endswith("-dirty") else "")
    return [name, task, files, f"`{run['run_id']}`", commit, check]


def report_sources(
    dirs: EvidenceDirs,
    reports: Mapping[str, Report],
    runs: Mapping[str, dict | None],
    mismatch: Mapping[str, list[str] | None],
) -> list[list[str]]:
    return [
        source_row(
            name, r.task, ", ".join(f"`{Path(getattr(dirs, r.dir)).name}/{f}`" for f in r.files), runs[name], mismatch
        )
        for name, r in reports.items()
    ]


def label_section(cfg: MLConfig) -> str:
    h, fl = cfg.horizon_days, cfg.label_floor
    return (
        f"y(i, t) = max(√((1/{h}) · Σ r²(i, t+k), k = 1…{h}), {num(fl, 3)}), với r = ln(C_t / C_{{t−1}}) trên lưới"
        " phiên (phiên không khớp r = 0), trung bình 0. Đơn vị: σ ngày. Nhãn để trống khi chưa đủ"
        f" {h} phiên tương lai, hoặc cửa sổ t+1…t+{h} có nến lỗi (`bad_return`) hay bước nhảy chưa giải thích"
        " (`is_jump`). Dự báo và chấm trên phương sai (y², σ̂²) bằng QLIKE (ADR-0013 mục 1, 2, 3)."
    )


def sampling_section(cfg: MLConfig, n_obs: float, n_sessions: float) -> str:
    u = cfg.universe
    return "\n".join(
        [
            f"- Universe tại ngày t: giá trị giao dịch trung vị 20 phiên ≥ {num(u.min_value_vnd / 1e9, 0)} tỷ đồng,"
            " khớp"
            f" ≥ {pct(u.min_traded_ratio, 0, sign=False)} số phiên trong 20 phiên, ≥ {u.min_history} phiên đã khớp"
            " (point-in-time, ADR-0013 mục 3).",
            f"- Phần chấm: {num(n_obs, 0)} ô mã × phiên trên {num(n_sessions, 0)} phiên"
            f" (trung bình {num(n_obs / n_sessions, 1)} mã mỗi phiên). Không lấy mẫu con, không"
            " cân bằng lại.",
        ]
    )


def preprocessing_section(cfg: MLConfig, snapshot_version: str, model_note: str) -> str:
    q, fl = cfg.dq, cfg.label_floor
    return "\n".join(
        [
            f"- DQ gate trước khi tính feature (ADR-0013 mục 2): dung sai giá {pct(q.price_tol, 1, sign=False)},"
            " bước giá"
            f" {q.tick_vnd} đồng, độ phủ tối thiểu {pct(q.min_coverage, 0, sign=False)} số mã, phiên cuối"
            f" của dữ liệu trễ tối đa {q.max_stale_sessions} phiên so với lịch. Snapshot qua gate:"
            f" `{snapshot_version}`.",
            f"- Nguồn nến: `{cfg.data.source}`. Lưới phiên theo lịch giao dịch; phiên không khớp có r = 0, không"
            " điền giá"
            " về trước.",
            f"- Nhãn chặn dưới ở {num(fl, 3)} (tránh log 0). {model_note}",
        ]
    )


def data_source_limitation(cfg: MLConfig) -> list[str]:
    if cfg.data.source != "dnse_crawl":
        return []
    return [
        "- **Nguồn dữ liệu:** số đo trên bản kéo DNSE của máy DS; chạy lại trên `gold.bars_1d` khi DE kéo lại lịch"
        " sử các mã qua GDKHQ (log 2026-12-17-ml-integration-gap)."
    ]
