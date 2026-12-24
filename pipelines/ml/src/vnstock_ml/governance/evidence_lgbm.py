"""Bằng chứng và model card của LightGBM (task T071; log T071 mục 1).

Không tính lại số đo nào: mọi con số đã có trong bảng của task tạo ra nó (T060 ``train lgbm``, T062 ``ablation``, T063
``inference``, T064 ``stability``, T065 ``calibration``, T066 ``ranking``, T067 ``importance``).
"""

from __future__ import annotations

import ast
from typing import Any

from vnstock_ml.governance.evidence import ModelEvidence, Report
from vnstock_ml.governance.model_card import num, pct, pval, table
from vnstock_ml.governance.sections import (
    data_source_limit,
    label,
    names,
    performance,
    preprocessing,
    row,
    sample_size_limit,
    sampling,
    skill_ci,
    slope_ci,
)
from vnstock_ml.modeling.ablation import GROUPS_V1
from vnstock_ml.modeling.baselines import KPI_BASE

MODEL, HAR = "lgbm", "har"
ROLES = ("val", "test")


def _inference(role: str, *extra: str) -> Report:
    tables = ("dm", "ci", "mcs", "stocks_summary", *extra)
    return Report("inference", {f"inference_{role}_{t}.csv": t for t in tables}, "inference", role, "T063")


#: Báo cáo bắt buộc của LightGBM (T071). Notebook MLOps §19 đòi kiểm thống kê, hiệu chuẩn, độ ổn định qua thời gian và
#: giải thích mô hình; T066 là câu hỏi nghiệp vụ Q3.
REPORTS: dict[str, Report] = {
    "inference_val": _inference("val"),
    "inference_test": _inference("test", "hypotheses"),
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


class LgbmEvidence(ModelEvidence):
    candidate = Report("lgbm", {"lgbm_folds.csv": "lgbm_folds"}, "candidate", "test", "T060")
    candidate_files = "`ml_lgbm/lgbm_{val,test}.csv`, `ml_lgbm/lgbm_folds.csv`"
    reports = REPORTS
    inputs = (
        ("lgbm", "predictions_lgbm.meta.json"),
        ("lgbm", "lgbm_val.csv"),
        ("lgbm", "lgbm_test.csv"),
        ("lgbm", "lgbm_folds.csv"),
        ("ablation", "decision.json"),
    )

    def load(self) -> None:
        src = self.src
        self.meta = src.json("lgbm", "predictions_lgbm.meta.json")
        self.model, self.har_model = MODEL, self.meta["har_spec"]
        self.data_version, self.feature_set_version = self.meta["data_version"], self.meta["feature_set_version"]
        self.perf = {role: src.csv("lgbm", f"lgbm_{role}.csv") for role in ROLES}
        self.test = row(self.perf["test"], model=MODEL, fold="all")
        self.qlike = float(self.test["qlike"])
        self.fits = src.csv("lgbm", "lgbm_folds.csv")
        groups = src.csv("stability", "stability_test_groups.csv")
        self.groups = groups[groups["model"] == MODEL]
        self.calibration = row(src.csv("calibration", "calibration_hypotheses.csv"), hypothesis="H9")
        folds = src.csv("calibration", "calibration_folds.csv")
        self.calibration_folds = folds[(folds["model"] == MODEL) & (folds["method"] == "ols")]
        self.rank_stability = src.csv("importance", "importance_stability.csv").set_index("kind")
        self.stress = src.json("stability", "stress_window.json")

    def gate_numbers(self) -> dict[str, Any]:
        kpi = row(self.src.csv("inference", "inference_test_hypotheses.csv"), hypothesis="H7")
        p_har = float(row(self.src.csv("inference", "inference_test_dm.csv"), model=MODEL, ref=HAR)["p_less"])
        g = self.groups
        by_fold = g[(g["by"] == "fold") & (g["group"] != "all") & (g["ref"] == KPI_BASE)].set_index("group")["skill"]
        return {
            "kpi_skill": float(kpi["skill_vs_kpi_base"]),
            "dm_p_vs_har": p_har,
            "dm_p_vs_champion": {self.har_model: p_har},
            "worst_fold": str(by_fold.idxmin()),
            "worst_fold_skill": float(by_fold.min()),
        }

    def extra_lineage(self) -> dict[str, str]:
        return {"Mốc HAR-log": f"`{self.har_model}`"}

    def sections(self) -> dict[str, str]:
        cells = self.test
        no_scaling = "Feature không chuẩn hoá: cây quyết định không cần."
        return {
            "Giai đoạn dữ liệu train": self._training_period(),
            "Định nghĩa nhãn": label(self.cfg),
            "Lấy mẫu": sampling(self.cfg, cells["n_obs"], cells["n_sessions"]),
            "Tiền xử lý": preprocessing(self.cfg, self.src.snapshot_version, no_scaling),
            "Feature": self._features(),
            "Thuật toán và tham số": self._algorithm(),
            "Hiệu năng": performance(
                "Cổng đọc trên phần chấm; validation lạc quan vì tham số và feature được chọn trên đó (log T071 mục"
                " 1.2). Khoảng tin cậy: stationary bootstrap khối 5 phiên, 10.000 lần (T063).",
                self._performance("val"),
                self._performance("test"),
            ),
            "Hiệu chuẩn": self._calibration(),
            "Giải thích mô hình": self._explanation(),
            "Độ bền": self._robustness(),
            "Hạn chế": self._limits(),
        }

    def _training_period(self) -> str:
        t, day, calendar = self.cfg.training, self.src.day, self.src.calendar
        folds = {f.name: f for f in self.src.folds}
        rows = []
        for _, r in self.fits.iterrows():
            f = folds[r["fold"]]
            train, test = (
                f"{day(a)} – {day(b)}" for a, b in ((f.train_start, f.train_end), (f.test_start, f.test_end))
            )
            rows.append([f.name, train, test, num(r["n_train"], 0), num(r["best_iter"], 0)])
        last = [f for f in self.src.folds if f.role == "test"][-1]
        return "\n".join(
            [
                f"Walk-forward {t.val_folds} fold validation + {t.folds} fold chấm, mỗi fold {t.fold_days} phiên; cửa"
                f" sổ train cuộn {t.years} năm, cách phần chấm {self.cfg.horizon_days} phiên. Lịch có dữ liệu từ"
                f" {day(0)} tới {day(len(calendar) - 1)}.",
                "",
                table(["Fold", "Train", "Chấm", "Ô train", "Số cây"], rows, "lllrr"),
                "",
                f"Model ghi trong run ứng viên là bản fit ở fold chấm cuối ({last.name}): train"
                f" {day(last.train_start)} – {day(last.train_end)}.",
            ]
        )

    def _features(self) -> str:
        chosen = self.src.json("ablation", "decision.json")
        return "\n".join(
            [
                f"Bộ `{self.feature_set_version}`: {len(self.meta['features'])} feature, tính point-in-time từ nến"
                " ngày (ADR-0013 mục 4).",
                "",
                table(["Nhóm", "Feature"], [[f"`{g}`", names(cols)] for g, cols in GROUPS_V1.items()], "ll"),
                "",
                f"Chọn bộ feature (T062): thử {chosen['family']} thay đổi trên 6 fold validation, luật ghi trước"
                f" (Holm–Bonferroni {pct(chosen['alpha'], 0, sign=False)}); {len(chosen['accepted'])} thay đổi được"
                f" nhận, giữ `{chosen['chosen']}`.",
            ]
        )

    def _algorithm(self) -> str:
        lc, raw = self.cfg.lgbm, self.meta["lgbm"]
        params = ast.literal_eval(raw) if isinstance(raw, str) else raw  # meta ghi str(dict)
        rows = [[f"`{k}`", f"`{v}`"] for k, v in params.items() if k != "verbose"]
        trees = self.fits.loc[self.fits["fold"].str.startswith("test"), "best_iter"]
        return "\n".join(
            [
                "LightGBM, `objective = gamma` trên y² (½ deviance Gamma = QLIKE, ADR-0013 mục 1). Tham số cây chọn ở"
                " T061 trên 6 fold validation; early stopping trên"
                f" {lc.es_sessions} phiên cuối cửa sổ train (dừng sau {lc.early_stopping_rounds} vòng không cải thiện,"
                f" trần {lc.max_rounds} cây), rồi fit lại cả cửa sổ với số cây tốt nhất. Số cây ở 6 fold chấm:"
                f" {num(trees.min(), 0)}–{num(trees.max(), 0)}.",
                "",
                table(["Tham số", "Giá trị"], rows, "ll"),
            ]
        )

    def _performance(self, role: str) -> dict[str, str]:
        csv, perf = self.src.csv, self.perf[role]
        p = row(perf, model=MODEL, fold="all")
        q = {ref: num(row(perf, model=ref, fold="all")["qlike"], 4) for ref in (KPI_BASE, HAR)}
        ci = csv("inference", f"inference_{role}_ci.csv")
        dm = row(csv("inference", f"inference_{role}_dm.csv"), model=MODEL, ref=HAR)
        stocks = row(csv("inference", f"inference_{role}_stocks_summary.csv"), model=MODEL, ref=HAR)
        mcs = csv("inference", f"inference_{role}_mcs.csv")
        kept = mcs[(mcs["set"] == "all") & mcs["in_mcs"]]["model"]
        return {
            "Ô / phiên": f"{num(p['n_obs'], 0)} / {num(p['n_sessions'], 0)}",
            "QLIKE": num(p["qlike"], 4),
            f"QLIKE `{KPI_BASE}` / HAR-log": f"{q[KPI_BASE]} / {q[HAR]}",
            f"Skill so với `{KPI_BASE}` [KTC 95 %]": skill_ci(row(ci, model=MODEL, ref=KPI_BASE)),
            "Skill so với naive thô": pct(p["skill_qlike_vs_naive"]),
            "Skill so với HAR-log [KTC 95 %]": skill_ci(row(ci, model=MODEL, ref=HAR)),
            "DM một phía so với HAR-log, p": pval(dm["p_less"]),
            f"MAE (σ ngày); skill MAE so với `{KPI_BASE}`": f"{num(p['mae'], 5)}; {pct(p[f'skill_mae_vs_{KPI_BASE}'])}",
            "Spearman theo ngày / precision@top 10 %": (
                f"{num(p['spearman_daily'], 3)} / {num(p['precision_top10'], 3)}"
            ),
            "Mã thắng / thua HAR-log có ý nghĩa": (
                f"{pct(stocks['share_win_sig'], 1, sign=False)} / {pct(stocks['share_loss_sig'], 1, sign=False)} trên"
                f" {num(stocks['n_stocks'], 0)} mã"
            ),
            "Model Confidence Set 90 %": names(kept) or "–",
        }

    def _calibration(self) -> str:
        c, folds = self.calibration, self.calibration_folds
        ratio = folds.loc[folds["frame"] == "test", "ratio"]
        rows = [
            ["b (OLS, Driscoll–Kraay) [KTC 95 %]", slope_ci(c)],
            ["b (GLS) [KTC 95 %]", slope_ci(c, "gls_b")],
            ["Wald a = 0, b = 1 (OLS), p", pval(c["wald_p"])],
            ["mean(y²) / mean(σ̂²)", num(c["ratio"], 3)],
            ["Tỉ số theo fold chấm", f"{num(ratio.min(), 3)} – {num(ratio.max(), 3)}"],
        ]
        verdict = f"{'chấp nhận' if c['accepted'] else 'bác bỏ'}{', vững' if c['solid'] else ', không vững'}"
        return "\n".join(
            [
                "Hồi quy Mincer–Zarnowitz trên phương sai, y² = a + b · σ̂² (T065, phần chấm):",
                "",
                table(["Thước đo", "Giá trị"], rows, "lr"),
                "",
                f"H9: {verdict}. Tỉ số dưới 1 nghĩa là trung bình dự báo cao hơn biến động thực hiện. Thước đo xếp hạng"
                " (Spearman theo phiên, mục Hiệu năng) không đổi khi dự báo bị nhân với một hằng số.",
            ]
        )

    def _explanation(self) -> str:
        features = self.src.csv("importance", "importance_feature.csv").head(5)
        groups = self.src.csv("importance", "importance_group.csv")
        top = [
            [f"`{r['name']}`", pct(r["mean"], 2), pct(r["min_fold"], 2), f"{int(r['n_folds_top'])}/6"]
            for _, r in features.iterrows()
        ]
        by_group = [[f"`{r['name']}`", pct(r["mean"], 1), pct(r["refit_drop"], 2)] for _, r in groups.iterrows()]
        w, p = self.rank_stability["kendall_w"], self.rank_stability["kendall_p"]
        return "\n".join(
            [
                "Permutation importance trên mô hình đã fit, đo trên 6 fold chấm: QLIKE tăng bao nhiêu % khi xáo một"
                " feature (hoặc cả nhóm, cùng một hoán vị dòng), 10 lần xáo mỗi fold (T067).",
                "",
                table(["Feature", "TB 6 fold", "Fold thấp nhất", "Số fold trong top 5"], top, "lrrr"),
                "",
                table(["Nhóm", "TB 6 fold", "Bỏ rồi fit lại (T062)"], by_group, "lrr"),
                "",
                f"- Thứ hạng giữa fold: Kendall W {num(w['feature'], 3)} (p {pval(p['feature'])}); theo nhóm W"
                f" {num(w['group'], 3)}.",
                "- Importance xáo đo mức mô hình **dựa vào** feature, không phải nhân quả hay mức cần thiết; feature"
                " biến động tương quan mạnh nên đọc theo nhóm và đối chiếu cột bỏ rồi fit lại (Hooker, Mentch & Zhou"
                " 2021).",
            ]
        )

    def _skills_by(self, by: str) -> list[list[str]]:
        g = self.groups[self.groups["by"] == by]
        return [
            ["gộp" if name == "all" else name, *(skill_ci(row(g, group=name, ref=ref)) for ref in (KPI_BASE, HAR))]
            for name in g["group"].drop_duplicates()
        ]

    def _robustness(self) -> str:
        day, first, last = self.src.day, int(self.stress["start_sess"]), int(self.stress["end_sess"])
        g = self.src.csv("stability", "stability_stress_groups.csv")
        g = g[(g["by"] == "fold") & (g["model"] == MODEL)]
        vs_base, vs_har = (skill_ci(row(g, group="all", ref=ref)) for ref in (KPI_BASE, HAR))
        refs = [f"So với `{KPI_BASE}`", "So với HAR-log"]
        return "\n".join(
            [
                "Theo fold chấm (skill QLIKE [KTC 95 %], T064):",
                "",
                table(["Fold", *refs], self._skills_by("fold"), "lrr"),
                "",
                "Theo sàn:",
                "",
                table(["Sàn", *refs], self._skills_by("exchange"), "lrr"),
                "",
                f"Cửa sổ stress {day(first)} – {day(last)}: khối {last - first + 1} phiên có biến động thị trường 20"
                " phiên (`mkt_cc20`) trung bình cao nhất, cấu hình giữ cố định, chỉ để báo cáo (T064):"
                f" so với `{KPI_BASE}` {vs_base}, so với HAR-log {vs_har}.",
            ]
        )

    def _shock_limit(self) -> str:
        """Fold tệ nhất của cửa sổ stress: ngày, skill, dự báo thấp hơn thực hiện bao nhiêu lần."""
        h8 = row(self.src.csv("stability", "stability_hypotheses.csv"), hypothesis="H8")
        fold, days = str(h8[f"stress_worst_fold_vs_{KPI_BASE}"]), self.cfg.training.fold_days
        first = int(self.stress["start_sess"]) + int(fold.removeprefix("stress")) * days
        ratio = float(row(self.calibration_folds, fold=fold)["ratio"])
        return (
            f"- **Tháng sốc.** Fold stress tệ nhất ({self.src.day(first)} – {self.src.day(first + days - 1)}): skill so"
            f" với `{KPI_BASE}` {pct(h8[f'stress_worst_fold_skill_vs_{KPI_BASE}'])}, so với naive thô"
            f" {pct(h8['stress_worst_fold_skill_vs_naive'])}; biến động thực hiện gấp {num(ratio, 2)} lần dự báo"
            " (mean(y²)/mean(σ̂²)). Cổng không xét cửa sổ này (ghi trước ở T064)."
        )

    def _rank_limit(self) -> str:
        """Bao nhiêu feature đầu bảng nằm trong top ở mọi fold (T067 mục 1.6); từ hạng kế tiếp thì không vững."""
        s = self.rank_stability.loc["feature"]
        in_top = self.src.csv("importance", "importance_feature.csv")["n_folds_top"] == int(s["kendall_m"])
        steady = int(in_top.cummin().sum())
        return (
            f"- **Giải thích:** {steady} feature đứng đầu nằm trong top {int(s['top'])} ở mọi fold; thứ hạng từ hạng"
            f" {steady + 1} trở xuống không ổn định (Spearman cặp nhỏ nhất {num(s['spearman_pairs_min'], 2)})."
        )

    def _limits(self) -> str:
        c = self.calibration
        out = [self._shock_limit()]
        if not bool(c["solid"]):
            out.append(
                f"- **Mức dự báo trôi.** H9 không vững: KTC của b tới {num(c['b_ci_hi'], 3)}, Wald p"
                f" {pval(c['wald_p'])}; tỉ số mean(y²)/mean(σ̂²) trên phần chấm {num(c['ratio'], 3)}. Dùng cho xếp hạng"
                " tin cậy hơn dùng mức."
            )
        pairs = self.src.csv("ranking", "ranking_pairs.csv")
        p_ewma = float(row(pairs, a=MODEL, b="ewma", metric="spearman", frame="test")["p_greater"])
        if p_ewma >= self.cfg.governance.alpha:
            out.append(f"- **Xếp hạng so với EWMA:** hơn chưa có ý nghĩa (Spearman, p một phía {pval(p_ewma)}; T066).")
        stocks = row(self.src.csv("inference", "inference_test_stocks_summary.csv"), model=MODEL, ref=HAR)
        out += [
            self._rank_limit(),
            f"- **Từng mã:** {pct(stocks['share_loss_sig'], 1, sign=False)} số mã thua HAR-log có ý nghĩa, ngang mức"
            f" nền {pct(stocks['alpha'], 0, sign=False)} của kiểm định.",
            sample_size_limit(self.test["n_sessions"]),
            *data_source_limit(self.cfg),
        ]
        return "\n".join(out)
