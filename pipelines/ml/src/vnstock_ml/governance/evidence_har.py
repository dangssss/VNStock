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

import re
from dataclasses import replace
from functools import cached_property
from typing import Any

import pandas as pd

from vnstock_ml.governance.evidence import ModelEvidence, Report
from vnstock_ml.governance.evidence_lgbm import HAR, MODEL, REPORTS, ROLES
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
from vnstock_ml.modeling.baselines import HAR_REGRESSORS, KPI_BASE
from vnstock_ml.tracking.registry import load_model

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
    "inference_val": replace(REPORTS["inference_val"], run_model=MODEL),
    "inference_test": replace(REPORTS["inference_test"], run_model=MODEL),
    "calibration": Report(
        "calibration",
        {"calibration_mz.csv": "mz", "calibration_folds.csv": "folds"},
        "calibration",
        "test",
        "T065",
        MODEL,
    ),
    "ranking": replace(REPORTS["ranking"], run_model=MODEL),
}


def har_snapshot(client, run_id: str) -> dict | None:
    """Hệ số của lần fit cuối, đọc từ model pyfunc đã log trong run (``HarModel``); không có model → ``None``."""
    exp_id = client.get_run(run_id).info.experiment_id
    models = list(client.search_logged_models([exp_id], filter_string=f"source_run_id = '{run_id}'"))
    if len(models) != 1:
        return None
    m = load_model(models[0].model_id)
    return {
        "beta": [float(b) for b in m.beta],
        "c": float(m.c),
        "fit_session": f"{pd.Timestamp(m.fit_session):%d/%m/%Y}",
        "model_id": models[0].model_id,
    }


def fold_skills(by_fold: pd.DataFrame) -> pd.DataFrame:
    """Bảng theo fold của T052 → QLIKE của HAR-log, của mốc và skill ``1 − q / q_mốc`` cho từng fold (bỏ ``all``)."""
    q = by_fold[by_fold["fold"] != "all"].pivot(index="fold", columns="model", values="qlike")
    out = pd.DataFrame({"qlike": q[HAR], "qlike_ref": q[KPI_BASE]})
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


class HarEvidence(ModelEvidence):
    """HAR-log ở chế độ champion đầu tiên."""

    candidate = Report("baselines", {"baselines_universe_test.csv": "summary"}, "baseline", "test", "T052")
    candidate_files = "`ml_baselines/baselines_universe_{val,test}.csv`, `…_by_fold.csv`, `har_grid_val.csv`"
    reports = REPORTS_HAR
    inputs = (("baselines", "predictions.meta.json"),)

    def load(self) -> None:
        src = self.src
        meta = src.json("baselines", "predictions.meta.json")
        self.model = self.har_model = meta["har_spec"]
        self.data_version, self.feature_set_version = meta["data_version"], meta["feature_set_version"]
        self.perf = {r: src.csv("baselines", f"baselines_universe_{r}.csv") for r in ROLES}
        self.by_fold = {r: src.csv("baselines", f"baselines_universe_{r}_by_fold.csv") for r in ROLES}
        self.test = row(self.perf["test"], model=HAR, fold="all")
        self.qlike = float(self.test["qlike"])
        self.dm = {r: src.csv("inference", f"inference_{r}_dm.csv") for r in ROLES}
        self.ci = {r: src.csv("inference", f"inference_{r}_ci.csv") for r in ROLES}
        self.stocks = {r: src.csv("inference", f"inference_{r}_stocks_summary.csv") for r in ROLES}
        self.mcs = {r: src.csv("inference", f"inference_{r}_mcs.csv") for r in ROLES}
        self.mz = src.csv("calibration", "calibration_mz.csv")
        window = re.search(r"_w(\d+)$", self.model)
        self.window = int(window.group(1)) if window else None
        self.window_text = f"{self.window} phiên" if window else "mở rộng từ đầu dữ liệu"

    def gate_numbers(self) -> dict[str, Any]:
        worst = float(self.test["worst_fold_skill_vs_base"])
        return {
            "kpi_skill": float(self.test[f"skill_qlike_vs_{KPI_BASE}"]),
            "dm_p_vs_har": None,
            "worst_fold": worst_fold(self.by_fold["test"], worst),
            "worst_fold_skill": worst,
            "first_champion": True,
        }

    @cached_property
    def snapshot(self) -> dict | None:
        """Hệ số của lần fit cuối; ``None`` khi không đọc được model đã log. Chỉ gọi sau khi đã tìm run ứng viên."""
        return None if self.run is None else har_snapshot(self.src.client, self.run["run_id"])

    def extra_lineage(self) -> dict[str, str]:
        return {"Model đã log": f"`{self.snapshot['model_id']}`" if self.snapshot else "–"}

    def extra_info(self) -> dict[str, Any]:
        return {"snapshot": self.snapshot}

    def _mz(self, frame: str, method: str = "ols") -> pd.Series:
        return row(self.mz, model=HAR, method=method, frame=frame)

    def _stress_rank(self) -> pd.Series:
        """Xếp hạng của HAR-log so với naive trong cửa sổ stress."""
        pairs = self.src.csv("ranking", "ranking_pairs.csv")
        return row(pairs, a=HAR, b="naive", metric="spearman", frame="stress")

    def sections(self) -> dict[str, str]:
        cfg, cells = self.cfg, self.test
        log_input = (
            f"Đầu vào HAR chặn dưới ở {num(cfg.label_floor, 3)} rồi lấy log. Không chuẩn hoá: hệ số tự co giãn theo đơn"
            " vị."
        )
        return {
            "Giai đoạn dữ liệu train": self._training_period(),
            "Định nghĩa nhãn": label(cfg),
            "Lấy mẫu": sampling(cfg, cells["n_obs"], cells["n_sessions"]),
            "Tiền xử lý": preprocessing(cfg, self.src.snapshot_version, log_input),
            "Feature": (
                f"HAR-log dùng 3 trong các feature của bộ `{self.feature_set_version}`: {names(HAR_REGRESSORS)}, tức"
                " biến động close-to-close 5, 20, 60 phiên (tầng tuần, tháng, quý của Corsi 2009), lấy log. Không dùng"
                " tầng 1 phiên: |r| ngày bằng 0 ở phiên không khớp nên log không xác định (T052)."
            ),
            "Thuật toán và tham số": self._algorithm(),
            "Hiệu năng": performance(
                "Cổng đọc trên phần chấm; biến thể HAR được chọn trên validation (log T071 mục 1.2). Khoảng tin cậy:"
                " stationary bootstrap khối 5 phiên, 10.000 lần (T063). HAR mức không thuộc lưới chọn của ADR-0013 mục"
                " 5, in để so.",
                self._performance("val"),
                self._performance("test"),
            ),
            "Hiệu chuẩn": self._calibration(),
            "Giải thích mô hình": self._explanation(),
            "Độ bền": self._robustness(),
            "Hạn chế": self._limits(),
        }

    def _training_period(self) -> str:
        h, t, day = self.cfg.horizon_days, self.cfg.training, self.src.day
        rows = []
        for f in self.src.folds:
            last = f.test_start - h - 1
            first = max(0, last - self.window + 1) if self.window else 0
            rows.append([f.name, f"{day(f.test_start)} – {day(f.test_end)}", f"{day(first)} – {day(last)}"])
        snap = self.snapshot
        logged = (
            f"Model ghi trong run ứng viên là ảnh chụp hệ số của lần fit tại phiên {snap['fit_session']} (phiên chấm"
            " cuối). Job hằng ngày (M5) fit lại trên cửa sổ mới rồi chấm, như cách chấm walk-forward."
            if snap
            else "Không đọc được model đã log trong run (chạy không MLflow): thiếu ảnh chụp hệ số."
        )
        return "\n".join(
            [
                f"HAR-log fit lại **mỗi phiên** t trên cửa sổ cuộn {self.window_text} kết thúc tại t − {h} − 1 (bỏ {h}"
                " phiên cuối vì nhãn của chúng chưa biết lúc t), chỉ trên ô thuộc universe và có nhãn (ADR-0013 mục"
                f" 5). Walk-forward {t.val_folds} fold validation + {t.folds} fold chấm, mỗi fold {t.fold_days} phiên."
                f" Lịch có dữ liệu từ {day(0)} tới {day(len(self.src.calendar) - 1)}.",
                "",
                table(["Fold", "Phiên chấm", "Cửa sổ fit của phiên chấm đầu tiên"], rows, "lll"),
                "",
                logged,
            ]
        )

    def _algorithm(self) -> str:
        t, spec, snap = self.cfg.training, self.model, self.snapshot
        grid = self.src.csv("baselines", "har_grid_val.csv")
        grid = grid[grid["model"].str.startswith("harlog_")].sort_values("qlike")
        top = [
            [f"`{r['model']}`" + (" ← chọn" if r["model"] == spec else ""), num(r["qlike"], 4)]
            for _, r in grid.head(5).iterrows()
        ]
        params = [
            ["Biến thể", f"`{spec}`"],
            ["Gộp mọi mã", "có" if "_pool_" in spec else "không (từng mã)"],
            ["Ước lượng", "WLS khả thi (FGLS, Wooldridge mục 8.4)" if "_wls_" in spec else "OLS"],
            ["Cửa sổ", self.window_text],
            ["Fit lại", "mỗi phiên"],
        ]
        out = [
            "Hồi quy log-HAR (Corsi 2009): ln y = b0 + b1 · ln cc5 + b2 · ln cc20 + b3 · ln cc60 + e. Đổi về phương"
            " sai: σ̂² = c · exp(2 · x'b), với c = mean(exp(2e)) trên cửa sổ fit (smearing, Duan 1983).",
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
            coef = [[num(v, 4) for v in (*snap["beta"], snap["c"])]]
            out += [
                "",
                f"Hệ số của lần fit cuối (phiên {snap['fit_session']}):",
                "",
                table(["b0", "b1 (cc5)", "b2 (cc20)", "b3 (cc60)", "c"], coef, "rrrrr"),
            ]
        return "\n".join(out)

    def _performance(self, role: str) -> dict[str, str]:
        perf, ci = self.perf[role], self.ci[role]
        p = row(perf, model=HAR, fold="all")
        q = {m: num(row(perf, model=m, fold="all")["qlike"], 4) for m in (KPI_BASE, "har_lvl")}
        dm = row(self.dm[role], model=HAR, ref=KPI_BASE)
        stocks = row(self.stocks[role], model=HAR, ref=KPI_BASE)
        mcs = self.mcs[role]
        kept = mcs[(mcs["set"] == "baselines") & mcs["in_mcs"]]["model"]
        return {
            "Ô / phiên": f"{num(p['n_obs'], 0)} / {num(p['n_sessions'], 0)}",
            "QLIKE": num(p["qlike"], 4),
            f"QLIKE `{KPI_BASE}` / HAR mức (chỉ để so)": f"{q[KPI_BASE]} / {q['har_lvl']}",
            f"Skill so với `{KPI_BASE}` [KTC 95 %]": skill_ci(row(ci, model=HAR, ref=KPI_BASE)),
            f"DM một phía so với `{KPI_BASE}`, p": pval(dm["p_less"]),
            "Skill so với naive thô": pct(p["skill_qlike_vs_naive"]),
            "Skill so với `ewma_cal` [KTC 95 %]": skill_ci(row(ci, model=HAR, ref="ewma_cal")),
            f"MAE (σ ngày); skill MAE so với `{KPI_BASE}`": f"{num(p['mae'], 5)}; {pct(p[f'skill_mae_vs_{KPI_BASE}'])}",
            "Spearman theo ngày / precision@top 10 %": (
                f"{num(p['spearman_daily'], 3)} / {num(p['precision_top10'], 3)}"
            ),
            f"Mã thắng / thua `{KPI_BASE}` có ý nghĩa": (
                f"{pct(stocks['share_win_sig'], 1, sign=False)} / {pct(stocks['share_loss_sig'], 1, sign=False)} trên"
                f" {num(stocks['n_stocks'], 0)} mã"
            ),
            "Model Confidence Set 90 % trong nhóm mốc": names(kept) or "–",
        }

    def _calibration(self) -> str:
        rows = []
        for frame, title in (("val", "Validation"), ("test", "Chấm"), ("stress", "Cửa sổ stress")):
            o = self._mz(frame)
            gls = self._mz(frame, "gls")
            rows.append([title, slope_ci(o), slope_ci(gls), pval(o["wald_p"]), num(o["ratio"], 3)])
        f = self.src.csv("calibration", "calibration_folds.csv")
        f = f[(f["model"] == HAR) & (f["method"] == "ols") & (f["frame"] == "test")]
        alpha = self.cfg.governance.alpha
        verdict = "không bác bỏ" if self._mz("test")["wald_p"] >= alpha else "bác bỏ"
        header = ["Phần", "b (OLS) [KTC 95 %]", "b (GLS) [KTC 95 %]", "Wald a = 0, b = 1, p", "mean(y²)/mean(σ̂²)"]
        return "\n".join(
            [
                "Hồi quy Mincer–Zarnowitz trên phương sai, y² = a + b · σ̂² (T065; OLS sai số Driscoll–Kraay, và GLS):",
                "",
                table(header, rows, "lrrrr"),
                "",
                f"Trên phần chấm, Wald {verdict} hiệu chuẩn đúng ở mức {pct(alpha, 0, sign=False)}. Tỉ số theo fold"
                f" chấm: {num(f['ratio'].min(), 3)} – {num(f['ratio'].max(), 3)}; b theo fold {num(f['b'].min(), 3)} –"
                f" {num(f['b'].max(), 3)}.",
            ]
        )

    def _explanation(self) -> str:
        if not (snap := self.snapshot):
            return "Mô hình tuyến tính trên log; không đọc được hệ số (chạy không MLflow)."
        slopes = snap["beta"][1:]
        total = sum(slopes)
        tiers = ("tuần (`cc5`)", "tháng (`cc20`)", "quý (`cc60`)")
        rows = [[t, num(b, 4), pct(b / total, 1, sign=False)] for t, b in zip(tiers, slopes, strict=True)]
        return "\n".join(
            [
                "Mô hình tuyến tính trên log nên hệ số là độ co giãn: ∂ ln σ̂ / ∂ ln cc = b. Tại lần fit cuối"
                f" ({snap['fit_session']}):",
                "",
                table(["Tầng", "Hệ số", "Phần trong tổng b1 + b2 + b3"], rows, "lrr"),
                "",
                f"Tổng b1 + b2 + b3 = {num(total, 3)}: σ̂ tăng khoảng {num(total, 2)} % khi cả ba tầng cùng tăng 1 %"
                " (dưới 1 là biến động quay về mức dài hạn).",
            ]
        )

    def _robustness(self) -> str:
        rows = [
            [fold, num(r["qlike"], 4), num(r["qlike_ref"], 4), pct(r["skill"])]
            for role in ROLES
            for fold, r in fold_skills(self.by_fold[role]).iterrows()
        ]
        rank, mz = self._stress_rank(), self._mz("stress")
        return "\n".join(
            [
                f"Theo fold (bảng theo fold của T052; skill = 1 − QLIKE / QLIKE `{KPI_BASE}`):",
                "",
                table(["Fold", "QLIKE HAR-log", f"QLIKE `{KPI_BASE}`", "Skill"], rows, "lrrr"),
                "",
                "Cửa sổ stress (T064 chọn, chỉ báo cáo): xếp hạng so với naive, Spearman theo phiên"
                f" {num(rank['mean_a'], 3)} so với {num(rank['mean_b'], 3)} (p một phía {pval(rank['p_greater'])});"
                f" Mincer–Zarnowitz b {num(mz['b'], 3)}, Wald p {pval(mz['wald_p'])}. Theo sàn: chưa đo cho HAR-log"
                " (T064 chỉ đo LightGBM).",
            ]
        )

    def _behind_lgbm(self) -> list[str]:
        """Hạn chế "thua ứng viên ML", chỉ khi LightGBM thắng có ý nghĩa."""
        dm = row(self.dm["test"], model=MODEL, ref=HAR)
        if dm["p_less"] >= self.cfg.governance.alpha:
            return []
        mcs = self.mcs["test"]
        kept = mcs[(mcs["set"] == "all") & mcs["in_mcs"]]["model"]
        gain = skill_ci(row(self.ci["test"], model=MODEL, ref=HAR))
        return [
            f"- **Thua ứng viên ML trên phần chấm:** LightGBM tốt hơn {gain} (DM p {pval(dm['p_less'])}); Model"
            f" Confidence Set 90 % trên mọi mô hình chỉ giữ {names(kept)}. HAR-log giữ champion tới khi ứng viên qua"
            " cổng và chấm bóng (ADR-0013 mục 5, 11)."
        ]

    def _behind_level_har(self) -> list[str]:
        """Hạn chế "HAR mức thấp hơn trên phần chấm", chỉ khi đúng là thấp hơn."""
        q = {(m, r): float(row(self.perf[r], model=m, fold="all")["qlike"]) for m in (HAR, "har_lvl") for r in ROLES}
        if q["har_lvl", "test"] >= q[HAR, "test"]:
            return []
        p = float(row(self.mcs["test"], model=HAR, set="baselines")["mcs_pvalue"])
        return [
            f"- **HAR mức thấp hơn trên phần chấm:** QLIKE {num(q['har_lvl', 'test'], 4)} so với"
            f" {num(q[HAR, 'test'], 4)}; Model Confidence Set 90 % của nhóm mốc giữ cả hai (p của HAR-log {pval(p)})."
            f" Trên validation, nơi chọn mô hình, HAR-log tốt hơn ({num(q[HAR, 'val'], 4)} so với"
            f" {num(q['har_lvl', 'val'], 4)}); HAR mức không thuộc lưới chọn của ADR-0013 mục 5."
        ]

    def _shock_limit(self) -> list[str]:
        alpha, rank, mz = self.cfg.governance.alpha, self._stress_rank(), self._mz("stress")
        found = []
        if rank["p_greater"] >= alpha:
            found.append(f"xếp hạng không hơn naive có ý nghĩa (Spearman, p {pval(rank['p_greater'])})")
        if mz["wald_p"] < alpha:
            found.append(f"hiệu chuẩn lệch (b {num(mz['b'], 3)}, Wald p {pval(mz['wald_p'])})")
        return ["- **Tháng sốc:** trong cửa sổ stress, " + "; ".join(found) + "."] if found else []

    def _limits(self) -> str:
        stocks = row(self.stocks["test"], model=HAR, ref=KPI_BASE)
        return "\n".join(
            [
                *self._behind_lgbm(),
                *self._behind_level_har(),
                *self._shock_limit(),
                f"- **Từng mã:** {pct(stocks['share_loss_sig'], 1, sign=False)} số mã thua `{KPI_BASE}` có ý nghĩa (mức"
                f" nền của kiểm định {pct(stocks['alpha'], 0, sign=False)}).",
                "- **Hệ số theo thời gian chưa lưu vào run:** run chỉ giữ ảnh chụp hệ số của lần fit cuối; độ ổn định"
                " hệ số giữa các phiên chưa có trong báo cáo.",
                "- **Theo sàn:** chưa đo cho HAR-log.",
                sample_size_limit(self.test["n_sessions"]),
                *data_source_limit(self.cfg),
            ]
        )
