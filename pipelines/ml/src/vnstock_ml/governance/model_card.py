"""Model card tự sinh (task T071; notebook MLOps §52; ADR-0013 mục 5, 6).

Card có đủ 19 mục của notebook §52 (:data:`REQUIRED_SECTIONS`), theo đúng thứ tự, mỗi mục một heading
``## <số>. <tên>``.
Module này lo **khung** và **câu chữ cố định** (mục đích dùng, fairness, monitoring, train lại, fallback/rollback, lịch
sử duyệt: lấy từ ADR-0013 mục 6, 7, 9, 11). Phần **có số** do :mod:`vnstock_ml.governance.evidence` sinh từ bảng của
T060–T067, nên card không có số chép tay.

Cổng (:mod:`vnstock_ml.governance.policy`, luật G1) đọc lại card bằng :func:`missing_sections`: mục thiếu hoặc rỗng là
trượt. Kết quả cổng và bảng nguồn số liệu được nối vào **sau** khi chạy cổng (:func:`with_gate`); hai mục này không
thuộc 19 mục bắt buộc.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from vnstock_ml.config import MLConfig

#: 19 mục của notebook §52, theo thứ tự (tên tiếng Việt dùng làm heading).
REQUIRED_SECTIONS: tuple[str, ...] = (
    "Mục tiêu nghiệp vụ",
    "Chủ model",
    "Mục đích dùng và ngoài phạm vi",
    "Giai đoạn dữ liệu train",
    "Định nghĩa nhãn",
    "Lấy mẫu",
    "Tiền xử lý",
    "Feature",
    "Thuật toán và tham số",
    "Hiệu năng",
    "Hiệu chuẩn",
    "Giải thích mô hình",
    "Hạn chế",
    "Fairness",
    "Độ bền",
    "Ngưỡng monitoring",
    "Điều kiện train lại",
    "Fallback và rollback",
    "Lịch sử duyệt",
)

_HEADING = re.compile(r"^## (?:\d+\.\s+)?(.+?)\s*$", re.MULTILINE)


# --- định dạng số kiểu Việt Nam (dấu phẩy thập phân, dấu chấm hàng nghìn) ---------------------------------------------


def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def num(x, nd: int = 3) -> str:
    """``0.58436`` → ``0,584``; ``31950`` (nd=0) → ``31.950``."""
    if _bad(x):
        return "–"
    s = f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return s.replace("-", "−")


def pct(x, nd: int = 1, sign: bool = True) -> str:
    """``0.2596`` → ``+26,0 %``."""
    if _bad(x):
        return "–"
    s = f"{x * 100:{'+' if sign else ''}.{nd}f} %".replace(".", ",")
    return s.replace("-", "−")


def pval(x) -> str:
    """p-value: 4 chữ số; nhỏ hơn 1e−4 thì ghi dạng mũ."""
    if _bad(x):
        return "–"
    if x < 1e-4:
        m, e = f"{x:.1e}".split("e")
        return f"{m.replace('.', ',')} · 10^{int(e)}"
    return f"{x:.4f}".replace(".", ",")


def table(header: Sequence[str], rows: Iterable[Sequence[str]], align: str | None = None) -> str:
    """Bảng markdown; ``align``: chuỗi ``l``/``r`` theo cột (mặc định cột đầu trái, còn lại phải)."""
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---" if a == "l" else "---:" for a in align]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


# --- khung card -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CardContext:
    """Đầu vào của :func:`render`: thông tin đầu card + nội dung markdown của từng mục (khóa = tên mục)."""

    model: str
    title: str
    generated: str
    lineage: Mapping[str, str]
    sections: Mapping[str, str]


def fixed_sections(cfg: MLConfig, *, model: str, har_model: str, first_champion: bool = False) -> dict[str, str]:
    """Các mục không có số đo: lấy từ cấu hình và ADR-0013 (mục 6, 7, 9, 11).

    ``first_champion``: card của lần đăng ký champion đầu tiên (HAR-log, ADR-0013 mục 5): chưa có ``@previous``.
    """
    gov, mon = cfg.governance, cfg.governance.monitoring
    if first_champion:
        rollback = (
            "- **Rollback** (ADR-0013 mục 6): champion đầu tiên nên chưa có `@previous`; `--rollback` từ chối và"
            f" predict dùng fallback ở trên. Khi một ứng viên ML qua cổng và được promote, `{model}` thành `@previous`."
        )
    else:
        rollback = (
            "- **Rollback** (ADR-0013 mục 6): `--rollback` trỏ `@champion` về `@previous`, không train lại. Khi"
            f" `{model}` được promote, champion đang chạy (`{har_model}`) thành `@previous`."
        )
    h = cfg.horizon_days
    return {
        "Mục tiêu nghiệp vụ": (
            f"Câu hỏi Q3 của hệ thống: mã nào có khả năng biến động mạnh trong {h} phiên tới. Model dự báo biến"
            " động thực"
            f" hiện {h} phiên của từng mã thanh khoản, mỗi ngày giao dịch; kết quả dùng để xếp hạng mã trên trang"
            " Dự báo"
            " và làm dải cảnh báo `ml_signal` trong speed layer (ADR-0013 mục 1, 7, 10)."
        ),
        "Chủ model": (
            f"`{gov.owner}` (cấu hình `ml.governance.owner`). Người duyệt promote: reviewer của PR promote theo"
            " ADR-0008; không ai promote trực tiếp vào registry."
        ),
        "Mục đích dùng và ngoài phạm vi": "\n".join(
            [
                f"- **Dùng cho:** xếp hạng mức biến động {h} phiên tới giữa các mã trong universe; ước lượng σ ngày"
                " (`sigma_1d`) cho luật cảnh báo vượt dải.",
                "- **Ngoài phạm vi:**",
                "  - dự báo chiều giá, khuyến nghị mua bán;",
                "  - mã ngoài universe thanh khoản (mục Lấy mẫu);",
                f"  - horizon khác {h} phiên;",
                "  - dùng trong phiên giao dịch thay cho dữ liệu realtime: model chấm theo lô sau phiên.",
            ]
        ),
        "Fairness": (
            "Không áp dụng: dữ liệu là giá và khối lượng giao dịch của mã chứng khoán, không có dữ liệu cá nhân hay"
            ' thuộc tính nhạy cảm (notebook §52 ghi "nếu phù hợp").'
        ),
        "Ngưỡng monitoring": "\n".join(
            [
                "Theo ADR-0013 mục 9, ngưỡng đọc từ `ml.governance.monitoring` (T082 dùng cùng chỗ):",
                "",
                table(
                    ["Lớp", "Tín hiệu", "Ngưỡng"],
                    [
                        [
                            "Drift",
                            "PSI từng feature và của `score` so với tập train",
                            f"{num(mon.psi_watch, 2)} theo dõi · {num(mon.psi_alert, 2)} cảnh báo",
                        ],
                        [
                            "Hiệu năng (nhãn trễ)",
                            f"QLIKE/MAE trượt {mon.live_window_sessions} phiên của champion, challenger, naive",
                            "chưa đặt ngưỡng (T082)",
                        ],
                        [
                            "Chất lượng dữ liệu",
                            "tỉ lệ thiếu, miền giá trị, độ tươi của feature ngày cuối",
                            "DQ gate fail → fallback (mục 7)",
                        ],
                        ["Nghiệp vụ", "số mã được chấm, số cảnh báo `ml_signal`/ngày", "chưa đặt ngưỡng (T082)"],
                    ],
                    "lll",
                ),
                "",
                "Chỉ cảnh báo khi drift đi kèm hiệu năng xấu đi, không cảnh báo vì một feature lệch đơn lẻ.",
            ]
        ),
        "Điều kiện train lại": (
            "DAG tuần `vnstock_ml_training`, hoặc khi monitoring báo hiệu năng xấu đi (ADR-0013 mục 11). Lần train lại"
            " chỉ tạo `@challenger`, **không bao giờ tự promote**: ứng viên → cổng này → chấm bóng ≥ 2 tuần → PR →"
            " `--promote`."
        ),
        "Fallback và rollback": "\n".join(
            [
                "- **Fallback** (ADR-0013 mục 7): không nạp được model hoặc DQ gate fail → chấm bằng naive"
                " `vol_20`, ghi"
                " `model_alias = fallback`; lỗi ML không dừng pipeline của lớp khác.",
                rollback,
            ]
        ),
        "Lịch sử duyệt": (
            "Card sinh lúc chạy cổng, trước mọi lần duyệt. Mỗi lần promote ghi lên tag của model version: `approval`"
            " (PR), `gate_run_id` (run cổng chứa card này), `promoted_at`; rollback ghi `retired_reason`. Lệnh"
            " `python -m vnstock_ml.train registry show` in lại lịch sử (T072)."
        ),
    }


def render(ctx: CardContext) -> str:
    """Card markdown: đầu card + 19 mục theo thứ tự của :data:`REQUIRED_SECTIONS` (mục không có nội dung để rỗng)."""
    head = [f"# Model card — {ctx.title}", ""]
    head += [f"- **{k}:** {v}" for k, v in {"Ngày sinh card": ctx.generated, **ctx.lineage}.items()]
    head += ["- Card sinh tự động bởi `python -m vnstock_ml.train governance`; không sửa tay số trong card.", ""]
    body = []
    for i, name in enumerate(REQUIRED_SECTIONS, start=1):
        body += [f"## {i}. {name}", "", ctx.sections.get(name, "").strip(), ""]
    return "\n".join(head + body).rstrip() + "\n"


def parse_sections(text: str) -> dict[str, str]:
    """Tên mục (heading ``##``, bỏ số thứ tự) → nội dung tới heading kế tiếp."""
    marks = list(_HEADING.finditer(text))
    out = {}
    for m, nxt in zip(marks, [*marks[1:], None], strict=True):
        out[m.group(1)] = text[m.end() : nxt.start() if nxt else len(text)].strip()
    return out


def missing_sections(text: str) -> list[str]:
    """Mục bắt buộc không có heading hoặc có heading mà rỗng."""
    s = parse_sections(text)
    return [name for name in REQUIRED_SECTIONS if not s.get(name, "").strip()]


def with_gate(card: str, gate, sources: Sequence[Sequence[str]]) -> str:
    """Nối kết quả cổng (``GateResult``) và bảng nguồn số liệu (báo cáo, file, run, commit) vào cuối card."""
    rows = [[c.code, c.rule, c.status, c.value, c.threshold, c.detail] for c in gate.checks]
    mode = " (chế độ champion đầu tiên)" if gate.first_champion else ""
    ref = "log T071 mục 1.3" + (
        "; bộ báo cáo của HAR-log và chế độ champion đầu tiên: log T072 mục 1.4" if gate.first_champion else ""
    )
    parts = [
        card.rstrip(),
        "",
        "## Kết quả cổng duyệt",
        "",
        f"**Quyết định: {gate.decision}**{mode}. Cổng không promote; cho qua nghĩa là đủ điều kiện mở PR promote"
        f" (ADR-0013 mục 6, 11). Luật và căn cứ: {ref}.",
        "",
        table(["Mã", "Luật", "Kết quả", "Giá trị", "Ngưỡng", "Ghi chú"], rows, "lllrrl"),
        "",
        "## Nguồn số liệu",
        "",
        "Mọi số trong card lấy từ các file dưới. Cột cuối: file trên đĩa so với bảng run đã ghi làm artifact (lọc"
        " theo frame của run, bỏ cột thời gian chạy, so tuyệt đối); cách xử lý rủi ro K10.",
        "",
        table(["Báo cáo", "Task", "File", "Run MLflow", "git_commit", "File ↔ bảng của run"], sources, "llllll"),
    ]
    return "\n".join(parts).rstrip() + "\n"
