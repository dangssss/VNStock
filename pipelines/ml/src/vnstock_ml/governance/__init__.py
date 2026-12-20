"""Governance (T071; ADR-0013 mục 5, 6): cổng duyệt dạng policy-as-code và model card tự sinh.

Cổng không promote. Kết quả chỉ nói một ứng viên đã đủ điều kiện mở PR promote hay chưa (ADR-0013 mục 11).
"""

from vnstock_ml.governance.model_card import REQUIRED_SECTIONS, missing_sections, parse_sections
from vnstock_ml.governance.policy import (
    FAIL,
    NA,
    PASS,
    REQUIRED_REPORTS,
    Check,
    GateInput,
    GateResult,
    RegistryState,
    ReportRef,
    evaluate,
)

__all__ = [
    "FAIL",
    "NA",
    "PASS",
    "REQUIRED_REPORTS",
    "REQUIRED_SECTIONS",
    "Check",
    "GateInput",
    "GateResult",
    "RegistryState",
    "ReportRef",
    "evaluate",
    "missing_sections",
    "parse_sections",
]
