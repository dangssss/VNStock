"""``data_version`` và snapshot tốt gần nhất (task T033; ADR-0013 mục 2).

``data_version`` trả lời câu "run này train trên dữ liệu nào?" bằng một chuỗi kiểm lại được:

- file Parquet (máy DS, file export gold): ``sha256:<64 hex>`` — hash nội dung file, nên cùng file → cùng hash, đổi một
  byte → hash khác, đổi tên file thì không đổi;
- bảng Delta trên lake: ``delta:gold.bars_1d@v<n>`` — phiên bản Delta, đọc lại đúng bản đó bằng time travel.

Định dạng khớp regex của tag ``data_version`` (``vnstock_ml.tracking``), nên ghi thẳng vào MLflow được.

Snapshot tốt gần nhất: mỗi lần dữ liệu qua DQ gate thì ghi lại (``last_good``). Khi lần sau gate fail, pipeline dừng
và báo snapshot tốt gần nhất để chạy lại trên đó, thay vì train/chấm trên dữ liệu lỗi.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

_CHUNK = 1 << 20


def sha256_version(path: Path | str) -> str:
    """``sha256:<hex>`` của nội dung file (đọc từng khối 1 MiB, không nạp cả file vào RAM)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def delta_version(table: str, version: int) -> str:
    """``delta:<schema>.<bảng>@v<n>`` — vd. ``delta:gold.bars_1d@v42``."""
    return f"delta:{table}@v{int(version)}"


@dataclass(frozen=True)
class Snapshot:
    """Một bản dữ liệu đã qua DQ gate."""

    data_version: str
    source: str
    rows: int
    symbols: int
    first_date: str
    last_date: str
    checked_at: str

    @classmethod
    def of(cls, bars: pd.DataFrame, data_version: str, source: str) -> Snapshot:
        """Snapshot của một bản nến (cột ``symbol``, ``trade_date``), đóng dấu giờ hiện tại."""
        first, last = (f"{d:%Y-%m-%d}" for d in (bars["trade_date"].min(), bars["trade_date"].max()))
        now = datetime.now(UTC).isoformat(timespec="seconds")
        return cls(data_version, source, len(bars), int(bars["symbol"].nunique()), first, last, now)


def save_last_good(path: Path, snap: Snapshot) -> None:
    """Ghi snapshot vừa qua gate (ghi file tạm rồi đổi tên, để không bao giờ còn nửa file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(asdict(snap), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_last_good(path: Path) -> Snapshot | None:
    """Snapshot tốt gần nhất, hoặc ``None`` nếu chưa lần nào qua gate."""
    if not path.exists():
        return None
    return Snapshot(**json.loads(path.read_text(encoding="utf-8")))
