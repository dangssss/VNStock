"""Lưu dữ liệu: bản gốc (JSONL, làm master dataset) + bảng CSV đã chuẩn hóa + file trạng thái để chạy tiếp."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo


class Store:
    def __init__(self, root: Path, timezone: str = "Asia/Ho_Chi_Minh"):
        self.root = Path(root)
        self.tz = ZoneInfo(timezone)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "_state.json"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.is_file() else {}

    def today(self) -> str:
        return dt.datetime.now(self.tz).date().isoformat()

    def raw(self, dataset: str, payload, request: dict | None = None, part: str = "rest") -> Path:
        """Ghi nguyên văn phản hồi (kèm thời điểm nhận và tham số gọi) vào raw/<dataset>/dt=<ngày>/."""
        folder = self.root / "raw" / dataset / f"dt={self.today()}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"part-{part}-{os.getpid()}.jsonl"
        line = {"ingest_time": dt.datetime.now(dt.UTC).isoformat(), "request": request, "data": payload}
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
        return path

    def write_csv(self, relpath: str, rows: list[dict]) -> Path:
        path = self.root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        fields: list[str] = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields or ["empty"])
            w.writeheader()
            for r in rows:
                w.writerow(
                    {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in r.items()}
                )
        tmp.replace(path)
        return path

    def read_csv(self, relpath: str) -> list[dict]:
        path = self.root / relpath
        if not path.is_file():
            return []
        with path.open(encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    def save_state(self) -> None:
        tmp = self.state_path.with_name("_state.json.tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)
