"""Đọc log cloudflared (stdin) và in trạng thái tunnel + các route hostname → service.

Tunnel chạy bằng token nên route và Access cấu hình trên dashboard Zero Trust, không nằm trong repo. cloudflared
in cấu hình nhận được vào log ("Updated to new configuration"), script này đọc lại để biết hostname nào đang mở.

    docker compose … logs tunnel-named | python3 infra/scripts/tunnel_routes.py .env.staging
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def routes(log: str) -> list[dict]:
    """Ingress của lần cập nhật cấu hình mới nhất trong log (rỗng nếu chưa nhận được)."""
    found: list[dict] = []
    for line in log.splitlines():
        if "Updated to new configuration" not in line:
            continue
        m = re.search(r'config="(.*)"\s+version=', line)
        if not m:
            continue
        try:
            cfg = json.loads(m.group(1).replace('\\"', '"'))
        except json.JSONDecodeError:
            continue
        found = cfg.get("ingress") or []
    return found


def allowed_hosts(env_file: str) -> str:
    try:
        for line in Path(env_file).read_text().splitlines():
            if line.startswith("MLFLOW_ALLOWED_HOSTS="):
                return line.split("=", 1)[1].split("#", 1)[0].strip()
    except OSError:
        pass
    return ""


def main() -> int:
    log = sys.stdin.read()
    connected = [ln for ln in log.splitlines() if "Registered tunnel connection" in ln]
    errors = [ln for ln in log.splitlines() if " ERR " in ln]
    if not connected:
        print("✗ tunnel chưa kết nối được tới Cloudflare")
        for ln in errors[-4:]:
            print("  " + ln)
        return 1
    print(f"✓ tunnel đã kết nối ({len(connected)} kết nối tới edge Cloudflare)")

    ingress = [r for r in routes(log) if r.get("hostname")]
    if not ingress:
        print("! chưa có hostname nào: thêm Public hostname cho tunnel trên dashboard Zero Trust")
        print("  (docs/runbook/staging-access.md)")
        return 0
    for r in ingress:
        print(f"  https://{r['hostname']}  →  {r.get('service', '?')}")

    mlflow = [r["hostname"] for r in ingress if "mlflow" in str(r.get("service", ""))]
    allowed = allowed_hosts(sys.argv[1]) if len(sys.argv) > 1 else ""
    for host in mlflow:
        if host not in allowed:
            print(f"! đặt MLFLOW_ALLOWED_HOSTS={host} trong .env.staging rồi make stg-up (MLflow trả 403 với Host lạ)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
