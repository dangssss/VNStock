"""Compose guardrails (CI + `make check-compose`): every service has a memory limit and belongs to a profile.

    docker compose --env-file .env.example --profile all --profile jobs --profile share config --format json \
      | python infra/scripts/check_compose.py

Why: on a laptop the Docker VM has ~8 GB. A service without a limit lets the kernel OOM killer pick the biggest
container (it killed Elasticsearch 658 times in one evening) instead of the service that grew.
"""

from __future__ import annotations

import json
import sys

ALWAYS_ON = {"kafka", "mongo"}  # services allowed without a profile


def problems(config: dict) -> list[str]:
    out = []
    for name, svc in sorted(config.get("services", {}).items()):
        limit = (((svc.get("deploy") or {}).get("resources") or {}).get("limits") or {}).get("memory")
        if not limit:
            out.append(f"{name}: no deploy.resources.limits.memory")
        if not svc.get("profiles") and name not in ALWAYS_ON:
            out.append(f"{name}: no profile (it would start for every role)")
    return out


def main() -> int:
    found = problems(json.load(sys.stdin))
    for p in found:
        print(f"✗ {p}")
    print(f"{'FAIL' if found else 'OK'}: {len(found)} problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
