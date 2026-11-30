"""Entry point: ``python -m vnstock_speed.alerts``."""

import sys


def main() -> int:
    print("vnstock_speed.alerts: chưa migrate — xem MIGRATION.md", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
