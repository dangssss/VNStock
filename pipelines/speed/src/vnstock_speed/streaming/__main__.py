"""Entry point: ``python -m vnstock_speed.streaming``."""

import sys


def main() -> int:
    print("vnstock_speed.streaming: chưa migrate — xem MIGRATION.md", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
