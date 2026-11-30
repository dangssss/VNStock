"""Entry point: ``python -m vnstock_batch.sinks``."""

import sys


def main() -> int:
    print("vnstock_batch.sinks: chưa migrate — xem MIGRATION.md", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
