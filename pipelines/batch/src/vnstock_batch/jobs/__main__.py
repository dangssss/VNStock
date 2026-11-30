"""Entry point: ``python -m vnstock_batch.jobs``."""

import sys


def main() -> int:
    print("vnstock_batch.jobs: chưa migrate — xem MIGRATION.md", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
