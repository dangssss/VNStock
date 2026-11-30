"""Entry point: ``python -m vnstock_batch.enrichment``."""

import sys


def main() -> int:
    print("vnstock_batch.enrichment: chưa migrate — xem MIGRATION.md", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
