"""Entry point: ``python -m vnstock_ingestion.producer_dnse``."""

import sys


def main() -> int:
    print("vnstock_ingestion.producer_dnse: chưa migrate — xem MIGRATION.md", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
