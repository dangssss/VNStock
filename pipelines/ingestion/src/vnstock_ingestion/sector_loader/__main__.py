"""Entry point: ``python -m vnstock_ingestion.sector_loader``."""

import sys


def main() -> int:
    print("vnstock_ingestion.sector_loader: chưa migrate — xem MIGRATION.md", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
