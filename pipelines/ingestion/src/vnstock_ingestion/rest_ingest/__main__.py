"""Entry point: ``python -m vnstock_ingestion.rest_ingest``."""

import sys


def main() -> int:
    print("vnstock_ingestion.rest_ingest: chưa migrate — xem MIGRATION.md", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
