"""Entry point: ``python -m vnstock_notifier`` — port from archive/v1-poc:pipeline/notifier.py, slack_notify.py."""

import sys


def main() -> int:
    print("vnstock_notifier: chưa migrate — xem MIGRATION.md", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
