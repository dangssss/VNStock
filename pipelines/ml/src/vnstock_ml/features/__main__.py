"""Entry point: ``python -m vnstock_ml.features --out data/ml/features.parquet [--years 4]`` (rồi ``dvc add``)."""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

from vnstock_common.settings import load_settings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vnstock_ml.features", description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--years", type=float, default=4)
    p.add_argument("--parquet", type=Path, help="đọc bars từ Parquet thay vì lake")
    args = p.parse_args(argv)

    from vnstock_ml import features
    from vnstock_ml.data import load_bars

    s = load_settings()
    bars, version = load_bars(s, date.today() - timedelta(days=int(args.years * 365.25)), args.parquet)
    df = features.build(bars, int(s["ml"]["prediction"]["horizon_days"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"{len(df)} dòng, {df['symbol'].nunique()} mã ({version}) → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
