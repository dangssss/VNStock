"""Nạp gold.bars_1d: từ lake (Delta, delta-rs — không cần JVM) hoặc file Parquet (bản DVC trên máy DS)."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd

from vnstock_ml.features import BARS_COLUMNS

DATASET = "gold.bars_1d"


def load_bars(settings: dict, since: date, parquet: Path | None = None) -> tuple[pd.DataFrame, str]:
    """→ (bars từ ``since``, data_version). data_version = ``delta:<uri>@v<N>`` hoặc ``parquet:<sha256[:12]>``.

    data_version được ghi vào MLflow (tag) để run tái lập được (working-agreement §4 Data Scientist).
    """
    if parquet is not None:
        df = pd.read_parquet(parquet, columns=BARS_COLUMNS)
        df = df[pd.to_datetime(df["trade_date"]).dt.date >= since]
        digest = hashlib.sha256(Path(parquet).read_bytes()).hexdigest()[:12]
        return df.reset_index(drop=True), f"parquet:{digest}"

    import pyarrow.compute as pc
    from deltalake import DeltaTable

    from vnstock_batch import lake
    from vnstock_common.contracts import load_registry

    ds = load_registry().dataset(DATASET)
    uri, opts = lake.dataset_uri(settings, ds), lake.storage_options(settings)
    dt = DeltaTable(uri, storage_options=opts)
    expr = (pc.field("year") >= since.year) & (pc.field("trade_date") >= pc.scalar(since))
    table = dt.to_pyarrow_dataset().to_table(filter=expr, columns=BARS_COLUMNS)
    return table.to_pandas(), f"delta:{uri}@v{dt.version()}"
