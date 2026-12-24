"""Vị trí bảng của contract trên lake cho delta-rs."""

from __future__ import annotations

from collections.abc import Mapping

from vnstock_common.contracts import Contract


def lake_table(settings: Mapping, dataset: Contract) -> tuple[str, dict[str, str] | None]:
    """(URI, tuỳ chọn kết nối) của bảng Delta ứng với ``dataset``."""
    from vnstock_batch.lake import dataset_uri, storage_options

    return dataset_uri(dict(settings), dataset), storage_options(dict(settings))
