"""Phần của job ghi ``gold.ml_features`` kiểm được khi không có Java. Phần Spark: ``features.job self-check``."""

from __future__ import annotations

import sys

import pytest

from vnstock_ml.features.build import release_memory


@pytest.mark.skipif(sys.platform != "linux", reason="malloc_trim là của glibc; job chạy trong image Debian")
def test_release_memory_runs():
    release_memory()  # pyarrow đổi API thì hỏng ở đây, không phải giữa job hằng ngày
