"""Test Spark (chạy bằng Python 3.11 + PySpark 3.5): dùng chung dữ liệu giả lập và mongomock với bộ test chính."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("vnstock_test_base", ROOT / "tests" / "conftest.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)  # fixture dữ liệu giả lập + lớp tương thích mongomock
cfg, crawl, db, make_crawl = base.cfg, base.crawl, base.db, base.make_crawl


@pytest.fixture(scope="session")
def spark():
    import os

    from pyspark.sql import SparkSession

    os.environ["PYSPARK_PYTHON"] = sys.executable  # worker cùng phiên bản Python với driver
    s = (
        SparkSession.builder.master("local[2]")
        .appName("vnstock-test")
        .config("spark.sql.session.timeZone", "Asia/Ho_Chi_Minh")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield s
    s.stop()
