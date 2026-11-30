import importlib


def test_package_imports():
    importlib.import_module("vnstock_batch")
    for sub in ["sinks", "enrichment", "jobs", "quality"]:
        importlib.import_module(f"vnstock_batch.{sub}")
