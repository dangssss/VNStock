import importlib


def test_package_imports():
    importlib.import_module("vnstock_ingestion")
    for sub in ["producer_dnse", "rest_ingest", "news_crawler", "sector_loader"]:
        importlib.import_module(f"vnstock_ingestion.{sub}")
