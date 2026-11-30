import importlib


def test_package_imports():
    importlib.import_module("vnstock_ml")
    for sub in ["features", "train", "predict"]:
        importlib.import_module(f"vnstock_ml.{sub}")
