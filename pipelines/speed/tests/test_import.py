import importlib


def test_package_imports():
    importlib.import_module("vnstock_speed")
    for sub in ["streaming", "alerts"]:
        importlib.import_module(f"vnstock_speed.{sub}")
