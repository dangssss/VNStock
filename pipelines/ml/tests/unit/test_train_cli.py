"""Dòng lệnh ``python -m vnstock_ml.train``: trợ giúp in được, mọi bước trong ``STAGES`` nhận tham số mặc định."""

import argparse

import pytest

from vnstock_ml.train import STAGES, main

#: Tham số bắt buộc của từng bước (bước không có ở đây chạy được không cần tham số).
REQUIRED = {"registry": ["show"]}


def test_help_liet_ke_moi_buoc(capsys):
    """Mô tả có ký tự % (``MCS 90 %``) từng làm argparse dừng với ValueError."""
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    out = capsys.readouterr().out
    assert stop.value.code == 0
    assert all(name in out for name in STAGES)
    assert "MCS 90 % trên" in " ".join(out.split())


@pytest.mark.parametrize("name", STAGES)
def test_moi_buoc_nhan_tham_so_mac_dinh(name):
    parser = argparse.ArgumentParser()
    STAGES[name].add_arguments(parser)
    parser.parse_args(REQUIRED.get(name, []))
    assert STAGES[name].help and callable(STAGES[name].execute)
