"""ml-trainer + Model Registry (MLflow, SQLite) + ml-prediction trên dữ liệu giả lập định dạng dnse-crawler."""

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("sklearn")


def test_huan_luyen_dang_ky_va_du_bao(crawl, tmp_path, monkeypatch):
    from vnstock.ml.predict import predict
    from vnstock.ml.train import train

    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    first = train(str(crawl), uri, test_days=40)
    assert first["version"] == "1" and first["baseline_mae"] > 0
    sent = []
    if first["champion"]:
        out = predict(str(crawl), uri, publish=lambda topic, msg: sent.append((topic, msg)))
        assert len(out) == 10 and len(sent) == 10  # 10 mã có phiên gần nhất (OLD thiếu lịch sử)
        topic, msg = sent[0]
        assert topic == "predictions" and msg["model_version"] == "vnstock-volatility/1" and msg["pred_vol"] > 0
        assert {"symbol", "sector", "pred_vol_sector", "horizon_days", "as_of"} <= set(msg)
    second = train(str(crawl), uri, test_days=40)  # cùng dữ liệu, cùng seed: không thắng champion
    assert second["version"] == "2" and second["champion"] is False
