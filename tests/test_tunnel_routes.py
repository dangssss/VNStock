"""infra/scripts/tunnel_routes.py: đọc route hostname từ log cloudflared."""

import importlib.util
import io
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "tunnel_routes", Path(__file__).resolve().parents[1] / "infra/scripts/tunnel_routes.py"
)
tunnel_routes = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tunnel_routes)

REGISTERED = (
    "2026-12-02T10:00:00Z INF Registered tunnel connection connIndex=0 connection=abc event=0 "
    "ip=198.41.200.13 location=sin01 protocol=quic\n"
)
CONFIG = (
    '2026-12-02T10:00:01Z INF Updated to new configuration config="{\\"ingress\\":['
    '{\\"hostname\\":\\"app.example.com\\", \\"originRequest\\":{}, \\"service\\":\\"http://app:8501\\"}, '
    '{\\"hostname\\":\\"mlflow.example.com\\", \\"originRequest\\":{}, \\"service\\":\\"http://mlflow:5000\\"}, '
    '{\\"service\\":\\"http_status:404\\"}], \\"warp-routing\\":{\\"enabled\\":false}}" version=2\n'
)


def run(log: str, env_text: str | None, tmp_path, monkeypatch, capsys) -> tuple[int, str]:
    argv = ["tunnel_routes.py"]
    if env_text is not None:
        env = tmp_path / ".env.staging"
        env.write_text(env_text)
        argv.append(str(env))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "stdin", io.StringIO(log))
    code = tunnel_routes.main()
    return code, capsys.readouterr().out


def test_routes_parses_latest_ingress():
    hosts = [r.get("hostname") for r in tunnel_routes.routes(CONFIG)]
    assert hosts == ["app.example.com", "mlflow.example.com", None]


def test_not_connected_fails(tmp_path, monkeypatch, capsys):
    code, out = run("2026 ERR failed to dial\n", None, tmp_path, monkeypatch, capsys)
    assert code == 1 and "chưa kết nối" in out


def test_warns_when_mlflow_host_not_allowed(tmp_path, monkeypatch, capsys):
    code, out = run(REGISTERED + CONFIG, "MLFLOW_ALLOWED_HOSTS=   # chưa đặt\n", tmp_path, monkeypatch, capsys)
    assert code == 0
    assert "https://app.example.com  →  http://app:8501" in out
    assert "MLFLOW_ALLOWED_HOSTS=mlflow.example.com" in out


def test_no_warning_when_mlflow_host_allowed(tmp_path, monkeypatch, capsys):
    _, out = run(REGISTERED + CONFIG, "MLFLOW_ALLOWED_HOSTS=mlflow.example.com\n", tmp_path, monkeypatch, capsys)
    assert "MLFLOW_ALLOWED_HOSTS=" not in out


def test_connected_without_hostnames(tmp_path, monkeypatch, capsys):
    code, out = run(REGISTERED, None, tmp_path, monkeypatch, capsys)
    assert code == 0 and "chưa có hostname" in out
