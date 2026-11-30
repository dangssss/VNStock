from fastapi.testclient import TestClient

from vnstock_api.main import app

client = TestClient(app)


def test_health_is_public_and_reports_down_without_mongo():
    import mongomock

    from vnstock_api import deps

    class DeadMongo(mongomock.MongoClient):
        def __getitem__(self, name):
            raise RuntimeError("mongo down")

    deps.set_handles(DeadMongo(), object())
    r = client.get("/api/v1/health")
    deps.set_handles()
    assert r.status_code == 200 and r.json()["status"] == "down"


def test_api_key_required(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.get("/api/v1/whoami").status_code == 401
    assert client.get("/api/v1/whoami", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/v1/whoami", headers={"X-API-Key": "secret"}).status_code == 200


def test_paths_are_declared_in_contract():
    """Every public FastAPI path must exist in contracts/api/openapi.yaml (contract-first)."""
    import yaml

    from vnstock_common.settings import repo_root

    contract = yaml.safe_load((repo_root() / "contracts/api/openapi.yaml").read_text(encoding="utf-8"))
    declared = set(contract["paths"])
    implemented = set(app.openapi()["paths"])
    assert implemented <= declared, f"undeclared paths: {implemented - declared}"
