import time

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("OCC_API_KEY", raising=False)
    app = create_app(str(tmp_path / "t.db"), str(tmp_path / "snaps"))
    return TestClient(app)


def register(client, **kw):
    body = {"id": "lib", "name": "Library", "kind": "crowd", "capacity": 100, **kw}
    r = client.post("/api/sources", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_ingest_and_read(client):
    register(client)
    now = time.time()
    r = client.post("/api/counts/batch", json={"counts": [
        {"source_id": "lib", "count": 10, "ts": now - 120},
        {"source_id": "lib", "count": 40, "ts": now - 60},
    ]})
    assert r.json() == {"stored": 2}
    latest = client.get("/api/sources/lib/latest").json()
    assert latest["latest"]["count"] == 40 and latest["latest"]["pct"] == 40.0 and latest["live"]
    s = client.get("/api/sources/lib/summary?days=1").json()
    assert s["all_time_max"] == 40 and s["today_peak"]["count"] in (10, 40)
    assert len(client.get("/api/sources/lib/hourly").json()["hours"]) == 24
    assert len(client.get("/api/sources/lib/timeseries?hours=1&bucket=60").json()["points"]) == 2
    csv = client.get("/api/sources/lib/export.csv").text
    assert csv.splitlines()[0] == "timestamp_local,unix_ts,count" and len(csv.splitlines()) == 3


def test_unknown_source_rejected(client):
    r = client.post("/api/counts", json={"source_id": "nope", "count": 1})
    assert r.status_code == 404
    assert client.get("/api/sources/nope/summary").status_code == 404


def test_validation(client):
    assert client.post("/api/sources", json={"id": "../etc", "name": "x"}).status_code == 422
    register(client)
    assert client.post("/api/counts", json={"source_id": "lib", "count": -1}).status_code == 422


def test_parking_slots_and_snapshot(client):
    register(client, id="lot", kind="parking", capacity=2)
    client.post("/api/counts", json={"source_id": "lot", "count": 1, "slots": {"A1": True, "A2": False}})
    assert client.get("/api/sources/lot/latest").json()["latest"]["slots"] == {"A1": True, "A2": False}
    assert client.put("/api/sources/lot/snapshot", content=b"not a jpeg").status_code == 400
    jpg = b"\xff\xd8\xff\xe0" + b"0" * 100
    assert client.put("/api/sources/lot/snapshot", content=jpg).status_code == 200
    r = client.get("/api/sources/lot/snapshot")
    assert r.status_code == 200 and r.content == jpg


def test_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OCC_API_KEY", "secret")
    c = TestClient(create_app(str(tmp_path / "k.db"), str(tmp_path / "s")))
    body = {"id": "lib", "name": "Library"}
    assert c.post("/api/sources", json=body).status_code == 401
    assert c.post("/api/sources", json=body, headers={"X-API-Key": "secret"}).status_code == 200
    assert c.get("/api/sources").status_code == 200  # reads stay public


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Campus Occupancy" in r.text
