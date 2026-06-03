import pytest


def _client():
    from fastapi.testclient import TestClient

    from ramcalc.web import create_app

    return TestClient(create_app())


try:
    _client()
    _HAS_WEB = True
except Exception:
    _HAS_WEB = False

requires_web = pytest.mark.skipif(not _HAS_WEB, reason="needs the 'web' extra")


@requires_web
def test_health():
    r = _client().get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@requires_web
def test_analyze_safetensors(safetensors_file):
    with open(safetensors_file, "rb") as fh:
        r = _client().post(
            "/api/analyze",
            files={"file": ("m.safetensors", fh, "application/octet-stream")},
            data={"optimizer": "adam"},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["model"]["numParams"] == 8 * 4 + 8 + 2 * 8
    assert {"quantRows", "training", "trainingTotal"} <= set(body["report"])


@requires_web
def test_analyze_unknown_format_returns_422(tmp_path):
    p = tmp_path / "mystery.dat"
    p.write_bytes(b"not a model")
    with open(p, "rb") as fh:
        r = _client().post("/api/analyze", files={"file": ("mystery.dat", fh)})
    assert r.status_code == 422


@requires_web
def test_index_served():
    r = _client().get("/")
    assert r.status_code == 200
    assert "ramcalc" in r.text
