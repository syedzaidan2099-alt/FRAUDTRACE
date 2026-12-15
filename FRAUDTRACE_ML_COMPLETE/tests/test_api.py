import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.app import app

client = TestClient(app)


def test_health_and_models():
    assert client.get("/health").json()["status"] == "ok"
    m = client.get("/models").json()
    assert m["scam_sms"]["status"] == "trained" and 0 < m["scam_sms"]["test_metrics"]["f1"] <= 1


def test_analyze_json_ok_and_errors():
    r = client.post("/analyze", json={"evidence": "http://bit.ly/3xYz-login-verify"})
    assert r.status_code == 200 and r.json()["results"][0]["category"] == "phishing_url"
    r = client.post("/analyze", json={"evidence": ""})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_evidence"
    r = client.post("/analyze", json={"evidence": "x", "evidence_type": "banana"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    assert client.post("/analyze", json={}).status_code == 422


def test_per_module_endpoints():
    assert client.post("/predict/sms", json={"text": "WIN a FREE prize now! call 09061701461"}).status_code == 200
    assert client.post("/predict/email", json={"text": "Subject: hi\n\nHello there, see you at the meeting tomorrow."}).status_code == 200
    assert client.post("/predict/url", json={"url": "https://example.org/a"}).status_code == 200
    assert client.post("/predict/sms", json={"text": ""}).status_code == 422
    assert client.post("/predict/url", json={"url": "has space"}).status_code == 400


def test_file_upload_image_and_garbage():
    b = io.BytesIO(); Image.fromarray(np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)).save(b, "JPEG")
    r = client.post("/analyze/file", files={"file": ("x.jpg", b.getvalue(), "image/jpeg")})
    j = r.json()
    assert r.status_code == 200 and j["evidence_type"] == "image"
    assert j["results"][0]["module"] == "image_observations" and j["results"][0]["prediction"] is None
    r = client.post("/analyze/file", files={"file": ("x.bin", b"not-a-real-file", "application/octet-stream")})
    assert r.status_code == 400


def test_api_key_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("FRAUDTRACE_API_KEY", "secret")
    assert client.post("/analyze", json={"evidence": "http://a.com"}).status_code == 401
    assert client.post("/analyze", json={"evidence": "http://a.com"}, headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_upload_size_limit(monkeypatch):
    import config
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1000)
    r = client.post("/analyze/file", files={"file": ("big.png", b"\x89PNG" + b"0" * 5000, "image/png")})
    assert r.status_code == 413
