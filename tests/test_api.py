"""End-to-end tests for the FastAPI service using an in-memory database."""
from __future__ import annotations

import time

import pytest

from tests.conftest import NO_KEY, upload


def test_health_and_model_info(client):
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["model_ready"] is True

    info = client.get("/v1/models")
    assert info.status_code == 200
    assert info.json()["rnn_type"] == "GRU"
    assert info.json()["classes"] == 47


def test_predict_requires_api_key(client):
    response = client.post("/v1/predict", files=upload(), data={"mode": "single"}, headers=NO_KEY)
    assert response.status_code == 401
    assert response.json()["detail"] == "Missing API key."


def test_predict_rejects_unknown_key(client):
    response = client.post(
        "/v1/predict", files=upload(), data={"mode": "single"}, headers={"X-API-Key": "nope"}
    )
    assert response.status_code == 401


def test_predict_modes_and_headers(client):
    response = client.post("/v1/predict", files=upload(), data={"mode": "Word / Line"})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "hello"
    assert body["mode"] == "word"
    assert body["confidence"] == pytest.approx(0.91)
    assert body["request_id"]
    assert response.headers["X-RateLimit-Limit"] == "5"
    assert "X-Request-ID" in response.headers


def test_predict_rejects_invalid_mode(client):
    response = client.post("/v1/predict", files=upload(), data={"mode": "hieroglyphs"})
    assert response.status_code == 422
    assert "Unsupported mode" in response.json()["detail"]


def test_predict_rejects_invalid_dilate(client):
    response = client.post("/v1/predict", files=upload(), data={"mode": "single", "dilate": 9})
    assert response.status_code == 422


def test_predict_rejects_non_image(client):
    response = client.post(
        "/v1/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
        data={"mode": "single"},
    )
    assert response.status_code == 415


def test_predict_rejects_undecodable_image(client):
    response = client.post(
        "/v1/predict",
        files={"file": ("broken.png", b"definitely not a png", "image/png")},
        data={"mode": "single"},
    )
    assert response.status_code == 422
    assert "decode" in response.json()["detail"].lower()


def test_predict_rejects_oversized_upload(client):
    oversized = b"0" * (2 * 1024 * 1024 + 10)
    response = client.post(
        "/v1/predict",
        files={"file": ("big.png", oversized, "image/png")},
        data={"mode": "single"},
    )
    assert response.status_code == 413


def test_predict_rejects_empty_upload(client):
    response = client.post(
        "/v1/predict", files={"file": ("empty.png", b"", "image/png")}, data={"mode": "single"}
    )
    assert response.status_code == 422


def test_rate_limit_returns_429(client):
    for _ in range(5):
        assert client.post("/v1/predict", files=upload(), data={"mode": "single"}).status_code == 200
    blocked = client.post("/v1/predict", files=upload(), data={"mode": "single"})
    assert blocked.status_code == 429
    assert blocked.headers["Retry-After"]
    assert blocked.headers["X-RateLimit-Remaining"] == "0"


def test_feedback_is_public_but_rated(client):
    created = client.post(
        "/v1/feedback",
        json={"rating": 4, "message": "Works well", "prediction": "A", "page": "web"},
        headers=NO_KEY,
    )
    assert created.status_code == 201
    body = created.json()
    assert body["rating"] == 4
    assert body["message"] == "Works well"

    invalid = client.post("/v1/feedback", json={"rating": 9}, headers=NO_KEY)
    assert invalid.status_code == 422

    listing = client.get("/v1/feedback")
    assert listing.status_code == 200
    data = listing.json()
    assert data["stats"]["total"] >= 1
    assert data["stats"]["distribution"]["4"] >= 1
    assert data["items"][0]["message"] == "Works well"


def test_feedback_needs_key_to_read(client):
    assert client.get("/v1/feedback", headers=NO_KEY).status_code == 401


def test_job_lifecycle(client):
    created = client.post(
        "/v1/jobs", files=upload(), data={"mode": "word", "invert": "false", "dilate": "1"}
    )
    assert created.status_code == 202
    job = created.json()
    assert job["status"] == "queued"

    deadline = time.time() + 5
    status = None
    while time.time() < deadline:
        polled = client.get(job["poll_url"])
        assert polled.status_code == 200
        status = polled.json()
        if status["status"] in {"succeeded", "failed"}:
            break
        time.sleep(0.05)

    assert status is not None
    assert status["status"] == "succeeded", status.get("error")
    assert status["result"]["text"] == "hello"
    assert status["finished_at"] is not None


def test_job_owner_isolation(client):
    created = client.post("/v1/jobs", files=upload(), data={"mode": "single"})
    job_id = created.json()["id"]

    other = client.post(
        "/v1/admin/keys", json={"label": "reader"}, headers={"X-API-Key": "admin-secret"}
    )
    assert other.status_code == 201
    other_key = other.json()["key"]
    response = client.get(f"/v1/jobs/{job_id}", headers={"X-API-Key": other_key})
    assert response.status_code == 404


def test_admin_key_issuance_and_revocation(client):
    created = client.post(
        "/v1/admin/keys",
        json={"label": "mobile", "rate_limit": 100},
        headers={"X-API-Key": "admin-secret"},
    )
    assert created.status_code == 201
    issued = created.json()
    assert issued["key"].startswith("hcr_")
    assert issued["rate_limit"] == 100

    used = client.post(
        "/v1/predict", files=upload(), data={"mode": "single"}, headers={"X-API-Key": issued["key"]}
    )
    assert used.status_code == 200
    assert used.headers["X-RateLimit-Limit"] == "100"

    duplicate = client.post(
        "/v1/admin/keys", json={"label": "mobile"}, headers={"X-API-Key": "admin-secret"}
    )
    assert duplicate.status_code == 409

    listed = client.get("/v1/admin/keys", headers={"X-API-Key": "admin-secret"})
    assert listed.status_code == 200
    assert any(item["label"] == "mobile" for item in listed.json())

    revoked = client.delete(f"/v1/admin/keys/{issued['id']}", headers={"X-API-Key": "admin-secret"})
    assert revoked.status_code == 200
    assert revoked.json()["active"] is False

    denied = client.post(
        "/v1/predict", files=upload(), data={"mode": "single"}, headers={"X-API-Key": issued["key"]}
    )
    assert denied.status_code == 401


def test_admin_endpoints_require_admin(client):
    response = client.post("/v1/admin/keys", json={"label": "nope"})
    assert response.status_code == 403


def test_metrics_expose_counters(client):
    client.post("/v1/predict", files=upload(), data={"mode": "single"})
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    text = metrics.text
    assert "hcr_http_requests_total" in text
    assert "hcr_predictions_total" in text
    assert 'mode="single"' in text


def test_root_serves_web_client(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Handwritten" in response.text
