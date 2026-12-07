"""Shared test fixtures: an in-memory app with a fake recogniser (no torch needed)."""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app

# 1x1 transparent PNG — always decodable by OpenCV.
PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06"
    b"\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00"
    b"\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)

# Overrides the client-wide key so a request goes out unauthenticated.
NO_KEY = {"X-API-Key": ""}


class FakeEngine:
    """Mimics CRNNEngine without loading torch."""

    ready = True
    name = "fake-crnn"

    def __init__(self) -> None:
        self.calls = 0

    def describe(self) -> dict:
        return {
            "name": self.name,
            "ready": True,
            "checkpoint": "fake/best.pt",
            "rnn_type": "GRU",
            "classes": 47,
        }

    def recognize(self, image, mode="single", invert=False, dilate=1) -> dict:
        self.calls += 1
        text = {"single": "A", "word": "hello", "paragraph": "line one\nline two"}[mode]
        return {
            "text": text,
            "mode": mode,
            "confidence": 0.91,
            "lines": [{"text": text, "confidence": 0.91, "box": [0, 0, 10, 10]}],
            "warnings": [],
            "annotated_image": None,
            "processing_ms": 3,
        }


@pytest.fixture()
def settings() -> Settings:
    return Settings(
        environment="test",
        database_url="sqlite+aiosqlite:///:memory:",
        api_keys="test-key:test-secret",
        admin_key="admin-secret",
        rate_limit_requests=5,
        anonymous_rate_limit_requests=3,
        rate_limit_window_seconds=60,
        max_upload_bytes=2 * 1024 * 1024,
        job_poll_interval_seconds=0.02,
    )


@pytest.fixture()
def app(settings):
    return create_app(settings, engine=FakeEngine())


@pytest.fixture()
def client(app):
    with TestClient(app) as test_client:
        test_client.headers.update({"X-API-Key": "test-secret"})
        yield test_client


def upload(name: str = "sample.png", payload: bytes = PNG_BYTES, content_type: str = "image/png"):
    return {"file": (name, io.BytesIO(payload), content_type)}
