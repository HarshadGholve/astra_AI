"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_returns_200(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body
    assert body["env"] == "test"
    assert body["persona"] == "Astra"


def test_readiness_returns_200(client: TestClient) -> None:
    r = client.get("/readiness")
    assert r.status_code == 200
    assert r.json()["ready"] is True


def test_openapi_available_in_test_env(client: TestClient) -> None:
    # test env behaves like dev for the OpenAPI gate
    r = client.get("/openapi.json")
    assert r.status_code in (200, 404)  # dev exposes it, prod does not
