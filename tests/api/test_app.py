"""Public HTTP outcomes for the native application."""

import pytest
from fastapi import APIRouter, Depends, Response
from fastapi.testclient import TestClient

from euroeval_api.app import create_app
from euroeval_api.dependencies import read_json
from scripts import volunteer_worker_operations as operations


def test_cors_allows_public_sites_and_rejects_hostile_preflights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public hosts receive bounded CORS access; hostile preflights are denied.

    Args:
        monkeypatch:
            Ensure default origins are tested independently of the environment.
    """
    monkeypatch.delenv("API_ALLOWED_ORIGINS", raising=False)
    app = create_app(evaluated_models={})
    router = APIRouter()

    @router.post("/probe")
    async def probe(response: Response, body: object = Depends(read_json)) -> object:
        response.headers["vary"] = "Accept-Encoding, Origin"
        return body

    app.include_router(router)
    client = TestClient(app)
    for origin in ("https://euroeval.com", "https://www.euroeval.com"):
        preflight = client.options(
            "/probe",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert preflight.status_code == 204
        assert preflight.headers["access-control-allow-origin"] == origin
        assert "POST" in preflight.headers["access-control-allow-methods"]
        assert "content-type" in preflight.headers["access-control-allow-headers"]
        actual = client.post("/probe", json={"ok": True}, headers={"Origin": origin})
        assert actual.status_code == 200
        assert actual.json() == {"ok": True}
        assert actual.headers["access-control-allow-origin"] == origin
        assert actual.headers.get_list("access-control-allow-origin") == [origin]
        assert [
            value.lower()
            for value in actual.headers.get_list("vary", split_commas=True)
        ].count("origin") == 1
        assert "access-control-allow-credentials" not in actual.headers

    hostile_method = client.options(
        "/probe",
        headers={
            "Origin": "https://euroeval.com",
            "Access-Control-Request-Method": "DELETE",
        },
    )
    hostile_header = client.options(
        "/probe",
        headers={
            "Origin": "https://euroeval.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-evil",
        },
    )
    hostile_origin = client.get(
        "/evaluated-models.json", headers={"Origin": "https://evil.example"}
    )
    assert hostile_method.status_code == 405
    assert hostile_header.status_code == 403
    assert hostile_origin.status_code == 200
    assert "access-control-allow-origin" not in hostile_origin.headers


def test_cors_override_and_bounded_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit CORS configuration overrides defaults; invalid JSON stays bounded."""
    monkeypatch.setenv("API_ALLOWED_ORIGINS", "https://custom.example")
    client = TestClient(create_app(evaluated_models={}))
    allowed = client.get(
        "/evaluated-models.json", headers={"Origin": "https://custom.example"}
    )
    denied = client.get(
        "/evaluated-models.json", headers={"Origin": "https://euroeval.com"}
    )
    assert allowed.headers["access-control-allow-origin"] == "https://custom.example"
    assert "access-control-allow-origin" not in denied.headers

    router = APIRouter()

    @router.post("/probe")
    async def probe(body: object = Depends(read_json)) -> object:
        return body

    client.app.include_router(router)
    invalid = client.post("/probe", content=b"not json")
    assert invalid.status_code == 400
    assert invalid.json()["error"] == "Invalid JSON"


def test_evaluated_index_is_cached_and_served() -> None:
    """The configured model index is available as a cacheable public asset."""
    client = TestClient(create_app(evaluated_models={"models": ["one"]}))
    response = client.get("/evaluated-models.json")
    assert response.status_code == 200
    assert response.json() == {"models": ["one"]}
    assert response.headers["cache-control"] == "public, max-age=300"


def test_native_worker_routes_support_harmless_smoke_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default deployment smoke accepts the real native route responses.

    Args:
        monkeypatch:
            Route outbound probes through the native HTTP application.
    """
    routes = (
        "auth/start",
        "auth/poll",
        "auth/revoke",
        "claim",
        "plan",
        "canary-corpus",
        "heartbeat",
        "result",
        "finalise",
        "release",
        "coordinator-lock",
        "coordinator-renew",
        "coordinator-release",
        "promotion-lock",
        "promotion-reserve",
        "promotion-status",
        "promote",
    )
    client = TestClient(create_app(evaluated_models={}))

    for route in routes:
        assert client.get(f"/api/worker/{route}").status_code == 405
        response = client.options(f"/api/worker/{route}")
        assert response.status_code == 204
        assert response.content == b""

    def request(
        url: str,
        *,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ) -> operations.HttpResult:
        """Send the smoke probe through the real application.

        Args:
            url: Target URL.
            method: HTTP method.
            headers: Probe headers.
            body: Probe body.

        Returns:
            Status and unmodified HTTP response body.
        """
        response = client.request(method=method, url=url, headers=headers, content=body)
        return operations.HttpResult(response.status_code, response.content)

    monkeypatch.setattr(operations, "request_http", request)
    assert operations.main(["smoke"]) == 0


@pytest.mark.parametrize("action", ["claim", "result", "release", "heartbeat"])
def test_worker_actions_require_authentication(action: str) -> None:
    """Expose worker actions through the application without anonymous authority.

    Args:
        action:
            Protected worker operation.
    """
    client = TestClient(create_app(evaluated_models={}))
    response = client.post(f"/api/worker/{action}", json={})
    assert response.status_code == 401
    assert "error" in response.json()
