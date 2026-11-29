"""Public verification of emitted static Vercel routing."""

import json
from pathlib import Path

import pytest

from euroeval_api.frontend_deployment import VerificationError, verify_static_frontend


def test_verify_rejects_function_assets(tmp_path: Path) -> None:
    """Reject emitted Vercel function handlers even when SPA routing is valid.

    Args:
        tmp_path: Isolated emitted build.
    """
    (tmp_path / "functions/api/old.func").mkdir(parents=True)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"routes": [{"src": "^/(.*)$", "dest": "/index.html"}]})
    )
    with pytest.raises(VerificationError):
        verify_static_frontend(config_path=config)


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "api_proxy",
        "api_exclusion_proxy",
        "api_handler",
        "static_api",
        "no_spa",
        "malformed",
    ],
)
def test_verify_static_routing(tmp_path: Path, defect: str | None) -> None:
    """Accept static SPA output and reject API routing or assets.

    Args:
        tmp_path: Isolated emitted build.
        defect: A distinct invalid output, or none for a valid build.
    """
    routes = [
        {"handle": "filesystem"},
        {"src": "^(?:/(.*))$", "dest": "/index.html", "check": True},
    ]
    if defect == "api_proxy":
        routes.insert(
            1, {"src": r"^/api/(.*)$", "dest": "https://api.euroeval.com/api/$1"}
        )
    elif defect == "api_handler":
        routes.insert(1, {"src": "^/api/(.*)$", "dest": "/api/handler.js"})
    elif defect == "no_spa":
        routes.pop()
    elif defect == "static_api":
        (tmp_path / "static/api").mkdir(parents=True)

    routes.extend(
        [
            {"handle": "error"},
            {"status": 404, "src": "^(?!/api).*$", "dest": "/404.html"},
        ]
    )
    if defect == "api_exclusion_proxy":
        routes[-1]["dest"] = "https://api.euroeval.com/api/$1"

    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"version": 3, "routes": routes})
        if defect != "malformed"
        else '{"routes":[1]}'
    )
    if defect is None:
        verify_static_frontend(config_path=config)
    else:
        with pytest.raises(VerificationError):
            verify_static_frontend(config_path=config)
