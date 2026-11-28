"""Public verification of emitted static Vercel routing."""

import json
from pathlib import Path

import pytest

from src.scripts.verify_vercel_functions import VerificationError, verify_vercel_routing


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "wrong_origin",
        "shadowed",
        "duplicate",
        "no_spa",
        "functions",
        "static_api",
        "malformed",
    ],
)
def test_verify_compiled_routing(tmp_path: Path, defect: str | None) -> None:
    """Accept Vercel-compiled routing only when all API work reaches the backend.

    Args:
        tmp_path:
            Isolated emitted build.
        defect:
            A distinct invalid deployment outcome, or none for a valid build.
    """
    proxy = {
        "src": r"^/api(?:/((?:[^/]+?)(?:/(?:[^/]+?))*))?$",
        "dest": "https://backend.example/api/$1",
        "check": True,
    }
    routes = [
        {"handle": "filesystem"},
        proxy,
        {"src": "^(?:/(.*))$", "dest": "/index.html", "check": True},
    ]
    if defect == "wrong_origin":
        proxy["dest"] = "https://wrong.example/api/$1"
    elif defect == "shadowed":
        routes.insert(0, {"src": "/(.*)", "dest": "/index.html"})
    elif defect == "duplicate":
        routes.append(proxy.copy())
    elif defect == "no_spa":
        routes.pop()
    elif defect == "functions":
        (tmp_path / "functions/api/old.func").mkdir(parents=True)
    elif defect == "static_api":
        (tmp_path / "static/api").mkdir(parents=True)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"version": 3, "routes": routes})
        if defect != "malformed"
        else '{"routes":[1]}'
    )
    if defect is None:
        verify_vercel_routing(config_path=config, origin="https://backend.example")
    else:
        with pytest.raises(VerificationError):
            verify_vercel_routing(config_path=config, origin="https://backend.example")
