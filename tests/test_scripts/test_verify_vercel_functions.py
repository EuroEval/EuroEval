"""Tests for emitted Vercel routing verification."""

import json
from pathlib import Path

import pytest

from src.scripts.verify_vercel_functions import VerificationError, verify_vercel_routing


def test_emitted_api_proxy_precedes_static_and_spa_routes(tmp_path: Path) -> None:
    """Accept the configured proxy before filesystem and SPA handling."""
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "routes": [
                    {"src": "/api/(.*)", "dest": "https://api.example.org/api/$1"},
                    {"handle": "filesystem"},
                    {"src": "/(.*)", "dest": "/index.html"},
                ]
            }
        ),
        encoding="utf-8",
    )
    verify_vercel_routing(config_path=config, origin="https://api.example.org")


@pytest.mark.parametrize(
    "routes",
    [
        [
            {"src": "/api/(.*)", "dest": "https://wrong.example/api/$1"},
            {"handle": "filesystem"},
            {"dest": "/index.html"},
        ],
        [
            {"handle": "filesystem"},
            {"src": "/api/(.*)", "dest": "https://api.example.org/api/$1"},
            {"dest": "/index.html"},
        ],
        [
            {"src": "/api/(.*)", "dest": "https://api.example.org/api/$1"},
            {"src": "/api/foo", "dest": "/api/foo"},
            {"handle": "filesystem"},
            {"dest": "/index.html"},
        ],
    ],
)
def test_rejects_unsafe_emitted_routes(
    tmp_path: Path, routes: list[dict[str, str]]
) -> None:
    """Reject incorrect destination, order, or leftover local API route."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"routes": routes}), encoding="utf-8")
    with pytest.raises(VerificationError):
        verify_vercel_routing(config_path=config, origin="https://api.example.org")
