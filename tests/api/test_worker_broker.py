"""Focused tests for worker broker transport behaviour."""

from __future__ import annotations

import json
import types
import urllib.request

import pytest

import euroeval_worker.broker as broker
from euroeval_worker.broker import BrokerClient


def test_heartbeat_accepts_valid_response_after_31_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow a heartbeat response that takes longer than the ordinary request limit."""

    def urlopen(request: urllib.request.Request, *, timeout: float) -> _Response:
        if timeout < 31:
            raise TimeoutError("response exceeded the transport deadline")
        return _Response()

    monkeypatch.setattr(broker.urllib.request, "urlopen", urlopen)
    client = BrokerClient(server="https://broker.example")

    assert client.heartbeat(credential="credential", lease_id="lease-1") == (
        "2099-01-01T00:00:00Z"
    )


class _Response:
    def __enter__(self) -> _Response:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(
            {
                "protocol_version": "volunteer-worker/v1",
                "lease_id": "lease-1",
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ).encode()
