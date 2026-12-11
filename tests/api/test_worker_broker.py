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
        """Reject transport budgets shorter than the simulated response delay.

        Returns:
            A response after the transport budget passes validation.

        Raises:
            TimeoutError: If the transport budget is too short.
        """
        if timeout < 31:
            raise TimeoutError("response exceeded the transport deadline")
        return _Response()

    monkeypatch.setattr(broker.urllib.request, "urlopen", urlopen)
    client = BrokerClient(server="https://broker.example")

    assert client.heartbeat(credential="credential", lease_id="lease-1") == (
        "2099-01-01T00:00:00Z"
    )


class _Response:
    """Minimal context-managed response returned by the broker transport stub."""

    def __enter__(self) -> _Response:
        """Return this response from its context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        """Close the response context without additional cleanup."""
        return None

    def read(self) -> bytes:
        """Return the encoded heartbeat response body."""
        return json.dumps(
            {
                "protocol_version": "volunteer-worker/v1",
                "lease_id": "lease-1",
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ).encode()
