"""Cancellation-safe boundaries around the official synchronous upload SDK."""

import asyncio
import threading

import httpx
import pytest
from huggingface_hub import HfApi

from euroeval_api.staging import upload_staging


@pytest.mark.anyio
async def test_cancelled_upload_waits_for_private_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not release cancellation to a caller while its SDK write is in flight.

    Args:
        monkeypatch:
            Isolated bucket credentials and official SDK upload seam.
    """
    monkeypatch.setenv("HF_STAGING_BUCKET", "test/cancel-safe")
    monkeypatch.setenv("HF_TOKEN", "test-token")
    entered, release = threading.Event(), threading.Event()
    written: dict[str, bytes] = {}

    def upload(api: HfApi, bucket_id: str, add: list[tuple[bytes, str]]) -> None:
        """Model a blocking SDK write which completes despite caller cancellation.

        Args:
            api:
                SDK client.
            bucket_id:
                Explicit private bucket.
            add:
                UTF-8 content and destination paths.
        """
        assert bucket_id == "test/cancel-safe"
        entered.set()
        assert release.wait(timeout=5)
        for content, path in add:
            written[path] = content

    def provider(request: httpx.Request) -> httpx.Response:
        """Verify the intended private bucket exists.

        Args:
            request:
                SDK-independent bucket metadata read.

        Returns:
            Private bucket metadata.
        """
        assert request.url.path == "/api/buckets/test/cancel-safe"
        return httpx.Response(200, json={"private": True})

    monkeypatch.setattr(HfApi, "batch_bucket_files", upload)
    path, content = "volunteer/manifests/cancelled.json", '{"text":"æøå"}'
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        task = asyncio.create_task(
            upload_staging(http=http, path=path, content=content)
        )
        try:
            assert await asyncio.to_thread(entered.wait, timeout=3)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
    assert written == {path: content.encode()}
