"""Shared setup builders for native API tests."""

from __future__ import annotations

import hashlib
import json

from upstash_redis.asyncio import Redis


async def seed_worker_credential(
    redis: Redis, *, credential: str, contributor: str
) -> None:
    """Store the hashed worker credential used by authenticated API workflows.

    Args:
        redis: Disposable Redis client used by the application.
        credential: Plain-text bearer token presented by the test client.
        contributor: Contributor identity associated with the token.
    """
    digest = hashlib.sha256(credential.encode()).hexdigest()
    await redis.set(
        key=f"euroeval:worker:credential:{digest}",
        value=json.dumps({"contributor": contributor}),
    )
