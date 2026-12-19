"""Grant confidentiality, deployed ciphertext and retryable revocation fences."""

from __future__ import annotations

import asyncio
import base64
import collections.abc as c
import hashlib
import json
import time
from pathlib import Path

import httpx
import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi import HTTPException
from redis.asyncio import Redis

from euroeval_api.app import create_app
from euroeval_api.github import GitHub as GithubClient
from euroeval_api.github import GithubIssue
from euroeval_api.grants import InvalidGrant, UserGrants, WorkerIdentity
from euroeval_api.leases import Lease
from euroeval_api.markers import (
    MarkerLease,
    VolunteerMarker,
    parse_volunteer_marker,
    sign_volunteer_marker,
)
from euroeval_api.state import put_lease

_USER = {"id": 4, "login": "volunteer"}
_HASH = hashlib.sha256(b"credential").hexdigest()
_CREDENTIAL_KEY = f"euroeval:worker:credential:{_HASH}"
_GRANT_KEY = f"euroeval:worker:user-grant:{_HASH}"


async def _completed() -> None:
    """Complete an ownership assertion."""


async def retain(
    grants: UserGrants, redis: Redis, access_seconds: int = 3600
) -> WorkerIdentity:
    """Issue the credential prerequisite and retain authority via the public method.

    Args:
        grants:
            Public grant manager.
        redis:
            Official SDK client.
        access_seconds (optional):
            Access lifetime, allowing immediate rotation tests.

    Returns:
        Verified identity.
    """
    await redis.set(
        name=_CREDENTIAL_KEY,
        value=json.dumps({"contributor": "volunteer", "grant_mode": "app"}),
        ex=3600,
    )
    now = int(time.time() * 1000)
    await grants.retain_user_grant(
        access_token="access.token",
        refresh_token="refresh.token",
        access_expires=now + access_seconds * 1000,
        refresh_expires=now + 86400000,
        credential="credential",
        expected_login="volunteer",
    )
    return {"hash": _HASH, "contributor": "volunteer"}


class GitHub:
    """In-memory installation/token/comment contract, including ambiguous writes."""

    def __init__(self, key: rsa.RSAPrivateKey) -> None:
        """Create an isolated provider.

        Args:
            key:
                Signing key whose public half verifies App requests.
        """
        self.key = key
        self.installation_tokens: set[str] = set()
        self.comments: list[dict[str, object]] = []
        self.repositories = [{"id": 386992479, "full_name": "EuroEval/EuroEval"}]
        self.revoke_failures = 0
        self.lost_comment = False
        self.rotated_verification_failures = 0
        self.refreshes = 0
        self.refresh_error: str | None = None
        self.refresh_status = 200
        self.revoked = False
        self.token_user: dict[str, object] = dict(_USER)
        self.comment_status: int | None = None
        self.comment_message: str | None = None
        self.comment_headers: dict[str, str] = {}
        self.on_refresh: c.Callable[[], c.Awaitable[None]] | None = None

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Serve the exercised public GitHub contracts and their failure modes.

        Args:
            request:
                Actual HTTPX request from the public grant operation.

        Returns:
            Contract response.

        Raises:
            httpx.ReadError:
                After a committed comment loses its response.
        """
        path, method = request.url.path, request.method
        authorization = request.headers.get("authorization", "")
        body = json.loads(request.content or b"{}")
        permissions = {"issues": "write", "metadata": "read"}
        if path.startswith("/app/installations/2"):
            if not self.valid_jwt(authorization=authorization):
                return httpx.Response(401)
            if method == "GET" and path == "/app/installations/2":
                return httpx.Response(
                    200,
                    json={
                        "id": 2,
                        "account": {"login": "EuroEval"},
                        "repository_selection": "selected",
                        "permissions": permissions,
                    },
                )
            if (
                method == "POST"
                and path.endswith("/access_tokens")
                and body == {"permissions": permissions}
            ):
                self.installation_tokens.add("temporary.token")
                return httpx.Response(
                    201, json={"token": "temporary.token", "permissions": permissions}
                )
        if (
            path == "/installation/repositories"
            and authorization == "Bearer temporary.token"
            and "temporary.token" in self.installation_tokens
        ):
            return httpx.Response(200, json={"repositories": self.repositories})
        if (
            path == "/installation/token"
            and method == "DELETE"
            and authorization == "Bearer temporary.token"
        ):
            self.installation_tokens.discard("temporary.token")
            return httpx.Response(204)
        if (
            path == "/applications/client/token"
            and authorization == "Basic Y2xpZW50OnNlY3JldA=="
        ):
            if (
                method == "POST"
                and body.get("access_token") in {"access.token", "access.rotated"}
                and not self.revoked
            ):
                if (
                    body["access_token"] == "access.rotated"
                    and self.rotated_verification_failures
                ):
                    self.rotated_verification_failures -= 1
                    raise httpx.ReadError(
                        "verification response unavailable", request=request
                    )
                return httpx.Response(
                    200,
                    json={
                        "token": body["access_token"],
                        "app": {"client_id": "client", "id": 1},
                        "user": self.token_user,
                    },
                )
            if method == "DELETE" and body.get("access_token") in {
                "access.token",
                "access.rotated",
            }:
                if self.revoke_failures:
                    self.revoke_failures -= 1
                    return httpx.Response(503)
                self.revoked = True
                return httpx.Response(204)
        if (
            path == "/login/oauth/access_token"
            and method == "POST"
            and body.get("client_id") == "client"
            and body.get("client_secret") == "secret"
            and body.get("refresh_token") == "refresh.token"
        ):
            self.refreshes += 1
            if self.refresh_error is not None:
                return httpx.Response(
                    self.refresh_status, json={"error": self.refresh_error}
                )
            if self.on_refresh is not None:
                await self.on_refresh()
            return httpx.Response(
                200,
                json={
                    "access_token": "access.rotated",
                    "refresh_token": "refresh.rotated",
                    "expires_in": 3600,
                    "refresh_token_expires_in": 86400,
                },
            )
        if (
            authorization in {"Bearer access.token", "Bearer access.rotated"}
            and not self.revoked
        ):
            if path == "/user":
                return httpx.Response(200, json=_USER)
            if path == "/repos/EuroEval/EuroEval/issues/7/comments":
                if method == "GET":
                    page = int(request.url.params.get("page", "1"))
                    return httpx.Response(
                        200, json=self.comments[(page - 1) * 100 : page * 100]
                    )
                if method == "POST":
                    return self.post_comment(request=request, body=body)
            if (
                path.startswith("/repos/EuroEval/EuroEval/issues/comments/")
                and method == "PATCH"
            ):
                comment_id = int(path.rsplit("/", 1)[1])
                comment = next(
                    item for item in self.comments if item["id"] == comment_id
                )
                comment["body"] = body["body"]
                return httpx.Response(200, json=comment)
        return httpx.Response(401)

    def post_comment(
        self, request: httpx.Request, body: dict[str, object]
    ) -> httpx.Response:
        """Apply a comment write or expose the configured provider failure.

        Args:
            request: Original request for transport failure evidence.
            body: Submitted comment payload.

        Returns:
            Confirmed comment or definitive rejection.

        Raises:
            httpx.ReadError: If a committed comment loses its response.
        """
        if self.comment_status is not None:
            status = self.comment_status
            self.comment_status = None
            return httpx.Response(
                status,
                headers=self.comment_headers,
                json={
                    "message": self.comment_message
                    or (
                        "Bad credentials"
                        if status == 401
                        else "Resource not accessible by integration"
                    )
                },
            )
        comment = {"id": len(self.comments) + 1, "body": body["body"], "user": _USER}
        self.comments.append(comment)
        if self.lost_comment:
            self.lost_comment = False
            raise httpx.ReadError("Committed response lost", request=request)
        return httpx.Response(201, json=comment)

    def valid_jwt(self, authorization: str) -> bool:
        """Verify the provider-facing RS256 assertion, rather than accepting a stub.

        Args:
            authorization:
                App bearer authorization.

        Returns:
            Whether signature, algorithm, issuer, and lifetime are valid.
        """
        try:
            header, payload, signature = authorization.removeprefix("Bearer ").split(
                "."
            )
            decoded = json.loads(
                base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
            )
            self.key.public_key().verify(
                base64.urlsafe_b64decode(signature + "=" * (-len(signature) % 4)),
                f"{header}.{payload}".encode(),
                padding.PKCS1v15(),
                hashes.SHA256(),
            )
            algorithm = json.loads(
                base64.urlsafe_b64decode(header + "=" * (-len(header) % 4))
            )
            return (
                algorithm["alg"] == "RS256"
                and decoded["iss"] == "1"
                and decoded["iat"] <= time.time() < decoded["exp"] <= time.time() + 600
            )
        except (ValueError, InvalidSignature, KeyError):
            return False


@pytest.fixture
async def grants(
    github: GitHub, native_redis_client: Redis
) -> c.AsyncIterator[UserGrants]:
    """Provide the public manager using real Redis and provider HTTP contracts.

    Args:
        github:
            Isolated GitHub provider.
        native_redis_client:
            Native client connected to real Redis.

    Yields:
        Public grant manager.
    """
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler=github)
    ) as client:
        yield UserGrants(http=client, redis=native_redis_client)


@pytest.mark.anyio
async def test_ambiguous_comment_write_is_confirmed_without_reposting(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """A lost POST response reserves the action until history confirms its effect."""
    identity = await retain(grants=grants, redis=native_redis_client)

    async def assert_owned() -> None:
        return None

    github.lost_comment = True
    with pytest.raises(httpx.ReadError):
        await grants.ensure_volunteer_comment(
            identity=identity, issue_number=7, assert_owned=assert_owned
        )
    assert len(github.comments) == 1
    assert await grants.ensure_volunteer_comment(
        identity=identity, issue_number=7, assert_owned=assert_owned
    )
    assert len(github.comments) == 1


@pytest.mark.anyio
async def test_comment_installation_failure_does_not_invalidate_user_authority(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Require maintainer repair rather than user consent for installation drift.

    Args:
        grants: Public retained-authority module.
        github: Stateful synthetic installation.
        native_redis_client: Isolated credential store.
    """
    identity = await retain(grants=grants, redis=native_redis_client)
    repositories = github.repositories
    github.repositories = []
    github.comment_status = 403
    with pytest.raises(HTTPException) as caught:
        await grants.ensure_volunteer_comment(
            identity=identity, issue_number=7, assert_owned=_completed
        )
    assert caught.value.status_code == 503
    github.repositories = repositories
    await grants.check_user_grant(identity=identity)
    assert github.comments == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "message", "headers"),
    [
        (403, "API rate limit exceeded", {"x-ratelimit-remaining": "0"}),
        (403, "You have exceeded a secondary rate limit", {"retry-after": "1"}),
        (403, "Forbidden", {}),
        (403, "Resource not accessible by integration", {"x-ratelimit-remaining": "0"}),
        (422, "Validation Failed", {}),
        (503, "Service Unavailable", {}),
    ],
)
async def test_comment_provider_failures_do_not_require_reauthorization(
    grants: UserGrants,
    github: GitHub,
    native_redis_client: Redis,
    status: int,
    message: str,
    headers: dict[str, str],
) -> None:
    """Keep healthy user authority when an intended comment fails operationally.

    Args:
        grants: Public retained-authority module.
        github: Stateful provider failure adapter.
        native_redis_client: Isolated credential store.
        status: Comment rejection status.
        message: Provider's error classification.
        headers: Rate-limit evidence, if present.
    """
    identity = await retain(grants=grants, redis=native_redis_client)
    github.comment_status = status
    github.comment_message = message
    github.comment_headers = headers
    with pytest.raises(HTTPException) as caught:
        await grants.ensure_volunteer_comment(
            identity=identity, issue_number=7, assert_owned=_completed
        )
    assert caught.value.status_code == 502
    await grants.check_user_grant(identity=identity)
    assert github.comments == []


@pytest.mark.anyio
async def test_config_loss_still_revokes_local_authority(
    grants: UserGrants,
    github: GitHub,
    native_redis_client: Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain encrypted cleanup when configuration disappears during revocation.

    Args:
        grants:
            Public grant manager.
        github:
            Provider's observable revocation state.
        native_redis_client:
            Real Redis SDK.
        monkeypatch:
            Simulated partial configuration loss.
    """
    identity = await retain(grants=grants, redis=native_redis_client)
    monkeypatch.delenv("VOLUNTEER_GITHUB_APP_ID")
    await grants.revoke_user_grant(identity=identity)
    assert await native_redis_client.get(_CREDENTIAL_KEY) is None
    assert await native_redis_client.get(_GRANT_KEY) is None
    assert isinstance(await native_redis_client.get(f"{_GRANT_KEY}:revocation"), str)
    assert not github.revoked
    monkeypatch.setenv("VOLUNTEER_GITHUB_APP_ID", "1")
    await grants.revoke_user_grant(identity=identity)
    assert github.revoked


@pytest.mark.anyio
async def test_deployed_typescript_envelope_remains_revocable(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Revoke independently generated WebCrypto ciphertext without exposing its token.

    Args:
        grants:
            Public grant manager.
        github:
            Provider enforcing the decrypted user's access token.
        native_redis_client:
            Real Redis SDK.
    """
    vector = json.loads(
        (Path(__file__).parent / "fixtures/typescript-user-grant.json").read_text()
    )
    identity: WorkerIdentity = {"hash": vector["hash"], "contributor": "volunteer"}
    await native_redis_client.set(
        name=_CREDENTIAL_KEY,
        value=json.dumps({"contributor": "volunteer", "grant_mode": "app"}),
        ex=3600,
    )
    await native_redis_client.set(
        name=_GRANT_KEY, value=json.dumps(vector["envelope"]), ex=3600
    )
    await grants.revoke_user_grant(identity=identity)
    assert github.revoked
    assert await native_redis_client.get(_CREDENTIAL_KEY) is None
    assert await native_redis_client.get(_GRANT_KEY) is None


@pytest.mark.anyio
async def test_encrypted_retention_and_retryable_revoke(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Keep encrypted retry state while removing local authority before remote retry.

    Args:
        grants:
            Public grant manager.
        github:
            Provider failure controls and observable remote state.
        native_redis_client:
            Real Redis SDK.
    """
    identity = await retain(grants=grants, redis=native_redis_client)
    encrypted = await native_redis_client.get(_GRANT_KEY)
    assert isinstance(encrypted, str)
    assert "access.token" not in encrypted and "refresh.token" not in encrypted
    assert not github.installation_tokens
    github.revoke_failures = 1
    with pytest.raises(HTTPException) as failure:
        await grants.revoke_user_grant(identity=identity)
    assert failure.value.status_code == 503
    assert await native_redis_client.get(_CREDENTIAL_KEY) is None
    assert await native_redis_client.get(_GRANT_KEY) is None
    assert isinstance(await native_redis_client.get(f"{_GRANT_KEY}:revocation"), str)
    assert not github.revoked
    await grants.revoke_user_grant(identity=identity)
    assert github.revoked
    assert await native_redis_client.get(f"{_GRANT_KEY}:revocation") is None


@pytest.mark.anyio
async def test_ensure_volunteer_comment_posts_once_and_confirms_history(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Use retained identity to enable assignment and confirm an existing comment."""
    identity = await retain(grants=grants, redis=native_redis_client)
    ownership_checks = 0

    async def assert_owned() -> None:
        nonlocal ownership_checks
        ownership_checks += 1

    assert await grants.ensure_volunteer_comment(
        identity=identity, issue_number=7, assert_owned=assert_owned
    )
    assert len(github.comments) == 1
    assert await grants.ensure_volunteer_comment(
        identity=identity, issue_number=7, assert_owned=assert_owned
    )
    assert len(github.comments) == 1


@pytest.mark.anyio
async def test_invalid_repository_still_revokes_temporary_token(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Reject expanded installation scope without retaining temporary authority.

    Args:
        grants:
            Public grant manager.
        github:
            Provider exposing an incorrectly selected repository.
        native_redis_client:
            Real Redis SDK.
    """
    github.repositories.append({"id": 99, "full_name": "EuroEval/another"})
    with pytest.raises(HTTPException) as failure:
        await retain(grants=grants, redis=native_redis_client)
    assert failure.value.status_code == 503
    assert await native_redis_client.get(_GRANT_KEY) is None
    assert not github.installation_tokens


@pytest.mark.anyio
async def test_malformed_token_identity_does_not_force_reauthorization(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Treat incomplete verification data as provider failure, not revoked consent.

    Args:
        grants: Public retained-authority module.
        github: Synthetic token-verification provider.
        native_redis_client: Isolated credential store.
    """
    identity = await retain(grants=grants, redis=native_redis_client)
    user_id = github.token_user.pop("id")
    with pytest.raises(HTTPException) as caught:
        await grants.check_user_grant(identity=identity)
    assert caught.value.status_code == 503
    github.token_user["id"] = user_id
    await grants.check_user_grant(identity=identity)


@pytest.mark.anyio
@pytest.mark.parametrize("mismatch", ["encryption_key", "client_id"])
async def test_mismatched_configuration_preserves_retryable_revocation(
    grants: UserGrants,
    github: GitHub,
    native_redis_client: Redis,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    """Keep encrypted cleanup when complete config cannot open the grant envelope."""
    identity = await retain(grants=grants, redis=native_redis_client)
    if mismatch == "encryption_key":
        monkeypatch.setenv(
            "VOLUNTEER_GITHUB_APP_TOKEN_ENCRYPTION_KEY",
            base64.b64encode(bytes(reversed(range(32)))).decode(),
        )
    else:
        monkeypatch.setenv("VOLUNTEER_GITHUB_APP_CLIENT_ID", "replacement-client")
    await grants.revoke_user_grant(identity=identity)
    assert await native_redis_client.get(_CREDENTIAL_KEY) is None
    assert await native_redis_client.get(_GRANT_KEY) is None
    assert isinstance(await native_redis_client.get(f"{_GRANT_KEY}:revocation"), str)
    assert not github.revoked

    monkeypatch.setenv("VOLUNTEER_GITHUB_APP_CLIENT_ID", "client")
    monkeypatch.setenv(
        "VOLUNTEER_GITHUB_APP_TOKEN_ENCRYPTION_KEY",
        base64.b64encode(bytes(range(32))).decode(),
    )
    await grants.revoke_user_grant(identity=identity)
    assert github.revoked
    assert await native_redis_client.get(f"{_GRANT_KEY}:revocation") is None


@pytest.mark.anyio
async def test_prewrite_fence_failure_allows_comment_retry(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """A failed fence before POST must not become an ambiguous write reservation.

    Args:
        grants: Public grant service.
        github: Assignment confirmation provider.
        native_redis_client: Isolated real Redis.
    """
    identity = await retain(grants=grants, redis=native_redis_client)
    checks = 0

    async def fenced() -> None:
        """Lose ownership only after the pre-write reservation was saved.

        Raises:
            RuntimeError: When the caller loses its issue mutex before POST.
        """
        nonlocal checks
        checks += 1
        if checks == 2:
            raise RuntimeError("issue ownership changed")

    with pytest.raises(RuntimeError, match="ownership changed"):
        await grants.ensure_volunteer_comment(
            identity=identity, issue_number=7, assert_owned=fenced
        )
    assert not github.comments
    assert await grants.ensure_volunteer_comment(
        identity=identity, issue_number=7, assert_owned=fenced
    )
    assert len(github.comments) == 1


@pytest.mark.anyio
async def test_progress_comment_deduplicates_after_intervening_streams(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Avoid repeat posts while keeping changed progress after other streams."""
    identity = await retain(grants=grants, redis=native_redis_client)

    async def owned() -> None:
        return None

    async def first_body() -> str:
        return "First stream progress"

    async def other_body() -> str:
        return "Other stream progress"

    await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/da",
        prepare_body=first_body,
        assert_owned=owned,
    )
    await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/sv",
        prepare_body=other_body,
        assert_owned=owned,
    )
    await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/da",
        prepare_body=first_body,
        assert_owned=owned,
    )
    assert len(github.comments) == 2

    async def changed_body() -> str:
        return "First stream advanced"

    await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/da",
        prepare_body=changed_body,
        assert_owned=owned,
    )
    assert len(github.comments) == 3
    assert "First stream advanced" in str(github.comments[-1]["body"])


@pytest.mark.anyio
async def test_progress_comment_does_not_suppress_reversion_to_ancient_body(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Compare only with the most recent owned body for the same progress key."""
    identity = await retain(grants=grants, redis=native_redis_client)

    async def owned() -> None:
        return None

    async def old_body() -> str:
        return "Earlier progress"

    async def new_body() -> str:
        return "Current progress"

    await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/da",
        prepare_body=old_body,
        assert_owned=owned,
    )
    github.comments.append(
        {"id": 2, "body": "A maintainer comment", "user": {"id": 9, "login": "other"}}
    )
    await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/da",
        prepare_body=new_body,
        assert_owned=owned,
    )

    await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/da",
        prepare_body=old_body,
        assert_owned=owned,
    )
    assert len(github.comments) == 3
    assert "Earlier progress" in str(github.comments[-1]["body"])


@pytest.mark.anyio
async def test_progress_comment_posts_after_intervening_comment(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Never edit an owned progress comment after someone else commented later."""
    identity = await retain(grants=grants, redis=native_redis_client)

    async def owned() -> None:
        return None

    async def body() -> str:
        return "Updated progress"

    async def changed_body() -> str:
        return "More progress"

    await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/da",
        prepare_body=body,
        assert_owned=owned,
    )
    github.comments.append(
        {"id": 2, "body": "A maintainer comment", "user": {"id": 9, "login": "other"}}
    )
    await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/da",
        prepare_body=changed_body,
        assert_owned=owned,
    )
    assert len(github.comments) == 3
    assert github.comments[1]["body"] == "A maintainer comment"
    assert "More progress" in str(github.comments[2]["body"])


@pytest.mark.anyio
async def test_progress_comment_updates_only_the_latest_owned_comment(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Progress writes update their latest comment through retained authority."""
    identity = await retain(grants=grants, redis=native_redis_client)

    async def owned() -> None:
        return None

    async def first_body() -> str:
        return "Progress one"

    async def second_body() -> str:
        return "Progress two"

    assert await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/da",
        prepare_body=first_body,
        assert_owned=owned,
    )
    assert await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="issue/model/da",
        prepare_body=second_body,
        assert_owned=owned,
    )
    assert len(github.comments) == 1
    assert "Progress two" in str(github.comments[0]["body"])


@pytest.mark.anyio
async def test_progress_recovery_refreshes_the_current_message(
    grants: UserGrants, github: GitHub, native_redis_client: Redis
) -> None:
    """Recover an uncertain intermediate write without losing completion feedback.

    Args:
        grants: Retained volunteer grant manager.
        github: Faithful issue-comment provider.
        native_redis_client: Isolated progress and grant store.
    """
    identity = await retain(grants=grants, redis=native_redis_client)
    message = "This model has been evaluated on 1/2 Danish evaluations."

    async def owned() -> None:
        """Keep the volunteer lease live throughout the recovery."""

    async def body() -> str:
        """Return the latest authoritative completion state.

        Returns:
            Public progress text to deliver.
        """
        return message

    github.lost_comment = True
    with pytest.raises(httpx.ReadError):
        await grants.ensure_progress_comment(
            identity=identity,
            issue_number=7,
            progress_key="model/da",
            prepare_body=body,
            assert_owned=owned,
        )
    message = (
        "I've now evaluated this model for Danish. There are 0 languages to go now."
    )
    assert await grants.ensure_progress_comment(
        identity=identity,
        issue_number=7,
        progress_key="model/da",
        prepare_body=body,
        assert_owned=owned,
    )
    assert len(github.comments) == 1
    assert message in str(github.comments[0]["body"])


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("heartbeat", "comment_status"), [(False, None), (True, None), (True, 403)]
)
async def test_reconciliation_assigns_missing_volunteer_after_comment(
    grants: UserGrants,
    github: GitHub,
    native_redis_client: Redis,
    monkeypatch: pytest.MonkeyPatch,
    heartbeat: bool,
    comment_status: int | None,
) -> None:
    """Repair assignment only after the retained volunteer authors confirmation."""
    monkeypatch.setenv("VOLUNTEER_MARKER_SECRET", "fabricated-marker-secret")
    monkeypatch.setenv("GITHUB_TOKEN", "fabricated-github-token")
    identity = await retain(grants=grants, redis=native_redis_client)
    github.comment_status = comment_status

    lease: Lease = {
        "issue_number": 7,
        "language": "da",
        "lease_id": "current-volunteer",
        "contributor": "volunteer",
        "expires_at": "2099-01-01T00:00:00Z",
        "ownership_mode": "public",
        "worker": "worker-da",
        "model_id": "org/model",
        "model_revision": "a" * 40,
        "model_type": "encoder",
        "model_metadata": {
            "architectures": [],
            "is_encoder_decoder": False,
            "model_type": "encoder",
            "pipeline_tag": "fill-mask",
        },
        "euroeval_version": "1.0",
        "worker_version": "1.0",
        "image_digest": "sha256:" + "a" * 64,
        "gpu_memory_utilisation": 0.8,
        "selected_gpu_index": 0,
        "selected_gpu_uuid": "gpu",
        "record_revision_required": True,
        "expected_scope": {
            "policy_version": "test",
            "language_group": "Danish",
            "task_groups": ["classification"],
            "warnings": [],
        },
    }
    assert await put_lease(redis=native_redis_client, lease=lease)
    current: MarkerLease = {
        "lease_id": "current-volunteer",
        "language": "da",
        "worker": "worker-da",
        "contributor": "volunteer",
        "expires_at": "2099-01-01T00:00:00Z",
        "ownership_mode": "public",
    }
    stale: MarkerLease = {
        "lease_id": "stale-swedish",
        "language": "sv",
        "worker": "worker-sv",
        "contributor": "OTHER-contributor",
        "expires_at": "2000-01-01T00:00:00Z",
        "ownership_mode": "public",
    }
    marker: VolunteerMarker = {
        "protocol_version": "volunteer-worker/v1",
        "coordinator": "broker",
        "submission": "active",
        "leases": [
            {
                **current,
                "lease_id": "expired-volunteer",
                "language": "fi",
                "expires_at": "2000-01-01T00:00:00Z",
            },
            current,
            stale,
        ],
    }
    signed = sign_volunteer_marker(issue_number=7, marker=marker)
    issue: GithubIssue = {
        "number": 7,
        "title": "Evaluation",
        "body": "<!-- euroeval-volunteer-worker:v1 " + json.dumps(signed) + " -->",
        "state": "open",
        "assignees": [],
    }

    class IssueHTTP:
        async def __call__(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/repos/EuroEval/EuroEval/issues/7":
                if request.method == "GET":
                    return httpx.Response(200, json=issue)
                if request.method == "PATCH":
                    issue["body"] = json.loads(request.content)["body"]
                    return httpx.Response(200, json=issue)
            if path == "/repos/EuroEval/EuroEval/issues/7/assignees":
                if request.method == "POST" and github.comments:
                    if heartbeat:
                        await asyncio.sleep(3.1)
                    issue["assignees"] = [{"login": "volunteer"}]
                    return httpx.Response(200, json=issue)
            if path == "/repos/EuroEval/EuroEval/assignees/volunteer":
                return httpx.Response(404)
            return await github(request)

    async def assert_owned() -> None:
        return None

    async with httpx.AsyncClient(transport=httpx.MockTransport(IssueHTTP())) as client:
        if heartbeat:
            app = create_app(http_client=client)
            app.state.redis = native_redis_client
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as worker:
                credential = "credential"
                for attempt in range(2):
                    response = await worker.post(
                        "/api/worker/heartbeat",
                        headers={"Authorization": f"Bearer {credential}"},
                        json={
                            "protocol_version": "volunteer-worker/v1",
                            "lease_id": lease["lease_id"],
                        },
                    )
                    if comment_status is not None and attempt == 0:
                        assert response.status_code == 401, response.text
                        assert response.json()["code"] == "github_grant_invalid"
                        with pytest.raises(InvalidGrant):
                            await grants.check_user_grant(identity=identity)
                        renewed_marker = parse_volunteer_marker(body=issue["body"])
                        assert renewed_marker is not None
                        assert any(
                            item["lease_id"] == lease["lease_id"]
                            for item in renewed_marker["leases"]
                        )
                        credential = "reauthorized"
                        await native_redis_client.set(
                            name="euroeval:worker:credential:"
                            + hashlib.sha256(credential.encode()).hexdigest(),
                            value=json.dumps(
                                {"contributor": "volunteer", "grant_mode": "app"}
                            ),
                        )
                        now = int(time.time() * 1000)
                        await grants.retain_user_grant(
                            access_token="access.rotated",
                            refresh_token="refresh.rotated",
                            access_expires=now + 3600000,
                            refresh_expires=now + 86400000,
                            credential=credential,
                            expected_login="volunteer",
                        )
                    else:
                        assert response.status_code == 200, response.text
        else:
            await GithubClient(http=client).reconcile_public_assignments(
                redis=native_redis_client,
                issue=issue,
                marker=signed,
                assert_owned=assert_owned,
                identity=identity,
            )
    assert issue["assignees"] == [{"login": "volunteer"}]
    observed_marker = parse_volunteer_marker(body=issue["body"])
    assert observed_marker is not None
    assert observed_marker["public_assignees"] == ["volunteer"]
    assert len(github.comments) == 1
    assert github.comments[0]["user"] == {"id": 4, "login": "volunteer"}


@pytest.fixture
def github(monkeypatch: pytest.MonkeyPatch) -> GitHub:
    """Configure a fake App with real cryptographic keys and no live credentials.

    Args:
        monkeypatch:
            Isolated environment editor.

    Returns:
        In-memory provider.
    """
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    values = {
        "VOLUNTEER_GITHUB_APP_CLIENT_ID": "client",
        "VOLUNTEER_GITHUB_APP_CLIENT_SECRET": "secret",
        "VOLUNTEER_GITHUB_APP_ID": "1",
        "VOLUNTEER_GITHUB_APP_PRIVATE_KEY": key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode(),
        "VOLUNTEER_GITHUB_APP_INSTALLATION_ID": "2",
        "VOLUNTEER_GITHUB_APP_REPOSITORY_ID": "386992479",
        "VOLUNTEER_GITHUB_APP_TOKEN_ENCRYPTION_KEY": base64.b64encode(
            bytes(range(32))
        ).decode(),
    }
    for name, value in values.items():
        monkeypatch.setenv(name=name, value=value)
    return GitHub(key=key)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "error", "expected_status"),
    [
        (200, "bad_refresh_token", 401),
        (400, "invalid_grant", 401),
        (503, "temporarily_unavailable", 503),
        (200, "incorrect_client_credentials", 503),
    ],
)
async def test_refresh_failure_distinguishes_reauth_from_provider_errors(
    grants: UserGrants,
    github: GitHub,
    native_redis_client: Redis,
    status: int,
    error: str,
    expected_status: int,
) -> None:
    """Request user consent only for an explicitly rejected renewable grant.

    Args:
        grants: Public retained-authority module.
        github: Synthetic OAuth and comment provider.
        native_redis_client: Isolated credential store.
        status: OAuth provider's HTTP status.
        error: OAuth error, including errors returned in HTTP 200 responses.
        expected_status: Public error classification.
    """
    identity = await retain(grants=grants, redis=native_redis_client, access_seconds=1)
    github.refresh_status = status
    github.refresh_error = error
    with pytest.raises(HTTPException) as caught:
        await grants.check_user_grant(identity=identity)
    assert caught.value.status_code == expected_status
    if expected_status == 401:
        assert isinstance(caught.value, InvalidGrant)
    assert github.comments == []


@pytest.mark.anyio
@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("progress", [False, True])
async def test_rejected_comment_authority_is_durable(
    grants: UserGrants,
    github: GitHub,
    native_redis_client: Redis,
    status: int,
    progress: bool,
) -> None:
    """Rejected intended-comment authority remains invalid on later checks.

    Args:
        grants: Public retained-authority module.
        github: Stateful synthetic comment provider.
        native_redis_client: Isolated credential store.
        status: Definitive rejection requiring user consent.
        progress: Whether the intended write is a progress update.
    """
    identity = await retain(grants=grants, redis=native_redis_client)
    github.comment_status = status

    async def body() -> str:
        """Return the ordinary progress message.

        Returns:
            Public progress text.
        """
        return "Evaluation is in progress."

    with pytest.raises(InvalidGrant):
        if progress:
            await grants.ensure_progress_comment(
                identity=identity,
                issue_number=7,
                progress_key="evaluation/da",
                prepare_body=body,
                assert_owned=_completed,
            )
        else:
            await grants.ensure_volunteer_comment(
                identity=identity, issue_number=7, assert_owned=_completed
            )

    with pytest.raises(InvalidGrant):
        await grants.check_user_grant(identity=identity)
    assert github.comments == []


@pytest.mark.anyio
@pytest.mark.parametrize("revoke", [False, True])
async def test_rotation_survives_verification_failure(
    grants: UserGrants, github: GitHub, native_redis_client: Redis, revoke: bool
) -> None:
    """Recover or revoke rotated authority after its verification read fails.

    Args:
        grants: Public grant service.
        github: Stateful token-rotating provider.
        native_redis_client: Isolated real Redis.
        revoke: Whether to revoke instead of retrying assignment confirmation.
    """
    identity = await retain(grants=grants, redis=native_redis_client, access_seconds=1)
    github.rotated_verification_failures = 1

    async def owned() -> None:
        """Represent the caller's held issue mutex."""
        return None

    with pytest.raises(httpx.ReadError):
        await grants.ensure_volunteer_comment(
            identity=identity, issue_number=7, assert_owned=owned
        )
    async with httpx.AsyncClient(transport=httpx.MockTransport(github)) as client:
        recovered = UserGrants(http=client, redis=native_redis_client)
        if revoke:
            await recovered.revoke_user_grant(identity=identity)
            assert github.revoked
            assert not github.comments
        else:
            assert await recovered.ensure_volunteer_comment(
                identity=identity, issue_number=7, assert_owned=owned
            )
            assert len(github.comments) == 1
    assert github.refreshes == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    "outcome", ["lost", "cancelled", "malformed", "malformed-error"]
)
async def test_uncertain_refresh_is_not_replayed(
    grants: UserGrants, github: GitHub, native_redis_client: Redis, outcome: str
) -> None:
    """Preserve an uncertain token rotation without resending its predecessor.

    Args:
        grants: Public grant module used to retain the initial authority.
        github: Stateful synthetic rotating token provider.
        native_redis_client: Isolated credential and reservation store.
        outcome: Lost, cancelled or malformed refresh response.
    """
    identity = await retain(grants=grants, redis=native_redis_client, access_seconds=1)

    async def provider(request: httpx.Request) -> httpx.Response:
        """Lose returned rotated credentials after the provider accepted refresh.

        Args:
            request: Outbound provider operation.

        Returns:
            Ordinary provider response or malformed refresh result.

        Raises:
            httpx.ReadError: If the refresh response is lost.
            asyncio.CancelledError: If the refresh request is cancelled.
        """
        response = await github(request)
        if request.url.path == "/login/oauth/access_token":
            if outcome == "lost":
                raise httpx.ReadError("Refresh response lost", request=request)
            if outcome == "cancelled":
                raise asyncio.CancelledError()
            if outcome == "malformed-error":
                return httpx.Response(200, json={"error": []})
            return httpx.Response(200, json={"access_token": "access.rotated"})
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
        checked = UserGrants(http=client, redis=native_redis_client)
        with pytest.raises((httpx.ReadError, asyncio.CancelledError, HTTPException)):
            await checked.check_user_grant(identity=identity)
        with pytest.raises(HTTPException) as caught:
            await checked.check_user_grant(identity=identity)
        assert caught.value.status_code == 503
    assert github.refreshes == 1
    assert github.comments == []
