"""Encrypted onboarding authority and fenced, retryable revocation."""

from __future__ import annotations

import asyncio
import base64
import collections.abc as c
import hashlib
import json
import math
import os
import re
import secrets
import time
import typing as t
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import HTTPException
from redis.asyncio import Redis

from . import VOLUNTEER_GITHUB_APP_SETTINGS
from .dependencies import fetch_with_retry, require_env

_NAMES = VOLUNTEER_GITHUB_APP_SETTINGS
_PREFIX = "euroeval:worker:user-grant:"
_CREDENTIAL = "euroeval:worker:credential:"
_PERMISSIONS = {"issues": "write", "metadata": "read"}
_COMMENT = "I'd like to evaluate this."
_RENEW = (
    "if redis.call('GET',KEYS[1]) == ARGV[1] then return "
    "redis.call('EXPIRE',KEYS[1],ARGV[2]) else return 0 end"
)
_DELETE = (
    "if redis.call('GET',KEYS[1]) == ARGV[1] then return "
    "redis.call('DEL',KEYS[1]) else return 0 end"
)
_PERSIST = """
if redis.call('GET',KEYS[1]) ~= ARGV[1] then return 0 end;
if redis.call('EXISTS',KEYS[2]) == 0 then return -1 end;
local old=redis.call('GET',KEYS[3]);
if ARGV[2] ~= '' and (not old or cjson.decode(old).generation ~= ARGV[2])
then return -2 end;
redis.call('SET',KEYS[3],ARGV[3],'EX',ARGV[4]); return 1
"""
_REMOVE = """
if redis.call('GET',KEYS[1]) ~= ARGV[1] then return 0 end;
local old=redis.call('GET',KEYS[2]);
if ARGV[2] ~= '' and old ~= ARGV[2] then return -1 end;
redis.call('DEL',KEYS[2],KEYS[3]); return 1
"""

_STAGE_ROTATION = """
if redis.call('GET',KEYS[1]) ~= ARGV[1] then return 0 end;
if redis.call('EXISTS',KEYS[2]) == 0 then return -1 end;
local old=redis.call('GET',KEYS[3]);
if not old or cjson.decode(old).generation ~= ARGV[2] then return -2 end;
redis.call('SET',KEYS[4],ARGV[3],'EX',2592000); return 1
"""

_CLEAR_PENDING = """
if redis.call('GET',KEYS[1]) == ARGV[1] then
return redis.call('DEL',KEYS[2]) else return 0 end
"""


class InvalidGrant(HTTPException):
    """Renewable authority is missing, revoked, corrupted, or from another identity."""

    def __init__(self) -> None:
        """Build the deployed reauthorization response."""
        super().__init__(
            status_code=401,
            detail={
                "error": "GitHub App authorization must be renewed.",
                "code": "github_grant_invalid",
            },
        )


@dataclass(frozen=True)
class _Config:
    """Concrete installation identity and non-printable encryption credentials."""

    client_id: str
    client_secret: str = field(repr=False)
    app_id: str
    private_key: str = field(repr=False)
    installation_id: str
    repository_id: str
    key: bytes = field(repr=False)


def _decode(value: str) -> bytes:
    """Decode the URL-safe/unpadded and standard base64 forms used by old grants.

    Args:
        value:
            Encoded configuration or envelope bytes.

    Returns:
        Decoded bytes.
    """
    compact = re.sub(r"[\t\r\n\f ]", "", value)
    return base64.b64decode(
        compact + "=" * (-len(compact) % 4), altchars=b"-_", validate=True
    )


def _encode(value: bytes) -> str:
    """Encode the deployed URL-safe unpadded base64 form.

    Args:
        value:
            Binary envelope or JWT data.

    Returns:
        Encoded text.
    """
    return base64.urlsafe_b64encode(value).decode().rstrip("=")


def app_grant_enabled() -> bool:
    """Enable App grants only for a complete, valid installation configuration.

    Returns:
        Whether App grants are configured.

    Raises:
        HTTPException:
            If partial or invalid configuration would weaken authority.
    """
    present = [name for name in _NAMES if os.getenv(name)]
    if len(present) != len(_NAMES):
        raise HTTPException(503, "GitHub App grant configuration is incomplete.")
    if os.getenv(_NAMES[5]) != "386992479":
        raise HTTPException(503, "GitHub App repository configuration is invalid.")
    try:
        key = _decode(value=require_env(name=_NAMES[6]))
    except ValueError as error:
        raise HTTPException(
            503, "GitHub App token encryption key must be 32 bytes in base64."
        ) from error
    if len(key) != 32:
        raise HTTPException(
            503, "GitHub App token encryption key must be 32 bytes in base64."
        )
    private_key = os.getenv(_NAMES[3], "").replace("\\n", "\n")
    try:
        if not private_key.strip().startswith("-----BEGIN PRIVATE KEY-----"):
            raise HTTPException(
                503, "GitHub App private key must be a valid PKCS8 RSA key."
            )
        parsed_key = serialization.load_pem_private_key(
            private_key.encode(), password=None
        )
    except (ValueError, TypeError) as error:
        raise HTTPException(
            503, "GitHub App private key must be a valid PKCS8 RSA key."
        ) from error
    if not isinstance(parsed_key, rsa.RSAPrivateKey):
        raise HTTPException(503, "GitHub App private key must be RSA.")
    return True


class WorkerIdentity(t.TypedDict):
    """A verified contributor and the hash of their opaque broker credential."""

    hash: str
    contributor: str


class _Grant(t.TypedDict):
    """The persisted, encrypted grant wire format."""

    version: int
    generation: str
    userId: int
    contributor: str
    credentialHash: str
    clientId: str
    access: str
    refresh: str
    accessExpires: int
    refreshExpires: int
    reauthorizationRequired: t.NotRequired[bool]
    refreshPending: t.NotRequired[bool]


class UserGrants:
    """Retain minimal GitHub authority without exposing or resurrecting user tokens."""

    def __init__(self, http: httpx.AsyncClient, redis: Redis) -> None:
        """Use the application's existing connection pools.

        Args:
            http:
                Outbound HTTP client.
            redis:
                Official asynchronous Redis client.
        """
        self.http = http
        self.redis = redis

    async def check_user_grant(self, identity: WorkerIdentity) -> None:
        """Confirm retained user authority is live and belongs to this worker.

        Args:
            identity: Verified worker whose retained authority must be checked.

        Raises:
            InvalidGrant: If the user must complete device authorization again.
        """
        config = self._config()
        await self.verify_app_installation()
        key = f"{_PREFIX}{identity['hash']}"
        async with self._lock(key=f"{key}:lock") as lock_token:
            encrypted = await self.redis.get(key)
            if not isinstance(encrypted, str):
                raise InvalidGrant()
            grant = self._unseal(
                raw=encrypted, config=config, credential_hash=identity["hash"]
            )
            if (
                grant.get("reauthorizationRequired")
                or grant["contributor"].casefold() != identity["contributor"].casefold()
                or grant["refreshExpires"] <= time.time() * 1000
            ):
                raise InvalidGrant()
            renewed = await self._renew_live_grant(
                identity=identity, config=config, grant=grant, lock_token=lock_token
            )
            user_id, login = await self._verify_user(
                config=config, access=renewed["access"]
            )
            if (
                user_id != renewed["userId"]
                or login.casefold() != renewed["contributor"].casefold()
            ):
                raise InvalidGrant()

    def _config(self) -> _Config:
        """Resolve exact installation identity and encryption configuration.

        Returns:
            Validated concrete configuration.

        Raises:
            HTTPException:
                If App grants are not configured.
        """
        if not app_grant_enabled():
            raise HTTPException(503, "GitHub App grants are not configured.")
        values = [require_env(name=name) for name in _NAMES]
        return _Config(
            client_id=values[0],
            client_secret=values[1],
            app_id=values[2],
            private_key=values[3].replace("\\n", "\n"),
            installation_id=values[4],
            repository_id=values[5],
            key=_decode(value=values[6]),
        )

    @asynccontextmanager
    async def _lock(self, key: str) -> c.AsyncIterator[str]:
        """Renew a token-owned grant/comment lock without deleting a successor.

        Args:
            key:
                Grant or comment lock key.

        Yields:
            Opaque owner token used by Lua mutation fences.

        Raises:
            HTTPException:
                If another operation owns this lock.
        """
        token = secrets.token_urlsafe(nbytes=18)
        if not await self.redis.set(name=key, value=token, ex=30, nx=True):
            raise HTTPException(409, "GitHub authorization is busy; retry.")

        async def renew() -> None:
            """Keep the owned lock alive; mutation scripts remain authoritative."""
            while True:
                await asyncio.sleep(10)
                with suppress(Exception):
                    await self.redis.execute_command(
                        *["EVAL", _RENEW, "1", key, token, "30"]
                    )

        task = asyncio.create_task(renew())
        try:
            yield token
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            with suppress(Exception):
                await self.redis.execute_command(*["EVAL", _DELETE, "1", key, token])

    async def _renew_live_grant(
        self, identity: WorkerIdentity, config: _Config, grant: _Grant, lock_token: str
    ) -> _Grant:
        """Recover or refresh authority without losing returned rotated credentials.

        Args:
            identity: Authenticated worker identity.
            config: Configured App and encryption authority.
            grant: Existing verified grant.
            lock_token: Held grant-lock owner.

        Returns:
            Verified, durably persisted authority.

        Raises:
            InvalidGrant: If refresh, identity, or persistence fencing fails.
            HTTPException: If refresh is retryable or its response is malformed.
            asyncio.CancelledError: After preserving any returned token rotation.
        """
        key = f"{_PREFIX}{identity['hash']}"
        rotation_key = f"{key}:rotation"
        pending = await self.redis.get(rotation_key)
        rotated: _Grant | None = None
        if isinstance(pending, str):
            candidate = self._unseal(
                raw=pending, config=config, credential_hash=identity["hash"]
            )
            if candidate["generation"] == grant["generation"]:
                rotated = candidate
        if rotated is None and grant["accessExpires"] > time.time() * 1000 + 60_000:
            return grant
        if rotated is None:
            if grant.get("refreshPending"):
                raise HTTPException(503, "GitHub token refresh outcome is uncertain.")
            await self._save_fenced_grant(
                identity=identity,
                config=config,
                grant={**grant, "refreshPending": True},
                lock_token=lock_token,
            )
            response = await self.http.post(
                "https://github.com/login/oauth/access_token",
                headers={
                    "accept": "application/json",
                    "content-type": "application/json",
                },
                json={
                    "client_id": config.client_id,
                    "client_secret": config.client_secret,
                    "grant_type": "refresh_token",
                    "refresh_token": grant["refresh"],
                },
                follow_redirects=False,
            )
            if not response.is_success:
                await self._save_fenced_grant(
                    identity=identity, config=config, grant=grant, lock_token=lock_token
                )
            try:
                data = response.json()
                oauth_error = data.get("error") if isinstance(data, dict) else None
                if oauth_error is not None and response.is_success:
                    if not isinstance(oauth_error, str) or not oauth_error:
                        raise HTTPException(
                            503, "GitHub user authority could not be renewed."
                        )
                    await self._save_fenced_grant(
                        identity=identity,
                        config=config,
                        grant=grant,
                        lock_token=lock_token,
                    )
                if (
                    oauth_error in {"invalid_grant", "bad_refresh_token"}
                    and response.status_code < 500
                    and response.status_code != 429
                ):
                    raise InvalidGrant()
                if not response.is_success or oauth_error is not None:
                    raise HTTPException(
                        503, "GitHub user authority could not be renewed."
                    )
                access, refresh = data["access_token"], data["refresh_token"]
                access_life, refresh_life = (
                    data["expires_in"],
                    data["refresh_token_expires_in"],
                )
                if (
                    not all(
                        type(value) in (int, float)
                        and math.isfinite(value)
                        and value > 0
                        for value in (access_life, refresh_life)
                    )
                    or not isinstance(access, str)
                    or not access
                    or not isinstance(refresh, str)
                    or not refresh
                ):
                    raise HTTPException(
                        503, "GitHub user authority could not be renewed."
                    )
            except (ValueError, KeyError, TypeError, AttributeError):
                raise HTTPException(
                    503, "GitHub user authority could not be renewed."
                ) from None
            now = time.time() * 1000
            # The staging envelope remains bound to the predecessor generation.
            # It is never usable for comments until identity verification succeeds.
            rotated = {
                **grant,
                "access": access,
                "refresh": refresh,
                "accessExpires": int(now + access_life * 1000),
                "refreshExpires": int(now + refresh_life * 1000),
            }
            operation = asyncio.create_task(
                self.redis.execute_command(
                    "EVAL",
                    _STAGE_ROTATION,
                    "4",
                    f"{key}:lock",
                    f"{_CREDENTIAL}{identity['hash']}",
                    key,
                    rotation_key,
                    lock_token,
                    grant["generation"],
                    self._seal(record=rotated, config=config),
                )
            )
            try:
                outcome = await asyncio.shield(operation)
            except asyncio.CancelledError:
                # Finish the bounded Redis write before releasing its owner lock.
                await operation
                raise
            if outcome != 1:
                raise InvalidGrant()
        user_id, login = await self._verify_user(
            config=config, access=rotated["access"]
        )
        if (
            user_id != grant["userId"]
            or login.casefold() != grant["contributor"].casefold()
        ):
            raise InvalidGrant()
        rotated = {**rotated, "generation": secrets.token_urlsafe(nbytes=18)}
        now = time.time() * 1000
        outcome = await self.redis.execute_command(
            "EVAL",
            _PERSIST,
            "3",
            f"{key}:lock",
            f"{_CREDENTIAL}{identity['hash']}",
            key,
            lock_token,
            grant["generation"],
            self._seal(record=rotated, config=config),
            str(
                max(
                    1, min(2592000, math.ceil((rotated["refreshExpires"] - now) / 1000))
                )
            ),
        )
        if outcome != 1:
            raise InvalidGrant()
        await self._clear_comment_pending(
            lock_key=f"{key}:lock", lock_token=lock_token, pending_key=rotation_key
        )
        return rotated

    async def _clear_comment_pending(
        self, lock_key: str, lock_token: str, pending_key: str
    ) -> None:
        """Clear only this operation's reservation after a definitive rejection."""
        await self.redis.execute_command(
            *["EVAL", _CLEAR_PENDING, "2", lock_key, pending_key, lock_token]
        )

    async def _save_fenced_grant(
        self, identity: WorkerIdentity, config: _Config, grant: _Grant, lock_token: str
    ) -> None:
        """Persist authority only while its credential, generation and lock survive.

        Args:
            identity: Verified worker owning the retained grant.
            config: Configured encryption authority.
            grant: Updated encrypted authority to persist.
            lock_token: Held grant-lock owner.

        Raises:
            InvalidGrant: If the authority was revoked or replaced.
        """
        key = f"{_PREFIX}{identity['hash']}"
        ttl = max(
            1,
            min(
                2592000,
                math.ceil((grant["refreshExpires"] - time.time() * 1000) / 1000),
            ),
        )
        outcome = await self.redis.execute_command(
            "EVAL",
            _PERSIST,
            "3",
            f"{key}:lock",
            f"{_CREDENTIAL}{identity['hash']}",
            key,
            lock_token,
            grant["generation"],
            self._seal(record=grant, config=config),
            str(ttl),
        )
        if outcome != 1:
            raise InvalidGrant()

    def _seal(self, record: _Grant, config: _Config) -> str:
        """Encrypt tokens with credential/generation-bound authenticated data.

        Args:
            record:
                Verified token record.
            config:
                Encryption configuration.

        Returns:
            Compatible encrypted JSON envelope.
        """
        iv = secrets.token_bytes(nbytes=12)
        plaintext = json.dumps(
            record, separators=(",", ":"), ensure_ascii=False
        ).encode()
        encrypted = AESGCM(config.key).encrypt(
            iv, plaintext, f"{record['credentialHash']}:{record['generation']}".encode()
        )
        return json.dumps(
            {
                "version": 1,
                "generation": record["generation"],
                "iv": _encode(value=iv),
                "ciphertext": _encode(value=encrypted),
            },
            separators=(",", ":"),
        )

    def _unseal(self, raw: str, config: _Config, credential_hash: str) -> _Grant:
        """Authenticate encrypted authority before making it available to any caller.

        Args:
            raw:
                Persisted envelope.
            config:
                Current App identity and key.
            credential_hash:
                Required credential binding.

        Returns:
            Authenticated grant record.

        Raises:
            InvalidGrant:
                If integrity, identity, or configuration binding fails.
        """
        try:
            envelope = json.loads(raw)
            if (
                type(envelope["version"]) is not int
                or envelope["version"] != 1
                or not envelope["generation"]
            ):
                raise InvalidGrant()
            plain = AESGCM(config.key).decrypt(
                _decode(value=envelope["iv"]),
                _decode(value=envelope["ciphertext"]),
                f"{credential_hash}:{envelope['generation']}".encode(),
            )
            record = json.loads(plain)
            if (
                type(record["version"]) is not int
                or record["version"] != 1
                or record["credentialHash"] != credential_hash
                or record["generation"] != envelope["generation"]
                or record["clientId"] != config.client_id
            ):
                raise InvalidGrant()
            return t.cast(_Grant, record)
        except Exception as error:
            raise InvalidGrant() from error

    async def _verify_user(self, config: _Config, access: str) -> tuple[int, str]:
        """Verify the token belongs to this App and the reported GitHub user.

        Args:
            config:
                Exact App identity.
            access:
                User access token.

        Returns:
            Verified user ID and current login.

        Raises:
            InvalidGrant:
                If the token is rejected or identity does not match.
            HTTPException:
                If GitHub cannot reliably verify the authority.
        """
        response = await self._request(
            url="https://api.github.com/user", authorization=f"Bearer {access}"
        )
        if response.status_code == 401:
            raise InvalidGrant()
        if not response.is_success:
            raise HTTPException(503, "GitHub user authority could not be verified.")
        try:
            user = response.json()
        except ValueError:
            raise HTTPException(
                503, "GitHub user authority could not be verified."
            ) from None
        if not isinstance(user, dict):
            raise HTTPException(503, "GitHub user authority could not be verified.")
        checked = await self._request(
            url=f"https://api.github.com/applications/{config.client_id}/token",
            method="POST",
            authorization=self._basic(config=config),
            body={"access_token": access},
        )
        if checked.status_code == 404:
            raise InvalidGrant()
        if not checked.is_success:
            raise HTTPException(503, "GitHub App authority could not be verified.")
        try:
            data = checked.json()
        except ValueError:
            raise HTTPException(
                503, "GitHub App authority could not be verified."
            ) from None
        if not isinstance(data, dict):
            raise HTTPException(503, "GitHub App authority could not be verified.")
        app = data.get("app")
        matched_user = data.get("user")
        if (
            not isinstance(user.get("id"), int)
            or not isinstance(user.get("login"), str)
            or not user["login"]
            or not isinstance(app, dict)
            or not isinstance(matched_user, dict)
            or type(matched_user.get("id")) is not int
            or not isinstance(matched_user.get("login"), str)
            or not isinstance(data.get("token"), str)
            or not isinstance(app.get("client_id"), str)
        ):
            raise HTTPException(503, "GitHub authority response was malformed.")
        if (
            data["token"] != access
            or app["client_id"] != config.client_id
            or ("id" in app and str(app["id"]) != config.app_id)
            or matched_user.get("id") != user["id"]
            or matched_user["login"].casefold() != user["login"].casefold()
        ):
            raise InvalidGrant()
        return user["id"], user["login"]

    def _basic(self, config: _Config) -> str:
        """Create the App's OAuth token-management authorization.

        Args:
            config:
                Exact App configuration.

        Returns:
            Basic authorization header.
        """
        return (
            "Basic "
            + base64.b64encode(
                f"{config.client_id}:{config.client_secret}".encode()
            ).decode()
        )

    async def _request(
        self,
        url: str,
        method: str = "GET",
        *,
        authorization: str = "",
        body: object | None = None,
        accept: str = "application/vnd.github+json",
    ) -> httpx.Response:
        """Retry safe reads without blindly replaying a credential mutation.

        Args:
            url:
                GitHub endpoint.
            method (optional):
                HTTP method.
            authorization (optional):
                Required authorization header.
            body (optional):
                JSON request body.
            accept (optional):
                Expected response representation.

        Returns:
            Provider response.
        """
        headers = {"accept": accept, "x-github-api-version": "2022-11-28"}
        if authorization:
            headers["authorization"] = authorization
        return await fetch_with_retry(
            http=self.http, method=method, url=url, headers=headers, body=body
        )

    async def verify_app_installation(self) -> None:
        """Verify exact selected-repository permissions and revoke temporary access.

        Raises:
            HTTPException:
                If installation identity, scope, or token cleanup fails.
        """
        config = self._config()
        authorization = f"Bearer {self._jwt(config=config)}"
        response = await self._request(
            url=f"https://api.github.com/app/installations/{config.installation_id}",
            authorization=authorization,
        )
        if not response.is_success:
            raise HTTPException(503, "GitHub App installation could not be verified.")
        installation = response.json()
        if (
            str(installation.get("id")) != config.installation_id
            or installation.get("account", {}).get("login", "").lower() != "euroeval"
            or installation.get("repository_selection") != "selected"
            or installation.get("permissions") != _PERMISSIONS
        ):
            raise HTTPException(
                503, "GitHub App installation permissions or owner are invalid."
            )
        minted = await self._request(
            url=f"https://api.github.com/app/installations/{config.installation_id}/access_tokens",
            method="POST",
            authorization=authorization,
            body={"permissions": _PERMISSIONS},
        )
        data = minted.json()
        token = data.get("token")
        if not minted.is_success or not isinstance(token, str) or not token:
            raise HTTPException(
                503, "GitHub App repository access could not be verified."
            )
        try:
            if data.get("permissions") != _PERMISSIONS:
                raise HTTPException(
                    503, "GitHub App installation permissions are invalid."
                )
            repositories = []
            url = (
                data.get("repositories_url")
                or "https://api.github.com/installation/repositories"
            )
            for page in range(1, 101):
                listed = await self._request(
                    url=f"{url}{'&' if '?' in url else '?'}per_page=100&page={page}",
                    authorization=f"Bearer {token}",
                )
                if not listed.is_success:
                    raise HTTPException(
                        503, "GitHub App repository access could not be verified."
                    )
                batch = listed.json().get("repositories", [])
                repositories.extend(batch)
                if len(batch) < 100:
                    break
            else:
                raise HTTPException(
                    503, "GitHub App repository history is too large to verify."
                )
            if (
                len(repositories) != 1
                or str(repositories[0].get("id")) != config.repository_id
                or repositories[0].get("full_name", "").lower() != "euroeval/euroeval"
            ):
                raise HTTPException(
                    503, "GitHub App installation must select only EuroEval/EuroEval."
                )
        finally:
            try:
                revoked = await self._request(
                    url="https://api.github.com/installation/token",
                    method="DELETE",
                    authorization=f"Bearer {token}",
                )
            except httpx.HTTPError as error:
                raise HTTPException(
                    503, "Temporary GitHub App token could not be revoked."
                ) from error
            if not revoked.is_success and revoked.status_code != 404:
                raise HTTPException(
                    503, "Temporary GitHub App token could not be revoked."
                )

    def _jwt(self, config: _Config) -> str:
        """Sign the short-lived GitHub App JWT using its PKCS8 RSA key.

        Args:
            config:
                App issuer and private key.

        Returns:
            Signed RS256 assertion.

        Raises:
            HTTPException:
                If the configured key is not a valid PKCS8 RSA key.
        """
        try:
            if not config.private_key.strip().startswith("-----BEGIN PRIVATE KEY-----"):
                raise HTTPException(
                    503, "GitHub App private key must be a valid PKCS8 key."
                )
            key = serialization.load_pem_private_key(
                config.private_key.encode(), password=None
            )
            if not isinstance(key, rsa.RSAPrivateKey):
                raise HTTPException(503, "GitHub App private key must be RSA.")
            now = int(time.time())
            header = _encode(value=b'{"alg":"RS256","typ":"JWT"}')
            payload = _encode(
                value=json.dumps(
                    {"iat": now - 30, "exp": now + 540, "iss": config.app_id},
                    separators=(",", ":"),
                ).encode()
            )
            content = f"{header}.{payload}"
            signature = key.sign(content.encode(), padding.PKCS1v15(), hashes.SHA256())
            return f"{content}.{_encode(value=signature)}"
        except (ValueError, TypeError) as error:
            raise HTTPException(
                503, "GitHub App private key must be a valid PKCS8 key."
            ) from error

    async def discard_user_access_token(self, access_token: str) -> None:
        """Revoke a partially verified onboarding token before discarding it.

        Args:
            access_token:
                App user access token.

        Raises:
            HTTPException:
                If remote cleanup remains unconfirmed.
        """
        config = self._config()
        response = await self._request(
            url=f"https://api.github.com/applications/{config.client_id}/token",
            method="DELETE",
            authorization=self._basic(config=config),
            body={"access_token": access_token},
        )
        if not response.is_success and response.status_code != 404:
            raise HTTPException(503, "GitHub App token cleanup failed.")

    async def ensure_progress_comment(
        self,
        identity: WorkerIdentity,
        issue_number: int,
        progress_key: str,
        prepare_body: c.Callable[[], c.Awaitable[str]],
        assert_owned: c.Callable[[], c.Awaitable[None]],
    ) -> bool:
        """Publish progress without overwriting comments added by others.

        A hidden marker ties the comment to an immutable progress key. Updates are
        permitted only when that owned comment is also the latest issue comment.
        An uncertain write is reconciled from history and is never blindly replayed.

        Returns:
            Whether the intended body is confirmed in comment history or by response.

        Raises:
            ValueError: If progress_key is empty or excessively long.
            InvalidGrant: If retained authority or its fencing has changed.
            HTTPException: If GitHub history or a write cannot be safely confirmed.
        """
        if not progress_key or len(progress_key) > 512:
            raise ValueError("progress_key must contain 1 to 512 characters.")
        config = self._config()
        hash_value = identity["hash"]
        grant_key = f"{_PREFIX}{hash_value}"
        op_key = hashlib.sha256(progress_key.encode()).hexdigest()
        contributor_key = identity["contributor"].casefold()
        pending_key = (
            f"{_PREFIX}progress-comment:{contributor_key}:{issue_number}:{op_key}"
        )
        marker = f"<!-- euroeval-progress:{op_key} -->"

        async def history(access: str) -> list[dict[str, object]]:
            """Read all comment pages in order.

            Returns:
                The ordered comments.

            Raises:
                HTTPException: If the history cannot be verified safely.
            """
            entries: list[dict[str, object]] = []
            for page in range(1, 101):
                response = await self._request(
                    url=(
                        f"https://api.github.com/repos/EuroEval/EuroEval/issues/"
                        f"{issue_number}/comments?per_page=100&page={page}"
                    ),
                    authorization=f"Bearer {access}",
                )
                if not response.is_success or not isinstance(response.json(), list):
                    raise HTTPException(502, "Unable to verify issue comments.")
                batch = response.json()
                entries.extend(item for item in batch if isinstance(item, dict))
                if len(batch) < 100:
                    return entries
            raise HTTPException(
                502, "Issue comment history is too large to verify safely."
            )

        async with self._lock(key=f"{grant_key}:lock") as grant_lock:
            encrypted = await self.redis.get(grant_key)
            if not isinstance(encrypted, str):
                raise InvalidGrant()
            grant = self._unseal(
                raw=encrypted, config=config, credential_hash=hash_value
            )
            if (
                grant.get("reauthorizationRequired")
                or grant["contributor"].lower() != identity["contributor"].lower()
                or grant["refreshExpires"] <= time.time() * 1000
            ):
                raise InvalidGrant()
            grant = await self._renew_live_grant(
                identity=identity, config=config, grant=grant, lock_token=grant_lock
            )
            async with self._lock(key=f"{pending_key}:lock") as comment_lock:
                comments = await history(access=grant["access"])
                own = [
                    item
                    for item in comments
                    if marker in str(item.get("body", ""))
                    and isinstance(item.get("user"), dict)
                    and item["user"].get("id") == grant["userId"]
                    and str(item["user"].get("login", "")).lower()
                    == grant["contributor"].lower()
                ]
                pending_raw = await self.redis.get(pending_key)
                pending: dict[str, object] | None = None
                if isinstance(pending_raw, str):
                    with suppress(ValueError, TypeError):
                        decoded = json.loads(pending_raw)
                        if isinstance(decoded, dict):
                            pending = decoded
                if pending is not None:
                    intended = pending.get("body")
                    if any(item.get("body") == intended for item in own):
                        await self.redis.set(name=pending_key, value="done", ex=2592000)
                    else:
                        return False
                latest = comments[-1] if comments else None
                target = next((item for item in own if item is latest), None)
                await assert_owned()
                body = await prepare_body()
                body = f"{body.rstrip()}\n\n{marker}"
                # Re-read immediately before the write; any new comment changes the
                # permitted operation from edit to append.
                comments = await history(access=grant["access"])
                latest = comments[-1] if comments else None
                own = [
                    item
                    for item in comments
                    if marker in str(item.get("body", ""))
                    and isinstance(item.get("user"), dict)
                    and item["user"].get("id") == grant["userId"]
                    and str(item["user"].get("login", "")).lower()
                    == grant["contributor"].lower()
                ]
                target = next((item for item in own if item is latest), None)
                most_recent_own = own[-1] if own else None
                await assert_owned()
                latest_grant = await self.redis.get(grant_key)
                if (
                    not isinstance(latest_grant, str)
                    or self._unseal(
                        raw=latest_grant, config=config, credential_hash=hash_value
                    )["generation"]
                    != grant["generation"]
                    or not await self.redis.get(f"{_CREDENTIAL}{hash_value}")
                    or await self.redis.get(f"{pending_key}:lock") != comment_lock
                ):
                    raise InvalidGrant()
                intent = json.dumps({"body": body}, separators=(",", ":"))
                if most_recent_own is not None and most_recent_own.get("body") == body:
                    return True
                await self.redis.set(name=pending_key, value=intent, ex=2592000)
                try:
                    await assert_owned()
                except BaseException:
                    await self._clear_comment_pending(
                        lock_key=f"{pending_key}:lock",
                        lock_token=comment_lock,
                        pending_key=pending_key,
                    )
                    raise
                url = (
                    f"https://api.github.com/repos/EuroEval/EuroEval/issues/"
                    f"{issue_number}/comments"
                )
                try:
                    if target is None:
                        response = await self.http.post(
                            url,
                            headers={
                                "accept": "application/vnd.github+json",
                                "authorization": f"Bearer {grant['access']}",
                                "x-github-api-version": "2022-11-28",
                            },
                            json={"body": body},
                            follow_redirects=False,
                        )
                    else:
                        response = await self.http.patch(
                            f"https://api.github.com/repos/EuroEval/EuroEval/issues/comments/{target.get('id')}",
                            headers={
                                "accept": "application/vnd.github+json",
                                "authorization": f"Bearer {grant['access']}",
                                "x-github-api-version": "2022-11-28",
                            },
                            json={"body": body},
                            follow_redirects=False,
                        )
                    if response.status_code in {401, 403, 422}:
                        await self._clear_comment_pending(
                            lock_key=f"{pending_key}:lock",
                            lock_token=comment_lock,
                            pending_key=pending_key,
                        )
                        await self._check_comment_rejection(
                            response=response,
                            identity=identity,
                            config=config,
                            grant=grant,
                            lock_token=grant_lock,
                        )
                        raise HTTPException(502, "Unable to write progress comment.")
                    if not response.is_success:
                        raise HTTPException(502, "Unable to confirm progress comment.")
                    result = response.json()
                    author = result.get("user") if isinstance(result, dict) else None
                    if (
                        not isinstance(author, dict)
                        or author.get("id") != grant["userId"]
                        or str(author.get("login", "")).lower()
                        != grant["contributor"].lower()
                        or result.get("body") != body
                    ):
                        raise HTTPException(502, "Unable to confirm progress comment.")
                    await self.redis.set(name=pending_key, value="done", ex=2592000)
                    return True
                except BaseException:
                    raise

    async def _check_comment_rejection(
        self,
        response: httpx.Response,
        identity: WorkerIdentity,
        config: _Config,
        grant: _Grant,
        lock_token: str,
    ) -> None:
        """Record only confirmed user-authority rejection from an intended write.

        Args:
            response: Definitive comment rejection from GitHub.
            identity: Verified owner of the retained grant.
            config: Configured App and encryption authority.
            grant: Rejected authority and its observed generation.
            lock_token: Held grant-lock owner.

        Raises:
            InvalidGrant: If the user must authorise again.
        """
        if response.status_code == 403:
            if response.headers.get(
                "x-ratelimit-remaining"
            ) == "0" or response.headers.get("retry-after"):
                return
            try:
                data = response.json()
            except ValueError:
                return
            message = data.get("message") if isinstance(data, dict) else None
            if (
                not isinstance(message, str)
                or message.casefold() != "resource not accessible by integration"
            ):
                return
            await self.verify_app_installation()
        elif response.status_code != 401:
            return
        await self._require_reauthorization(
            identity=identity, config=config, grant=grant, lock_token=lock_token
        )
        raise InvalidGrant()

    async def _require_reauthorization(
        self, identity: WorkerIdentity, config: _Config, grant: _Grant, lock_token: str
    ) -> None:
        """Durably mark retained authority rejected by a user-authority operation.

        Args:
            identity: Verified worker whose authority was rejected.
            config: Configured App and encryption authority.
            grant: Rejected authority and its observed generation.
            lock_token: Held grant-lock owner.
        """
        grant = t.cast(_Grant, {**grant, "reauthorizationRequired": True})
        await self._save_fenced_grant(
            identity=identity, config=config, grant=grant, lock_token=lock_token
        )

    async def ensure_volunteer_comment(
        self,
        identity: WorkerIdentity,
        issue_number: int,
        assert_owned: c.Callable[[], c.Awaitable[None]],
    ) -> bool:
        """Confirm the authenticated worker's comment without replaying ambiguity.

        The ownership callback is checked before each possible comment mutation.
        A false result means a previous write may have committed and needs a later
        history scan; callers must not treat it as confirmed.

        Args:
            identity: Verified worker identity.
            issue_number: Public issue receiving the assignment-enabling comment.
            assert_owned: Async check of the caller's live lease.

        Returns:
            Whether the exact comment is confirmed under the verified user identity.

        Raises:
            InvalidGrant: If the retained authority is invalid or revoked.
            HTTPException: If GitHub cannot safely confirm or post the comment.
        """
        config = self._config()
        hash_value = identity["hash"]
        grant_key = f"{_PREFIX}{hash_value}"
        pending_key = f"{grant_key}:comment:{issue_number}"
        async with self._lock(key=f"{grant_key}:lock") as grant_lock:
            encrypted = await self.redis.get(grant_key)
            if not isinstance(encrypted, str):
                raise InvalidGrant()
            grant = self._unseal(
                raw=encrypted, config=config, credential_hash=hash_value
            )
            if (
                grant.get("reauthorizationRequired")
                or grant["contributor"].lower() != identity["contributor"].lower()
                or grant["refreshExpires"] <= time.time() * 1000
            ):
                raise InvalidGrant()
            grant = await self._renew_live_grant(
                identity=identity, config=config, grant=grant, lock_token=grant_lock
            )
            comment_lock_key = f"{pending_key}:lock"
            async with self._lock(key=comment_lock_key) as comment_lock:
                comments: list[object] = []
                for page in range(1, 101):
                    response = await self._request(
                        url=f"https://api.github.com/repos/EuroEval/EuroEval/issues/{issue_number}/comments?per_page=100&page={page}",
                        authorization=f"Bearer {grant['access']}",
                    )
                    if not response.is_success:
                        raise HTTPException(502, "Unable to verify issue comments.")
                    batch = response.json()
                    if not isinstance(batch, list):
                        raise HTTPException(502, "Unable to verify issue comments.")
                    comments.extend(batch)
                    if len(batch) < 100:
                        break
                else:
                    raise HTTPException(
                        502, "Issue comment history is too large to verify safely."
                    )
                if any(
                    isinstance(item, dict)
                    and item.get("body") == _COMMENT
                    and isinstance(item.get("user"), dict)
                    and item["user"].get("id") == grant["userId"]
                    and isinstance(item["user"].get("login"), str)
                    and item["user"]["login"].lower() == grant["contributor"].lower()
                    for item in comments
                ):
                    await self.redis.set(name=pending_key, value="done", ex=2592000)
                    return True
                if await self.redis.get(pending_key):
                    return False
                await assert_owned()
                latest = await self.redis.get(grant_key)
                credential = await self.redis.get(f"{_CREDENTIAL}{hash_value}")
                if (
                    not isinstance(latest, str)
                    or self._unseal(
                        raw=latest, config=config, credential_hash=hash_value
                    )["generation"]
                    != grant["generation"]
                    or not credential
                    or await self.redis.get(f"{comment_lock_key}") != comment_lock
                ):
                    raise InvalidGrant()
                await self.redis.set(name=pending_key, value="pending", ex=2592000)
                try:
                    await assert_owned()
                except BaseException:
                    # No comment request has started, so this reservation is safe
                    # to clear even when the ownership check was cancelled.
                    await asyncio.shield(
                        self._clear_comment_pending(
                            lock_key=comment_lock_key,
                            lock_token=comment_lock,
                            pending_key=pending_key,
                        )
                    )
                    raise
                try:
                    posted = await self.http.post(
                        f"https://api.github.com/repos/EuroEval/EuroEval/issues/{issue_number}/comments",
                        headers={
                            "accept": "application/vnd.github+json",
                            "authorization": f"Bearer {grant['access']}",
                            "x-github-api-version": "2022-11-28",
                        },
                        json={"body": _COMMENT},
                        follow_redirects=False,
                    )
                    if posted.status_code in {401, 403, 422}:
                        await self._clear_comment_pending(
                            lock_key=comment_lock_key,
                            lock_token=comment_lock,
                            pending_key=pending_key,
                        )
                        await self._check_comment_rejection(
                            response=posted,
                            identity=identity,
                            config=config,
                            grant=grant,
                            lock_token=grant_lock,
                        )
                        raise HTTPException(502, "Unable to post issue comment.")
                    if not posted.is_success:
                        raise HTTPException(502, "Unable to confirm issue comment.")
                    result = posted.json()
                    author = result.get("user") if isinstance(result, dict) else None
                    if (
                        not isinstance(author, dict)
                        or author.get("id") != grant["userId"]
                        or not isinstance(author.get("login"), str)
                        or author["login"].lower() != grant["contributor"].lower()
                    ):
                        raise HTTPException(
                            502, "Unable to confirm issue comment author."
                        )
                    await self.redis.set(name=pending_key, value="done", ex=2592000)
                    return True
                except BaseException:
                    # Preserve the reservation after any potentially committed POST.
                    raise

    async def retain_user_grant(
        self,
        access_token: str,
        refresh_token: str,
        access_expires: int,
        refresh_expires: int,
        credential: str,
        expected_login: str,
    ) -> None:
        """Verify and retain renewable authority without persisting plaintext tokens.

        Args:
            access_token:
                App user access token.
            refresh_token:
                Renewable refresh token.
            access_expires:
                Access expiry in Unix milliseconds.
            refresh_expires:
                Refresh expiry in Unix milliseconds.
            credential:
                Opaque worker credential.
            expected_login:
                Independently verified onboarding login.

        Raises:
            InvalidGrant:
                If login or renewable expiry does not match.
        """
        config = self._config()
        await self.verify_app_installation()
        user_id, login = await self._verify_user(config=config, access=access_token)
        now = int(time.time() * 1000)
        if (
            login.lower() != expected_login.lower()
            or not refresh_token
            or access_expires <= now
            or refresh_expires <= now
        ):
            raise InvalidGrant()
        record: _Grant = {
            "version": 1,
            "generation": secrets.token_urlsafe(nbytes=18),
            "userId": user_id,
            "contributor": login,
            "credentialHash": hashlib.sha256(credential.encode()).hexdigest(),
            "clientId": config.client_id,
            "access": access_token,
            "refresh": refresh_token,
            "accessExpires": access_expires,
            "refreshExpires": refresh_expires,
        }
        await self._persist(record=record, config=config)

    async def _persist(self, record: _Grant, config: _Config) -> None:
        """Commit an envelope only while its credential, generation, and lock agree.

        Args:
            record:
                Verified grant record.
            config:
                Encryption configuration.

        Raises:
            InvalidGrant:
                If authority was revoked.
            HTTPException:
                If lock ownership changed during persistence.
        """
        digest = record["credentialHash"]
        key = f"{_PREFIX}{digest}"
        async with self._lock(key=f"{key}:lock") as token:
            current = await self.redis.get(key)
            generation = (
                json.loads(current)["generation"] if isinstance(current, str) else ""
            )
            ttl = max(
                1,
                min(
                    2592000,
                    math.ceil((record["refreshExpires"] - time.time() * 1000) / 1000),
                ),
            )
            outcome = await self.redis.execute_command(
                *[
                    "EVAL",
                    _PERSIST,
                    "3",
                    f"{key}:lock",
                    f"{_CREDENTIAL}{digest}",
                    key,
                    token,
                    generation,
                    self._seal(record=record, config=config),
                    str(ttl),
                ]
            )
            if outcome == -1:
                raise InvalidGrant()
            if outcome != 1:
                raise HTTPException(409, "GitHub authorization changed; retry.")

    async def revoke_user_grant(self, identity: WorkerIdentity) -> None:
        """Remove local authority first and retain encrypted retryable remote cleanup.

        Args:
            identity:
                Authenticated identity, or hash of a pending revocation.

        Raises:
            HTTPException:
                If lock fencing or remote revocation remains unconfirmed.
        """
        try:
            config = self._config()
        except HTTPException:
            config = None
        key = f"{_PREFIX}{identity['hash']}"
        pending_key = f"{key}:revocation"
        async with self._lock(key=f"{key}:lock") as token:
            encrypted = await self.redis.get(key)
            rotation = await self.redis.get(f"{key}:rotation")
            if isinstance(rotation, str):
                encrypted = rotation
            if isinstance(encrypted, str):
                if config is None:
                    await self.redis.set(name=pending_key, value=encrypted, ex=2592000)
                else:
                    try:
                        grant = self._unseal(
                            raw=encrypted,
                            config=config,
                            credential_hash=identity["hash"],
                        )
                    except InvalidGrant:
                        # Keep the original encrypted envelope so a later retry with
                        # restored configuration can still authenticate its cleanup.
                        await self.redis.set(
                            name=pending_key, value=encrypted, ex=2592000
                        )
                    else:
                        pending: _Grant = {
                            **grant,
                            "generation": secrets.token_urlsafe(nbytes=18),
                            "userId": 0,
                            "contributor": "",
                            "refresh": "",
                            "accessExpires": int(time.time() * 1000),
                            "refreshExpires": int(time.time() * 1000) + 2592000000,
                        }
                        await self.redis.set(
                            name=pending_key,
                            value=self._seal(record=pending, config=config),
                            ex=2592000,
                        )
            await self.redis.delete(
                f"{_CREDENTIAL}{identity['hash']}", f"{key}:rotation"
            )
            removed = await self.redis.execute_command(
                *[
                    "EVAL",
                    _REMOVE,
                    "3",
                    f"{key}:lock",
                    key,
                    f"{_CREDENTIAL}{identity['hash']}",
                    token,
                    "",
                ]
            )
            if removed != 1:
                raise HTTPException(
                    503,
                    "Credential revocation could not confirm ownership; retry revoke.",
                )
        stored = await self.redis.get(pending_key)
        if config is None or not isinstance(stored, str):
            return
        try:
            pending = self._unseal(
                raw=stored, config=config, credential_hash=identity["hash"]
            )
        except InvalidGrant:
            return
        response = await self._request(
            url=f"https://api.github.com/applications/{config.client_id}/token",
            method="DELETE",
            authorization=self._basic(config=config),
            body={"access_token": pending["access"]},
        )
        if response.is_success or response.status_code == 404:
            await self.redis.delete(pending_key)
        else:
            raise HTTPException(
                503, "GitHub App token revocation is pending; retry revoke."
            )
