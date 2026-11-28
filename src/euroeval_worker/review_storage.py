"""Exact-file storage operations for volunteer-result review."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from huggingface_hub.errors import EntryNotFoundError

from .review_models import BucketApi, PublicStagingError, ReviewError

_MANIFEST_PREFIX = "volunteer/manifests"
_DECISION_PREFIX = "volunteer/decisions"


class BucketStore:
    """Small exact-file wrapper around Hugging Face bucket APIs."""

    def __init__(self, api: BucketApi, token: str, staging_bucket: str) -> None:
        """Initialise and verify the private staging bucket.

        Args:
                    api:
                        Api.
                    token:
                        Token.
                    staging_bucket:
                        Staging bucket.

        Raises:
                    PublicStagingError:
                        If the staging bucket is public.
        """
        self.api = api
        self.token = token
        self.staging_bucket = staging_bucket
        info = self.api.bucket_info(staging_bucket, token=token)
        if not info.private:
            raise PublicStagingError("HF_STAGING_BUCKET must be private")

    def list_all_decisions(self) -> list[str]:
        """List all legacy and content-addressed decision objects once.

        Returns:
            Sorted decision object paths.
        """
        entries = self.api.list_bucket_tree(
            self.staging_bucket,
            prefix=_DECISION_PREFIX,
            recursive=True,
            token=self.token,
        )
        return sorted(
            entry.path
            for entry in entries
            if getattr(entry, "type", None) == "file"
            and entry.path.startswith(f"{_DECISION_PREFIX}/")
            and entry.path.endswith(".json")
        )

    def list_decisions(self, submission_id: str) -> list[str]:
        """List all legacy and content-addressed decision objects.

        Args:
                    submission_id:
                        Submission id.

        Returns:
                    Sorted decision object paths.
        """
        prefix = f"{_DECISION_PREFIX}/{submission_id}"
        entries = self.api.list_bucket_tree(
            self.staging_bucket, prefix=prefix, recursive=True, token=self.token
        )
        legacy = f"{prefix}.json"
        return sorted(
            entry.path
            for entry in entries
            if getattr(entry, "type", None) == "file"
            and (entry.path == legacy or entry.path.startswith(f"{prefix}/"))
            and entry.path.endswith(".json")
        )

    def list_manifests(self) -> list[str]:
        """List durable submission manifests without consulting Redis.

        Returns:
            Sorted bucket paths for all manifests.
        """
        entries = self.api.list_bucket_tree(
            self.staging_bucket,
            prefix=_MANIFEST_PREFIX,
            recursive=True,
            token=self.token,
        )
        return sorted(
            entry.path
            for entry in entries
            if getattr(entry, "type", None) == "file" and entry.path.endswith(".json")
        )

    def read_optional(self, bucket: str, path: str) -> bytes | None:
        """Read an object when present.

        Args:
                    bucket:
                        Bucket.
                    path:
                        Path.

        Returns:
                    Exact object bytes, or ``None`` when absent.
        """
        entries = list(self.api.get_bucket_paths_info(bucket, [path], token=self.token))
        if not entries:
            return None
        return self.read(bucket=bucket, path=path)

    def read(self, bucket: str, path: str) -> bytes:
        """Download one exact bucket object.

        Args:
                    bucket:
                        Bucket.
                    path:
                        Path.

        Returns:
                    Exact object bytes.

        Raises:
                    ReviewError:
                        If the object cannot be found.
        """
        with tempfile.TemporaryDirectory(prefix="euroeval-review-") as directory:
            target = Path(directory) / "object"
            self.api.download_bucket_files(
                bucket, [(path, target)], raise_on_missing_files=True, token=self.token
            )
            if not target.is_file():
                raise ReviewError(f"Bucket object is missing: {bucket}/{path}")
            return target.read_bytes()

    def read_optional_many(
        self, bucket: str, paths: list[str]
    ) -> dict[str, bytes | None]:
        """Fetch existing objects together, retaining missing destinations.

        Args:
            bucket: Bucket to inspect.
            paths: Exact destination paths.

        Returns:
            Bytes for existing paths and None for absent paths.
        """
        if not paths:
            return {}
        entries = self.api.get_bucket_paths_info(bucket, paths, token=self.token)
        present = {entry.path for entry in entries if entry.type == "file"}
        contents = self.read_many(
            bucket=bucket, paths=[p for p in paths if p in present]
        )
        return {path: contents.get(path) for path in paths}

    def read_many(self, bucket: str, paths: list[str]) -> dict[str, bytes]:
        """Download exact objects in one SDK call, rejecting unsafe destinations.

        Args:
            bucket: Bucket containing the objects.
            paths: Exact bucket paths to download.

        Returns:
            Mapping from each requested path to its bytes.

        Raises:
            ReviewError: If any requested object is missing.
        """
        if not paths:
            return {}
        with tempfile.TemporaryDirectory(prefix="euroeval-review-") as directory:
            root = Path(directory).resolve()
            targets = [
                (path, root / f"{index}.object") for index, path in enumerate(paths)
            ]
            try:
                for start in range(0, len(targets), 10):
                    self.api.download_bucket_files(
                        bucket,
                        targets[start : start + 10],
                        raise_on_missing_files=True,
                        token=self.token,
                    )
            except (EntryNotFoundError, FileNotFoundError) as error:
                raise ReviewError(
                    f"Requested bucket object is missing in download batch: {bucket}"
                ) from error
            result: dict[str, bytes] = {}
            for path, target in targets:
                resolved = target.resolve()
                if root not in resolved.parents or not resolved.is_file():
                    raise ReviewError(f"Bucket object is missing: {bucket}/{path}")
                result[path] = resolved.read_bytes()
            return result

    def write_verified(self, bucket: str, path: str, content: bytes) -> None:
        """Upload bytes and verify destination metadata and content.

        Args:
            bucket:
                Bucket.
            path:
                Path.
            content:
                Content.

        Raises:
            ReviewError:
                If the bucket is not the staging bucket or verification fails.
        """
        if bucket != self.staging_bucket:
            raise ReviewError(
                "Canonical writes require an explicit publication session"
            )
        self.api.batch_bucket_files(
            bucket_id=bucket, add=[(content, path)], token=self.token
        )
        self.verify(bucket=bucket, path=path, content=content)

    def verify(self, bucket: str, path: str, content: bytes) -> None:
        """Verify an existing object's metadata, content, and digest.

        Args:
                    bucket:
                        Bucket.
                    path:
                        Path.
                    content:
                        Content.

        Raises:
                    ReviewError:
                        If the object does not match the expected bytes.
        """
        entries = list(self.api.get_bucket_paths_info(bucket, [path], token=self.token))
        if len(entries) != 1:
            raise ReviewError(f"Upload metadata is missing for {bucket}/{path}")
        entry = entries[0]
        if entry.path != path or entry.size != len(content) or not entry.xet_hash:
            raise ReviewError(f"Upload metadata is inconsistent for {bucket}/{path}")
        downloaded = self.read(bucket=bucket, path=path)
        if downloaded != content or content_digest(downloaded) != content_digest(
            content
        ):
            raise ReviewError(f"Upload verification failed for {bucket}/{path}")


def content_digest(content: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of bytes.

    Args:
        content: Bytes to hash.

    Returns:
        A 64-character lowercase hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(content).hexdigest()
