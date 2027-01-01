"""Data contracts for volunteer-result review."""

from __future__ import annotations

import collections.abc as c
import dataclasses
import typing as t
from pathlib import Path

from leaderboards.result_identity import ResultIdentity

from .types import InvalidBenchmarkOutcome

JsonObject: t.TypeAlias = dict[str, object]
BrokerPromoter: t.TypeAlias = t.Callable[
    [int, str, str, str, list[dict[str, str]], str], None
]
BrokerReservation: t.TypeAlias = t.Callable[
    [int, str, str, str, list[dict[str, str]], str | None], "BrokerReservationResult"
]
BrokerRenewer: t.TypeAlias = t.Callable[
    [int, str, str, str, list[dict[str, str]], str], str
]
BrokerBinder: t.TypeAlias = t.Callable[
    [int, str, str, str, str, list[dict[str, str]]], str
]


@dataclasses.dataclass(frozen=True)
class BrokerReservationResult:
    """Reservation token and server-bound decision metadata."""

    token: str
    decision_reviewer: str
    decision_created_at: str
    decision_digest: str | None = None
    status: t.Literal["reserved", "terminal"] = "reserved"


class BucketEntry(t.Protocol):
    """Bucket file metadata used for exact verification."""

    type: str
    path: str
    size: int
    xet_hash: str


class BucketInfo(t.Protocol):
    """Bucket visibility metadata used by the reviewer."""

    private: bool


class BucketApi(t.Protocol):
    """HfApi bucket operations required by the reviewer."""

    def batch_bucket_files(
        self, bucket_id: str, *, add: list[tuple[bytes, str]], token: str
    ) -> object:
        """Upload the supplied files to a bucket.

        Args:
            bucket_id: Target bucket identifier.
            add: Byte-content and destination-path pairs to upload.
            token: Hugging Face authentication token.

        Returns:
            The API response returned for the batch upload.
        """
        ...

    def bucket_info(self, bucket_id: str, *, token: str) -> BucketInfo:
        """Return bucket visibility metadata.

        Args:
            bucket_id: Bucket identifier to inspect.
            token: Hugging Face authentication token.

        Returns:
            Metadata exposing whether the bucket is private.
        """
        ...

    def download_bucket_files(
        self,
        bucket_id: str,
        files: list[tuple[str, Path]],
        *,
        raise_on_missing_files: bool,
        token: str,
    ) -> None:
        """Download selected bucket files.

        Args:
            bucket_id:
                Bucket id.
            files:
                Files.
            raise_on_missing_files:
                Raise on missing files.
            token:
                Token.
        """
        ...

    def get_bucket_paths_info(
        self, bucket_id: str, paths: list[str], *, token: str
    ) -> c.Iterable[BucketEntry]:
        """Return metadata for selected paths.

        Args:
            bucket_id: Bucket containing the paths.
            paths: Exact bucket paths to inspect.
            token: Hugging Face authentication token.

        Returns:
            An iterable of metadata entries for the requested paths.
        """
        ...

    def list_bucket_tree(
        self, bucket_id: str, prefix: str, *, recursive: bool, token: str
    ) -> c.Iterable[BucketEntry]:
        """List files beneath a bucket prefix.

        Args:
            bucket_id: Bucket to list.
            prefix: Path prefix to list beneath.
            recursive: Whether to include descendants recursively.
            token: Hugging Face authentication token.

        Returns:
            An iterable of file metadata entries beneath the prefix.

        Raises:
            NotImplementedError: If the bucket API does not implement tree listing.
        """
        raise NotImplementedError(
            f"BucketApi implementations must handle recursive={recursive!r}"
        )


@dataclasses.dataclass(frozen=True)
class CanonicalObservation:
    """Canonical destination observed while preparing a review plan."""

    identity: ResultIdentity
    canonical_path: str
    predecessor_digest: str | None
    predecessor_content: bytes | None
    replacement: bool
    conflict: str | None = None


class ReviewError(RuntimeError):
    """Raised when staged evidence cannot be safely promoted."""


class PublicStagingError(ReviewError):
    """Raised when the configured staging bucket is publicly readable."""


@dataclasses.dataclass(frozen=True)
class ValidatedRecord:
    """One byte-verified, schema-verified staged result."""

    identity: ResultIdentity
    digest: str
    staged_path: str
    canonical_path: str
    content: bytes
    scores: tuple[tuple[str, float], ...]
    warnings: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ReviewReport:
    """Independently validated evidence for one submission."""

    submission_id: str
    issue_number: int
    contributor: str
    model_id: str
    model_revision: str
    language: str
    euroeval_version: str
    provenance: JsonObject
    expected_identities: tuple[ResultIdentity, ...]
    records: tuple[ValidatedRecord, ...]
    canonical_observations: tuple[CanonicalObservation, ...]
    plan_fingerprint: str
    warnings: tuple[str, ...]
    checks: tuple[str, ...]
    invalid_benchmarks: tuple[InvalidBenchmarkOutcome, ...] = ()
