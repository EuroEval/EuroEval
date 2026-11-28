"""Shared structural validation for API identity values."""

from __future__ import annotations

import json

from pydantic import TypeAdapter, ValidationError

_Identity = tuple[str, bool | None, bool | None]
_IDENTITY_ADAPTER = TypeAdapter(_Identity)


def parse_identity(
    value: str, *, require_canonical: bool, require_dataset: bool
) -> _Identity:
    """Parse and structurally validate a dataset identity tuple.

    Args:
        value: JSON-encoded identity.
        require_canonical: Require compact canonical JSON spelling.
        require_dataset: Require a non-empty dataset identifier.

    Returns:
        Validated identity tuple.

    Raises:
        ValueError: If JSON or tuple structure is invalid.
    """
    try:
        parsed = json.loads(value)
        identity = _IDENTITY_ADAPTER.validate_python(parsed, strict=True)
    except (json.JSONDecodeError, ValidationError) as error:
        raise ValueError("Malformed identity") from error
    if not identity[0] and require_dataset:
        raise ValueError("Malformed identity")
    if (
        require_canonical
        and json.dumps(list(identity), ensure_ascii=False, separators=(",", ":"))
        != value
    ):
        raise ValueError("Non-canonical identity")
    return identity
