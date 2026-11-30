"""Verify a completed static frontend build without contacting Cloudflare."""

import argparse
import logging
from pathlib import Path

from euroeval_api.frontend_deployment import VerificationError, verify_static_frontend

LOGGER = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Verify emitted static output.

    Args:
        argv: CLI arguments, defaulting to the process arguments.

    Returns:
        Zero for valid output, otherwise one.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    arguments = parser.parse_args(argv)
    try:
        verify_static_frontend(dist_dir=arguments.dist)
    except VerificationError as error:
        LOGGER.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
