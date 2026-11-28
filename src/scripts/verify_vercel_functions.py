"""Verify emitted standalone-backend routing without contacting Vercel."""

import argparse
import logging
from pathlib import Path

from euroeval_api.frontend_deployment import VerificationError as VerificationError
from euroeval_api.frontend_deployment import (
    verify_vercel_routing as verify_vercel_routing,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG = Path(".vercel/output/config.json")


def main(argv: list[str] | None = None) -> int:
    """Verify emitted routing without contacting Vercel.

    Args:
        argv (optional):
            CLI arguments, defaulting to the process arguments.

    Returns:
        Zero for valid routing, otherwise one.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--origin", required=True)
    arguments = parser.parse_args(argv)
    try:
        verify_vercel_routing(config_path=arguments.config, origin=arguments.origin)
    except VerificationError as error:
        LOGGER.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
