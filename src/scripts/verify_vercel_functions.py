"""Verify emitted static frontend routing without contacting Vercel."""

import argparse
import logging
from pathlib import Path

from euroeval_api.frontend_deployment import VerificationError, verify_static_frontend

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG = Path(".vercel/output/config.json")


def main(argv: list[str] | None = None) -> int:
    """Verify emitted routing without contacting Vercel.

    Args:
        argv: CLI arguments, defaulting to the process arguments.

    Returns:
        Zero for valid routing, otherwise one.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    arguments = parser.parse_args(argv)
    try:
        verify_static_frontend(config_path=arguments.config)
    except VerificationError as error:
        LOGGER.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
