"""Build and verify the static frontend for Cloudflare Pages."""

from euroeval_api.frontend_deployment import build_frontend

if __name__ == "__main__":
    raise SystemExit(build_frontend())
