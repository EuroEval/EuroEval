"""Build the frontend with verified production backend routing."""

from euroeval_api.frontend_deployment import build_frontend

main = build_frontend

if __name__ == "__main__":
    raise SystemExit(build_frontend())
