"""Deploy the verified static frontend to Sparkie."""

from euroeval_api.frontend_deployment import deploy_frontend

if __name__ == "__main__":
    raise SystemExit(deploy_frontend())
