"""Deploy the verified static frontend to Cloudflare Pages."""

from dotenv import load_dotenv

from euroeval_api.frontend_deployment import deploy_pages_frontend

if __name__ == "__main__":
    load_dotenv()
    raise SystemExit(deploy_pages_frontend())
