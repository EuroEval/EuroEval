# ADR 0016: Serve the website from the EuroEval Compose project

- Status: Accepted
- Date: 2026-12-31

## Context

The website is a static Vite build. The public API and Redis already run on Sparkie
under the fixed Compose project described in [ADR 0007](0007-api-redis-compose.md).
Frontend releases must not restart these services or change volunteer state.

## Options considered

- Keep Cloudflare Pages as production and operate the API separately.
- Serve the frontend in a separate Compose project on Sparkie.
- Add an isolated website service to the existing EuroEval project.

## Decision

Add a pinned, unprivileged NGINX service to the existing project. It listens only on
loopback behind shared Caddy, has no access to the Redis network, and uses the existing
public API origin. The existing Compose wrapper starts the website explicitly, without
dependencies. Keep the Cloudflare Pages project `euroeval-git` and its domain
attachments for DNS rollback. Caddy uses TLS-ALPN on public TCP 443, so the website
DNS must resolve directly to Sparkie before it can obtain certificates.

Deploy verified Vite output over SSH into unique directories under
`~/.config/euroeval/api-compose/website/releases`. Under a host lock, atomically switch
`current` to the new release and verify the site and leaderboard manifest over public HTTPS.
Restore the previous target if verification fails. Bind-mount the parent so releasing
new content does not require container recreation.

## Consequences

Operators need SSH and rsync access to Sparkie to publish. Leaderboard generation
continues to deploy the same built artifact that was previewed. For a build without
local leaderboard output, set `EUROEVAL_USE_PUBLISHED_DATA=1` to use the verified public
snapshot. Update the frontend independently of API model metadata and worker images.
