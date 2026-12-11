# ADR 0007: Compose deployment for the API and Redis

- Status: Accepted
- Date: 2026-12-11

## Context

Recreating Sparkie's API container without its separate Docker network configuration
removed Redis connectivity and caused volunteer requests to return 503. Repeated manual
recreation must not lose topology, credentials, limits, or persisted volunteer state.

## Options considered

- Continue manual Docker recreation: small immediate change, but network attachments
  remain separate from container configuration and easy to omit.
- Compose with repository-managed secrets: repeatable, but exposes credentials.
- Compose topology with a private runtime override: repeatable deployment while
  preserving existing credentials, images, Redis configuration and data.

## Decision

Manage the API and Redis as the fixed `euroeval-api` Compose project using
`compose.api.yaml` and the private mode-0600 override at
`~/.config/euroeval/api-compose/runtime.compose.json`. Public `x-runtime` settings
contain immutable image IDs and the preflighted egress subnet, gateway and exact trusted
proxy address. The private `services.api.environment` mapping preserves the complete
API environment, including credentials and multiline keys, from Docker inspection.
Escape literal dollars only in Compose environment mappings and verify resolved
configuration against captured values privately. Never load or change `.env`.

Compose owns both an internal state network and an egress bridge. Service-level
`gw_priority` chooses the egress default route. Forwarded-IP trust is exactly its
gateway, not a broad range or wildcard. Only the API publishes a host-loopback port;
Redis remains private and retains the external `euroeval-redis-data` volume and
read-only native configuration. Real authenticated Redis and HTTP health checks gate
startup. Existing users, immutable images, limits and restart policies are preserved.

The operational wrapper always loads both files with `--env-file /dev/null` and
rejects unrelated running volume writers. API-only updates require healthy Redis and
use `--no-deps`, preventing unintended Redis recreation. Destructive volume
operations and arbitrary Compose passthrough are not exposed.

## Consequences

Runtime configuration is private durable deployment state, rather than dependent on an
existing container's environment. Future changes update it atomically, retain a private
rollback copy, and use the wrapper rather than manual recreation. Subnets must be
preflighted when moving hosts. Migration requires a short interruption, a clean Redis
shutdown and a volume backup. Retain legacy containers stopped with restart disabled;
rollback must stop the new writer before restarting legacy Redis against current data.
Health checks report broken connectivity but do not claim automatic outage recovery.
