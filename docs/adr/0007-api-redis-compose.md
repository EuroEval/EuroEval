# ADR 0007: Compose deployment for the API and Redis

- Status: Accepted
- Date: 2026-12-11

## Context

The Sparkie API and its Redis state need repeatable deployment with clear network,
resource, and secret handling. Manual recreation risks losing the Redis volume,
exposing Redis, or trusting forwarded headers from arbitrary peers.

## Decision

Manage the API and Redis as the fixed `euroeval-api` Compose project using
`compose.api.yaml` and the private runtime override at
`~/.config/euroeval/api-compose/runtime.compose.json`. Its public `x-runtime` object
contains immutable image IDs and the preflighted subnet, gateway, and exact trusted
proxy address. The authenticated `REDIS_URL` remains private: deployment takes it from
the complete environment of the existing API container and validates the resolved
Compose configuration in memory. The runtime file never contains credentials or
application environment values. Compose uses `/dev/null` as its env file.

The API joins an internal Redis state network and an egress bridge with its default
route selected using service-level `gw_priority`. Forwarded-IP trust is exactly the
usable gateway address, not a broad range or wildcard. The API binds only to host
loopback and runs as UID/GID 10001. Redis retains the existing external
`euroeval-redis-data` volume and reads its native config read-only. Health checks gate
startup and bounded resource/restart policies constrain operation.

Every `up` verifies exclusive volume writing. Only the exact canonical
`euroeval-api` Redis container is exempt. API-only updates use `--no-deps`, require
healthy existing Redis, and have a bounded wait; this avoids restarting Redis during
routine API recreation. The wrapper does not offer destructive volume operations or
accept arbitrary Compose arguments.

Alternatives rejected: storing Redis credentials in the Compose override duplicates
secret state and increases exposure; broad trusted proxy ranges accept spoofable
forwarded headers; ordinary dependency-driven API recreation may restart the shared
stateful Redis service; a custom bridge device name is unnecessary for routing.

## Consequences

Deployment requires a mode-0600 private runtime override and an existing API container
whose full environment provides `REDIS_URL`. Image changes require updating public
image IDs while preserving the original private environment in memory, then validating
the resolved Compose configuration before recreation. Rollback retains prior containers
and the external volume and must preserve single-writer operation. Real Compose
validation and deployment are performed by an authorised orchestrator, not by this
repository wrapper during development.
