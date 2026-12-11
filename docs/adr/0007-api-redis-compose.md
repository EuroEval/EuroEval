# ADR 0007: Compose deployment for the API and Redis

- Status: Accepted
- Date: 2026-12-11

## Context

The Sparkie API and its Redis state need a repeatable deployment with clear network,
resource, and secret handling. Recreating them by hand risks losing the Redis volume,
exposing Redis, or trusting forwarded headers from arbitrary peers.

## Decision

Manage the API and Redis as the fixed `euroeval-api` Compose project using
`compose.api.yaml` and the private runtime override at
`~/.config/euroeval/api-compose/runtime.compose.json`. The override contains immutable
image IDs, Redis connection secret, explicit egress subnet/gateway, and the trusted
forwarded-IP range. The wrapper validates that file and passes both Compose files,
`--env-file /dev/null`, and the fixed project name on every operation.

Redis is reachable only over an internal state network, retains the pre-existing
external `euroeval-redis-data` volume, and reads its native config read-only. The API
joins that network and a Compose-managed egress bridge with its default route selected
by `gw_priority`. Neither container publishes Redis; the API binds only to host
loopback. Compose health checks gate startup, and fixed resource/restart policies
bound operation.

The wrapper permits only validation, start/recreation, status, and stop. It rejects
unsafe runtime-file permissions and refuses to start Redis when an unrelated running
container mounts its data volume. It never reads `.env`, accepts arbitrary Compose
arguments, or offers destructive volume operations. Image promotion and data migration
remain orchestrator-managed operations outside this deployment interface.

## Consequences

Deployments require a private mode-0600 runtime override and preflighted network
settings. Image changes require updating the override with immutable image IDs and a
secret-safe recreation. `stop` retains containers and the external volume; rollback
keeps the previous containers stopped with automatic restart disabled until cutover is
confirmed. Real Compose validation and deployment are performed by an authorised
orchestrator, not by this repository wrapper during development.
