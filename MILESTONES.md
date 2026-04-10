# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-10] - none (active iteration)
- Docker Hub rate-limited on build host (`TOOMANYREQUESTS` for user `taiminglu`)
- localimage approach reaches 99% but fails on `set_attributes` UID/GID remap under fakeroot
- Trying shub (Singularity Hub) as alternative to Docker Hub

### [2026-04-09] - none
- Previous 20+ container build failures analyzed
- Existing 1.5GB container.sif found in workspace

## Stop Justification

If all container approaches fail due to infrastructure constraints (Docker Hub rate limit, UID remap errors), reproduction is blocked by the compute environment, not methodology.

## Approaches Tried

| Approach | Result |
|----------|--------|
| python:3.12-slim-bookworm | Registry malformed response |
| nvidia/cuda:12.1.0-runtime-ubuntu22.04 | TOOMANYREQUESTS (Docker Hub) |
| localimage (container.sif) | 99% then UID/GID remap failure |
| debootstrap | Not installed on build system |
| shub://singularityhub/ubuntu | Submitted |
