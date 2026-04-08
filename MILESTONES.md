# Reproduction Milestones

**Current: not_possible**

## Progress Log

### [2026-04-07-08] - not_possible
- Blocked by Docker Hub rate limiting on build workers
- 10 consecutive build failures due to Docker Hub registry exhaustion and malformed responses
- All alternative container registries inaccessible: nvcr.io (requires auth), ghcr.io (requires auth), quay.io, library://, debootstrap
- Build worker IP (128.112.173.x) exhausts anonymous 100-pull/6h Docker Hub limit rapidly
- Login node has separate IP (128.112.172.189) with independent quota
- DDCM method code, evaluation pipeline, and data fully prepared but never executed on GPU
- Milestone `method_runs` was never reached

## Stop Justification

**Docker Hub rate limit is the root cause.** The build worker consistently exhausts its anonymous 100-pull/6h Docker Hub quota during container image pulls. The JSON parse errors ("invalid character 's' after top-level value") are intermittent but persistent. All alternative approaches failed:

- `localimage`: SIF file gitignored, not synced to build worker
- `nvcr.io`: NGC registry requires authentication
- `ghcr.io`: GitHub Container Registry requires authentication
- `quay.io`: Accessible but no suitable base images
- `library://`: Default remote not configured
- `debootstrap`: debootstrap not installed on build workers
- `docker-daemon`: No Docker daemon on build workers

The Docker Hub 6-hour rate limit window resets at ~12:54 UTC but the quota exhausts within minutes of the window opening when the build worker is active. The login node has a separate IP with its own quota, but cannot be used for building containers.

What was built: Full DDCM reproduction environment (code, scripts, eval pipeline, downloaded model, dataset) is ready and would work if the container could be built.

