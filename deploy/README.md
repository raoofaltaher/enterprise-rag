# Deployment files

`compose.yaml` at the repository root runs the whole stack. Its Onyx services and the files in `deploy/nginx/` come from [onyx-dot-app/onyx](https://github.com/onyx-dot-app/onyx) at tag `v5.1.4` (commit `dd0eb0de5fc3eda3665f1af1b446960cb1ebbdd0`). Onyx is MIT-licensed outside its `ee` directories; `deploy/LICENSE.onyx` is the upstream licence text.

## What was copied

- The Onyx services from `deployment/docker_compose/docker-compose.yml`.
- The Onyx settings from the active lines of `deployment/docker_compose/env.template`, written as `environment:` values.
- `deploy/nginx/` from `deployment/data/nginx/`: `run-nginx.sh`, `app.conf.template`, `mcp.conf.inc.template`, `mcp_upstream.conf.inc.template`.

## Changes from the originals

- Comments and the `build:` blocks are removed. The stack uses the published images only.
- `minio`, `object-store-copy` and `code-interpreter` are removed. The first two only migrate files from installs older than v5.0. The code interpreter mounts the Docker socket as root, and this showcase does not use it. `CODE_INTERPRETER_BASE_URL` is removed with it.
- `object-store` runs without a Compose profile.
- Each service gets only the settings it needs. `x-common-env` holds the logging and telemetry settings. `x-backend-env` holds the database, storage, search and auth settings, and only `api_server`, `background` and `mcp_server` use it. `nginx`, `cache`, `web_server` and the two model servers receive no secret. Upstream gives every service the full `.env` file.
- Every Onyx service has a CPU and a memory limit: 8 vCPU and 16 GiB in total. nginx binds `127.0.0.1:3700` only.
- Every image is pinned by tag and digest. `IMAGE_TAG` is fixed at `v5.1.4`.
- `MCP_SERVER_ENABLED=true` and `DISABLE_TELEMETRY=true`.
- `mcp_server` reads `MCP_SERVER_ENABLED` from its container environment at run time, and the Postgres health check uses the literal user `postgres`. Upstream reads both from Compose variables.
- These keys stay as upstream sets them: `shm_size: 1g` on `relational_db`, `tmpfs: /data` on `cache`, and `extra_hosts: host.docker.internal:host-gateway` on the three backend services.

## Secrets

`compose.yaml` reads five secrets from the root `.env` and stops with a clear message when one is missing: `USER_AUTH_SECRET`, `POSTGRES_PASSWORD`, `S3_AWS_ACCESS_KEY_ID`, `S3_AWS_SECRET_ACCESS_KEY` and `OPENSEARCH_ADMIN_PASSWORD`. Use long random values. The template's empty `USER_AUTH_SECRET` stops Onyx at start, and its `minioadmin` and OpenSearch defaults are public. OpenSearch applies its password only when its data volume is first created, and it needs an upper-case letter, a lower-case letter, a digit and a special character.

## Services that are not from Onyx

`tei-gpu`, `tei-cpu` and `llama-server` run only with the Compose profiles `gpu`, `cpu` and `local-llm`. `TEI_IMAGE` selects the TEI GPU image for another GPU generation; the default is the Blackwell 12.0 build.

## Updating Onyx

Copy the same files from the new tag, apply the same changes, and compare the result with the upstream file service by service.
