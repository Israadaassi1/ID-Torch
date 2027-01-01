# Ansible provisioning

Provisions **one host** that runs the whole production stack: Docker + compose
plugin, the gVisor (`runsc`) runtime, observability agents (node_exporter,
promtail), nginx, and the compose stack as a `studio.service` systemd unit.

Separate worker hosts and several app hosts are not supported: the compose file
runs postgres, redis and minio next to the app. `site.yml` refuses any other
inventory. docs/10 §4 describes a larger target topology that is not built.

> **Scaffolding.** This is a runnable starting point, not a validated
> production run. It targets Debian/Ubuntu hosts and has not been executed
> against real infrastructure — review every role before applying, and pin the
> download versions in `group_vars`. Syntax check, `ansible-lint`, the inventory
> assertion and the nginx config have been checked in throwaway containers.

## Layout

```
site.yml                     # inventory check → common → docker → app + nginx
inventory.example.ini        # copy to inventory.ini and fill in hosts
group_vars/all.example.yml   # copy to group_vars/all.yml and set values
roles/
  common/                    # base packages, node_exporter, promtail
  docker/                    # Docker Engine + compose plugin + gVisor
  app/                       # env file + studio.service systemd unit
  nginx/                     # reverse proxy and TLS for the app and storage
```

## Usage

```bash
cd infra/ansible
cp inventory.example.ini inventory.ini            # set real hosts
cp group_vars/all.example.yml group_vars/all.yml  # set real values
ansible-playbook -i inventory.ini site.yml --check   # dry run first
ansible-playbook -i inventory.ini site.yml
```

Every value, secrets included, goes in `studio_env` in `group_vars/all.yml`,
with secrets as **Ansible Vault** references. The role rewrites the host's
`.env` on each run, so hand edits there are lost. It also resets
`STUDIO_IMAGE_TAG` to `image_tag`: set that to the release you have deployed
before re-running. Provide `registry_user` / `registry_token` to log in to GHCR.

## What the app role deploys

The `app` role copies `roles/app/files/compose.prod.yaml` to `{{ app_dir }}`
(default `/opt/studio`), renders `.env`, and installs the `studio` systemd unit
that starts `web`, `api`, `worker` and `beat` (plus the data services they
depend on). `minio-init` creates the buckets with versioning, and `migrate` runs
`alembic upgrade head`. `app_deploy_user` (default `ansible_user`) owns the
directory and `.env`; `deploy.yaml` must log in as that user.

The `nginx` role installs the TLS edge for `web`, `api`, the WebSocket gateway
and, on a second host name, object storage.

## Settings

Every variable in `.env` reaches `api`, `worker`, `beat` and `migrate`, so any
`STUDIO_` setting in `apps/api/src/studio_api/settings.py` can be set in
`studio_env`. `web` gets none of them.

| Settings | In production |
|---|---|
| `POSTGRES_PASSWORD`, `STUDIO_JWT_SECRET`, `STUDIO_S3_SECRET_KEY` | Required, no default. `settings.py` refuses the public development JWT secret. |
| `STUDIO_CORS_ORIGINS`, `STUDIO_WEB_BASE_URL`, `STUDIO_API_BASE_URL`, `STUDIO_S3_PUBLIC_ENDPOINT` | Required, no default. |
| `STUDIO_S3_ACCESS_KEY` | Defaults to `studio`. |
| `ENV`, `DEBUG`, `CELERY_EAGER`, `FETCH_ALLOW_PRIVATE_HOSTS`, `DATABASE_URL`, `REDIS_URL`, `S3_ENDPOINT` | Fixed in `compose.prod.yaml`; `.env` cannot override them. |
| Anthropic, SMTP, GitHub and Google sign-in, Sentry, OTel | Optional. Off while unset. |
| Token lifetimes, rate limits, timeouts, `SANDBOX_*` | Optional. `settings.py` defaults apply. |

**Sandbox.** User and AI-generated code runs in throwaway containers without
network, secrets or write access to the application. The `sandbox-broker` service
starts them for the API and the worker. It is the only one with the Docker socket,
which makes it root on the host in effect: never publish it or give it an
`env_file`. `STUDIO_SANDBOX_MODE` is fixed to `broker` in `compose.prod.yaml`.

- Needs Docker Engine 26 or newer.
- Each sandbox gets 2 GB of memory and 2 CPUs, and 16 run at once; more wait. Change
  this with `STUDIO_SANDBOX_MEMORY_LIMIT`, `_CPU_LIMIT` and `_MAX_CONCURRENT`.
- Deployed models use the same 16 places: one sandbox per served build and API
  process, 1 GB each (`STUDIO_SANDBOX_SERVE_MEMORY_LIMIT`), at most
  `STUDIO_SERVING_MAX_MODELS` (4) per API process. The API runs 2 processes, so
  8 places can be taken by models. Raise `_MAX_CONCURRENT` with it.
- `STUDIO_SANDBOX_CONTAINER_RUNTIME=runsc` selects gVisor. It has not been tested.

**Upgrading from a release without the broker.** Run this playbook first, with
`image_tag` set to the new release: the new compose file needs an image that
contains the broker. `deploy.yaml` checks both before it changes anything. To roll
back past that release, restore its own `compose.prod.yaml`.

## What the operator still provides

- **DNS and TLS certs** for both host names (app and storage): run certbot
  (webroot `/var/www/certbot`) before the nginx role, or nginx won't start.
- **Storage URL**: presigned upload/download URLs use
  `STUDIO_S3_PUBLIC_ENDPOINT`, which the browser must reach (the storage vhost).
  `STUDIO_S3_ENDPOINT` is the internal `http://minio:9000`.
- **`NEXT_PUBLIC_API_URL`**: baked at web **build** time via the `images.yaml`
  build arg (leave empty for same-origin `/api` behind nginx).
- **Off-host backups**: the daily database dump is stored in MinIO on the same
  host.
- `deploy.yaml` then bumps `STUDIO_IMAGE_TAG`, migrates and recreates the app
  containers (brief downtime).
