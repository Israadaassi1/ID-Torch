# Ansible provisioning

Provisions hosts for the production topology (docs/10-devops-deployment.md §4):
Docker + compose plugin, the gVisor (`runsc`) runtime for sandboxed workloads,
and observability agents (node_exporter, promtail). The app tier and worker
tiers then run the compose stack as a `studio.service` systemd unit.

> **Scaffolding.** This is a runnable starting point, not a validated
> production run. It targets Debian/Ubuntu hosts and has not been executed
> against real infrastructure — review every role before applying, and pin the
> download versions in `group_vars`.

## Layout

```
site.yml                     # top-level play: common → docker → app/worker
inventory.example.ini        # copy to inventory.ini and fill in hosts
group_vars/all.example.yml   # copy to group_vars/all.yml and set values
roles/
  common/                    # base packages, node_exporter, promtail
  docker/                    # Docker Engine + compose plugin + gVisor
  app/                       # env file + studio.service systemd unit (per profile)
```

## Usage

```bash
cd infra/ansible
cp inventory.example.ini inventory.ini            # set real hosts
cp group_vars/all.example.yml group_vars/all.yml  # set real values
ansible-playbook -i inventory.ini site.yml --check   # dry run first
ansible-playbook -i inventory.ini site.yml
```

Secrets (JWT, DB/S3 passwords, `STUDIO_ANTHROPIC_API_KEY`, registry token) go in
**Ansible Vault** or are injected by the pipeline — never in `all.yml`. Provide
`registry_user` / `registry_token` to have the `app` role log in to GHCR.

## What the app role deploys

The `app` role copies `roles/app/files/compose.prod.yaml` to `{{ app_dir }}`
(default `/opt/studio`), renders `.env`, and installs the `studio` systemd unit
that runs only this host's services (`web api` on app hosts, `worker` on worker
hosts). The prod compose pulls app images from the registry by tag, runs
migrations as a pre-start job, and binds app ports to localhost for nginx.

The `nginx` role (app hosts) installs the TLS edge that fronts `web`/`api` and
forwards the WebSocket `Upgrade` handshake to the gateway (`roles/nginx`).

## What the operator still provides

- **Secrets** in `.env` / Vault: `POSTGRES_PASSWORD`, `STUDIO_JWT_SECRET`,
  `STUDIO_S3_SECRET_KEY`, `STUDIO_ANTHROPIC_API_KEY`, registry token.
- **TLS certs**: run certbot (webroot `/var/www/certbot`) before the nginx role,
  or nginx won't start until the configured cert paths exist.
- **MinIO reachability**: presigned upload/download URLs use `STUDIO_S3_ENDPOINT`,
  which must be a URL the browser can reach (a public MinIO vhost) — the
  internal `http://minio:9000` only works server-side.
- **`NEXT_PUBLIC_API_URL`**: baked at web **build** time via the `images.yaml`
  build arg — set the repo variable `NEXT_PUBLIC_API_URL` to the public API URL
  (leave empty for same-origin `/api` behind nginx).
- The `deploy.yaml` workflow then bumps `STUDIO_IMAGE_TAG` and rolling-restarts.
