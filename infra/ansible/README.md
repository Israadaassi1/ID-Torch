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

## What the operator still provides

- `compose.prod.yaml` in `{{ app_dir }}` (default `/opt/studio`). The `studio`
  systemd unit runs it with only this host's services (`web api` on app hosts,
  `worker` on worker hosts). Derive it from `infra/compose.dev.yaml` — swap the
  `build:` blocks for `image: ${STUDIO_IMAGE_REGISTRY}/studio-*:${STUDIO_IMAGE_TAG}`
  and drop the dev bind-mounts / `--reload`.
- nginx + TLS termination in front of `web`/`api` (topology §4).
- The `deploy.yaml` workflow bumps `STUDIO_IMAGE_TAG` and rolling-restarts.
