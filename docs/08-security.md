# ID-Torch — Security Specification

> **Design and target controls, written 2026-07-12. Many are not implemented. Do not read this as a description of the running system.** See [STATUS.md](STATUS.md).
>
> **Today:**
> - Access tokens are HS256, 15 minutes; refresh tokens rotate with reuse detection (a token rotated in the last 10 s is still accepted, so a stolen one used in that window is not flagged at once). Logout revokes the family. They travel in the JSON body, not a cookie.
> - Sign-in: password (argon2id), and GitHub and Google OAuth with PKCE. No breach-list check, and a new account's email is not verified; the first GitHub or Google sign-in to it removes the password, sessions and API keys made before.
> - API keys: `psa_` prefix, SHA-256 at rest, sent as `Authorization: Bearer`, limited to one project. No permission sets. Endpoint keys: `pse_`, sent as `X-Endpoint-Key`.
> - The default sandbox mode (`subprocess`, also used by the dev compose stack) has no isolation. The production stack uses `broker` mode: the controls of `container` mode, started by a small service that alone holds the Docker socket (`sandbox_broker.py`). Neither has GPU, a disk quota, a training wall-clock limit or a metrics socket; gVisor is optional and untested.
> - The URL and Hugging Face dataset sources connect only to public addresses, checked on every redirect (`safe_http.py`).
> - Deployed models run in the same sandbox as other user code, one process per build, without network. The isolation is that of the sandbox mode: none in `subprocess` mode.
> - Not present: gitleaks, semgrep, ZAP, key-rotation runbooks, account deletion, encryption at rest, secret scanning of model output.

| Field    | Value                                                                                                                    |
|----------|--------------------------------------------------------------------------------------------------------------------------|
| Document | Security & Threat Model                                                                                                  |
| Version  | 1.0                                                                                                                      |
| Date     | 2026-07-12                                                                                                               |
| Baseline | OWASP ASVS Level 2 alignment                                                                                             |
| Related  | [01-srs.md](01-srs.md) NFR-4, [02-architecture.md](02-architecture.md) §4, [06-ai-agent-spec.md](06-ai-agent-spec.md) §8 |

---

## 1. Threat Model Summary

The platform's defining risk: **it executes arbitrary user- and AI-generated Python by design.** Everything else is standard SaaS security. Ranked threats:

| #  | Threat                             | Vector                                                       | Primary control                                                                |
|----|------------------------------------|--------------------------------------------------------------|--------------------------------------------------------------------------------|
| T1 | Sandbox escape / lateral movement  | malicious training code                                      | container hardening (§3), no-network, gVisor                                   |
| T2 | Secret exfiltration                | code reading env/mounts; prompt injection steering the agent | secrets never enter sandboxes; agent guardrails (§5)                           |
| T3 | Cross-tenant data access           | IDOR, broken RBAC                                            | server-side RBAC on every route, UUIDv7 ids + ownership checks in queries (§4) |
| T4 | Prompt injection via data          | dataset contents / logs instructing the agent                | untrusted-data framing + plan approval gate (§5)                               |
| T5 | Resource abuse (cryptomining, DoS) | free GPU compute                                             | quotas, no-network sandboxes, job time limits (§3)                             |
| T6 | Supply chain                       | malicious PyPI packages in user envs                         | pinned base images; allowlisted package proxy at build time only               |
| T7 | Endpoint abuse                     | deployed model endpoints scraped/flooded                     | endpoint keys, rate limits, isolation from control plane                       |
| T8 | Credential theft                   | token/key leakage                                            | short-lived JWTs, hashed keys, rotation, audit log                             |

## 2. Authentication & Authorization

- **Passwords**: argon2id (memory 64 MB, iterations tuned to ~100ms); breach-list check on registration; rate-limited login with exponential backoff + per-IP and per-account counters.
- **JWT access tokens**: 15 min TTL; target `RS256` with `kid`-based key rotation (today `HS256`). **Refresh tokens**: opaque 256-bit, hashed at rest, rotating (reuse detection revokes the family, except within `STUDIO_REFRESH_REUSE_GRACE_SECONDS`, default 10, of the rotation while the family still has a live token; logout revokes the family), 30-day TTL, bound to user agent fingerprint.
- **OAuth** (GitHub/Google) with PKCE, written against the providers' endpoints (`auth/oauth.py`); `state` verified and tied to the browser that started the sign-in, by a cookie with the PKCE verifier and by a secret the web app checks before it accepts the tokens; provider emails must be verified.
- **API keys**: `psa_` prefix + 256-bit random; stored as SHA-256; limited to one project (no permission sets); last-used tracking; revocable.
- **Endpoint keys** (serving plane): separate namespace `pse_`, per-deployment, never grant control-plane access.
- **RBAC**: enforced in a FastAPI dependency on every project-scoped route (FR-1.3); object ownership re-checked in queries (no trust in path params). Privileged actions (member changes, stage→production, deployment, key mint/revoke, project delete) additionally write `audit_log`.
- **WS auth**: one-time tickets (60s TTL) minted over REST; channels authorized per subscription against project membership.

## 3. Sandbox Security (T1, T5, T6)

Applies to: training runs, HPO trials, XAI jobs, codegen test execution, `run_sandbox` agent tool.

| Control      | Setting                                                                                                                                                                                                                     |
|--------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Runtime      | Docker with gVisor (`runsc`) where host supports it; otherwise hardened runc                                                                                                                                                |
| User         | non-root fixed UID, `no-new-privileges`                                                                                                                                                                                     |
| Capabilities | `--cap-drop ALL`                                                                                                                                                                                                            |
| Filesystem   | read-only rootfs; writable tmpfs `/tmp` (size-capped); bind mounts: dataset (ro), `/workspace` (code, ro), `/outputs` (rw, quota)                                                                                           |
| Network      | `--network none`. No exceptions at runtime. Pretrained weights & packages are fetched by the **build step** (trusted worker code) through an allowlisted proxy (PyPI mirror, HF hub, torchvision zoo) and mounted read-only |
| Resources    | cgroup CPU/RAM caps, GPU via device requests (exclusive or MIG slice), disk quota, wall-clock timeout (default 12h, configurable ≤ quota), PID limit                                                                        |
| Secrets      | none mounted; env is scrubbed; the only egress is the metrics Unix socket to the worker                                                                                                                                     |
| Images       | pinned digest base images rebuilt weekly (CVE scan via trivy in CI)                                                                                                                                                         |
| Seccomp      | default Docker profile minimum                                                                                                                                                                                              |

Worker hosts run nothing but the worker + container runtime; they hold storage-scoped credentials only (S3 prefix-scoped, DB via API not direct where feasible).

## 4. API & Web Security (T3)

- TLS 1.2+ everywhere; HSTS; TLS termination at nginx.
- Input validation: Pydantic on every request body/param; file uploads verified by magic bytes + size caps; images re-encoded on thumbnail generation; zip extraction with path-traversal and zip-bomb protection (entry count, ratio, absolute-path checks).
- Standard headers: CSP (no `unsafe-inline` scripts; Monaco/workers via hashed sources), `X-Content-Type-Options`, `Referrer-Policy`, `frame-ancestors 'none'`.
- CORS: exact origin allowlist; credentials mode only for the app origin.
- CSRF: pure bearer-token API (no cookie auth for API calls) → CSRF-safe by construction; refresh token endpoint uses `SameSite=Strict` httpOnly cookie + double-submit if cookie flow is enabled.
- SQL injection: SQLAlchemy bound parameters only; raw SQL forbidden by lint rule.
- SSRF: URL dataset imports resolved through a fetcher that blocks private/link-local ranges and validates redirects.
- Rate limiting: Redis token bucket per user/IP/route class; login and AI routes tightened (see API spec §1).
- Presigned URLs: short TTL (15 min), content-type pinned, upload size-capped.

## 5. AI-Specific Security (T2, T4)

- **Plan approval gate** is a security control, not just UX: mutating tools cannot execute without user approval (or explicit per-project auto-approve). See [06-ai-agent-spec.md](06-ai-agent-spec.md) §3.
- **Untrusted data framing**: dataset contents, run logs, tracebacks, and user file contents are injected inside delimited blocks marked as data-not-instructions. The agent's authority comes only from the system prompt and the user's messages.
- **Tool allowlist**: the agent has no shell, no raw SQL, no HTTP tool; `run_sandbox` inherits full §3 isolation.
- **Scope guardrails**: agent tools cannot touch auth, membership, keys, quotas, or billing.
- **Secret hygiene**: Anthropic API key lives only in the Core API environment; never in sandboxes, workers' user-code paths, or the browser. Model outputs are scanned for accidental secret patterns before persisting generated code (regex detectors for common key formats).
- **Output handling**: AI-generated markdown is sanitized before render (no raw HTML); generated code is never auto-executed outside the sandbox.
- **Token abuse**: per-user daily token quotas; anomaly alerts on usage spikes (NFR-7).

## 6. Serving Plane Security (T7)

- Endpoint containers: same hardening class as sandboxes (non-root, cap-drop, read-only fs, resource caps) but with network enabled **only** for ingress via the routing layer; no egress except telemetry.
- Endpoint auth: `X-Endpoint-Key` required by default (public endpoints are an explicit, warned choice); per-endpoint rate limits.
- Request/response size caps; input schema validation generated from the model signature.
- Serving plane is network-segmented from control plane (separate Docker network/host group); endpoints cannot reach Postgres/Redis.

## 7. Data Protection & Privacy

- At rest: Postgres and MinIO volumes encrypted (LUKS/cloud KMS); MinIO SSE enabled.
- In transit: TLS internal where crossing hosts; mTLS is the documented hardening step for multi-host prod.
- PII inventory: emails, names, OAuth subjects, IPs (auth logs). Deletion: account deletion purges PII and anonymizes audit references within 30 days (GDPR-aligned).
- User data (datasets, models, code) is tenant-private; never used for AI training; sent to the AI provider only as inference context per Anthropic's API data-use terms — this is disclosed in the privacy policy.
- Backups encrypted; restore procedure tested quarterly ([10-devops-deployment.md](10-devops-deployment.md)).

## 8. Secrets & Configuration Management

- Dev: `.env` (gitignored) + committed `.env.example`. Prod: injected via deploy tooling / secret store; never in images or repo.
- Secret scanning in CI (gitleaks) blocks merges.
- Key rotation runbook: JWT signing keys (quarterly), DB/MinIO creds (semiannual), Anthropic key (on incident), documented in `infra/runbooks/`.

## 9. Logging, Detection & Response

- Auth events, RBAC denials, quota trips, sandbox policy violations (e.g., attempted network syscalls surfaced by gVisor), and admin actions → structured security log + `audit_log`.
- Alerts: repeated auth failures, refresh-token reuse, sandbox violation, unusual AI-token or GPU consumption.
- Incident response runbook: sever → snapshot → rotate → notify; RPO 24h (daily backups), RTO 4h target.

## 10. Security Testing Gates

- CI: dependency audit (pip-audit, pnpm audit), gitleaks, trivy image scan, semgrep ruleset (injection, SSRF, path traversal patterns).
- Pre-release: authenticated-scanner pass (OWASP ZAP baseline) + manual review of new endpoints against RBAC matrix.
- Sandbox escape test suite: known-technique corpus (network attempts, /proc probing, privilege syscalls) must all fail — run on every base-image update. See [09-testing-strategy.md](09-testing-strategy.md).
