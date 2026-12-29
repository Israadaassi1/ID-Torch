# ID-Torch — Documentation Index

Reference documentation for building **ID-Torch** — "the intelligent operating system for building, training, deploying, and understanding PyTorch models."

Documents 00-10 are the version 1.0 design baseline, dated 2026-07-12. They describe the target, not the current code. For the current system read [ARCHITECTURE.md](../ARCHITECTURE.md), [STATUS.md](STATUS.md) and [CHANGELOG.md](../CHANGELOG.md). Requirement IDs in the SRS are the traceability spine: architecture decisions, tests, and roadmap work packages all reference them.

## Reading Order

| # | Document | What it covers | Read when |
|---|---|---|---|
| 0 | [Product Vision](00-product-vision.md) | Mission, personas, 17 pillar features, success metrics, non-goals | First — the "why" |
| 1 | [SRS — Requirements](01-srs.md) | Functional (FR-1…FR-17) and non-functional (NFR-1…NFR-8) requirements with stable IDs | Before building any feature |
| 2 | [Architecture](02-architecture.md) | Modular monolith + workers, data flows, sandbox model, ADRs, scaling paths | Before writing code |
| 3 | [Tech Stack](03-tech-stack.md) | Every technology choice with versions and rationale; repo layout; rejected alternatives | Project setup |
| 4 | [Data Model](04-data-model.md) | Full PostgreSQL schema, object-storage layout, retention rules | Before migrations |
| 5 | [API Spec](05-api-spec.md) | REST endpoints, WebSocket protocol, error codes, conventions | Before any endpoint work |
| 6 | [AI Agent Spec](06-ai-agent-spec.md) | Model policy, tool catalog, plan/approval state machine, context assembly, AI pipelines, evals | Before agent work |
| 7 | [UI/UX Spec](07-ui-ux-spec.md) | Design system (color/type/motion), app shell, key screens, realtime UX rules, accessibility | Before frontend work |
| 8 | [Security](08-security.md) | Threat model, sandbox hardening, auth details, AI-specific security, testing gates | Continuously |
| 9 | [Testing Strategy](09-testing-strategy.md) | Test pyramid, ML determinism tactics, AI eval harness, E2E journeys, release gates | Before writing tests |
| 10 | [DevOps & Deployment](10-devops-deployment.md) | Environments, CI/CD, images, prod topology, observability, backups, runbooks | Infra work |
| 11 | [Progress Audit & Remaining Roadmap](11-remaining-roadmap.md) | Requirement-by-requirement status against the code, findings that change the plan, and the remaining work in dependency order | Deciding what to build next |
| — | [Status](STATUS.md) | Done, known gaps and what is not verified | Before relying on a feature |
| — | [**ROADMAP**](ROADMAP.md) | **Phase-by-phase build plan (P0–P11): work packages, effort, dependencies, exit criteria, risks** | Planning every sprint |

## Quick Facts

- **Stack**: Next.js 16 + React 19 + TypeScript · FastAPI (Python 3.12+) · Celery/Redis worker · PostgreSQL 16 · MinIO (S3) · subprocess sandbox by default, isolated containers in production · Anthropic Claude API (`claude-opus-4-8`, own tool loop).
- **Shape**: one API app plus one Celery worker and beat; the API serves deployed models from sandboxes it starts; realtime via WebSocket + Redis pub/sub.
- **Signature interaction**: the assistant's changes go through **plan → approve → execute** (a project can turn on auto-approve), streamed to the workspace.
- **Critical path**: P0 Foundations → P1 Core Platform → P2 Datasets → P3 Models/Codegen → P4 Training → P5 Agent — culminating in the "magic demo": *describe a model in English, approve the plan, watch it train live.*

## Document Maintenance Rules

1. Requirement IDs (FR-x.y / NFR-x) are stable — append, never renumber.
2. Architecture changes require an ADR entry in [02-architecture.md](02-architecture.md) §7.
3. The generated OpenAPI schema outranks [05-api-spec.md](05-api-spec.md) on field-level detail; update the doc when contracts change shape.
4. Roadmap exit criteria are binding; scope changes go through the backlog, not silent edits.
