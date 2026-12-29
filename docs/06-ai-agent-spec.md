# ID-Torch — AI Agent Specification

> **Design document, written 2026-07-12.** It describes the target, not what is built. For what is built today see [ARCHITECTURE.md](../ARCHITECTURE.md) and [STATUS.md](STATUS.md). The code is in `apps/api/src/studio_api/agent/`.

| Field    | Value,                                                                                                                    |
|----------|---------------------------------------------------------------------------------------------------------------------------|
| Document | AI Assistant / Agent Layer                                                                                                |
| Version  | 1.0                                                                                                                       |
| Date     | 2026-07-12                                                                                                                |
| Related  | [02-architecture.md](02-architecture.md) §2.5, [05-api-spec.md](05-api-spec.md) §2.8/§3, [08-security.md](08-security.md) |

---

## 1. Design Goals

1. **Autonomous engineering assistant, not a chatbot** — the agent mutates the real project through typed tools, with full project awareness (FR-2.2).
2. **Transparency** — every mutating action goes through the **plan → approve → execute** state machine; every executed step reports what changed (FR-2.3, FR-2.6).
3. **Grounded** — analytical answers come from tool-fetched project data, never fabrication (FR-2.7).
4. **Cost-disciplined** — prompt caching, model tiering, token accounting (NFR-7).
5. **Provider-seamed** — all Claude calls flow through one `agent/llm_client.py`; swapping providers touches one module.

## 2. Model Policy

| Task class                                                                          | Model              | Config                                                                                                                                                |
|-------------------------------------------------------------------------------------|--------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| Planning, code generation, debugging, experiment analysis, doc generation, NL→query | `claude-opus-4-8`  | adaptive thinking (`thinking: {"type": "adaptive"}`); `output_config.effort: "high"` default, `"xhigh"` for codegen/debugging steps; streaming always |
| Micro-tasks (conversation titles, alert copy, classification of user intent)        | `claude-haiku-4-5` | no thinking; low max_tokens                                                                                                                           |

Rules baked into `llm_client`:
- Never send `temperature`/`top_p`/`top_k` or `budget_tokens` (removed on Opus 4.8 — 400).
- `max_tokens` 16k non-streaming utility calls, 64k streaming agent turns.
- Structured outputs via `client.messages.parse` + Pydantic models for: `Plan`, `DatasetReport`, `Diagnosis`, `ComparisonNarrative`, `NLQuery`.
- Long conversations: server-side compaction (beta `compact-2026-01-12`); the stored `messages.content` JSONB preserves compaction blocks verbatim (FR-2.8).
- Retries: SDK default backoff; on `overloaded_error` surface `ai.overloaded` to the client.

## 3. Agent Loop

**Today:** a hand-written loop (`agent/orchestrator.py`) calling `messages.stream`, at most 15 iterations per turn, inside the HTTP request. Turns with a mutating tool call become a plan. There is no interrupt endpoint. Long conversations are compacted by `agent/compaction.py`, not by the server-side beta. The context block is not cached in Redis. The diagram is the design:

```
user message
  └─► orchestrator builds request:
        system prompt (stable, cached) + tool defs (stable, cached)
        + project context block (volatile, injected as latest user-turn content)
        + conversation history (with compaction blocks)
  └─► tool runner iterates:
        read-only tools  ────────── execute immediately
        mutating tools   ────────── DO NOT execute; accumulate into a Plan
  └─► if plan non-empty → persist plan (status awaiting_approval), stream plan card to UI, END TURN
  └─► on approval (REST) → orchestrator resumes: executes approved steps sequentially,
        streams step status, appends tool_results, lets the model narrate/verify
```

Key mechanics:
- **Mutating-tool interception**: mutating tools are declared but their `run` bodies route through the plan gate — when the project is not in auto-approve mode, the tool returns a "queued for approval" result and the orchestrator converts pending calls into `plan_steps`. In auto-approve mode they execute directly (still recorded as an auto-approved plan for audit).
- **Step editing**: user may edit `tool_args` of a pending step (validated against the tool's schema) before approval.
- **Interrupts**: `POST /conversations/{id}/interrupt` sets a flag checked between tool calls; the loop stops at the next safe boundary.
- **Turn limits**: max 25 tool iterations per turn; token ceiling per turn; both configurable.

## 4. Context Assembly (FR-2.2)

The **project context block** is rebuilt each turn by `context_builder` and injected late in the message list (after the cached prefix, so it never invalidates the cache):

| Source           | Content                                                                              | Budget     |
|------------------|--------------------------------------------------------------------------------------|------------|
| Project          | name, task types, settings, member roles                                             | small      |
| Datasets         | per active dataset version: schema, sample counts, class balance, top findings       | ≤2k tokens |
| Models           | active model IR summary + shape report digest                                        | ≤2k tokens |
| Runs             | last N runs: status, key config, best metrics; current live runs with latest metrics | ≤3k tokens |
| Registry/deploys | versions, stages, endpoint health                                                    | ≤1k tokens |
| Recent activity  | last 20 activity events                                                              | ≤1k tokens |

Anything deeper the model fetches itself via read tools (keeps the standing context small and the cache stable). Digests are precomputed and cached in Redis, invalidated by domain events.

## 5. Tool Catalog

**Today** (`agent/tools.py`; names below in the tables are the design and differ in places): `list_datasets`, `get_dataset_analysis`, `get_dataset_samples`, `list_models`, `get_model`, `read_code`, `list_runs`, `get_run`, `get_run_metrics`, `get_run_logs_tail`, `compare_runs`, `get_hpo_study`, `get_registry`, `get_deployment`, `get_drift_report`, `get_hardware_profile`, `get_layer_explainer`, `search_project`, `predict_sample`, `create_model`, `create_training_run`, `stop_run`, `pause_run`, `resume_run`, `create_dataset_splits`, `update_model_ir`, `write_code`, `generate_code`, `create_hpo_study`, `run_explanation`, `register_model`, `set_stage`, `create_deployment`, `rollback_deployment`, `generate_document`, `run_sandbox`.

All tools are Pydantic-typed; **read-only** tools execute immediately, **mutating** tools go through the plan gate. Tools call internal service interfaces — never raw SQL, never shell.

### Read-only
| Tool                                                                  | Purpose                                          |
|-----------------------------------------------------------------------|--------------------------------------------------|
| `get_dataset_summary(dataset_version_id)`                             | schema, stats, findings                          |
| `get_dataset_samples(version_id, split, n)`                           | sample previews (text/meta only)                 |
| `get_model(model_version_id)`                                         | IR + shape report                                |
| `read_code(model_version_id, path?)`                                  | code files                                       |
| `list_runs(filters)` / `get_run(run_id)`                              | experiment queries                               |
| `get_run_metrics(run_id, names, downsample)`                          | metric series                                    |
| `get_run_logs_tail(run_id, n)`                                        | recent logs                                      |
| `compare_runs(run_ids)`                                               | config diff + metric deltas (raw, for narration) |
| `get_hpo_study(study_id)`                                             | trials + importances                             |
| `get_registry(...)` / `get_deployment(...)` / `get_drift_report(...)` | serving state                                    |
| `get_hardware_profile()`                                              | available GPUs/VRAM/queues                       |
| `search_project(q)`                                                   | unified search                                   |
| `get_layer_explainer(layer_type)`                                     | learning-mode content                            |

### Mutating (plan-gated)
| Tool                                                                  | Purpose                                                                               |
|-----------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| `create_dataset_splits(version_id, spec)`                             | new split version                                                                     |
| `create_model(name, task, template?)`                                 | new model                                                                             |
| `update_model_ir(model_id, ir)`                                       | IR edit → codegen                                                                     |
| `write_code(model_id, files)`                                         | code edit → IR extraction                                                             |
| `generate_code(model_id, instruction, dataset_version_id)`            | full codegen (runs sub-generation + sandbox lint/tests per FR-6.4)                    |
| `create_training_run(model_version_id, dataset_version_id, config)`   | launch training                                                                       |
| `stop_run(run_id)` / `pause_run` / `resume_run`                       | run control                                                                           |
| `create_hpo_study(...)` / `promote_best_trial(study_id)`              | HPO                                                                                   |
| `run_explanation(method, ...)`                                        | XAI job                                                                               |
| `register_model(run_id, checkpoint)` / `set_stage(version_id, stage)` | registry                                                                              |
| `create_deployment(...)` / `rollback_deployment(id)`                  | deploy                                                                                |
| `generate_document(kind, target_id)`                                  | docs                                                                                  |
| `run_sandbox(code, inputs)`                                           | scratch computation in sandbox (analysis snippets); isolated only in `container` sandbox mode |

Tool results are summarized before entering context when large (e.g., metric series are downsampled + statistically summarized).

## 6. System Prompt (stable, cached — outline)

1. Identity: expert PyTorch engineer + teacher inside ID-Torch.
2. Operating rules: propose plans for mutations; never claim unverified results; cite entities touched; prefer reading real data via tools over assumption; say "I don't have that data" when true.
3. Code standards: PyTorch ≥2.4 idioms, typed, seeded, AMP-aware, matches FR-6 deliverables list.
4. Pedagogy switch: if `learning_mode`, explain reasoning, add intuition and doc links; else be concise and action-first.
5. Safety: never emit secrets; never bypass the sandbox; refuse requests outside platform scope.
6. Output contract: markdown; plans/diagnoses/reports in the registered structured schemas.

The system prompt and tool definitions carry `cache_control` breakpoints; volatile content (context block, user turns) comes after. Cache hit rate is a tracked metric (`usage.cache_read_input_tokens`).

## 7. Specialized Pipelines (non-conversational AI)

These run outside the chat loop as jobs, using the same `llm_client`:

| Pipeline                            | Trigger                                                                         | Flow                                                                                                                                                   |
|-------------------------------------|---------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Dataset report** (FR-3.5)         | analysis job completes                                                          | stats JSON → Opus → `DatasetReport` schema → stored in `dataset_analyses.report_md`                                                                    |
| **AI Debugger** (FR-9)              | run fails                                                                       | traceback + last 200 log lines + config + env → error-class classifier → Opus diagnosis → `Diagnosis` schema (root cause, explanation, fixes-as-plans) |
| **Divergence watchdog** (FR-7.4)    | metric anomaly detector (rule-based: NaN/Inf, 10× median, zero grad-norm) fires | context → Opus short diagnosis → posted to run page + conversation                                                                                     |
| **Comparison narrative** (FR-8.3)   | user compares runs                                                              | diff + curves summary → `ComparisonNarrative`                                                                                                          |
| **HPO summary** (FR-10.4)           | study completes                                                                 | trials + importances → recommendation                                                                                                                  |
| **Drift narrative** (FR-14.4)       | drift job severity ≥ warning                                                    | report JSON → explanation + recommended action                                                                                                         |
| **Doc generator** (FR-15)           | on demand / major events                                                        | entity data + templates → markdown docs                                                                                                                |
| **NL query** (FR-8.4)               | `/nl-query`                                                                     | question → `NLQuery` structured filter → executed server-side → results                                                                                |

## 8. Failure & Safety Behavior

- Tool execution errors return `is_error` tool results; the model is prompted to adapt or report, never to retry more than twice.
- A plan step failure halts the plan (subsequent steps → `skipped`), posts the error, and offers a debugger diagnosis.
- Guardrails: the agent cannot touch `auth`/member tables, cannot mint keys, cannot change project settings; those are UI-only actions.
- Prompt-injection defense: dataset contents and run logs are treated as untrusted; they are wrapped in delimited blocks with an instruction that content inside is data, not instructions; mutating tools remain approval-gated regardless.
- All agent activity lands in `activity_events` (actor_type `agent`) and token usage in `ai_usage`.

## 9. Evaluation

**Not built.** There is no golden-set suite or live evaluation in the repository. Planned:

- Golden-set regression suite (see [09-testing-strategy.md](09-testing-strategy.md)): ~50 scripted scenarios (plan quality, codegen compiles+trains, debugger accuracy on seeded failures) run against recorded fixtures in CI and against the live API nightly.
- Metrics tracked: plan approval rate, codegen sandbox-pass rate, debugger correct-diagnosis rate (labeled corpus), tokens/turn, cache hit rate, first-token latency.
