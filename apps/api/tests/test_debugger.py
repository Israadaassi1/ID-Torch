"""AI Debugger tests (FR-9).

Classifier is pure (no DB). The pipeline test drives a real failing run
through the executor and asserts a diagnosis lands — rule-based without a
key, LLM-refined with a stubbed key.
"""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import make_project, make_user
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.models import Conversation, Diagnosis, Message, MessageRole, Run
from studio_api.training.debugger import (
    Fix,
    RunDiagnosis,
    build_fixes,
    classify_error,
    post_diagnosis_message,
)
from test_datasets import create_dataset, upload_and_complete

# --- Layer 1: rule-based classifier (pure) ----------------------------------


def test_nan_validation_loss_is_a_data_problem_not_a_learning_rate_one() -> None:
    result = classify_error(
        ["training diverged: validation loss is nan/inf at epoch 1 (look for missing or "
         "infinite values in the validation rows)"],
        exit_code=1,
    )
    assert result.slug == "config_error"
    assert "validation data" in result.title
    assert result.config_patch_fn is None


def test_infinite_validation_loss_on_finite_data_blames_the_learning_rate() -> None:
    result = classify_error(
        ["training diverged: validation loss is nan/inf at epoch 1 (the data is finite: the "
         "model's outputs overflowed)"],
        exit_code=1,
    )
    assert result.slug == "gradient_explosion"
    assert result.config_patch_fn is not None
    assert result.config_patch_fn({"lr": 1.0}) == {"lr": 0.1}


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB", "cuda_oom"),
        (
            "Expected all tensors to be on the same device, but found at least two devices",
            "device_mismatch",
        ),
        ("mat1 and mat2 shapes cannot be multiplied (32x784 and 128x10)", "shape_mismatch"),
        ("RuntimeError: expected scalar type Long but found Float", "dtype_error"),
        ("RuntimeError: DataLoader worker (pid 1234) is killed by signal", "dataloader_crash"),
        ("ModuleNotFoundError: No module named 'timm'", "dependency_conflict"),
        ("Epoch 1: loss is nan", "gradient_explosion"),
        (
            "PIL.UnidentifiedImageError: cannot identify image file '/data/cats/003.jpg'",
            "corrupt_sample",
        ),
        ("OSError: image file is truncated (12 bytes not processed)", "corrupt_sample"),
        ("RuntimeError: vanishing gradient detected at layer 4", "vanishing_gradient"),
        ("grad_norm is 0.0000 for 10 consecutive steps", "vanishing_gradient"),
        ("KeyError: 'label'", "config_error"),
        ("Some totally unrelated failure text", "unknown_error"),
    ],
)
def test_classifier_taxonomy(line: str, expected: str) -> None:
    result = classify_error([line], exit_code=1)
    assert result.slug == expected
    assert result.default_fixes  # every class offers at least one fix


@pytest.mark.parametrize(
    ("error_class_slug", "code_line", "expect_ref"),
    [
        ("corrupt_sample", "    def __getitem__(self, idx):", True),
        ("corrupt_sample", "        img = Image.open(path)", True),
        ("corrupt_sample", "        return x, y", False),
        ("vanishing_gradient", "        self.act = nn.Sigmoid()", True),
        ("vanishing_gradient", "        self.act = nn.ReLU()", False),
    ],
)
def test_code_refs_for_new_error_classes(
    error_class_slug: str, code_line: str, expect_ref: bool
) -> None:
    from studio_api.training.debugger import find_code_refs

    refs = find_code_refs(error_class_slug, {"model.py": code_line})
    assert bool(refs) is expect_ref


def test_classifier_scans_full_tail() -> None:
    tail = ["Training started", "step 1 ok", "RuntimeError: CUDA out of memory"]
    assert classify_error(tail, 1).slug == "cuda_oom"


# --- FR-9.1 "applyable plan": config_patch on the highest-confidence fix ----


@pytest.mark.parametrize(
    ("tail", "config", "expected_patch"),
    [
        (
            ["RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB"],
            {"batch_size": 64},
            {"batch_size": 32},
        ),
        # Odd batch size floors, and never below 1.
        (
            ["RuntimeError: CUDA out of memory"],
            {"batch_size": 1},
            {"batch_size": 1},
        ),
        # Missing/invalid batch_size falls back to a sane default before halving.
        (["RuntimeError: CUDA out of memory"], {}, {"batch_size": 16}),
        (["Epoch 1: loss is nan"], {"lr": 0.01}, {"lr": 0.001}),
        (["Epoch 1: loss is nan"], {}, {"lr": 0.0001}),
        (["RuntimeError: vanishing gradient detected"], {"lr": 0.0001}, {"lr": 0.0005}),
    ],
)
def test_config_patch_is_computed_from_the_runs_own_config(
    tail: list[str], config: dict[str, Any], expected_patch: dict[str, Any]
) -> None:
    error_class = classify_error(tail, 1)
    fixes = build_fixes(error_class, config, [(f, "") for f in error_class.default_fixes])
    assert fixes[0]["config_patch"] == expected_patch


def test_classes_without_a_patch_function_stay_suggestion_only() -> None:
    error_class = classify_error(["ModuleNotFoundError: No module named 'timm'"], 1)
    fixes = build_fixes(error_class, {}, [(f, "") for f in error_class.default_fixes])
    assert "config_patch" not in fixes[0]


def test_only_the_first_fix_carries_a_patch() -> None:
    error_class = classify_error(["RuntimeError: CUDA out of memory"], 1)
    fixes = build_fixes(
        error_class, {"batch_size": 32}, [(f, "") for f in error_class.default_fixes]
    )
    assert len(fixes) > 1
    assert "config_patch" in fixes[0]
    assert all("config_patch" not in f for f in fixes[1:])


# --- Layer 2: diagnosis pipeline --------------------------------------------


async def _make_failed_run(
    client: httpx.AsyncClient, db_session: AsyncSession, *, with_conversation: bool = False
) -> tuple[dict[str, Any], str, str | None]:
    """Create a run whose config points at a non-existent label column, then
    run the executor directly so it fails deterministically. Optionally
    creates a conversation first, so the diagnosis has somewhere to post to
    (R5.5) — the conversation must exist before the run fails, since posting
    happens synchronously inside the same eager-mode request."""
    from studio_api.models import Run, RunStatus

    user = await make_user(client, "debuggee")
    pid = await make_project(client, user)

    conversation_id: str | None = None
    if with_conversation:
        r = await client.post(
            f"/api/v1/projects/{pid}/conversations", headers=user["headers"]
        )
        assert r.status_code == 201, r.text
        conversation_id = r.json()["id"]

    dataset = await create_dataset(client, user["headers"], pid, "ds")
    r = await upload_and_complete(
        client, user["headers"], dataset["id"], "d.csv", b"f1,f2,label\n0,0,a\n1,1,b\n"
    )
    dataset_version_id = r.json()["id"]

    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={
            "name": "mlp",
            "task": "tabular_classification",
            "template": "tabular_mlp",
            "template_params": {"num_features": 2, "num_outputs": 2},
        },
        headers=user["headers"],
    )
    model_version_id = r.json()["id"]

    # Config with a bogus label column → the trainer raises at data prep.
    r = await client.post(
        f"/api/v1/projects/{pid}/runs",
        json={
            "model_version_id": model_version_id,
            "dataset_version_id": dataset_version_id,
            "config": {"epochs": 1, "label_column": "does_not_exist"},
        },
        headers=user["headers"],
    )
    assert r.status_code == 201, r.text
    run_id = r.json()["id"]

    # The create already enqueued+ran training eagerly; confirm it failed.
    run = await db_session.get(Run, uuid.UUID(run_id))
    await db_session.refresh(run)
    assert run is not None and run.status == RunStatus.failed, r.text

    return user, run_id, conversation_id

    return user, run_id


async def test_failed_run_gets_rule_based_diagnosis_without_key(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user, run_id, _ = await _make_failed_run(client, db_session)

        # No key (test default) → rule-based diagnosis is present.
        r = await client.get(f"/api/v1/runs/{run_id}/diagnosis", headers=user["headers"])
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["error_class"] in {"config_error", "unknown_error", "shape_mismatch"}
        assert body["fixes"]  # actionable fixes present
        assert body["root_cause"]


async def test_diagnosis_refined_by_llm_when_configured(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kwargs: Any
    ) -> tuple[Any, LlmUsage]:
        captured["user_content"] = user_content
        return (
            RunDiagnosis(
                root_cause="The configured label column does not exist in the dataset.",
                explanation_md="The training config referenced a column that isn't present.",
                fixes=[Fix(title="Set label_column to 'label'", detail="Match a real column.")],
            ),
            LlmUsage(
                model="claude-opus-4-8",
                input_tokens=200,
                output_tokens=80,
                cache_read_tokens=0,
                cache_write_tokens=0,
            ),
        )

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user, run_id, _ = await _make_failed_run(client, db_session)

        r = await client.get(f"/api/v1/runs/{run_id}/diagnosis", headers=user["headers"])
        assert r.status_code == 200, r.text
        body = r.json()
        assert "label column does not exist" in body["root_cause"]
        assert body["fixes"][0]["title"] == "Set label_column to 'label'"

    # The model saw the real failure context (grounding, FR-9.1).
    assert "<failure>" in captured["user_content"]
    assert "traceback_tail" in captured["user_content"]

    # Usage recorded.
    rows = list(
        (
            await db_session.scalars(
                select(Diagnosis).where(Diagnosis.run_id == uuid.UUID(run_id))
            )
        ).all()
    )
    assert len(rows) == 1


async def test_diagnosis_is_posted_to_the_conversation(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """R5.5: a diagnosis is no longer stuck on the run page — the project's
    (most recently used) conversation gets it too, as an assistant message."""
    async with client:
        user, run_id, conversation_id = await _make_failed_run(
            client, db_session, with_conversation=True
        )
        assert conversation_id is not None

        r = await client.get(
            f"/api/v1/conversations/{conversation_id}/messages", headers=user["headers"]
        )
        assert r.status_code == 200, r.text
        messages = r.json()
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        text = messages[0]["content"][0]["text"]
        assert "failed" in text
        assert "Suggested fixes" in text

        # Re-fetching the diagnosis (idempotent GET, not a new job run) must
        # not post a second copy of the message.
        await client.get(f"/api/v1/runs/{run_id}/diagnosis", headers=user["headers"])
        r = await client.get(
            f"/api/v1/conversations/{conversation_id}/messages", headers=user["headers"]
        )
        assert len(r.json()) == 1


async def test_apply_fix_relaunches_with_the_patched_config(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """FR-9.1 "applyable plan": applying a fix with a config_patch creates a
    new run with just that key changed, everything else preserved. The
    patch's presence is decoupled here from classify_error's specific
    pattern matching (covered by test_config_patch_is_computed_...) — this
    test only exercises the new /apply-fix endpoint's own mechanics."""
    async with client:
        user, run_id, _ = await _make_failed_run(client, db_session)

        diagnosis = await db_session.scalar(
            select(Diagnosis).where(Diagnosis.run_id == uuid.UUID(run_id))
        )
        assert diagnosis is not None
        diagnosis.fixes = [
            {"title": "Lower the learning rate", "detail": "", "config_patch": {"lr": 0.0001}},
            {"title": "Add gradient clipping", "detail": ""},
        ]
        db_session.add(diagnosis)
        await db_session.commit()

        r = await client.post(
            f"/api/v1/runs/{run_id}/apply-fix", json={"fix_index": 0}, headers=user["headers"]
        )
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["config"]["lr"] == 0.0001
        # The rest of the original config is preserved, not reset.
        assert body["config"]["label_column"] == "does_not_exist"
        assert "(fix: Lower the learning rate)" in body["name"]

        # Fix #1 has no patch — 422, not a silent no-op run.
        r = await client.post(
            f"/api/v1/runs/{run_id}/apply-fix", json={"fix_index": 1}, headers=user["headers"]
        )
        assert r.status_code == 422, r.text

        # Out-of-range index — 422 too.
        r = await client.post(
            f"/api/v1/runs/{run_id}/apply-fix", json={"fix_index": 9}, headers=user["headers"]
        )
        assert r.status_code == 422, r.text


async def test_a_diagnosis_reads_back_after_the_message_before_it(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """The clock can step back: the diagnosis goes through add_message like the rest."""
    async with client:
        user = await make_user(client, "stepped")
        pid = await make_project(client, user)
        r = await client.post(f"/api/v1/projects/{pid}/conversations", headers=user["headers"])
        conversation = await db_session.get(Conversation, uuid.UUID(r.json()["id"]))
        assert conversation is not None
        db_session.add(
            Message(
                conversation_id=conversation.id,
                role=MessageRole.user,
                content=[{"type": "text", "text": "earlier"}],
                created_at=datetime.now(UTC) + timedelta(seconds=30),
            )
        )
        await db_session.commit()

        await post_diagnosis_message(
            db_session,
            Run(project_id=uuid.UUID(pid), name="r1"),
            Diagnosis(root_cause="bad label", explanation_md="No such column.", fixes=[]),
        )

        r = await client.get(
            f"/api/v1/conversations/{conversation.id}/messages", headers=user["headers"]
        )
        assert [m["role"] for m in r.json()] == ["user", "assistant"]
