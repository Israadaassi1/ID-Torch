"""AI Debugger tests (FR-9).

Classifier is pure (no DB). The pipeline test drives a real failing run
through the executor and asserts a diagnosis lands — rule-based without a
key, LLM-refined with a stubbed key.
"""

import uuid
from typing import Any

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import make_project, make_user
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.models import Diagnosis
from studio_api.training.debugger import Fix, RunDiagnosis, classify_error
from test_datasets import create_dataset, upload_and_complete

# --- Layer 1: rule-based classifier (pure) ----------------------------------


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
        ("KeyError: 'label'", "config_error"),
        ("Some totally unrelated failure text", "unknown_error"),
    ],
)
def test_classifier_taxonomy(line: str, expected: str) -> None:
    result = classify_error([line], exit_code=1)
    assert result.slug == expected
    assert result.default_fixes  # every class offers at least one fix


def test_classifier_scans_full_tail() -> None:
    tail = ["Training started", "step 1 ok", "RuntimeError: CUDA out of memory"]
    assert classify_error(tail, 1).slug == "cuda_oom"


# --- Layer 2: diagnosis pipeline --------------------------------------------


async def _make_failed_run(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> tuple[dict[str, Any], str]:
    """Create a run whose config points at a non-existent label column, then
    run the executor directly so it fails deterministically."""
    from studio_api.models import Run, RunStatus

    user = await make_user(client, "debuggee")
    pid = await make_project(client, user)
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

    return user, run_id


async def test_failed_run_gets_rule_based_diagnosis_without_key(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user, run_id = await _make_failed_run(client, db_session)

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
        user, run_id = await _make_failed_run(client, db_session)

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
