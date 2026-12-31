"""Direct handler tests for the agent tools added to fill the gap between
docs/06-ai-agent-spec.md §5 and the previously-registered subset (tools.py
only wired list/create/stop before this). Each handler is exercised the way
the orchestrator calls it: (session, project_id, actor_id, args) -> result
dict, project-scoped. The plan-gate mechanics themselves are covered by
test_agent.py; these tests focus on correct delegation + scoping per tool.
"""

import uuid
from typing import Any

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import make_project, make_user
from studio_api.agent.tools import get_tool
from test_datasets import create_dataset, upload_and_complete


async def _call(
    session: AsyncSession, name: str, project_id: str, actor: dict[str, Any], args: dict[str, Any]
) -> dict[str, Any]:
    tool = get_tool(name)
    assert tool is not None, f"tool {name!r} not registered"
    return await tool.handler(session, uuid.UUID(project_id), uuid.UUID(actor["id"]), args)


async def _dataset_version(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str, rows: str = "small"
) -> str:
    dataset = await create_dataset(client, user["headers"], pid, "ds")
    csv = b"f1,f2,label\n0,0,a\n1,1,b\n3,3,a\n4,4,b\n0.1,0.1,a\n3.9,3.9,b\n"
    r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", csv)
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


async def _model_version(client: httpx.AsyncClient, user: dict[str, Any], pid: str) -> str:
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
    assert r.status_code == 201, r.text
    return str(r.json()["id"])


async def _succeeded_run(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str, model_version_id: str, dsv: str
) -> str:
    r = await client.post(
        f"/api/v1/projects/{pid}/runs",
        json={
            "model_version_id": model_version_id,
            "dataset_version_id": dsv,
            "config": {"epochs": 2},
        },
        headers=user["headers"],
    )
    assert r.status_code == 201, r.text
    assert r.json()["status"] == "succeeded", r.text  # eager training already ran
    return str(r.json()["id"])


async def _registered_version(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str, run_id: str, name: str | None = None
) -> tuple[str, str]:
    model_id = (
        await client.post(
            f"/api/v1/projects/{pid}/registry",
            json={"name": name or f"reg-{uuid.uuid4().hex[:8]}"},
            headers=user["headers"],
        )
    ).json()["id"]
    version = (
        await client.post(
            f"/api/v1/registry/{model_id}/versions",
            json={"run_id": run_id},
            headers=user["headers"],
        )
    ).json()
    return model_id, version["id"]


# --- Model read/write tools ---------------------------------------------------


async def test_get_model_and_read_code(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "toolreader")
        pid = await make_project(client, user)
        mv = await _model_version(client, user, pid)

        result = await _call(db_session, "get_model", pid, user, {"model_version_id": mv})
        assert result.get("error") is not True
        assert result["ir"] is not None
        assert result["shape_report"]["total_params"] > 0

        code = await _call(db_session, "read_code", pid, user, {"model_version_id": mv})
        assert "model.py" in code["files"]

        scoped = await _call(
            db_session, "read_code", pid, user, {"model_version_id": mv, "path": "model.py"}
        )
        assert list(scoped["files"].keys()) == ["model.py"]

        missing = await _call(
            db_session, "get_model", pid, user, {"model_version_id": str(uuid.uuid4())}
        )
        assert missing["error"] is True


async def test_update_model_ir_and_write_code(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "toolwriter")
        pid = await make_project(client, user)

        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={"name": "editable", "task": "tabular_classification", "template": "tabular_mlp",
                  "template_params": {"num_features": 2, "num_outputs": 2}},
            headers=user["headers"],
        )
        # /models returns the version; fetch the model id from the version.
        mv_id = r.json()["id"]
        model_read = await _call(db_session, "get_model", pid, user, {"model_version_id": mv_id})
        assert model_read.get("error") is not True

        from studio_api.models import ModelVersion

        version_row = await db_session.get(ModelVersion, uuid.UUID(mv_id))
        assert version_row is not None
        model_id = str(version_row.ml_model_id)

        # Round-trip the same IR — still valid, produces a new version.
        result = await _call(
            db_session, "update_model_ir", pid, user,
            {"model_id": model_id, "ir": model_read["ir"]},
        )
        assert result.get("error") is not True
        assert "refs" in result

        new_mv_id = result["refs"]["model_version_id"]
        files = await _call(db_session, "read_code", pid, user, {"model_version_id": new_mv_id})
        result2 = await _call(
            db_session, "write_code", pid, user,
            {"model_id": model_id, "files": files["files"]},
        )
        assert result2.get("error") is not True
        assert result2["refs"]["model_id"] == model_id

        # Wrong project → not found, not a leak.
        other_pid = await make_project(client, await make_user(client, "outsider"))
        denied = await _call(
            db_session, "update_model_ir", other_pid, user,
            {"model_id": model_id, "ir": model_read["ir"]},
        )
        assert denied["error"] is True


_GOOD_GENERATED_FILES = [
    {
        "path": "dataset.py",
        "content": (
            "import pandas as pd\n\n\n"
            "def load(path: str) -> pd.DataFrame:\n"
            "    return pd.read_csv(path)\n"
        ),
    },
    {
        "path": "train.py",
        "content": (
            "from dataset import load\n\n\n"
            "def main() -> None:\n"
            "    frame = load(\"data.csv\")\n"
            "    print(len(frame))\n\n\n"
            "if __name__ == \"__main__\":\n"
            "    main()\n"
        ),
    },
    {
        "path": "evaluate.py",
        "content": "def main() -> None:\n    pass\n",
    },
    {"path": "config.yaml", "content": "epochs: 5\nlr: 0.001\n"},
    {"path": "README.md", "content": "# Generated project\n"},
    {
        "path": "tests/test_project.py",
        "content": "def test_smoke() -> None:\n    assert 1 + 1 == 2\n",
    },
]

_BROKEN_GENERATED_FILES = [
    {"path": "dataset.py", "content": "import os\n\n\ndef load():\n    return None\n"},
    {"path": "tests/test_project.py", "content": "def test_smoke():\n    assert 1 == 2\n"},
]


async def test_generate_code_tool_passes_gate_and_persists(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio_api.agent import llm_client
    from studio_api.agent.llm_client import LlmUsage
    from studio_api.mlmodels.codegen import GeneratedProject

    async def fake_generate(schema: type[Any], system: str, user_content: str, **kw: Any) -> Any:
        assert "dataset_schema" in user_content
        return (
            GeneratedProject(summary="A tabular training project.", files=_GOOD_GENERATED_FILES),
            LlmUsage(
                model="claude-opus-4-8", input_tokens=100, output_tokens=200,
                cache_read_tokens=0, cache_write_tokens=0,
            ),
        )

    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "codegenner")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)

        from studio_api.models import ModelVersion

        version_row = await db_session.get(ModelVersion, uuid.UUID(mv))
        assert version_row is not None
        model_id = str(version_row.ml_model_id)

        result = await _call(
            db_session, "generate_code", pid, user,
            {"model_id": model_id, "instruction": "add a training project",
             "dataset_version_id": dsv},
        )
        assert result.get("error") is not True, result
        assert set(result["files"]) == {
            "config.yaml", "dataset.py", "evaluate.py", "README.md", "train.py",
            "tests/test_project.py",
        }

        new_mv_id = result["refs"]["model_version_id"]
        files = await _call(db_session, "read_code", pid, user, {"model_version_id": new_mv_id})
        assert "model.py" in files["files"]  # kept, not regenerated
        assert "dataset.py" in files["files"]


async def test_generate_code_tool_rejects_failing_gate(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio_api.agent import llm_client
    from studio_api.agent.llm_client import LlmUsage
    from studio_api.mlmodels.codegen import GeneratedProject

    async def fake_generate(schema: type[Any], system: str, user_content: str, **kw: Any) -> Any:
        return (
            GeneratedProject(summary="Broken project.", files=_BROKEN_GENERATED_FILES),
            LlmUsage(
                model="claude-opus-4-8", input_tokens=50, output_tokens=50,
                cache_read_tokens=0, cache_write_tokens=0,
            ),
        )

    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "codegenfail")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)

        from studio_api.models import ModelVersion

        version_row = await db_session.get(ModelVersion, uuid.UUID(mv))
        assert version_row is not None
        model_id = str(version_row.ml_model_id)
        versions_before = version_row.version

        result = await _call(
            db_session, "generate_code", pid, user,
            {"model_id": model_id, "instruction": "bad gen", "dataset_version_id": dsv},
        )
        assert result["error"] is True
        assert "lint_output" in result  # unused `os` import caught by ruff (F401)

        latest = await _call(db_session, "get_model", pid, user, {"model_version_id": mv})
        assert latest.get("error") is not True
        # Nothing new was persisted — still v1.
        await db_session.refresh(version_row)
        assert version_row.version == versions_before


async def test_run_sandbox_tool(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with client:
        user = await make_user(client, "sandboxer")
        pid = await make_project(client, user)

        ok = await _call(
            db_session, "run_sandbox", pid, user,
            {
                "code": "print(sum(INPUTS['xs']))",
                "inputs": {"xs": [1, 2, 3, 4]},
            },
        )
        assert ok.get("error") is not True
        assert ok["stdout"].strip() == "10"

        failing = await _call(
            db_session, "run_sandbox", pid, user, {"code": "raise ValueError('boom')"}
        )
        assert failing["error"] is True
        assert "boom" in failing["stderr"]

        from studio_api.agent import sandbox

        monkeypatch.setattr(sandbox, "TIMEOUT_SECONDS", 1)
        timeout = await _call(
            db_session, "run_sandbox", pid, user,
            {"code": "import time\ntime.sleep(5)"},
        )
        assert timeout["error"] is True

        monkeypatch.setattr(sandbox, "MAX_CODE_BYTES", 10)
        too_big_code = await _call(
            db_session, "run_sandbox", pid, user, {"code": "print('this is definitely > 10 bytes')"}
        )
        assert too_big_code["error"] is True

        monkeypatch.setattr(sandbox, "MAX_INPUTS_BYTES", 10)
        too_big_inputs = await _call(
            db_session, "run_sandbox", pid, user,
            {"code": "print(1)", "inputs": {"xs": list(range(100))}},
        )
        assert too_big_inputs["error"] is True


# --- Run / experiment tools ----------------------------------------------------


async def test_pause_run_and_resume_run_tools(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    from studio_api.models import Run, RunStatus

    async with client:
        user = await make_user(client, "pauser")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)
        run_id = await _succeeded_run(client, user, pid, mv, dsv)

        # A finished run can't be paused.
        rejected = await _call(db_session, "pause_run", pid, user, {"run_id": run_id})
        assert rejected["error"] is True

        # Reopen as if paused mid-flight (same trick as test_training.py —
        # eager-mode jobs run to completion inside the request, so there's
        # no live subprocess to interrupt here).
        run = await db_session.get(Run, uuid.UUID(run_id))
        assert run is not None
        run.config = {**run.config, "epochs": run.config.get("epochs", 1) + 1}
        run.status = RunStatus.paused
        db_session.add(run)
        await db_session.commit()

        resumed = await _call(db_session, "resume_run", pid, user, {"run_id": run_id})
        assert resumed.get("error") is not True

        # The resumed training ran synchronously in a background thread over
        # its own DB connection; db_session's identity map still holds the
        # pre-resume object, so force a fresh read before checking it.
        db_session.expire_all()
        final = await _call(db_session, "get_run", pid, user, {"run_id": run_id})
        assert final["status"] == "succeeded"

        cant_resume = await _call(db_session, "resume_run", pid, user, {"run_id": run_id})
        assert cant_resume["error"] is True


async def test_get_run_and_compare_runs(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "comparer")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)
        run_a = await _succeeded_run(client, user, pid, mv, dsv)
        run_b = await _succeeded_run(client, user, pid, mv, dsv)

        single = await _call(db_session, "get_run", pid, user, {"run_id": run_a})
        assert single["status"] == "succeeded"

        cmp = await _call(
            db_session, "compare_runs", pid, user, {"run_ids": [run_a, run_b]}
        )
        assert cmp.get("error") is not True
        assert "config_diff" in cmp and "metric_deltas" in cmp

        missing = await _call(
            db_session, "compare_runs", pid, user, {"run_ids": [run_a, str(uuid.uuid4())]}
        )
        assert missing["error"] is True


async def test_create_dataset_splits_tool(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "splitter")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)

        result = await _call(
            db_session, "create_dataset_splits", pid, user,
            {"dataset_version_id": dsv, "fractions": {"train": 0.8, "val": 0.2}, "seed": 7},
        )
        assert result.get("error") is not True
        assert "dataset_version_id" in result["refs"]

        bad = await _call(
            db_session, "create_dataset_splits", pid, user,
            {"dataset_version_id": dsv, "fractions": {"train": 0.5}},
        )
        assert bad["error"] is True  # doesn't sum to 1.0


# --- HPO / explainability tools ------------------------------------------------


async def test_create_hpo_study_and_get_hpo_study_tools(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "hpouser")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)

        created = await _call(
            db_session, "create_hpo_study", pid, user,
            {"name": "agent-sweep", "dataset_version_id": dsv, "max_trials": 2},
        )
        assert created.get("error") is not True
        study_id = created["refs"]["study_id"]

        study = await _call(db_session, "get_hpo_study", pid, user, {"study_id": study_id})
        assert study["status"] == "completed"
        assert len(study["trials"]) == 2


async def test_run_explanation_tool(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    async with client:
        user = await make_user(client, "explainer")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)
        run_id = await _succeeded_run(client, user, pid, mv, dsv)
        _model_id, version_id = await _registered_version(client, user, pid, run_id)

        result = await _call(
            db_session, "run_explanation", pid, user, {"registry_version_id": version_id}
        )
        assert result.get("error") is not True
        assert "explanation_id" in result["refs"]

        shap_result = await _call(
            db_session, "run_explanation", pid, user,
            {"registry_version_id": version_id, "method": "shap"},
        )
        assert shap_result.get("error") is not True

        embedding_result = await _call(
            db_session, "run_explanation", pid, user,
            {"registry_version_id": version_id, "method": "embedding_projection"},
        )
        assert embedding_result.get("error") is not True


async def test_predict_sample_tool(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    async with client:
        user = await make_user(client, "predictor")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)
        run_id = await _succeeded_run(client, user, pid, mv, dsv)
        _model_id, version_id = await _registered_version(client, user, pid, run_id)

        result = await _call(
            db_session, "predict_sample", pid, user,
            {"registry_version_id": version_id, "inputs": [0.1, 2.5]},
        )
        assert result.get("error") is not True
        assert len(result["probabilities"]) == 2

        missing_input = await _call(
            db_session, "predict_sample", pid, user, {"registry_version_id": version_id}
        )
        assert missing_input["error"] is True


async def test_get_dataset_samples_tool(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "previewer")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)

        result = await _call(
            db_session, "get_dataset_samples", pid, user,
            {"dataset_version_id": dsv, "n": 3},
        )
        assert result.get("error") is not True
        assert result["columns"] == ["f1", "f2", "label"]
        assert len(result["rows"]) == 3

        missing = await _call(
            db_session, "get_dataset_samples", pid, user,
            {"dataset_version_id": str(uuid.uuid4())},
        )
        assert missing["error"] is True


async def test_get_hardware_profile_tool(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "hwprober")
        pid = await make_project(client, user)

        result = await _call(db_session, "get_hardware_profile", pid, user, {})
        assert result.get("error") is not True
        assert result["cpu_count"] >= 1
        assert set(result["queues"]) == {"training", "analysis", "build"}


async def test_get_layer_explainer_tool(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "learner")
        pid = await make_project(client, user)

        curated = await _call(
            db_session, "get_layer_explainer", pid, user, {"layer_type": "Linear"}
        )
        assert curated["source"] == "curated"

        unknown = await _call(
            db_session, "get_layer_explainer", pid, user, {"layer_type": "QuantumConv"}
        )
        assert unknown["error"] is True  # no key configured in tests


# --- Registry / deploy / docs tools --------------------------------------------


async def test_register_model_and_set_stage_tools(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "registrar2")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)
        run_id = await _succeeded_run(client, user, pid, mv, dsv)

        registered = await _call(
            db_session, "register_model", pid, user,
            {"run_id": run_id, "registry_model_name": "agent-registered"},
        )
        assert registered.get("error") is not True
        version_id = registered["refs"]["registry_version_id"]

        # Second call to the same name reuses the registry model (get-or-create).
        run_id_2 = await _succeeded_run(client, user, pid, mv, dsv)
        registered_2 = await _call(
            db_session, "register_model", pid, user,
            {"run_id": run_id_2, "registry_model_name": "agent-registered"},
        )
        assert registered_2["refs"]["registry_model_id"] == registered["refs"]["registry_model_id"]

        staged = await _call(
            db_session, "set_stage", pid, user,
            {"registry_version_id": version_id, "stage": "staging"},
        )
        assert staged.get("error") is not True


async def test_set_stage_production_approval_gate(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    from studio_api.models import Project

    async with client:
        user = await make_user(client, "gatekeeper")
        pid = await make_project(client, user)

        project = await db_session.get(Project, uuid.UUID(pid))
        assert project is not None
        project.settings = {"require_prod_approval": True}
        db_session.add(project)
        await db_session.commit()

        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)
        run_id = await _succeeded_run(client, user, pid, mv, dsv)
        registered = await _call(
            db_session, "register_model", pid, user,
            {"run_id": run_id, "registry_model_name": "gated-agent"},
        )
        version_id = registered["refs"]["registry_version_id"]

        # The invoking user (owner) IS an admin, so this should still succeed —
        # the gate only blocks sub-admin actors, exercised via the RBAC suite
        # for the HTTP path. Here we confirm the tool evaluates the gate at all
        # by checking a bogus actor id is rejected as non-member.
        stranger = str(uuid.uuid4())
        blocked = await get_tool("set_stage").handler(  # type: ignore[union-attr]
            db_session, uuid.UUID(pid), uuid.UUID(stranger),
            {"registry_version_id": version_id, "stage": "production"},
        )
        assert blocked["error"] is True

        allowed = await _call(
            db_session, "set_stage", pid, user,
            {"registry_version_id": version_id, "stage": "production"},
        )
        assert allowed.get("error") is not True


async def test_create_deployment_and_rollback_tools(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "deployer2")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)
        run_id = await _succeeded_run(client, user, pid, mv, dsv)
        _model_id, version_id = await _registered_version(client, user, pid, run_id)

        created = await _call(
            db_session, "create_deployment", pid, user,
            {"registry_version_id": version_id, "name": "agent-endpoint"},
        )
        assert created.get("error") is not True
        deployment_id = created["refs"]["deployment_id"]

        got = await _call(db_session, "get_deployment", pid, user, {"deployment_id": deployment_id})
        assert got["status"] == "healthy"
        assert "requests_window" in got["metrics"]

        no_drift_yet = await _call(
            db_session, "get_drift_report", pid, user, {"deployment_id": deployment_id}
        )
        assert no_drift_yet["error"] is True  # none generated in this test

        rollback = await _call(
            db_session, "rollback_deployment", pid, user, {"deployment_id": deployment_id}
        )
        assert rollback["error"] is True  # nothing to roll back to yet


async def test_get_registry_tool(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    async with client:
        user = await make_user(client, "registrylister")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)
        run_id = await _succeeded_run(client, user, pid, mv, dsv)
        model_id, _version_id = await _registered_version(client, user, pid, run_id, name="listed")

        overview = await _call(db_session, "get_registry", pid, user, {})
        assert any(m["name"] == "listed" for m in overview["models"])

        detail = await _call(
            db_session, "get_registry", pid, user, {"registry_model_id": model_id}
        )
        assert detail["name"] == "listed"
        assert len(detail["versions"]) == 1


async def test_search_project_tool(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    async with client:
        user = await make_user(client, "searcher")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        mv = await _model_version(client, user, pid)
        run_id = await _succeeded_run(client, user, pid, mv, dsv)
        await _registered_version(client, user, pid, run_id, name="zebra-classifier")

        result = await _call(db_session, "search_project", pid, user, {"q": "zebra"})
        assert result["results"] == [
            {"type": "registry_model", "id": result["results"][0]["id"], "name": "zebra-classifier"}
        ]

        by_model_name = await _call(db_session, "search_project", pid, user, {"q": "mlp"})
        assert any(r["type"] == "model" and r["name"] == "mlp" for r in by_model_name["results"])

        empty = await _call(db_session, "search_project", pid, user, {"q": "no-such-thing"})
        assert empty["results"] == []


async def test_generate_document_tool(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    async with client:
        user = await make_user(client, "writer3")
        pid = await make_project(client, user)

        result = await _call(db_session, "generate_document", pid, user, {"kind": "readme"})
        assert result.get("error") is not True
        assert "document_id" in result["refs"]


async def test_the_sandbox_tool_shows_the_end_of_output_that_was_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from studio_api import sandbox_runner
    from studio_api.agent.sandbox import MAX_OUTPUT_CHARS, run_sandboxed

    monkeypatch.setattr(sandbox_runner, "MAX_OUTPUT_BYTES", 10_000)
    result = await run_sandboxed("for n in range(5000): print(n)", {})

    assert result.stdout.startswith(sandbox_runner.OUTPUT_CUT)
    assert result.stdout.endswith("4998\n4999\n")
    assert len(result.stdout) <= MAX_OUTPUT_CHARS
