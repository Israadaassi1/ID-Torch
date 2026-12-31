"""Ids passed in a body or a tool argument must belong to the caller's project.

Path ids are resolved through a membership check; these are the ones that
aren't. Each test gives one user another project's id and expects a refusal,
with nothing created and nothing read."""

import re
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import make_project, make_user
from studio_api.agent.tools import anthropic_tool_defs, get_tool
from studio_api.jobs import runtime
from studio_api.models import (
    Comment,
    Deployment,
    Diagnosis,
    Document,
    Explanation,
    HpoStudy,
    Job,
    MlModel,
    ModelVersion,
    RegistryModel,
    RegistryVersion,
    Run,
    RunStatus,
    StudyStatus,
)
from test_datasets import create_dataset, upload_and_complete

CSV = b"f1,f2,secret_column\n0,0,a\n1,1,b\n3,3,a\n4,4,b\n0.1,0.1,a\n3.9,3.9,b\n4,3,b\n0,1,a\n"


@dataclass
class Tenant:
    user: dict[str, Any]
    project_id: str
    dataset_version_id: str
    model_version_id: str


async def _tenant(client: httpx.AsyncClient, label: str) -> Tenant:
    user = await make_user(client, label)
    pid = await make_project(client, user)
    dataset = await create_dataset(client, user["headers"], pid, f"{label}-data")
    r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", CSV)
    assert r.status_code == 200, r.text
    dsv = r.json()["id"]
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
    return Tenant(user, pid, dsv, r.json()["id"])


async def _deployment_row(session: AsyncSession, tenant: Tenant) -> str:
    """Only ownership matters here, so no training or build behind it."""
    entry = RegistryModel(project_id=uuid.UUID(tenant.project_id), name="m")
    session.add(entry)
    await session.flush()
    version = RegistryVersion(
        registry_model_id=entry.id, version=1,
        model_version_id=uuid.UUID(tenant.model_version_id),
    )
    session.add(version)
    await session.flush()
    deployment = Deployment(
        project_id=uuid.UUID(tenant.project_id),
        registry_version_id=version.id,
        slug=f"d-{uuid.uuid4().hex[:10]}",
    )
    session.add(deployment)
    await session.commit()
    return str(deployment.id)


async def _call(
    session: AsyncSession, name: str, tenant: Tenant, args: dict[str, Any]
) -> dict[str, Any]:
    tool = get_tool(name)
    assert tool is not None
    return await tool.handler(
        session, uuid.UUID(tenant.project_id), uuid.UUID(tenant.user["id"]), args
    )


async def _rows(session: AsyncSession, model: type[Any]) -> int:
    return int(await session.scalar(select(func.count()).select_from(model)) or 0)


async def test_create_study_refuses_another_projects_dataset(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        attacker = await _tenant(client, "attacker")
        victim = await _tenant(client, "victim")
        before = (await _rows(db_session, HpoStudy), await _rows(db_session, Job))

        r = await client.post(
            f"/api/v1/projects/{attacker.project_id}/hpo-studies",
            json={
                "name": "steal",
                "dataset_version_id": victim.dataset_version_id,
                "label_column": "secret_column",
                "max_trials": 1,
            },
            headers=attacker.user["headers"],
        )

        assert r.status_code == 404, r.text
        assert r.json()["error"]["message"] == "Dataset version not found."
        assert (await _rows(db_session, HpoStudy), await _rows(db_session, Job)) == before


async def test_promote_refuses_a_study_holding_another_projects_dataset(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """Studies created before the check above can still point elsewhere."""
    async with client:
        attacker = await _tenant(client, "attacker2")
        victim = await _tenant(client, "victim2")
        r = await client.post(
            f"/api/v1/projects/{attacker.project_id}/hpo-studies",
            json={
                "name": "old",
                "dataset_version_id": attacker.dataset_version_id,
                "label_column": "secret_column",
                "max_trials": 1,
            },
            headers=attacker.user["headers"],
        )
        study_id = r.json()["id"]
        await db_session.execute(
            update(HpoStudy)
            .where(HpoStudy.id == uuid.UUID(study_id))
            .values(dataset_version_id=uuid.UUID(victim.dataset_version_id))
        )
        await db_session.commit()
        before = await _rows(db_session, Run)

        r = await client.post(
            f"/api/v1/hpo-studies/{study_id}/promote",
            json={"model_version_id": attacker.model_version_id},
            headers=attacker.user["headers"],
        )

        assert r.status_code == 404, r.text
        assert await _rows(db_session, Run) == before


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("get_dataset_analysis", {}),
        ("get_dataset_samples", {}),
        ("create_dataset_splits", {"fractions": {"train": 0.8, "val": 0.2}}),
        ("create_hpo_study", {"name": "s", "label_column": "secret_column", "max_trials": 1}),
        ("create_training_run", {"epochs": 1, "label_column": "secret_column"}),
    ],
)
async def test_tools_refuse_another_projects_dataset_version(
    client: httpx.AsyncClient, db_session: AsyncSession, name: str, args: dict[str, Any]
) -> None:
    async with client:
        attacker = await _tenant(client, "attacker3")
        victim = await _tenant(client, "victim3")
        before = [await _rows(db_session, m) for m in (HpoStudy, Run, Job)]
        if name == "create_training_run":
            args = {**args, "model_version_id": attacker.model_version_id}

        result = await _call(
            db_session, name, attacker,
            {"dataset_version_id": victim.dataset_version_id, **args},
        )

        assert result.get("error") is True, result
        assert "secret_column" not in str(result)
        assert [await _rows(db_session, m) for m in (HpoStudy, Run, Job)] == before


async def test_owner_still_reads_their_own_dataset(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        owner = await _tenant(client, "owner")
        own = await _call(
            db_session, "get_dataset_analysis", owner,
            {"dataset_version_id": owner.dataset_version_id},
        )
        assert "secret_column" in str(own["schema"])


async def test_generate_document_refuses_another_projects_target(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        attacker = await _tenant(client, "attacker4")
        victim = await _tenant(client, "victim4")
        before = await _rows(db_session, Document)

        for target in (victim.model_version_id, str(uuid.uuid4())):
            result = await _call(
                db_session, "generate_document", attacker,
                {"kind": "model_card", "target_id": target},
            )
            assert result.get("error") is True, result
        assert await _rows(db_session, Document) == before

        own = await _call(
            db_session, "generate_document", attacker,
            {"kind": "model_card", "target_id": attacker.model_version_id},
        )
        assert own.get("error") is not True, own


async def test_document_target_may_be_an_own_deployment(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        attacker = await _tenant(client, "attacker5")
        victim = await _tenant(client, "victim5")
        theirs = await _deployment_row(db_session, victim)
        mine = await _deployment_row(db_session, attacker)

        for target, refused in ((theirs, True), (mine, False)):
            result = await _call(
                db_session, "generate_document", attacker,
                {"kind": "deploy_guide", "target_id": target},
            )
            assert (result.get("error") is True) == refused, result


async def _run_row(
    session: AsyncSession, tenant: Tenant, dataset_version_id: str, **extra: Any
) -> str:
    version = await session.get(ModelVersion, uuid.UUID(tenant.model_version_id))
    assert version is not None
    run = Run(
        project_id=uuid.UUID(tenant.project_id),
        ml_model_id=version.ml_model_id,
        model_version_id=version.id,
        dataset_version_id=uuid.UUID(dataset_version_id),
        name="r",
        **extra,
    )
    session.add(run)
    await session.commit()
    return str(run.id)


@pytest.mark.parametrize(
    ("action", "status"),
    [
        ("reproduce", RunStatus.failed),
        ("apply-fix", RunStatus.failed),
        ("resume", RunStatus.paused),
    ],
)
async def test_relaunching_a_run_refuses_another_projects_dataset(
    client: httpx.AsyncClient, db_session: AsyncSession, action: str, status: RunStatus
) -> None:
    async with client:
        attacker = await _tenant(client, "attacker6")
        victim = await _tenant(client, "victim6")
        run_id = await _run_row(db_session, attacker, victim.dataset_version_id, status=status)
        db_session.add(
            Diagnosis(
                run_id=uuid.UUID(run_id),
                error_class="e",
                root_cause="r",
                explanation_md="x",
                fixes=[{"title": "t", "config_patch": {"lr": 0.1}}],
            )
        )
        await db_session.commit()
        before = (await _rows(db_session, Run), await _rows(db_session, Job))

        r = await client.post(
            f"/api/v1/runs/{run_id}/{action}", json={}, headers=attacker.user["headers"]
        )

        assert r.status_code == 404, r.text
        assert r.json()["error"]["message"] == "Dataset version not found."
        assert (await _rows(db_session, Run), await _rows(db_session, Job)) == before


async def test_queued_study_holding_another_projects_dataset_does_not_run(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        attacker = await _tenant(client, "attacker7")
        victim = await _tenant(client, "victim7")
        study = HpoStudy(
            project_id=uuid.UUID(attacker.project_id),
            dataset_version_id=uuid.UUID(victim.dataset_version_id),
            name="old",
            objective={"direction": "maximize"},
            search_space={"lr": {"type": "uniform", "low": 0.1, "high": 0.2}},
            label_column="secret_column",
            max_trials=1,
        )
        db_session.add(study)
        await db_session.commit()
        job = Job(
            kind="training.hpo_study", queue="training", args={"study_id": str(study.id)}
        )
        db_session.add(job)
        await db_session.commit()

        await runtime.execute(job.id)

        await db_session.refresh(study)
        await db_session.refresh(job)
        assert study.status == StudyStatus.failed
        assert "Dataset version not found." in (study.summary_md or "")
        assert study.best_params is None


async def test_comment_ids_must_belong_to_the_project(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        attacker = await _tenant(client, "attacker8")
        victim = await _tenant(client, "victim8")
        mine = await _run_row(db_session, attacker, attacker.dataset_version_id)
        theirs = await _run_row(db_session, victim, victim.dataset_version_id)

        async def post(tenant: Tenant, **fields: Any) -> httpx.Response:
            return await client.post(
                f"/api/v1/projects/{tenant.project_id}/comments",
                json={"target_type": "run", "body_md": "x", **fields},
                headers=tenant.user["headers"],
            )

        r = await post(victim, target_id=theirs)
        assert r.status_code == 201, r.text
        foreign_parent = r.json()["id"]
        r = await post(attacker, target_id=attacker.model_version_id, target_type="code_file")
        assert r.status_code == 201, r.text
        other_target_parent = r.json()["id"]
        before = await _rows(db_session, Comment)

        for kind in ("run", "dataset", "registry_version"):
            for target in (theirs, str(uuid.uuid4())):
                r = await post(attacker, target_type=kind, target_id=target)
                assert r.status_code == 404, r.text
        r = await post(attacker, target_type="code_file", target_id=victim.model_version_id)
        assert r.status_code == 404, r.text

        answers = []
        for parent in (foreign_parent, other_target_parent, str(uuid.uuid4())):
            r = await post(attacker, target_id=mine, parent_id=parent)
            assert r.status_code == 404, r.text
            answers.append(r.json())
        assert answers[0] == answers[1] == answers[2]
        assert await _rows(db_session, Comment) == before


async def test_document_route_refuses_another_projects_target(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        attacker = await _tenant(client, "attacker9")
        victim = await _tenant(client, "victim9")
        url = f"/api/v1/projects/{attacker.project_id}/documents/generate"
        before = await _rows(db_session, Document)

        for target in (victim.model_version_id, str(uuid.uuid4())):
            r = await client.post(
                url,
                json={"kind": "model_card", "target_id": target},
                headers=attacker.user["headers"],
            )
            assert r.status_code == 404, r.text
        assert await _rows(db_session, Document) == before

        r = await client.post(
            url,
            json={"kind": "model_card", "target_id": attacker.model_version_id},
            headers=attacker.user["headers"],
        )
        assert r.status_code == 201, r.text


async def _seed(session: AsyncSession, tenant: Tenant, secret: str) -> dict[str, str]:
    """One of everything a tool takes an id for, without training anything."""
    version = await session.get(ModelVersion, uuid.UUID(tenant.model_version_id))
    assert version is not None
    project_id = uuid.UUID(tenant.project_id)
    run = Run(
        project_id=project_id,
        ml_model_id=version.ml_model_id,
        model_version_id=version.id,
        dataset_version_id=uuid.UUID(tenant.dataset_version_id),
        name=secret,
        config={},
        status=RunStatus.paused,
    )
    study = HpoStudy(
        project_id=project_id,
        dataset_version_id=uuid.UUID(tenant.dataset_version_id),
        name=secret,
        objective={"direction": "maximize"},
        search_space={},
    )
    session.add_all([run, study])
    await session.commit()
    deployment_id = await _deployment_row(session, tenant)
    deployment = await session.get(Deployment, uuid.UUID(deployment_id))
    assert deployment is not None
    entry_version = await session.get(RegistryVersion, deployment.registry_version_id)
    assert entry_version is not None
    entry = await session.get(RegistryModel, entry_version.registry_model_id)
    assert entry is not None
    entry.name = secret
    await session.commit()
    return {
        "run": str(run.id),
        "study": str(study.id),
        "model": str(version.ml_model_id),
        "model_version": str(version.id),
        "dataset_version": tenant.dataset_version_id,
        "registry_model": str(entry.id),
        "registry_version": str(entry_version.id),
        "deployment": deployment_id,
    }


def _foreign_calls(own: dict[str, str], other: dict[str, str]) -> list[tuple[str, dict[str, Any]]]:
    """Every id-taking tool, each given an id from another project."""
    run = {"run_id": other["run"]}
    model = {"model_id": other["model"]}
    version = {"model_version_id": other["model_version"]}
    dataset = {"dataset_version_id": other["dataset_version"]}
    entry = {"registry_version_id": other["registry_version"]}
    deployment = {"deployment_id": other["deployment"]}
    return [
        ("get_run", run),
        ("get_run_metrics", run),
        ("get_run_logs_tail", run),
        ("stop_run", run),
        ("pause_run", run),
        ("resume_run", run),
        ("register_model", {**run, "registry_model_name": "stolen"}),
        ("compare_runs", {"run_ids": [own["run"], other["run"]]}),
        ("get_model", version),
        ("read_code", version),
        ("update_model_ir", {**model, "ir": {}}),
        ("write_code", {**model, "files": {"model.py": "x = 1"}}),
        (
            "generate_code",
            {**model, "instruction": "x", "dataset_version_id": own["dataset_version"]},
        ),
        ("generate_code", {"model_id": own["model"], "instruction": "x", **dataset}),
        ("get_dataset_analysis", dataset),
        ("get_dataset_samples", dataset),
        ("create_dataset_splits", {**dataset, "fractions": {"train": 0.8, "val": 0.2}}),
        ("create_training_run", {**version, "dataset_version_id": own["dataset_version"]}),
        ("create_training_run", {"model_version_id": own["model_version"], **dataset}),
        ("create_hpo_study", {"name": "s", **dataset}),
        (
            "create_hpo_study",
            {"name": "s", "dataset_version_id": own["dataset_version"], **version},
        ),
        ("get_hpo_study", {"study_id": other["study"]}),
        ("get_registry", {"registry_model_id": other["registry_model"]}),
        ("predict_sample", {**entry, "inputs": [0.0, 0.0]}),
        ("run_explanation", entry),
        ("set_stage", {**entry, "stage": "production"}),
        ("create_deployment", {**entry, "name": "stolen"}),
        ("get_deployment", deployment),
        ("get_drift_report", deployment),
        ("rollback_deployment", deployment),
        ("generate_document", {"kind": "model_card", "target_id": other["model"]}),
    ]


async def test_every_id_taking_tool_refuses_another_projects_id(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        attacker = await _tenant(client, "attacker6")
        victim = await _tenant(client, "victim6")
        own = await _seed(db_session, attacker, "mine")
        other = await _seed(db_session, victim, "TOPSECRET")
        calls = _foreign_calls(own, other)
        tables = (Run, HpoStudy, Job, Document, Deployment, Explanation, MlModel,
                  ModelVersion, RegistryModel, RegistryVersion)
        before = [await _rows(db_session, t) for t in tables]

        leaked = []
        for name, args in calls:
            result = await _call(db_session, name, attacker, args)
            # The refusal must be about ownership: several of these calls would
            # also fail for other reasons (nothing to roll back to, no AI key).
            refused = re.search("not found|missing or not ready", str(result.get("summary")), re.I)
            if result.get("error") is not True or not refused or "TOPSECRET" in str(result):
                leaked.append((name, args, result))
        assert not leaked
        assert [await _rows(db_session, t) for t in tables] == before

        run = await db_session.get(Run, uuid.UUID(other["run"]))
        entry = await db_session.get(RegistryVersion, uuid.UUID(other["registry_version"]))
        assert run is not None and entry is not None
        await db_session.refresh(run)
        await db_session.refresh(entry)
        assert run.status == RunStatus.paused and entry.stage.value == "none"

    # A tool added later has to join the list above.
    takes_ids = {
        t["name"]
        for t in anthropic_tool_defs()
        if any(p.endswith(("_id", "_ids")) for p in t["input_schema"]["properties"])
    }
    assert takes_ids <= {name for name, _args in calls}


async def test_create_study_refuses_another_projects_model(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        attacker = await _tenant(client, "attacker7")
        victim = await _tenant(client, "victim7")
        before = (await _rows(db_session, HpoStudy), await _rows(db_session, Job))

        for model_version_id in (victim.model_version_id, str(uuid.uuid4())):
            r = await client.post(
                f"/api/v1/projects/{attacker.project_id}/hpo-studies",
                json={
                    "name": "steal",
                    "dataset_version_id": attacker.dataset_version_id,
                    "model_version_id": model_version_id,
                    "label_column": "secret_column",
                    "max_trials": 1,
                },
                headers=attacker.user["headers"],
            )
            assert r.status_code == 404, r.text
            assert r.json()["error"]["message"] == "Model version not found."
        assert (await _rows(db_session, HpoStudy), await _rows(db_session, Job)) == before
