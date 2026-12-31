"""Per-project quotas (NFR-7, studio_api/quotas.py). DB-backed — needs
Postgres (and MinIO for the storage-quota case), same as every integration
test in this suite."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from helpers import make_project, make_user
from studio_api import quotas
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.agent.tools import get_tool
from studio_api.models import AiUsage, Job, JobStatus, Project
from test_datasets import create_dataset, upload_and_complete
from test_experiments import _model_and_dataset

USAGE = LlmUsage(
    model="claude-opus-4-8", input_tokens=100, output_tokens=40,
    cache_read_tokens=0, cache_write_tokens=0,
)


async def _set_quota(
    client: httpx.AsyncClient, pid: str, headers: dict[str, str], **fields: Any
) -> None:
    r = await client.patch(f"/api/v1/projects/{pid}/settings", json=fields, headers=headers)
    assert r.status_code == 200, r.text


async def test_ai_quota_blocks_a_new_call_once_todays_usage_meets_it(
    client: httpx.AsyncClient, db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_generate(schema: type[Any], system: str, user_content: str, **kw: Any) -> Any:
        raise AssertionError("must not be called once the quota is exhausted")

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "quota-ai")
        pid = await make_project(client, user)
        await _set_quota(client, pid, user["headers"], quota_ai_tokens_per_day=100)

        db_session.add(AiUsage(project_id=uuid.UUID(pid), model="claude-opus-4-8", purpose="test",
                                input_tokens=80, output_tokens=20))
        await db_session.commit()

        r = await client.post(
            f"/api/v1/projects/{pid}/nl-search",
            json={"question": "runs with lr above 0.05"},
            headers=user["headers"],
        )
        assert r.status_code == 429, r.text
        assert r.json()["error"]["code"] == "quota.ai_tokens_exceeded"


async def test_ai_quota_allows_the_call_when_under_budget(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio_api.experiments.search import Condition, NlQuery

    async def fake_generate(schema: type[Any], system: str, user_content: str, **kw: Any) -> Any:
        return NlQuery(conditions=[Condition(field="config.lr", op="gt", value=0.05)]), USAGE

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "quota-ai-ok")
        pid = await make_project(client, user)
        await _set_quota(client, pid, user["headers"], quota_ai_tokens_per_day=1_000_000)

        r = await client.post(
            f"/api/v1/projects/{pid}/nl-search",
            json={"question": "runs with lr above 0.05"},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text


async def test_unset_ai_quota_is_unlimited(client: httpx.AsyncClient, db_session: Any) -> None:
    """No quota configured (every project's default) never blocks a call,
    regardless of how much usage has already been recorded."""
    async with client:
        user = await make_user(client, "no-quota")
        pid = await make_project(client, user)
        db_session.add(AiUsage(project_id=uuid.UUID(pid), model="claude-opus-4-8", purpose="test",
                                input_tokens=10_000_000, output_tokens=10_000_000))
        await db_session.commit()
        assert await quotas.ai_quota_ok(db_session, uuid.UUID(pid))


async def test_negative_or_non_numeric_quota_in_settings_is_treated_as_unlimited(
    db_session: Any,
) -> None:
    """The API rejects a non-positive quota (Field(gt=0)), but settings is a
    loosely-typed JSONB blob — a row written some other way (a manual
    migration, a future direct-DB tool) with a stale or malformed value must
    degrade safely rather than block every call on a garbage value."""
    from studio_api.ids import uuid7
    from studio_api.models import ProjectMember, Role, User

    user = User(id=uuid7(), email="garbage-quota@example.com", password_hash="x", name="G")
    db_session.add(user)
    await db_session.flush()
    project = Project(
        owner_id=user.id, name="Garbage", slug="garbage",
        settings={"quota_ai_tokens_per_day": -5, "quota_storage_bytes": "lots"},
    )
    db_session.add(project)
    await db_session.flush()
    db_session.add(ProjectMember(project_id=project.id, user_id=user.id, role=Role.owner))
    await db_session.commit()

    assert await quotas.ai_quota_ok(db_session, project.id)
    await quotas.check_storage_quota(db_session, project.id, additional_bytes=10**12)


async def test_storage_quota_blocks_an_upload_that_would_exceed_it(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "quota-storage")
        pid = await make_project(client, user)
        await _set_quota(client, pid, user["headers"], quota_storage_bytes=10)

        dataset = await create_dataset(client, user["headers"], pid, "ds")
        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "d.csv", b"f1,f2,label\n0,0,a\n1,1,b\n"
        )
        assert r.status_code == 429, r.text
        assert r.json()["error"]["code"] == "quota.storage_exceeded"


async def test_storage_quota_allows_an_upload_within_budget(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "quota-storage-ok")
        pid = await make_project(client, user)
        await _set_quota(client, pid, user["headers"], quota_storage_bytes=10_000_000)

        dataset = await create_dataset(client, user["headers"], pid, "ds")
        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "d.csv", b"f1,f2,label\n0,0,a\n1,1,b\n"
        )
        assert r.status_code == 200, r.text  # upload completion answers 200


async def test_training_quota_blocks_a_new_run_once_todays_minutes_meet_it(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    """Exercises the real HTTP call site (runs/router.py's check before
    `Run(...)`), not just the pure gate — but backdates the completed run's
    timestamps rather than trusting real wall-clock training time to exceed
    a quota, which would be flaky under CI load."""
    from datetime import UTC, datetime, timedelta

    from studio_api.models import Run

    async with client:
        user = await make_user(client, "quota-train")
        pid = await make_project(client, user)
        mv, dsv = await _model_and_dataset(client, user, pid)

        # Celery runs eagerly in tests (STUDIO_CELERY_EAGER=true) — this run
        # completes for real before the request returns.
        r = await client.post(
            f"/api/v1/projects/{pid}/runs",
            json={"model_version_id": mv, "dataset_version_id": dsv, "config": {"epochs": 2}},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        run_id = uuid.UUID(r.json()["id"])

        now = datetime.now(UTC)
        run = await db_session.get(Run, run_id)
        run.started_at = now - timedelta(minutes=30)
        run.finished_at = now - timedelta(minutes=10)
        db_session.add(run)
        await db_session.commit()

        await _set_quota(client, pid, user["headers"], quota_training_minutes_per_day=20)

        r = await client.post(
            f"/api/v1/projects/{pid}/runs",
            json={"model_version_id": mv, "dataset_version_id": dsv, "config": {"epochs": 2}},
            headers=user["headers"],
        )
        assert r.status_code == 429, r.text
        assert r.json()["error"]["code"] == "quota.training_exceeded"


async def test_training_quota_check_is_minute_accurate(db_session: Any) -> None:
    """Direct check against a synthetic Run, avoiding any real-training
    timing flakiness: a run that already consumed the whole budget blocks
    the next one; a shorter one doesn't."""
    from datetime import UTC, datetime, timedelta

    from studio_api.errors import ApiError
    from studio_api.ids import uuid7
    from studio_api.models import MlModel, ModelTask, ModelVersion, ProjectMember, Role, Run, User

    user = User(id=uuid7(), email="train-quota@example.com", password_hash="x", name="T")
    db_session.add(user)
    await db_session.flush()
    project = Project(owner_id=user.id, name="Train", slug="train", settings={})
    db_session.add(project)
    await db_session.flush()
    db_session.add(ProjectMember(project_id=project.id, user_id=user.id, role=Role.owner))
    model = MlModel(project_id=project.id, name="m", task=ModelTask.tabular_classification)
    db_session.add(model)
    await db_session.flush()
    version = ModelVersion(ml_model_id=model.id, version=1, code_snapshot_key="test/none.json")
    db_session.add(version)
    await db_session.flush()

    now = datetime.now(UTC)
    db_session.add(Run(
        id=uuid7(), project_id=project.id, ml_model_id=model.id, model_version_id=version.id,
        name="r1", started_at=now - timedelta(minutes=30), finished_at=now - timedelta(minutes=10),
    ))
    await db_session.commit()

    # 30 minutes used today; a 20-minute quota is already exceeded.
    project.settings = {"quota_training_minutes_per_day": 20}
    db_session.add(project)
    await db_session.commit()
    with pytest.raises(ApiError) as exc_info:
        await quotas.check_training_quota(db_session, project.id)
    assert exc_info.value.code == "quota.training_exceeded"

    # A 60-minute quota still has headroom.
    project.settings = {"quota_training_minutes_per_day": 60}
    db_session.add(project)
    await db_session.commit()
    await quotas.check_training_quota(db_session, project.id)  # does not raise


async def test_usage_summary_reflects_recorded_usage(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    async with client:
        user = await make_user(client, "usage")
        pid = await make_project(client, user)
        await _set_quota(client, pid, user["headers"], quota_ai_tokens_per_day=5_000)

        db_session.add(AiUsage(project_id=uuid.UUID(pid), model="claude-opus-4-8", purpose="test",
                                input_tokens=300, output_tokens=200))
        await db_session.commit()

        r = await client.get(f"/api/v1/projects/{pid}/usage", headers=user["headers"])
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ai_tokens_per_day"] == {"used": 500, "quota": 5_000}
        assert body["storage_bytes"]["quota"] is None  # never configured


async def test_settings_patch_round_trips_and_clears_a_quota(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "quota-settings")
        pid = await make_project(client, user)

        r = await client.patch(
            f"/api/v1/projects/{pid}/settings",
            json={"quota_ai_tokens_per_day": 42},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["settings"]["quota_ai_tokens_per_day"] == 42

        r = await client.patch(
            f"/api/v1/projects/{pid}/settings",
            json={"quota_ai_tokens_per_day": None},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["settings"]["quota_ai_tokens_per_day"] is None


async def test_settings_patch_rejects_a_non_positive_quota(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "quota-invalid")
        pid = await make_project(client, user)
        r = await client.patch(
            f"/api/v1/projects/{pid}/settings",
            json={"quota_storage_bytes": -1},
            headers=user["headers"],
        )
        assert r.status_code == 422


@pytest.mark.parametrize("status", [JobStatus.cancelled, JobStatus.failed, JobStatus.running])
async def test_sweep_time_uses_up_the_training_quota(
    client: httpx.AsyncClient, db_session: Any, status: JobStatus
) -> None:
    async with client:
        user = await make_user(client, "quota-sweep")
        pid = await make_project(client, user)
        await _set_quota(client, pid, user["headers"], quota_training_minutes_per_day=5)
        await quotas.check_training_quota(db_session, uuid.UUID(pid))

        midnight = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        start = max(datetime.now(UTC) - timedelta(minutes=6), midnight)
        db_session.add(
            Job(
                project_id=uuid.UUID(pid), kind="training.hpo_study", queue="training",
                status=status, started_at=start,
                finished_at=None if status == JobStatus.running else datetime.now(UTC),
            )
        )
        await db_session.commit()

        used = await quotas.usage_summary(db_session, uuid.UUID(pid))
        assert used["training_minutes_per_day"]["used"] == pytest.approx(6, abs=1)

        # The built-in network has no model to check, but is still refused.
        dsv = await upload_and_complete(
            client, user["headers"],
            (await create_dataset(client, user["headers"], pid, "q"))["id"],
            "q.csv", b"f1,label\n1,a\n2,b\n",
        )
        r = await client.post(
            f"/api/v1/projects/{pid}/hpo-studies",
            json={"name": "s", "dataset_version_id": dsv.json()["id"]},
            headers=user["headers"],
        )
        assert r.status_code == 429, r.text
        assert r.json()["error"]["code"] == "quota.training_exceeded"

        tool = get_tool("create_hpo_study")
        assert tool is not None
        result = await tool.handler(
            db_session, uuid.UUID(pid), uuid.UUID(user["id"]),
            {"name": "s", "dataset_version_id": dsv.json()["id"]},
        )
        assert result.get("error") is True and "quota" in result["summary"], result
