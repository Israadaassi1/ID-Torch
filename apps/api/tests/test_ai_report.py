"""AI dataset report tests (FR-3.5).

The LLM call is stubbed (recorded-fixture mode per docs/09-testing-strategy.md
§5) — these tests verify orchestration: ingest chains the report job, the
report lands on the analysis, usage is recorded, and the platform degrades
gracefully without a key.
"""

import asyncio
import uuid
from typing import Any

import httpx
import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from helpers import make_project, make_user
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.datasets import report, service
from studio_api.datasets.report import (
    DatasetReport,
    PreprocessingRecommendation,
    render_report_md,
    store_report,
)
from studio_api.db import get_engine
from studio_api.jobs.service import enqueue_job
from studio_api.models import AiUsage, DatasetAnalysis, DatasetVersion, Job
from test_datasets import create_dataset, upload_and_complete

USAGE = LlmUsage("m", 1, 1, 0, 0)
CSV = b"price,quantity,label\n1.0,2,a\n2.0,3,b\n3.0,4,a\n"

FIXTURE_REPORT = DatasetReport(
    overview="A small tabular dataset with 3 rows covering prices and quantities.",
    data_quality="No warnings were raised; the data looks healthy.",
    recommendations=[
        PreprocessingRecommendation(
            title="Standardize numeric features",
            rationale="price and quantity are on different scales.",
            priority="medium",
        )
    ],
    suggested_split="Use an 80/10/10 split with a fixed seed (42).",
)


def test_render_report_md_sections() -> None:
    md = render_report_md(FIXTURE_REPORT)
    assert "## Overview" in md
    assert "## Data quality" in md
    assert "- **Standardize numeric features** (medium):" in md
    assert "## Suggested split" in md


@pytest.fixture
def stubbed_llm(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: dict[str, Any] = {"count": 0}

    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kwargs: Any
    ) -> tuple[Any, LlmUsage]:
        calls["count"] += 1
        calls["system"] = system
        calls["user_content"] = user_content
        usage = LlmUsage(
            model="claude-opus-4-8",
            input_tokens=1200,
            output_tokens=400,
            cache_read_tokens=800,
            cache_write_tokens=0,
        )
        return FIXTURE_REPORT, usage

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)
    return calls


async def test_ingest_chains_report_and_stores_markdown(
    client: httpx.AsyncClient, db_session: AsyncSession, stubbed_llm: dict[str, Any]
) -> None:
    async with client:
        user = await make_user(client, "reporter")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "reported")

        r = await upload_and_complete(client, user["headers"], dataset["id"], "data.csv", CSV)
        assert r.status_code == 200, r.text
        version_id = r.json()["id"]

        r = await client.get(
            f"/api/v1/dataset-versions/{version_id}/analysis", headers=user["headers"]
        )
        report_md = r.json()["report_md"]
        assert report_md is not None
        assert "## Recommended preprocessing" in report_md

    # The model was called once, with grounded statistics in the user turn.
    assert stubbed_llm["count"] == 1
    assert "dataset_statistics" in stubbed_llm["user_content"]
    assert '"num_samples": 3' in stubbed_llm["user_content"]

    # Token usage was recorded against the project.
    usage_rows = list(
        (
            await db_session.scalars(
                select(AiUsage).where(AiUsage.project_id == uuid.UUID(pid))
            )
        ).all()
    )
    assert len(usage_rows) == 1
    assert usage_rows[0].purpose == "dataset_report"
    assert usage_rows[0].input_tokens == 1200
    assert usage_rows[0].cache_read_tokens == 800


async def test_without_key_no_report_job_runs(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """Degrade mode: no key (test default) → ingest succeeds, no report job."""
    async with client:
        user = await make_user(client, "nokey")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "plain")

        r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", CSV)
        version_id = r.json()["id"]

        r = await client.get(
            f"/api/v1/dataset-versions/{version_id}/analysis", headers=user["headers"]
        )
        assert r.status_code == 200
        assert r.json()["report_md"] is None

    report_jobs = list(
        (
            await db_session.scalars(
                select(Job).where(
                    Job.project_id == uuid.UUID(pid),
                    Job.kind == "analysis.dataset_report",
                )
            )
        ).all()
    )
    assert report_jobs == []


# --- Splits made before the report is ready ---------------------------------


async def _version_without_report(
    client: httpx.AsyncClient, csv: bytes = CSV
) -> tuple[dict[str, Any], str, str]:
    """(user, project id, version id) for an ingested version with no report yet."""
    user = await make_user(client, "early")
    pid = await make_project(client, user)
    dataset = await create_dataset(client, user["headers"], pid, "early")
    r = await upload_and_complete(client, user["headers"], dataset["id"], "data.csv", csv)
    assert r.status_code == 200, r.text
    return user, pid, r.json()["id"]


async def _split(
    client: httpx.AsyncClient, user: dict[str, Any], version_id: str, **extra: Any
) -> str:
    r = await client.post(
        f"/api/v1/dataset-versions/{version_id}/splits",
        json={
            "train": {"fraction": 0.6},
            "val": {"fraction": 0.2},
            "test": {"fraction": 0.2},
            **extra,
        },
        headers=user["headers"],
    )
    assert r.status_code == 201, r.text
    return str(r.json()["id"])


async def _report_of(client: httpx.AsyncClient, user: dict[str, Any], version_id: str) -> Any:
    r = await client.get(
        f"/api/v1/dataset-versions/{version_id}/analysis", headers=user["headers"]
    )
    assert r.status_code == 200, r.text
    return r.json()["report_md"]


async def _run_report_job(db_session: AsyncSession, pid: str, version_id: str) -> None:
    await enqueue_job(
        db_session,
        "analysis.dataset_report",
        {"dataset_version_id": version_id},
        project_id=uuid.UUID(pid),
    )


async def test_report_finishing_after_splits_reaches_them_with_one_ai_call(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with client:
        user, pid, root = await _version_without_report(client)
        first = await _split(client, user, root)
        second = await _split(client, user, first)  # a split of a split
        kept = await _split(client, user, root)
        await db_session.execute(
            update(DatasetAnalysis)
            .where(DatasetAnalysis.dataset_version_id == uuid.UUID(kept))
            .values(report_md="already here")
        )
        await db_session.commit()

        calls = 0

        async def fake_generate(*args: Any, **kwargs: Any) -> tuple[Any, LlmUsage]:
            nonlocal calls
            calls += 1
            return FIXTURE_REPORT, LlmUsage("m", 1, 1, 0, 0)

        monkeypatch.setattr(llm_client, "generate_structured", fake_generate)
        await _run_report_job(db_session, pid, root)
        await _run_report_job(db_session, pid, root)  # a redelivered job
        after = await _split(client, user, first)

        expected = render_report_md(FIXTURE_REPORT)
        for version_id in (root, first, second, after):
            assert await _report_of(client, user, version_id) == expected
        assert await _report_of(client, user, kept) == "already here"
        assert calls == 1


async def test_split_in_flight_while_the_report_lands_still_gets_it(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The split has read "no report" but not committed when the job writes."""
    async with client:
        user, pid, root = await _version_without_report(client)
        sessions = async_sessionmaker(get_engine(), expire_on_commit=False)
        reached, release = asyncio.Event(), asyncio.Event()
        async with sessions() as splitting, sessions() as reporting:
            real_commit = splitting.commit

            async def held_commit() -> None:
                reached.set()
                await release.wait()
                await real_commit()

            monkeypatch.setattr(splitting, "commit", held_commit)
            version = await splitting.get(DatasetVersion, uuid.UUID(root))
            assert version is not None
            split = asyncio.create_task(
                service.create_splits(
                    splitting,
                    version,
                    project_id=uuid.UUID(pid),
                    actor_id=uuid.UUID(user["id"]),
                    fractions={"train": 0.6, "val": 0.2, "test": 0.2},
                    seed=1,
                )
            )
            await reached.wait()
            writing = store_report(reporting, uuid.UUID(root), "the report", USAGE, None)
            job = asyncio.create_task(writing)
            await asyncio.wait({job}, timeout=1)
            release.set()
            new_version = await split
            await job

        assert await _report_of(client, user, str(new_version.id)) == "the report"


async def test_a_second_delivery_cannot_replace_the_report(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """Two overlapping deliveries both pass the early return."""
    async with client:
        user, _pid, root = await _version_without_report(client)
        split = await _split(client, user, root)
        await store_report(db_session, uuid.UUID(root), "first", USAGE, None)
        await store_report(db_session, uuid.UUID(root), "second", USAGE, None)
        assert await _report_of(client, user, root) == "first"
        assert await _report_of(client, user, split) == "first"


async def test_report_committing_during_a_stratified_split_is_copied(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stratify check loads the analysis before the report commits."""
    real_label = service._stratification_label
    held: list[DatasetAnalysis | None] = []  # keeps the row in the identity map

    async def label_then_report(session: AsyncSession, version: DatasetVersion) -> str:
        held.append(
            await session.scalar(
                select(DatasetAnalysis).where(DatasetAnalysis.dataset_version_id == version.id)
            )
        )
        label = await real_label(session, version)
        async with async_sessionmaker(get_engine())() as other:
            await store_report(other, version.id, "the report", USAGE, None)
        return label

    async with client:
        user, _pid, root = await _version_without_report(client)
        monkeypatch.setattr(service, "_stratification_label", label_then_report)
        split = await _split(client, user, root, strategy="stratified")
        assert await _report_of(client, user, split) == "the report"


async def test_crash_after_the_report_commits_loses_neither_usage_nor_event(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with client:
        user, pid, root = await _version_without_report(client)

        async def fake_generate(*args: Any, **kwargs: Any) -> tuple[Any, LlmUsage]:
            return FIXTURE_REPORT, USAGE

        monkeypatch.setattr(llm_client, "generate_structured", fake_generate)
        real_store = report.store_report

        async def store_then_crash(*args: Any) -> None:
            await real_store(*args)
            raise RuntimeError("worker died")

        monkeypatch.setattr(report, "store_report", store_then_crash)
        await _run_report_job(db_session, pid, root)
        monkeypatch.setattr(report, "store_report", real_store)

        events: list[str] = []

        async def record_status(_s: Any, _c: Any, _v: Any, status: str) -> None:
            events.append(status)

        monkeypatch.setattr(report, "_emit_status", record_status)
        await _run_report_job(db_session, pid, root)  # the redelivery

        assert events == ["report_ready"]
        rows = await db_session.scalars(select(AiUsage).where(AiUsage.project_id == uuid.UUID(pid)))
        assert [r.purpose for r in rows] == ["dataset_report"]
