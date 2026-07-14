"""AI dataset report tests (FR-3.5).

The LLM call is stubbed (recorded-fixture mode per docs/09-testing-strategy.md
§5) — these tests verify orchestration: ingest chains the report job, the
report lands on the analysis, usage is recorded, and the platform degrades
gracefully without a key.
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
from studio_api.datasets.report import (
    DatasetReport,
    PreprocessingRecommendation,
    render_report_md,
)
from studio_api.models import AiUsage, Job
from test_datasets import create_dataset, upload_and_complete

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
