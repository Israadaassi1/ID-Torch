"""AI dataset report (FR-3.5, roadmap P2.5).

Chained after ingest when an AI key is configured: profiling output →
Claude → schema-validated report → dataset_analyses.report_md.
The platform stays fully usable without a key (degrade mode).
"""

import json
import uuid
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import quotas
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.datasets.ingest import _emit_status, _sessions
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.models import Dataset, DatasetAnalysis, DatasetVersion


class PreprocessingRecommendation(BaseModel):
    title: str = Field(description="Short imperative title, e.g. 'Normalize pixel values'")
    rationale: str = Field(description="Why, grounded in the provided statistics/findings")
    priority: Literal["high", "medium", "low"]


class DatasetReport(BaseModel):
    """Structured output schema for the dataset report."""

    overview: str = Field(description="2-3 markdown paragraphs describing the dataset")
    data_quality: str = Field(
        description="Markdown assessment referencing the concrete findings by name"
    )
    recommendations: list[PreprocessingRecommendation]
    suggested_split: str = Field(
        description="Markdown recommendation for train/val/test split strategy and seeds"
    )


SYSTEM_PROMPT = """You are the dataset analyst inside ID-Torch, writing for a user \
who just uploaded a dataset and is about to train a PyTorch model on it.

Rules:
- Ground every statement in the statistics and findings you are given. Never invent \
numbers, columns, classes, or files that are not in the input.
- If the findings list is empty, say the data looks healthy rather than manufacturing \
concerns.
- Recommendations must be actionable in PyTorch terms (transforms, samplers, class \
weights, imputation) and reference the evidence that motivates them.
- Write for a practitioner: precise, warm, no filler."""


def render_report_md(report: DatasetReport) -> str:
    lines = ["## Overview", "", report.overview, "", "## Data quality", "", report.data_quality]
    if report.recommendations:
        lines += ["", "## Recommended preprocessing", ""]
        for rec in report.recommendations:
            lines.append(f"- **{rec.title}** ({rec.priority}): {rec.rationale}")
    lines += ["", "## Suggested split", "", report.suggested_split, ""]
    return "\n".join(lines)


def build_context(
    dataset: Dataset, version: DatasetVersion, analysis: DatasetAnalysis
) -> str:
    payload = {
        "dataset_name": dataset.name,
        "modality": dataset.modality.value if dataset.modality else None,
        "num_samples": version.num_samples,
        "size_bytes": version.size_bytes,
        "schema": version.schema_info,
        "profile_summary": analysis.summary,
        "findings": analysis.findings,
    }
    return (
        "Analyze this dataset and produce the report.\n\n"
        "<dataset_statistics>\n"
        + json.dumps(payload, indent=1, default=str)
        + "\n</dataset_statistics>"
    )


async def store_report(
    session: AsyncSession,
    version_id: uuid.UUID,
    report_md: str,
    usage: LlmUsage,
    project_id: uuid.UUID | None,
) -> None:
    """Save the report and what it cost, and give the report to splits of this
    data made before it was ready. Commits once, so a crash loses neither.

    `create_splits` holds the dataset row until it commits, so taking the same
    lock here means every split either is visible to the update below, or is
    created afterwards and copies the report itself."""
    version = await session.get(DatasetVersion, version_id)
    assert version is not None
    await session.execute(
        select(Dataset.id).where(Dataset.id == version.dataset_id).with_for_update(key_share=True)
    )
    # This version and later ones over the same data (the match
    # service.chart_object_key makes), where no report is there yet.
    same_data = select(DatasetVersion.id).where(
        DatasetVersion.dataset_id == version.dataset_id,
        DatasetVersion.storage_prefix == version.storage_prefix,
        DatasetVersion.size_bytes == version.size_bytes,
        DatasetVersion.num_samples == version.num_samples,
        DatasetVersion.version >= version.version,
    )
    await session.execute(
        update(DatasetAnalysis)
        .where(
            DatasetAnalysis.dataset_version_id.in_(same_data),
            DatasetAnalysis.report_md.is_(None),
        )
        .values(report_md=report_md)
    )
    # Commits the report along with the usage row.
    await llm_client.record_usage(session, usage, "dataset_report", project_id=project_id)


@job_handler("analysis.dataset_report")
async def generate_dataset_report(ctx: JobContext) -> None:
    version_id = uuid.UUID(str(ctx.args["dataset_version_id"]))
    engine, sessions = _sessions()
    try:
        async with sessions() as session:
            version = await session.get(DatasetVersion, version_id)
            analysis = await session.scalar(
                select(DatasetAnalysis).where(
                    DatasetAnalysis.dataset_version_id == version_id
                )
            )
            if version is None or analysis is None:
                raise ValueError("dataset version or analysis missing for report")
            if analysis.report_md is not None:
                # Run twice: no second AI call, but the first run may have
                # died before telling anyone.
                await _emit_status(sessions, ctx, version_id, "report_ready")
                return
            dataset = await session.get(Dataset, version.dataset_id)
            assert dataset is not None
            await quotas.check_ai_quota(session, ctx.project_id)

        await ctx.report_progress(0.2)
        report, usage = await llm_client.generate_structured(
            DatasetReport,
            system=SYSTEM_PROMPT,
            user_content=build_context(dataset, version, analysis),
        )

        async with sessions() as session:
            await store_report(
                session, version_id, render_report_md(report), usage, ctx.project_id
            )
        await _emit_status(sessions, ctx, version_id, "report_ready")
    finally:
        await engine.dispose()
