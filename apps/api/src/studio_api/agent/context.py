"""Project context block (FR-2.2, docs/06-ai-agent-spec.md §4).

Injected as the leading content block of the latest user turn — after
the cached system/tools prefix, so it never invalidates the cache.
Deep detail stays behind read tools; this is the standing digest.
"""

import json
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.models import (
    Dataset,
    DatasetVersion,
    Deployment,
    MlModel,
    ModelVersion,
    Project,
    Run,
)


async def build_context_block(session: AsyncSession, project_id: uuid.UUID) -> str:
    project = await session.get(Project, project_id)
    assert project is not None

    datasets: list[dict[str, Any]] = []
    for dataset in (
        await session.scalars(
            select(Dataset)
            .where(Dataset.project_id == project_id, Dataset.deleted_at.is_(None))
            .limit(10)
        )
    ).all():
        latest = await session.scalar(
            select(DatasetVersion)
            .where(DatasetVersion.dataset_id == dataset.id)
            .order_by(DatasetVersion.version.desc())
            .limit(1)
        )
        datasets.append(
            {
                "name": dataset.name,
                "modality": dataset.modality.value if dataset.modality else None,
                "latest_version_id": str(latest.id) if latest else None,
                "status": latest.status.value if latest else None,
                "num_samples": latest.num_samples if latest else None,
            }
        )

    models: list[dict[str, Any]] = []
    for model in (
        await session.scalars(
            select(MlModel)
            .where(MlModel.project_id == project_id, MlModel.deleted_at.is_(None))
            .limit(10)
        )
    ).all():
        latest_version = await session.scalar(
            select(ModelVersion)
            .where(ModelVersion.ml_model_id == model.id)
            .order_by(ModelVersion.version.desc())
            .limit(1)
        )
        models.append(
            {
                "name": model.name,
                "task": model.task.value,
                "latest_version_id": str(latest_version.id) if latest_version else None,
                # R5.4: lets the agent tell a custom-code model from an
                # IR-editable one without a read tool call — e.g. before
                # offering the visual builder or a natural-language edit.
                "has_ir": latest_version.ir is not None if latest_version else None,
            }
        )

    # R5.4: deployment state — previously entirely absent from the standing
    # digest, unlike datasets/models/runs, so the agent couldn't say whether
    # anything was even deployed without a read tool call first.
    deployments = [
        {
            "slug": d.slug,
            "status": d.status.value,
            "target": d.target.value,
        }
        for d in (
            await session.scalars(
                select(Deployment).where(Deployment.project_id == project_id).limit(10)
            )
        ).all()
    ]

    runs = [
        {
            "run_id": str(r.id),
            "name": r.name,
            "status": r.status.value,
            "best_metric": r.best_metric,
        }
        for r in (
            await session.scalars(
                select(Run)
                .where(Run.project_id == project_id)
                .order_by(Run.created_at.desc())
                .limit(5)
            )
        ).all()
    ]

    digest = {
        "project": project.name,
        "datasets": datasets,
        "models": models,
        "recent_runs": runs,
        "deployments": deployments,
    }
    return (
        "<project_context>\n"
        + json.dumps(digest, indent=1, default=str)
        + "\n</project_context>"
    )
