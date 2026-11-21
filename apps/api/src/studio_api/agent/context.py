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

# Caps keep the digest a bounded standing cost, not proportional to a wide
# dataset/model — it's injected on every single turn, unlike a read tool's
# one-off result.
MAX_DIGEST_ITEMS = 20


def _schema_summary(schema_info: dict[str, Any] | None) -> dict[str, Any] | None:
    """The real shape of a dataset version's data — column names/dtypes,
    class names, or text fields, whichever `kind` applies — not just a
    sample count (R5.4, FR-2.2)."""
    if not schema_info:
        return None
    kind = schema_info.get("kind")
    if kind == "tabular":
        columns = schema_info.get("columns") or []
        return {
            "kind": kind,
            "columns": [
                {"name": c.get("name"), "dtype": c.get("dtype")}
                for c in columns[:MAX_DIGEST_ITEMS]
            ],
        }
    if kind == "image_folder":
        return {"kind": kind, "classes": (schema_info.get("classes") or [])[:MAX_DIGEST_ITEMS]}
    if kind == "jsonl":
        return {"kind": kind, "fields": (schema_info.get("fields") or [])[:MAX_DIGEST_ITEMS]}
    if kind == "plain_text":
        return {"kind": kind, "non_empty_lines": schema_info.get("non_empty_lines")}
    return None


def _architecture_summary(shape_report: dict[str, Any] | None) -> dict[str, Any] | None:
    """The layer-type sequence and totals a shape report already computed —
    enough for the agent to describe "what does this model look like"
    without reading model.py (R5.4, FR-2.2)."""
    if not shape_report:
        return None
    nodes = shape_report.get("nodes") or []
    return {
        "layers": [n.get("type") for n in nodes[:MAX_DIGEST_ITEMS]],
        "total_params": shape_report.get("total_params"),
        "output_shape": shape_report.get("output_shape"),
    }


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
                # R5.4: the real schema, not just a sample count — lets the
                # agent name actual columns/classes/fields in its answer
                # without a read tool call first (FR-2.2's "dataset schemas").
                "schema": _schema_summary(latest.schema_info if latest else None),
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
                # R5.4: a compact architecture summary — the layer sequence
                # and param/shape totals already computed and stored on the
                # version — so the agent can describe the model's structure
                # without reading model.py (FR-2.2's "model architectures").
                "architecture": _architecture_summary(
                    latest_version.shape_report if latest_version else None
                ),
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
