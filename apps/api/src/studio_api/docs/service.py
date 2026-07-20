"""AI documentation generator (FR-15).

Gathers the real project state, asks Claude for a structured document, and
renders markdown. Regenerable + versioned. Without a key it falls back to
a deterministic template so the platform stays useful (degrade mode)."""

import json
import uuid
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.agent import llm_client
from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.models import (
    ActorType,
    Dataset,
    DocKind,
    Document,
    MlModel,
    Project,
    Run,
    RunStatus,
)


class GeneratedDoc(BaseModel):
    title: str = Field(description="Document title")
    content_md: str = Field(description="Full markdown body, well structured with headings")


async def _gather(session: AsyncSession, project_id: uuid.UUID) -> dict[str, Any]:
    project = await session.get(Project, project_id)
    assert project is not None
    datasets = (
        await session.scalars(
            select(Dataset).where(
                Dataset.project_id == project_id, Dataset.deleted_at.is_(None)
            )
        )
    ).all()
    models = (
        await session.scalars(
            select(MlModel).where(
                MlModel.project_id == project_id, MlModel.deleted_at.is_(None)
            )
        )
    ).all()
    runs = (
        await session.scalars(
            select(Run)
            .where(Run.project_id == project_id)
            .order_by(Run.created_at.desc())
            .limit(20)
        )
    ).all()
    return {
        "project": {"name": project.name, "description": project.description},
        "datasets": [
            {"name": d.name, "modality": d.modality.value if d.modality else None}
            for d in datasets
        ],
        "models": [{"name": m.name, "task": m.task.value} for m in models],
        "runs": [
            {
                "name": r.name,
                "status": r.status.value,
                "config": r.config,
                "best_metric": r.best_metric,
            }
            for r in runs
        ],
        "succeeded_runs": sum(1 for r in runs if r.status == RunStatus.succeeded),
    }


SYSTEM_PROMPTS = {
    DocKind.readme: "You are a technical writer. Write a project README in markdown for "
    "this PyTorch project, grounded strictly in the provided state. Cover what the "
    "project does, its datasets, models, and how to reproduce the best run. Never "
    "invent results.",
    DocKind.model_card: "You are writing a model card in markdown for the project's "
    "primary model, grounded in the provided runs and metrics. Cover intended use, "
    "training data, metrics, and limitations. Do not invent numbers.",
    DocKind.experiment_report: "You are writing an experiment report in markdown "
    "summarizing the training runs, what was tried, and what worked best — grounded "
    "strictly in the provided run configs and metrics.",
    DocKind.deploy_guide: "You are writing a deployment guide in markdown for serving "
    "this project's model via the platform's inference endpoint. Be practical.",
}


def _fallback(kind: DocKind, context: dict[str, Any]) -> GeneratedDoc:
    """Deterministic template when no AI key is configured."""
    name = context["project"]["name"]
    dataset_lines = [f"- {d['name']} ({d['modality']})" for d in context["datasets"]] or [
        "- none"
    ]
    model_lines = [f"- {m['name']} ({m['task']})" for m in context["models"]] or ["- none"]
    lines = [f"# {name} — {kind.value.replace('_', ' ').title()}", ""]
    if context["project"].get("description"):
        lines += [context["project"]["description"], ""]
    lines += [
        "## Datasets",
        *dataset_lines,
        "",
        "## Models",
        *model_lines,
        "",
        f"## Runs\n\n{len(context['runs'])} run(s), "
        f"{context['succeeded_runs']} succeeded.",
        "",
        "_Configure an AI key for a richer, written document._",
    ]
    return GeneratedDoc(title=f"{name} {kind.value}", content_md="\n".join(lines))


async def generate_document(
    session: AsyncSession,
    project_id: uuid.UUID,
    kind: DocKind,
    actor_id: uuid.UUID,
    target_id: uuid.UUID | None = None,
) -> Document:
    context = await _gather(session, project_id)

    if llm_client.is_configured():
        generated, usage = await llm_client.generate_structured(
            GeneratedDoc,
            system=SYSTEM_PROMPTS[kind],
            user_content=(
                "Generate the document from this project state.\n\n<project_state>\n"
                + json.dumps(context, indent=1, default=str)
                + "\n</project_state>"
            ),
            max_tokens=6000,
        )
        await llm_client.record_usage(session, usage, "docgen", project_id=project_id)
    else:
        generated = _fallback(kind, context)

    # Version: supersede the previous doc of this kind+target.
    prior = await session.scalar(
        select(func.max(Document.version)).where(
            Document.project_id == project_id,
            Document.kind == kind,
            Document.target_id == target_id,
        )
    )
    document = Document(
        project_id=project_id,
        kind=kind,
        target_id=target_id,
        title=generated.title[:200],
        content_md=generated.content_md,
        version=(prior or 0) + 1,
    )
    session.add(document)
    await session.commit()
    await session.refresh(document)
    await emit(
        session,
        event="document.generated",
        project_id=project_id,
        payload={"document_id": str(document.id), "kind": kind.value},
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    return document


async def latest_documents(session: AsyncSession, project_id: uuid.UUID) -> list[Document]:
    """The newest version of each (kind, target)."""
    rows = (
        await session.scalars(
            select(Document)
            .where(Document.project_id == project_id)
            .order_by(Document.created_at.desc())
        )
    ).all()
    seen: set[tuple[str, uuid.UUID | None]] = set()
    latest: list[Document] = []
    for doc in rows:
        key = (doc.kind.value, doc.target_id)
        if key not in seen:
            seen.add(key)
            latest.append(doc)
    return latest


async def get_document(session: AsyncSession, document_id: uuid.UUID) -> Document:
    document = await session.get(Document, document_id)
    if document is None:
        raise ApiError("resource.not_found", "Document not found.", 404)
    return document
