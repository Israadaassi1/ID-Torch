"""AI documentation generator (FR-15).

Gathers the real project state, asks Claude for a structured document, and
renders markdown. Regenerable + versioned. Without a key it falls back to
a deterministic template so the platform stays useful (degrade mode)."""

import json
import uuid
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import quotas
from studio_api.agent import llm_client
from studio_api.docs.api_reference import render_openapi_markdown
from studio_api.docs.architecture_diagram import render_architecture_markdown
from studio_api.docs.sections import apply_pinned_sections, section_headings
from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.models import (
    ActorType,
    Dataset,
    Deployment,
    DocKind,
    Document,
    MlModel,
    ModelVersion,
    Project,
    RegistryModel,
    RegistryVersion,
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
            select(Dataset).where(Dataset.project_id == project_id, Dataset.deleted_at.is_(None))
        )
    ).all()
    models = (
        await session.scalars(
            select(MlModel).where(MlModel.project_id == project_id, MlModel.deleted_at.is_(None))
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
            {"name": d.name, "modality": d.modality.value if d.modality else None} for d in datasets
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


async def _gather_architecture(
    session: AsyncSession, project_id: uuid.UUID
) -> list[tuple[str, dict[str, Any]]]:
    """R6.5: each model's CURRENT (latest version's) IR, skipping models
    whose latest version has none — a custom/code-only model, not an
    IR-editable one, has nothing here to diagram."""
    models = (
        await session.scalars(
            select(MlModel).where(MlModel.project_id == project_id, MlModel.deleted_at.is_(None))
        )
    ).all()
    out: list[tuple[str, dict[str, Any]]] = []
    for model in models:
        latest = await session.scalar(
            select(ModelVersion)
            .where(ModelVersion.ml_model_id == model.id)
            .order_by(ModelVersion.version.desc())
            .limit(1)
        )
        if latest is not None and latest.ir is not None:
            out.append((model.name, latest.ir))
    return out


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
    dataset_lines = [f"- {d['name']} ({d['modality']})" for d in context["datasets"]] or ["- none"]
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
        f"## Runs\n\n{len(context['runs'])} run(s), {context['succeeded_runs']} succeeded.",
        "",
        "_Configure an AI key for a richer, written document._",
    ]
    return GeneratedDoc(title=f"{name} {kind.value}", content_md="\n".join(lines))


async def is_project_target(
    session: AsyncSession, project_id: uuid.UUID, target_id: uuid.UUID
) -> bool:
    """A document is "about" a model, run or deployment of this project."""
    row: MlModel | Run | RegistryModel | Deployment | None = (
        await session.get(MlModel, target_id)
        or await session.get(Run, target_id)
        or await session.get(RegistryModel, target_id)
        or await session.get(Deployment, target_id)
    )
    if row is not None:
        return row.project_id == project_id
    if version := await session.get(ModelVersion, target_id):
        model = await session.get(MlModel, version.ml_model_id)
        return model is not None and model.project_id == project_id
    if registry_version := await session.get(RegistryVersion, target_id):
        entry = await session.get(RegistryModel, registry_version.registry_model_id)
        return entry is not None and entry.project_id == project_id
    return False


async def generate_document(
    session: AsyncSession,
    project_id: uuid.UUID,
    kind: DocKind,
    actor_id: uuid.UUID,
    target_id: uuid.UUID | None = None,
) -> Document:
    if target_id is not None and not await is_project_target(session, project_id, target_id):
        raise ApiError("resource.not_found", "Document target not found.", 404)
    context = await _gather(session, project_id)

    if kind == DocKind.api_reference:
        # Never the LLM (see api_reference.py's docstring): rendered straight
        # from the app's own OpenAPI schema, lazily imported to dodge the
        # main <-> docs.router <-> docs.service import cycle (main.py wires
        # up docs_router, so docs.service can't import main at module load).
        from studio_api.main import app

        generated = GeneratedDoc(
            title=f"{context['project']['name']} API Reference",
            content_md=render_openapi_markdown(app.openapi()),
        )
    elif kind == DocKind.architecture_diagram:
        # Never the LLM (see architecture_diagram.py's docstring): a model's
        # IR already fully determines its structure.
        models_with_ir = await _gather_architecture(session, project_id)
        generated = GeneratedDoc(
            title=f"{context['project']['name']} Architecture",
            content_md=render_architecture_markdown(context["project"]["name"], models_with_ir),
        )
    elif llm_client.is_configured() and await quotas.ai_quota_ok(session, project_id):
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

    # Version: supersede the previous doc of this kind+target, and (R6.6)
    # inherit its pinned sections, splicing their old text back in — the
    # model has no notion of "leave this section alone".
    prior_doc = await session.scalar(
        select(Document)
        .where(
            Document.project_id == project_id,
            Document.kind == kind,
            Document.target_id == target_id,
        )
        .order_by(Document.version.desc())
        .limit(1)
    )
    pinned_sections = list(prior_doc.pinned_sections) if prior_doc else []
    content_md = generated.content_md
    if prior_doc is not None and pinned_sections:
        content_md = apply_pinned_sections(content_md, prior_doc.content_md, pinned_sections)

    document = Document(
        project_id=project_id,
        kind=kind,
        target_id=target_id,
        title=generated.title[:200],
        content_md=content_md,
        version=(prior_doc.version if prior_doc else 0) + 1,
        pinned_sections=pinned_sections,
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


async def document_history(
    session: AsyncSession, project_id: uuid.UUID, kind: DocKind, target_id: uuid.UUID | None
) -> list[Document]:
    """Every version ever generated for this (kind, target), newest first
    (R6.6). Regeneration already never deletes the row it supersedes — only
    `latest_documents` (which every version shares an `emit()` under) ever
    filtered them out; this is the first endpoint to surface the rest."""
    rows = (
        await session.scalars(
            select(Document)
            .where(
                Document.project_id == project_id,
                Document.kind == kind,
                Document.target_id == target_id,
            )
            .order_by(Document.version.desc())
        )
    ).all()
    return list(rows)


async def pin_section(
    session: AsyncSession, document_id: uuid.UUID, heading: str, pinned: bool
) -> Document:
    """R6.6: toggle whether `heading`'s H2 section survives this document's
    next regeneration verbatim. Only meaningful on the latest version of a
    (kind, target) — generate_document reads pinned_sections off whichever
    row is currently newest when it runs — but it's set on the row the
    caller is actually looking at, same as everything else in this file."""
    document = await get_document(session, document_id)
    headings = section_headings(document.content_md)
    if heading not in headings:
        raise ApiError(
            "validation.failed", f"No section titled {heading!r} in this document.", 422
        )
    current = set(document.pinned_sections)
    if pinned:
        current.add(heading)
    else:
        current.discard(heading)
    # Keep pinned_sections in document order rather than set/insertion order,
    # so it reads sensibly if ever surfaced as a list rather than a lookup.
    document.pinned_sections = [h for h in headings if h in current]
    session.add(document)
    await session.commit()
    await session.refresh(document)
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
