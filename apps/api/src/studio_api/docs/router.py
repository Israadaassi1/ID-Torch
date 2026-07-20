"""Docs generator + learning-mode endpoints (FR-15, FR-17)."""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Path, status
from pydantic import BaseModel, ConfigDict

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.docs import service
from studio_api.learning import explainers
from studio_api.models import DocKind, Role
from studio_api.projects.deps import ProjectCtx, require_project_role

router = APIRouter(tags=["docs"])

ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]
ProjectEditor = Annotated[ProjectCtx, Depends(require_project_role(Role.editor))]


class GenerateDocRequest(BaseModel):
    kind: DocKind
    target_id: uuid.UUID | None = None


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    kind: DocKind
    target_id: uuid.UUID | None
    title: str
    content_md: str
    version: int
    created_at: datetime


class DocumentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    kind: DocKind
    title: str
    version: int
    created_at: datetime


@router.post("/projects/{project_id}/documents/generate", status_code=status.HTTP_201_CREATED)
async def generate_document(body: GenerateDocRequest, ctx: ProjectEditor) -> DocumentResponse:
    document = await service.generate_document(
        ctx.session, ctx.project.id, body.kind, ctx.user_id, body.target_id
    )
    return DocumentResponse.model_validate(document)


@router.get("/projects/{project_id}/documents")
async def list_documents(ctx: ProjectViewer) -> list[DocumentSummary]:
    docs = await service.latest_documents(ctx.session, ctx.project.id)
    return [DocumentSummary.model_validate(d) for d in docs]


@router.get("/documents/{document_id}")
async def get_document(
    document_id: uuid.UUID,
    user: CurrentUser,
    session: Annotated[object, Depends(get_session)],
) -> DocumentResponse:
    from sqlalchemy.ext.asyncio import AsyncSession

    from studio_api.errors import ApiError
    from studio_api.models import ProjectMember

    assert isinstance(session, AsyncSession)
    document = await service.get_document(session, document_id)
    member = await session.get(ProjectMember, (document.project_id, user.id))
    if member is None:
        raise ApiError("resource.not_found", "Document not found.", 404)
    return DocumentResponse.model_validate(document)


# --- Learning mode (FR-17): layer explainers ---------------------------------


class LayerExplainerResponse(BaseModel):
    layer_type: str
    purpose: str
    operation: str
    operation_latex: str | None
    computational_cost: str
    alternatives: list[str]
    best_practices: list[str]
    docs_url: str
    source: str  # "curated" | "ai"


@router.get("/layer-explainers/{layer_type}")
async def get_layer_explainer(
    layer_type: Annotated[str, Path(pattern=r"^[A-Za-z0-9_]{1,40}$")],
    user: CurrentUser,
) -> LayerExplainerResponse:
    data = await explainers.get_explainer(layer_type)
    return LayerExplainerResponse(**data)
