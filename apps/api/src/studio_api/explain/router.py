"""Explainability endpoints (FR-11)."""

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.jobs import service as jobs_service
from studio_api.models import (
    DatasetVersion,
    Explanation,
    ExplanationStatus,
    ProjectMember,
    RegistryModel,
    RegistryVersion,
    Role,
)
from studio_api.models.project import ROLE_ORDER
from studio_api.training.trainers import refuse_per_region, refuse_seq2seq

router = APIRouter(tags=["explainability"])

Session = Annotated[AsyncSession, Depends(get_session)]


class ExplainRequest(BaseModel):
    method: str = Field(
        default="permutation_importance",
        pattern=(
            "^(permutation_importance|shap|grad_cam|grad_cam_pp|saliency|activation_maps"
            "|embedding_projection|attention)$"
        ),
    )


class PredictSampleRequest(BaseModel):
    inputs: list[float] | None = Field(default=None, max_length=10_000)
    # ~8M base64 chars (~6 MB decoded) is generous for a single inspection
    # sample; unbounded would let a client force a huge buffer/decode before
    # any real validation, unlike this codebase's other free-text bodies
    # (e.g. SendMessageRequest.content, agent/router.py).
    image_base64: str | None = Field(default=None, max_length=8_000_000)
    text: str | None = Field(default=None, max_length=20_000)
    # R4.8: one PCM WAV clip, same budget as an image (~6 MB is ~3 min of
    # 16 kHz mono — far more than a classifier's window reads).
    audio_base64: str | None = Field(default=None, max_length=8_000_000)
    # FR-11.5: opt-in — Grad-CAM/saliency/attention each add a real extra
    # pass, and not every model has the layer each one needs (a Conv2d for
    # grad_cam, a TransformerEncoderLayer for attention), so this stays
    # None (no explanation computed) unless the caller asks for one.
    explain_method: str | None = Field(
        default=None, pattern="^(grad_cam|grad_cam_pp|saliency|attention)$"
    )


class AttentionHead(BaseModel):
    head_index: int
    attention: list[float]


class AttentionLayerResult(BaseModel):
    layer_index: int
    heads: list[AttentionHead]
    attention_mean: list[float]


class PredictedRegion(BaseModel):
    """One class of a segmentation mask."""

    label: str
    color: str | None  # as painted in overlay_png; None for the background
    share: float  # of the image's pixels
    confidence: float


class PredictedBox(BaseModel):
    label: str
    color: str
    confidence: float
    box: list[float]  # left, top, right, bottom, as shares of the image


class PredictSampleResponse(BaseModel):
    # Segmentation: the class covering most of the image. Detection: that of the
    # surest box, None without one.
    predicted_class: Any
    confidence: float
    probabilities: list[float]
    classes: list[str] | None = None
    # FR-11.5: only set for an image model when explain_method was given;
    # original_png also for segmentation and detection, as the model saw it.
    original_png: str | None = None
    heatmap_png: str | None = None
    # Seq2seq: the text the model wrote (also in predicted_class).
    output_text: str | None = None
    # FR-11.3/11.5: only set for a text model when explain_method="attention",
    # and `tokens` for a seq2seq model's answer.
    tokens: list[str] | None = None
    attention: list[float] | None = None
    layers: list[AttentionLayerResult] | None = None
    # Segmentation: the mask painted over the image, and its classes.
    overlay_png: str | None = None
    regions: list[PredictedRegion] | None = None
    # Detection: surest first; an empty list when nothing was found.
    boxes: list[PredictedBox] | None = None


class ExplanationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    registry_version_id: uuid.UUID
    method: str
    status: ExplanationStatus
    result: dict[str, Any] | None
    error: str | None
    created_at: datetime


async def _version_project(
    session: AsyncSession, version_id: uuid.UUID, user_id: uuid.UUID, min_role: Role
) -> tuple[RegistryVersion, uuid.UUID]:
    version = await session.get(RegistryVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Registry version not found.", 404)
    model = await session.get(RegistryModel, version.registry_model_id)
    if model is None:
        raise ApiError("resource.not_found", "Registry version not found.", 404)
    member = await session.get(ProjectMember, (model.project_id, user_id))
    if member is None:
        raise ApiError("resource.not_found", "Registry version not found.", 404)
    if ROLE_ORDER[Role(member.role)] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    return version, model.project_id


@router.post(
    "/registry-versions/{version_id}/explain", status_code=status.HTTP_201_CREATED
)
async def create_explanation(
    version_id: uuid.UUID,
    user: CurrentUser,
    session: Session,
    body: ExplainRequest | None = None,
) -> ExplanationResponse:
    version, project_id = await _version_project(session, version_id, user.id, Role.editor)
    method = (body or ExplainRequest()).method
    if version.dataset_version_id is not None:
        trained_on = await session.get(DatasetVersion, version.dataset_version_id)
        refuse_per_region(trained_on.schema_info if trained_on else None, "Explanation")
    await refuse_seq2seq(session, version.model_version_id, "Explanation")
    explanation = Explanation(registry_version_id=version.id, method=method)
    session.add(explanation)
    await session.commit()
    await session.refresh(explanation)
    job = await jobs_service.enqueue_job(
        session,
        "analysis.explain",
        {"explanation_id": str(explanation.id)},
        project_id=project_id,
        created_by=user.id,
    )
    explanation.job_id = job.id
    session.add(explanation)
    await session.commit()
    await session.refresh(explanation)
    return ExplanationResponse.model_validate(explanation)


@router.get("/registry-versions/{version_id}/explanations")
async def list_explanations(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[ExplanationResponse]:
    await _version_project(session, version_id, user.id, Role.viewer)
    rows = await session.scalars(
        select(Explanation)
        .where(Explanation.registry_version_id == version_id)
        .order_by(Explanation.created_at.desc())
    )
    return [ExplanationResponse.model_validate(e) for e in rows.all()]


@router.post("/registry-versions/{version_id}/predict-sample")
async def predict_sample_endpoint(
    version_id: uuid.UUID,
    body: PredictSampleRequest,
    user: CurrentUser,
    session: Session,
) -> PredictSampleResponse:
    """Prediction inspector (FR-11.5): run the checkpoint on one sample and
    return its confidence distribution — synchronous, no job/Explanation
    row, since a single forward pass is fast enough to answer inline."""
    from studio_api.explain.predict import predict_sample

    version, _project_id = await _version_project(session, version_id, user.id, Role.viewer)
    result = await predict_sample(session, version, body.model_dump())
    return PredictSampleResponse(**result)
