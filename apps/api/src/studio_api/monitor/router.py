"""Monitoring endpoints (FR-14)."""

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.jobs import service as jobs_service
from studio_api.models import (
    Alert,
    AlertSeverity,
    Deployment,
    DriftReport,
    DriftSeverity,
    ProjectMember,
    Role,
)
from studio_api.models.project import ROLE_ORDER
from studio_api.monitor import service as monitor_service
from studio_api.projects.deps import ProjectCtx, require_project_role

router = APIRouter(tags=["monitoring"])

Session = Annotated[AsyncSession, Depends(get_session)]
ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]


async def _resolve_deployment(
    session: AsyncSession, deployment_id: uuid.UUID, user_id: uuid.UUID, min_role: Role
) -> Deployment:
    deployment = await session.get(Deployment, deployment_id)
    if deployment is None:
        raise ApiError("resource.not_found", "Deployment not found.", 404)
    member = await session.get(ProjectMember, (deployment.project_id, user_id))
    if member is None:
        raise ApiError("resource.not_found", "Deployment not found.", 404)
    if ROLE_ORDER[Role(member.role)] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    return deployment


class DriftReportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    deployment_id: uuid.UUID
    window: dict[str, Any]
    input_drift: dict[str, Any]
    severity: DriftSeverity
    narrative_md: str | None
    created_at: datetime


class AlertResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    deployment_id: uuid.UUID | None
    severity: AlertSeverity
    title: str
    body_md: str
    ai_recommendation_md: str | None
    acknowledged_at: datetime | None
    created_at: datetime


@router.get("/deployments/{deployment_id}/metrics")
async def endpoint_metrics(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> dict[str, Any]:
    await _resolve_deployment(session, deployment_id, user.id, Role.viewer)
    return await monitor_service.live_metrics(session, deployment_id)


@router.get("/deployments/{deployment_id}/feature-statistics")
async def feature_statistics(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[dict[str, Any]]:
    """R6.4, FR-14.2: per-feature mean/min/max/std over recent traffic —
    a separate, on-demand call rather than bundled into /metrics, since
    it's a heavier query over raw inputs that most metric polls don't need."""
    await _resolve_deployment(session, deployment_id, user.id, Role.viewer)
    return await monitor_service.feature_statistics(session, deployment_id)


@router.post("/deployments/{deployment_id}/drift-check", status_code=status.HTTP_202_ACCEPTED)
async def trigger_drift(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> dict[str, str]:
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.editor)
    job = await jobs_service.enqueue_job(
        session,
        "analysis.drift_check",
        {"deployment_id": str(deployment_id)},
        project_id=deployment.project_id,
        created_by=user.id,
    )
    return {"job_id": str(job.id)}


@router.post(
    "/deployments/{deployment_id}/serving-alert-check", status_code=status.HTTP_202_ACCEPTED
)
async def trigger_serving_alert_check(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> dict[str, str]:
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.editor)
    job = await jobs_service.enqueue_job(
        session,
        "analysis.serving_alert_check",
        {"deployment_id": str(deployment_id)},
        project_id=deployment.project_id,
        created_by=user.id,
    )
    return {"job_id": str(job.id)}


@router.get("/deployments/{deployment_id}/drift-reports")
async def list_drift_reports(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[DriftReportResponse]:
    await _resolve_deployment(session, deployment_id, user.id, Role.viewer)
    rows = await session.scalars(
        select(DriftReport)
        .where(DriftReport.deployment_id == deployment_id)
        .order_by(DriftReport.created_at.desc())
        .limit(20)
    )
    return [DriftReportResponse.model_validate(r) for r in rows.all()]


@router.get("/projects/{project_id}/alerts")
async def list_alerts(ctx: ProjectViewer) -> list[AlertResponse]:
    rows = await ctx.session.scalars(
        select(Alert)
        .where(Alert.project_id == ctx.project.id, Alert.acknowledged_at.is_(None))
        .order_by(Alert.created_at.desc())
        .limit(50)
    )
    return [AlertResponse.model_validate(a) for a in rows.all()]


@router.post("/alerts/{alert_id}/ack")
async def acknowledge_alert(
    alert_id: uuid.UUID, user: CurrentUser, session: Session
) -> AlertResponse:
    from datetime import UTC

    alert = await session.get(Alert, alert_id)
    if alert is None:
        raise ApiError("resource.not_found", "Alert not found.", 404)
    member = await session.get(ProjectMember, (alert.project_id, user.id))
    if member is None:
        raise ApiError("resource.not_found", "Alert not found.", 404)
    if ROLE_ORDER[Role(member.role)] < ROLE_ORDER[Role.editor]:
        raise ApiError("rbac.forbidden", "Acknowledging alerts requires editor.", 403)
    alert.acknowledged_by = user.id
    alert.acknowledged_at = datetime.now(UTC)
    session.add(alert)
    await session.commit()
    await session.refresh(alert)
    return AlertResponse.model_validate(alert)
