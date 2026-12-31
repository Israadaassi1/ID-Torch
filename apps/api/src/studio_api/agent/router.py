"""Agent endpoints (docs/05-api-spec.md §2.8)."""

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.agent import orchestrator
from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.models import (
    Conversation,
    Message,
    MessageRole,
    Plan,
    PlanStatus,
    PlanStep,
    ProjectMember,
    Role,
    StepStatus,
)
from studio_api.models.project import ROLE_ORDER
from studio_api.projects.deps import ProjectCtx, require_project_role

router = APIRouter(tags=["agent"])

Session = Annotated[AsyncSession, Depends(get_session)]
ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]
ProjectEditor = Annotated[ProjectCtx, Depends(require_project_role(Role.editor))]


class ConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    role: MessageRole
    content: list[dict[str, Any]]
    created_at: datetime


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=20_000)


class StepResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ordinal: int
    title: str
    tool_name: str
    tool_args: dict[str, Any]
    mutating: bool
    status: StepStatus
    result_summary: str | None
    result_refs: dict[str, Any] | None
    error: str | None


class PlanResponse(BaseModel):
    id: uuid.UUID
    conversation_id: uuid.UUID
    title: str
    status: PlanStatus
    auto_approved: bool
    steps: list[StepResponse]


class TurnResponse(BaseModel):
    status: str
    plan: PlanResponse | None = None


class ApproveRequest(BaseModel):
    step_ids: list[uuid.UUID] | None = None


class EditStepRequest(BaseModel):
    tool_args: dict[str, Any]


async def _resolve_conversation(
    session: AsyncSession, conversation_id: uuid.UUID, user_id: uuid.UUID, min_role: Role
) -> Conversation:
    conversation = await session.get(Conversation, conversation_id)
    if conversation is None:
        raise ApiError("resource.not_found", "Conversation not found.", 404)
    member = await session.get(ProjectMember, (conversation.project_id, user_id))
    if member is None:
        raise ApiError("resource.not_found", "Conversation not found.", 404)
    if ROLE_ORDER[Role(member.role)] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    return conversation


async def _resolve_plan(
    session: AsyncSession, plan_id: uuid.UUID, user_id: uuid.UUID, min_role: Role
) -> Plan:
    plan = await session.get(Plan, plan_id)
    if plan is None:
        raise ApiError("resource.not_found", "Plan not found.", 404)
    member = await session.get(ProjectMember, (plan.project_id, user_id))
    if member is None:
        raise ApiError("resource.not_found", "Plan not found.", 404)
    if ROLE_ORDER[Role(member.role)] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    return plan


async def _plan_response(session: AsyncSession, plan: Plan) -> PlanResponse:
    steps = await orchestrator.plan_steps(session, plan.id)
    return PlanResponse(
        id=plan.id,
        conversation_id=plan.conversation_id,
        title=plan.title,
        status=PlanStatus(plan.status),
        auto_approved=plan.auto_approved,
        steps=[StepResponse.model_validate(s) for s in steps],
    )


async def _turn_response(
    session: AsyncSession, outcome: orchestrator.TurnOutcome
) -> TurnResponse:
    plan = None
    if outcome.plan_id is not None:
        row = await session.get(Plan, outcome.plan_id)
        if row is not None:
            plan = await _plan_response(session, row)
    return TurnResponse(status=outcome.status, plan=plan)


# --- Conversations ------------------------------------------------------------


@router.post("/projects/{project_id}/conversations", status_code=status.HTTP_201_CREATED)
async def create_conversation(ctx: ProjectEditor) -> ConversationResponse:
    conversation = Conversation(project_id=ctx.project.id)
    ctx.session.add(conversation)
    await ctx.session.commit()
    await ctx.session.refresh(conversation)
    return ConversationResponse.model_validate(conversation)


@router.get("/projects/{project_id}/conversations")
async def list_conversations(ctx: ProjectViewer) -> list[ConversationResponse]:
    rows = await ctx.session.scalars(
        select(Conversation)
        .where(Conversation.project_id == ctx.project.id, Conversation.archived_at.is_(None))
        .order_by(Conversation.updated_at.desc())
    )
    return [ConversationResponse.model_validate(c) for c in rows.all()]


@router.get("/conversations/{conversation_id}/messages")
async def list_messages(
    conversation_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[MessageResponse]:
    await _resolve_conversation(session, conversation_id, user.id, Role.viewer)
    await orchestrator.recover_stale_plans(session.bind, conversation_id)
    rows = await session.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at, Message.id)
    )
    return [MessageResponse.model_validate(m) for m in rows.all()]


@router.post("/conversations/{conversation_id}/messages")
async def send_message(
    conversation_id: uuid.UUID,
    body: SendMessageRequest,
    user: CurrentUser,
    session: Session,
) -> TurnResponse:
    conversation = await _resolve_conversation(session, conversation_id, user.id, Role.editor)
    await orchestrator.recover_stale_plans(session.bind, conversation_id)
    outcome = await orchestrator.run_user_turn(session, conversation, user.id, body.content)
    return await _turn_response(session, outcome)


# --- Plans --------------------------------------------------------------------


@router.get("/conversations/{conversation_id}/plans")
async def list_conversation_plans(
    conversation_id: uuid.UUID,
    user: CurrentUser,
    session: Session,
    plan_status: Annotated[PlanStatus | None, Query(alias="status")] = None,
) -> list[PlanResponse]:
    """A conversation's plans, newest first, optionally by status.

    `?status=awaiting_approval` is how a client finds the plan waiting on
    it after a reload, in another tab, or one a teammate's turn produced —
    the web app used to remember the id in sessionStorage, which lost it
    with the tab and never showed it to anyone else.
    """
    await _resolve_conversation(session, conversation_id, user.id, Role.viewer)
    await orchestrator.recover_stale_plans(session.bind, conversation_id)
    query = select(Plan).where(Plan.conversation_id == conversation_id)
    if plan_status is not None:
        query = query.where(Plan.status == plan_status)
    rows = await session.scalars(query.order_by(Plan.created_at.desc(), Plan.id.desc()))
    return [await _plan_response(session, plan) for plan in rows.all()]


@router.get("/plans/{plan_id}")
async def get_plan(plan_id: uuid.UUID, user: CurrentUser, session: Session) -> PlanResponse:
    plan = await _resolve_plan(session, plan_id, user.id, Role.viewer)
    if await orchestrator.recover_stale_plans(session.bind, plan.conversation_id):
        await session.refresh(plan)
    return await _plan_response(session, plan)


@router.post("/plans/{plan_id}/approve")
async def approve_plan(
    plan_id: uuid.UUID, body: ApproveRequest, user: CurrentUser, session: Session
) -> TurnResponse:
    plan = await _resolve_plan(session, plan_id, user.id, Role.editor)
    outcome = await orchestrator.approve_plan(session, plan, user.id, body.step_ids)
    return await _turn_response(session, outcome)


@router.post("/plans/{plan_id}/reject")
async def reject_plan(
    plan_id: uuid.UUID, user: CurrentUser, session: Session
) -> TurnResponse:
    plan = await _resolve_plan(session, plan_id, user.id, Role.editor)
    outcome = await orchestrator.reject_plan(session, plan, user.id)
    return await _turn_response(session, outcome)


@router.patch("/plans/{plan_id}/steps/{step_id}")
async def edit_step(
    plan_id: uuid.UUID,
    step_id: uuid.UUID,
    body: EditStepRequest,
    user: CurrentUser,
    session: Session,
) -> StepResponse:
    plan = await _resolve_plan(session, plan_id, user.id, Role.editor)
    # The status as it is now, with the row locked until the commit: an approval
    # claiming the plan either has already won or waits for this edit.
    current = await session.scalar(
        select(Plan.status).where(Plan.id == plan.id).with_for_update(key_share=True)
    )
    if current != PlanStatus.awaiting_approval:
        raise ApiError("plan.not_approved", "Steps can only be edited before approval.", 409)
    step = await session.get(PlanStep, step_id)
    if step is None or step.plan_id != plan.id:
        raise ApiError("resource.not_found", "Step not found.", 404)
    step.tool_args = body.tool_args
    session.add(step)
    await session.commit()
    await session.refresh(step)
    return StepResponse.model_validate(step)
