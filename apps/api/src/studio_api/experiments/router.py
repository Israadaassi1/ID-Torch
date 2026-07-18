"""Experiment intelligence endpoints (FR-8.2/8.3/8.4)."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from studio_api.experiments import compare as compare_service
from studio_api.experiments import search as search_service
from studio_api.experiments.compare import ComparisonResult
from studio_api.experiments.search import Condition
from studio_api.models import Role
from studio_api.projects.deps import ProjectCtx, require_project_role
from studio_api.runs.router import RunResponse

router = APIRouter(tags=["experiments"])

ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]


class CompareRequest(BaseModel):
    run_ids: list[uuid.UUID] = Field(min_length=2, max_length=8)


class NlSearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class NlSearchResponse(BaseModel):
    conditions: list[Condition]
    runs: list[RunResponse]


@router.post("/projects/{project_id}/runs/compare")
async def compare_runs(body: CompareRequest, ctx: ProjectViewer) -> ComparisonResult:
    return await compare_service.compare_runs(ctx.session, ctx.project.id, body.run_ids)


@router.post("/projects/{project_id}/nl-search")
async def nl_search(body: NlSearchRequest, ctx: ProjectViewer) -> NlSearchResponse:
    query, runs = await search_service.nl_search(ctx.session, ctx.project.id, body.question)
    return NlSearchResponse(
        conditions=query.conditions,
        runs=[RunResponse.model_validate(r) for r in runs],
    )
