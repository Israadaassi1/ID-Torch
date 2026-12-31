import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Path, status
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.datasets import service
from studio_api.datasets.deps import DatasetCtx, require_dataset_role, resolve_dataset
from studio_api.datasets.schemas import (
    AnalysisResponse,
    CompletedPart,
    CompleteUploadRequest,
    CreateDatasetRequest,
    CreateSplitsRequest,
    DatasetResponse,
    PartUrl,
    ResumeUploadResponse,
    StartUploadRequest,
    StartUploadResponse,
    VersionResponse,
)
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.models import DatasetAnalysis, DatasetVersion, Role, UploadSession
from studio_api.projects.deps import ProjectCtx, require_project_role
from studio_api.storage import service as storage

router = APIRouter(tags=["datasets"])

Session = Annotated[AsyncSession, Depends(get_session)]
ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]
ProjectEditor = Annotated[ProjectCtx, Depends(require_project_role(Role.editor))]
DatasetViewer = Annotated[DatasetCtx, Depends(require_dataset_role(Role.viewer))]
DatasetEditor = Annotated[DatasetCtx, Depends(require_dataset_role(Role.editor))]


@router.post("/projects/{project_id}/datasets", status_code=status.HTTP_201_CREATED)
async def create_dataset(body: CreateDatasetRequest, ctx: ProjectEditor) -> DatasetResponse:
    dataset = await service.create_dataset(
        ctx.session, ctx.project.id, ctx.user_id, body.name, body.source, body.source_ref
    )
    return DatasetResponse.model_validate(dataset)


@router.get("/projects/{project_id}/datasets")
async def list_datasets(ctx: ProjectViewer) -> list[DatasetResponse]:
    datasets = await service.list_datasets(ctx.session, ctx.project.id)
    return [DatasetResponse.model_validate(d) for d in datasets]


@router.get("/datasets/{dataset_id}")
async def get_dataset(ctx: DatasetViewer) -> DatasetResponse:
    return DatasetResponse.model_validate(ctx.dataset)


@router.get("/datasets/{dataset_id}/versions")
async def list_versions(ctx: DatasetViewer) -> list[VersionResponse]:
    versions = await service.list_versions(ctx.session, ctx.dataset.id)
    return [VersionResponse.model_validate(v) for v in versions]


@router.post("/datasets/{dataset_id}/upload-sessions", status_code=status.HTTP_201_CREATED)
async def start_upload(body: StartUploadRequest, ctx: DatasetEditor) -> StartUploadResponse:
    upload, part_urls = await service.start_upload_session(
        ctx.session, ctx.dataset, ctx.user_id, body.filename, body.total_bytes, body.content_type
    )
    return StartUploadResponse(
        session_id=upload.id, part_size=upload.part_size, part_urls=part_urls
    )


@router.get("/upload-sessions/{session_id}/resume")
async def resume_upload(
    session_id: uuid.UUID,
    user: CurrentUser,
    session: Session,
) -> ResumeUploadResponse:
    """A client that lost its progress (reload, crash, a pause long enough
    for the original part URLs to expire) calls this instead of starting a
    brand-new session, to pick up only the parts it hasn't sent yet."""
    upload = await session.get(UploadSession, session_id)
    if upload is None:
        raise ApiError("resource.not_found", "Upload session not found.", 404)
    await resolve_dataset(
        session, upload.dataset_id, user.id, Role.editor, "Upload session not found."
    )
    uploaded, remaining = await service.resume_upload_session(upload)
    return ResumeUploadResponse(
        session_id=upload.id,
        part_size=upload.part_size,
        total_bytes=upload.total_bytes,
        uploaded_parts=[CompletedPart(part_number=n, etag=e) for n, e in uploaded],
        part_urls=[PartUrl(part_number=n, url=u) for n, u in remaining],
    )


@router.post("/upload-sessions/{session_id}/complete")
async def complete_upload(
    session_id: uuid.UUID,
    body: CompleteUploadRequest,
    user: CurrentUser,
    session: Session,
) -> VersionResponse:
    upload = await session.get(UploadSession, session_id)
    if upload is None:
        raise ApiError("resource.not_found", "Upload session not found.", 404)
    dataset, _role = await resolve_dataset(
        session, upload.dataset_id, user.id, Role.editor, "Upload session not found."
    )
    version = await service.complete_upload(
        session,
        upload,
        [(p.part_number, p.etag) for p in body.parts],
        project_id=dataset.project_id,
        actor_id=user.id,
    )
    return VersionResponse.model_validate(version)


@router.get("/dataset-versions/{version_id}")
async def get_version(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> VersionResponse:
    version = await session.get(DatasetVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Dataset version not found.", 404)
    await resolve_dataset(
        session, version.dataset_id, user.id, Role.viewer, "Dataset version not found."
    )
    return VersionResponse.model_validate(version)


@router.get("/dataset-versions/{version_id}/viz/{chart_key:path}")
async def get_chart(
    version_id: uuid.UUID,
    # Histogram keys carry the column's own name ("km/h" included); only keys in
    # this version's manifest are served.
    chart_key: Annotated[str, Path(max_length=300)],
    user: CurrentUser,
    session: Session,
) -> RedirectResponse:
    """Presigned redirect to the precomputed chart payload (FR-4.2)."""
    version = await session.get(DatasetVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Dataset version not found.", 404)
    await resolve_dataset(
        session, version.dataset_id, user.id, Role.viewer, "Dataset version not found."
    )
    url = storage.presign_get("viz", await service.chart_object_key(session, version, chart_key))
    return RedirectResponse(url, status_code=307)


@router.post("/dataset-versions/{version_id}/splits", status_code=status.HTTP_201_CREATED)
async def create_splits(
    version_id: uuid.UUID,
    body: CreateSplitsRequest,
    user: CurrentUser,
    session: Session,
) -> VersionResponse:
    version = await session.get(DatasetVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Dataset version not found.", 404)
    dataset, _role = await resolve_dataset(
        session, version.dataset_id, user.id, Role.editor, "Dataset version not found."
    )
    new_version = await service.create_splits(
        session,
        version,
        project_id=dataset.project_id,
        actor_id=user.id,
        fractions={
            "train": body.train.fraction,
            "val": body.val.fraction,
            "test": body.test.fraction,
        },
        seed=body.seed,
        strategy=body.strategy,
    )
    return VersionResponse.model_validate(new_version)


@router.get("/dataset-versions/{version_id}/analysis")
async def get_analysis(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> AnalysisResponse:
    version = await session.get(DatasetVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Dataset version not found.", 404)
    await resolve_dataset(
        session, version.dataset_id, user.id, Role.viewer, "Dataset version not found."
    )
    analysis = await session.scalar(
        select(DatasetAnalysis).where(DatasetAnalysis.dataset_version_id == version_id)
    )
    if analysis is None:
        raise ApiError(
            "resource.not_found",
            "No analysis yet — the dataset may still be processing.",
            404,
        )
    return AnalysisResponse(
        dataset_version_id=version_id,
        summary=analysis.summary,
        findings=analysis.findings,
        report_md=analysis.report_md,
        viz_manifest=analysis.viz_manifest,
    )
