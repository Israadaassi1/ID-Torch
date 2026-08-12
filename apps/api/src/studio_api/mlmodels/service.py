"""Model authoring flows (FR-5.4): tri-modal edits over the canonical IR.

Every edit path — template, code save, IR save — produces a new
append-only ModelVersion with a content-addressed code snapshot and
(when the model is inside the IR) a shape report.
"""

import hashlib
import json
import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from studio_ir import (
    IrValidationError,
    ModelIR,
    ShapeError,
    build_shape_report,
    parse_model_code,
    render_model_code,
)

from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.mlmodels.templates import build_template
from studio_api.models import ActorType, MlModel, ModelTask, ModelVersion, VersionAuthor
from studio_api.storage import service as storage

MAX_FILE_BYTES = 512 * 1024
MAX_FILES = 50


async def _store_snapshot(project_id: uuid.UUID, files: dict[str, str]) -> str:
    canonical = json.dumps(files, sort_keys=True).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    key = f"{project_id}/{digest}.json"
    await storage.put_json("code", key, files)
    return key


async def load_snapshot(key: str) -> dict[str, str]:
    import asyncio

    def _get() -> dict[str, str]:
        body = storage.s3().get_object(Bucket="code", Key=key)["Body"].read()
        loaded = json.loads(body)
        assert isinstance(loaded, dict)
        return loaded

    return await asyncio.to_thread(_get)


async def _next_version(session: AsyncSession, model_id: uuid.UUID) -> int:
    current = await session.scalar(
        select(func.max(ModelVersion.version)).where(ModelVersion.ml_model_id == model_id)
    )
    return (current or 0) + 1


def _report_for(ir: ModelIR) -> dict[str, object]:
    try:
        return build_shape_report(ir).model_dump()
    except (ShapeError, IrValidationError) as exc:
        raise ApiError("validation.failed", str(exc), 422) from exc


async def create_model(
    session: AsyncSession,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    name: str,
    task: ModelTask,
    template: str | None,
    template_params: dict[str, int | list[int]] | None,
) -> tuple[MlModel, ModelVersion]:
    model = MlModel(project_id=project_id, name=name.strip(), task=task)
    session.add(model)
    await session.flush()

    ir = build_template(template or _default_template(task), task, template_params)
    report = _report_for(ir)
    code = render_model_code(ir)
    snapshot_key = await _store_snapshot(project_id, {"model.py": code})

    version = ModelVersion(
        ml_model_id=model.id,
        version=1,
        ir=ir.model_dump(),
        code_snapshot_key=snapshot_key,
        entrypoint=f"model.py:{ir.name}",
        shape_report=report,
        created_by=VersionAuthor.user,
    )
    session.add(version)
    await session.commit()
    await session.refresh(model)
    await session.refresh(version)
    await emit(
        session,
        event="model.created",
        project_id=project_id,
        payload={"model_id": str(model.id), "name": model.name, "task": task.value},
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    return model, version


def _default_template(task: ModelTask) -> str:
    if task in (ModelTask.tabular_classification, ModelTask.tabular_regression):
        return "tabular_mlp"
    if task == ModelTask.text_classification:
        return "text_classification_transformer"
    return "image_classification_cnn"


async def save_code(
    session: AsyncSession,
    model: MlModel,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    files: dict[str, str],
    author: VersionAuthor = VersionAuthor.user,
) -> ModelVersion:
    """Code edit → parse to IR when possible → new version (FR-5.4)."""
    _validate_files(files)
    model_source = files.get("model.py")
    if model_source is None:
        raise ApiError("validation.failed", "A model.py file is required.", 422)

    ir = parse_model_code(model_source)
    report = None
    entrypoint = "model.py:Model"
    if ir is not None:
        try:
            report = build_shape_report(ir).model_dump()
        except (ShapeError, IrValidationError):
            # Parsable but not shape-consistent: keep the code, mark custom.
            ir = None
        else:
            entrypoint = f"model.py:{ir.name}"

    snapshot_key = await _store_snapshot(project_id, files)
    latest = await _next_version(session, model.id)
    version = ModelVersion(
        ml_model_id=model.id,
        version=latest,
        ir=ir.model_dump() if ir is not None else None,
        code_snapshot_key=snapshot_key,
        entrypoint=entrypoint,
        shape_report=report,
        created_by=author,
        parent_version=latest - 1 if latest > 1 else None,
    )
    session.add(version)
    await session.commit()
    await session.refresh(version)
    await _emit_version(session, project_id, model, version, actor_id)
    return version


async def save_ir(
    session: AsyncSession,
    model: MlModel,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    ir_payload: dict[str, object],
    author: VersionAuthor = VersionAuthor.user,
) -> ModelVersion:
    """Visual-builder edit → validate → codegen → new version (FR-5.4)."""
    try:
        ir = ModelIR.model_validate(ir_payload)
        ir.validate_structure()
    except (ValueError, IrValidationError) as exc:
        raise ApiError("validation.failed", str(exc), 422) from exc
    report = _report_for(ir)
    code = render_model_code(ir)

    snapshot_key = await _store_snapshot(project_id, {"model.py": code})
    latest = await _next_version(session, model.id)
    version = ModelVersion(
        ml_model_id=model.id,
        version=latest,
        ir=ir.model_dump(),
        code_snapshot_key=snapshot_key,
        entrypoint=f"model.py:{ir.name}",
        shape_report=report,
        created_by=author,
        parent_version=latest - 1 if latest > 1 else None,
    )
    session.add(version)
    await session.commit()
    await session.refresh(version)
    await _emit_version(session, project_id, model, version, actor_id)
    return version


def _validate_files(files: dict[str, str]) -> None:
    if not files or len(files) > MAX_FILES:
        raise ApiError("validation.failed", f"Between 1 and {MAX_FILES} files required.", 422)
    for path, content in files.items():
        clean = path.replace("\\", "/")
        if clean.startswith("/") or ".." in clean.split("/"):
            raise ApiError("validation.failed", f"Unsafe file path {path!r}.", 422)
        if len(content.encode()) > MAX_FILE_BYTES:
            raise ApiError("validation.failed", f"File {path!r} exceeds 512 KiB.", 422)


async def _emit_version(
    session: AsyncSession,
    project_id: uuid.UUID,
    model: MlModel,
    version: ModelVersion,
    actor_id: uuid.UUID,
) -> None:
    await emit(
        session,
        event="model.version_created",
        project_id=project_id,
        payload={
            "model_id": str(model.id),
            "model_version_id": str(version.id),
            "version": version.version,
            "has_ir": version.ir is not None,
        },
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
