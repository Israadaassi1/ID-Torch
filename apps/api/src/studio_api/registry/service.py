"""Model registry (FR-12). Versions are immutable; a single version holds
the `production` stage at a time, so promotion + rollback is just relabeling."""

import uuid
from datetime import UTC, datetime

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.audit.service import audit
from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.models import (
    ActorType,
    Alert,
    AlertSeverity,
    Artifact,
    ModelVersion,
    RegistryModel,
    RegistryVersion,
    Run,
    RunStatus,
    Stage,
)


def _now() -> datetime:
    return datetime.now(UTC)


async def create_registry_model(
    session: AsyncSession, project_id: uuid.UUID, name: str, description: str | None
) -> RegistryModel:
    existing = await session.scalar(
        select(RegistryModel.id).where(
            RegistryModel.project_id == project_id,
            RegistryModel.name == name,
            RegistryModel.deleted_at.is_(None),
        )
    )
    if existing is not None:
        raise ApiError("resource.conflict", "A registry model with this name exists.", 409)
    model = RegistryModel(project_id=project_id, name=name.strip(), description=description)
    session.add(model)
    await session.commit()
    await session.refresh(model)
    return model


async def register_version(
    session: AsyncSession,
    registry_model: RegistryModel,
    run: Run,
    actor_id: uuid.UUID,
) -> RegistryVersion:
    """Snapshot a successful run's best checkpoint as an immutable version."""
    if run.status != RunStatus.succeeded:
        raise ApiError("resource.conflict", "Only succeeded runs can be registered.", 409)

    checkpoint = await session.scalar(
        select(Artifact)
        .where(Artifact.run_id == run.id, Artifact.kind == "checkpoint")
        .order_by(Artifact.created_at.desc())
    )
    signature = await _infer_signature(session, run)

    next_version = (
        await session.scalar(
            select(func.max(RegistryVersion.version)).where(
                RegistryVersion.registry_model_id == registry_model.id
            )
        )
        or 0
    ) + 1

    version = RegistryVersion(
        registry_model_id=registry_model.id,
        version=next_version,
        run_id=run.id,
        model_version_id=run.model_version_id,
        dataset_version_id=run.dataset_version_id,
        checkpoint_key=checkpoint.storage_key if checkpoint else None,
        signature=signature,
        metrics=run.best_metric,
        size_bytes=checkpoint.size_bytes if checkpoint else None,
        stage=Stage.none,
    )
    session.add(version)
    await session.commit()
    await session.refresh(version)

    await emit(
        session,
        event="registry.version_created",
        project_id=registry_model.project_id,
        payload={
            "registry_model_id": str(registry_model.id),
            "registry_version_id": str(version.id),
            "version": version.version,
        },
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    return version


async def _infer_signature(session: AsyncSession, run: Run) -> dict[str, object] | None:
    version = await session.get(ModelVersion, run.model_version_id)
    if version is None or not version.shape_report:
        return None
    report = version.shape_report
    return {
        "input_shape": report.get("input_shape"),
        "output_shape": report.get("output_shape"),
        "total_params": report.get("total_params"),
    }


async def set_stage(
    session: AsyncSession,
    version: RegistryVersion,
    registry_model: RegistryModel,
    stage: Stage,
    actor_id: uuid.UUID,
) -> RegistryVersion:
    """Move a version to a stage. Only one version may hold `production`;
    promoting demotes the incumbent (this is what makes rollback a relabel)."""
    if stage == Stage.production:
        await session.execute(
            update(RegistryVersion)
            .where(
                RegistryVersion.registry_model_id == registry_model.id,
                RegistryVersion.stage == Stage.production,
                RegistryVersion.id != version.id,
            )
            .values(stage=Stage.none, stage_changed_by=actor_id, stage_changed_at=_now())
        )
    version.stage = stage
    version.stage_changed_by = actor_id
    version.stage_changed_at = _now()
    # R7.5: any stage change resolves a pending promotion request — either
    # this *is* the approval (an admin promoting to production), or the
    # version moved to some other stage and the request is now moot.
    version.promotion_requested_by = None
    version.promotion_requested_at = None
    session.add(version)
    await session.commit()
    await session.refresh(version)

    await emit(
        session,
        event="registry.stage_changed",
        project_id=registry_model.project_id,
        payload={
            "registry_version_id": str(version.id),
            "version": version.version,
            "stage": stage.value,
        },
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    # NFR-4: every stage change is privileged (production promotion demotes
    # the incumbent), so it belongs in the audit trail, not just the event feed.
    await audit(
        session,
        "registry.stage_changed",
        actor_id=actor_id,
        target=f"registry_version:{version.id}",
        payload={
            "registry_model_id": str(registry_model.id),
            "version": version.version,
            "stage": stage.value,
        },
    )
    return version


async def request_promotion(
    session: AsyncSession,
    version: RegistryVersion,
    registry_model: RegistryModel,
    actor_id: uuid.UUID,
) -> RegistryVersion:
    """R7.5: an editor asks an admin to promote this version to production,
    for a project with `require_prod_approval` set. Raises an Alert so it
    surfaces on the Deploy page's existing alert badge — no separate
    "pending requests" inbox needed for a first version of this flow."""
    version.promotion_requested_by = actor_id
    version.promotion_requested_at = _now()
    session.add(version)
    session.add(
        Alert(
            project_id=registry_model.project_id,
            severity=AlertSeverity.info,
            title=f"{registry_model.name} v{version.version}: promotion requested",
            body_md=(
                f"A promotion of **{registry_model.name} v{version.version}** to "
                "production is waiting for an admin's review."
            ),
        )
    )
    await session.commit()
    await session.refresh(version)
    await emit(
        session,
        event="registry.promotion_requested",
        project_id=registry_model.project_id,
        payload={"registry_version_id": str(version.id), "version": version.version},
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    return version


async def reject_promotion(
    session: AsyncSession,
    version: RegistryVersion,
    registry_model: RegistryModel,
    actor_id: uuid.UUID,
) -> RegistryVersion:
    if version.promotion_requested_by is None:
        raise ApiError("resource.conflict", "No promotion request is pending.", 409)
    version.promotion_requested_by = None
    version.promotion_requested_at = None
    session.add(version)
    await session.commit()
    await session.refresh(version)
    await emit(
        session,
        event="registry.promotion_rejected",
        project_id=registry_model.project_id,
        payload={"registry_version_id": str(version.id), "version": version.version},
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    await audit(
        session,
        "registry.promotion_rejected",
        actor_id=actor_id,
        target=f"registry_version:{version.id}",
        payload={"registry_model_id": str(registry_model.id), "version": version.version},
    )
    return version


async def list_versions(
    session: AsyncSession, registry_model_id: uuid.UUID
) -> list[RegistryVersion]:
    rows = await session.scalars(
        select(RegistryVersion)
        .where(RegistryVersion.registry_model_id == registry_model_id)
        .order_by(RegistryVersion.version.desc())
    )
    return list(rows.all())
