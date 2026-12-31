"""Deployment build job (FR-13.1/13.2): export the registered checkpoint to
TorchScript + ONNX, validate parity, then flip the endpoint to healthy
(blue/green). Runs on the `build` queue."""

import asyncio
import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api import sandbox_runner
from studio_api.deploy import bundle
from studio_api.deploy.build_script import EXPORT_SCRIPT
from studio_api.events.service import emit
from studio_api.jobs import abandoned
from studio_api.jobs.runtime import JobCancelled, JobContext, job_handler
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import (
    BuildStatus,
    Deployment,
    DeploymentBuild,
    DeployStatus,
    Job,
    JobStatus,
    ModelVersion,
    RegistryVersion,
)
from studio_api.settings import get_settings
from studio_api.storage import service as storage
from studio_api.training.executor import _smallest_vocab_size


def _sessions() -> tuple[Any, async_sessionmaker[AsyncSession]]:
    from studio_api.datasets.ingest import _sessions as make

    return make()


# A build in one of these is over; running its job again must change nothing.
_FINISHED = (BuildStatus.ready, BuildStatus.failed)


@job_handler("build.deployment")
async def build_deployment(ctx: JobContext) -> None:
    build_id = uuid.UUID(str(ctx.args["build_id"]))
    engine, sessions = _sessions()
    try:
        try:
            await _build(ctx, sessions, build_id)
        except JobCancelled:
            raise  # the job runtime closes out the build and the deployment
        except Exception as exc:  # noqa: BLE001 — surface build errors as data
            import traceback

            await _fail_build(
                sessions, ctx, build_id,
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=10)}",
            )
    finally:
        await engine.dispose()


async def _build(
    ctx: JobContext, sessions: async_sessionmaker[AsyncSession], build_id: uuid.UUID
) -> None:
    async with sessions() as session:
        build = await session.get(DeploymentBuild, build_id)
        if build is None or build.status in _FINISHED:  # superseded, or a re-run
            return
        deployment = await session.get(Deployment, build.deployment_id)
        registry_version = await session.get(
            RegistryVersion, build.registry_version_id
        )
        assert deployment is not None and registry_version is not None
        model_version = await session.get(
            ModelVersion, registry_version.model_version_id
        )
        assert model_version is not None
        files = await load_snapshot(model_version.code_snapshot_key)
        entrypoint = model_version.entrypoint
        input_shape = (model_version.shape_report or {}).get("input_shape") or [1]
        checkpoint_key = registry_version.checkpoint_key
        project_id = deployment.project_id
        # Text models take integer token ids, not floats — a random float
        # example would fail nn.Embedding during tracing/export. Ids valid for
        # every table: an encoder-decoder's two vocabularies differ in size.
        ir_nodes = (model_version.ir or {}).get("nodes", [])
        is_token_input = any(n.get("type") == "Embedding" for n in ir_nodes)
        vocab_size = _smallest_vocab_size(model_version.ir or {}) if is_token_input else None

    if not checkpoint_key:
        await _fail_build(sessions, ctx, build_id, "registry version has no checkpoint")
        return

    await _stop_if_cancelled(ctx)
    await _set_build(sessions, build_id, BuildStatus.building)

    # `trusted` is never visible to the sandbox: what export.py wrote is copied
    # there before it is read, and nothing is written back into the workspace.
    with sandbox_runner.workspace() as workspace, tempfile.TemporaryDirectory() as trusted_str:
        trusted = Path(trusted_str)
        (workspace / "outputs").mkdir()
        for path, content in files.items():
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        await storage.download_to(
            "runs", checkpoint_key, str(workspace / "checkpoint.pt")
        )
        (workspace / "export_config.json").write_text(
            json.dumps({
                "entrypoint": entrypoint,
                "input_shape": input_shape,
                "vocab_size": vocab_size,
            })
        )
        (workspace / "export.py").write_text(EXPORT_SCRIPT, encoding="utf-8")

        await _stop_if_cancelled(ctx)
        await _set_build(sessions, build_id, BuildStatus.testing)
        report, stderr = await _run_export(workspace)
        await _stop_if_cancelled(ctx)
        if report is None or not report.get("ok"):
            await _fail_build(
                sessions, ctx, build_id,
                f"export/parity failed: report={report} stderr={stderr[-1500:]}",
            )
            return

        ts_path = await asyncio.to_thread(
            sandbox_runner.copy_output, workspace, "outputs/model.ts", trusted
        )
        onnx_path = await asyncio.to_thread(
            sandbox_runner.copy_output, workspace, "outputs/model.onnx", trusted
        )
        if ts_path is None:
            await _fail_build(sessions, ctx, build_id, "export wrote no outputs/model.ts")
            return

        ts_key = f"{build.deployment_id}/{build_id}/model.ts"
        await storage.upload_file("exports", ts_key, str(ts_path))
        onnx_key: str | None = None
        if onnx_path is not None:
            onnx_key = f"{build.deployment_id}/{build_id}/model.onnx"
            await storage.upload_file("exports", onnx_key, str(onnx_path))

        signature = {
            "input_shape": input_shape,
            "output_shape": report.get("output_shape"),
            "dtype": "long" if vocab_size else "float32",
        }

        # FR-13.6: a downloadable, self-contained alternative to the managed
        # endpoint — built from the same artifacts, so it's always available
        # alongside hosted serving rather than gating it behind a separate
        # deploy target.
        bundle_key = f"{build.deployment_id}/{build_id}/self-host.zip"
        bundle_bytes = bundle.build_bundle_zip(
            slug=deployment.slug,
            model_bytes=ts_path.read_bytes(),
            signature=signature,
            onnx_bytes=onnx_path.read_bytes() if onnx_path is not None else None,
        )
        bundle_path = trusted / "self-host.zip"
        bundle_path.write_bytes(bundle_bytes)
        await storage.upload_file("bundles", bundle_key, str(bundle_path))

        # R3.3, FR-13.2: a TorchServe `.mar` for an operator who already
        # runs TorchServe. Built from the same TorchScript artifact as the
        # bundle above, so all three download routes (raw artifact, bundle,
        # archive) describe the same model by construction.
        mar_key = f"{build.deployment_id}/{build_id}/model.mar"
        mar_path = trusted / "model.mar"
        mar_path.write_bytes(
            bundle.build_mar(
                model_name=deployment.slug.replace("-", "_"),
                model_bytes=ts_path.read_bytes(),
                signature=signature,
            )
        )
        await storage.upload_file("bundles", mar_key, str(mar_path))

    await _ready_and_activate(
        sessions, ctx, build_id, deployment.id, project_id,
        ts_key, onnx_key, bundle_key, mar_key, signature, report,
    )


async def _stop_if_cancelled(ctx: JobContext) -> None:
    if await ctx.is_cancelled():
        raise JobCancelled()


async def _run_export(workspace: Path) -> tuple[dict[str, Any] | None, str]:
    # export.py imports the user's model code, so it goes through the sandbox
    # seam. "." and not the workspace's host path, which a container never sees.
    launch = sandbox_runner.resolve_launch(workspace, [sys.executable, "export.py", "."])
    timeout = get_settings().export_timeout_seconds
    try:
        proc = await asyncio.to_thread(
            sandbox_runner.run, launch, timeout=timeout, encoding="utf-8", whole_stdout=True
        )
    except subprocess.TimeoutExpired:
        return None, f"export timed out after {timeout}s"
    except sandbox_runner.OutputTooLarge as exc:
        return None, f"export {exc}"
    if proc.returncode != 0:
        return None, proc.stderr
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("STUDIO_EXPORT_REPORT "):
            return json.loads(line[len("STUDIO_EXPORT_REPORT "):]), proc.stderr
    return None, proc.stderr


async def _set_build(
    sessions: async_sessionmaker[AsyncSession], build_id: uuid.UUID, status: BuildStatus
) -> None:
    async with sessions() as session:
        # Never revives a finished build: superseded, or activated by an earlier run.
        await session.execute(
            update(DeploymentBuild)
            .where(DeploymentBuild.id == build_id, DeploymentBuild.status.not_in(_FINISHED))
            .values(status=status)
        )
        await session.commit()


async def _fail_build(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    build_id: uuid.UUID,
    error: str,
) -> None:
    async with sessions() as session:
        build = await session.get(DeploymentBuild, build_id)
        if build is None:
            return
        # Deployment before build, the order rollback and the cutover lock in.
        await session.get(Deployment, build.deployment_id, with_for_update=True)
        await session.refresh(build)  # a rollback may have committed meanwhile
        finished = build.status in _FINISHED
        if not finished:
            build.status = BuildStatus.failed
            build.error = error[:2000]
            session.add(build)
        deployment_id = build.deployment_id
        await abandoned.release_deployment(session, deployment_id, build.created_at)
        project_id = await session.scalar(
            select(Deployment.project_id).where(Deployment.id == deployment_id)
        )
        await session.commit()
    if project_id is not None and not finished:
        await emit(
            None, event="deployment.status_changed", project_id=project_id,
            payload={"deployment_id": str(deployment_id), "status": "build_failed"},
            record_activity=False,
        )


async def _ready_and_activate(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    build_id: uuid.UUID,
    deployment_id: uuid.UUID,
    project_id: uuid.UUID,
    ts_key: str,
    onnx_key: str | None,
    bundle_key: str,
    mar_key: str,
    signature: dict[str, Any],
    report: dict[str, Any],
) -> None:
    async with sessions() as session:
        # Locked until the cutover commits: a cancel either lands before this
        # read and stops the activation, or waits and finds the job finished.
        job_status = await session.scalar(
            select(Job.status).where(Job.id == ctx.job_id).with_for_update()
        )
        # failed: the reaper gave up on this handler and closed out the build.
        if job_status in (JobStatus.cancelled, JobStatus.failed):
            raise JobCancelled()
        # Locked too: a stop or rollback lands before this, or after the cutover.
        deployment = await session.get(Deployment, deployment_id, with_for_update=True)
        # Read under that lock, so a rollback's "superseded" is seen.
        build = await session.get(DeploymentBuild, build_id)
        assert build is not None and deployment is not None
        if build.status in _FINISHED:
            return
        build.status = BuildStatus.ready
        build.torchscript_key = ts_key
        build.onnx_key = onnx_key
        build.bundle_key = bundle_key
        build.mar_key = mar_key
        build.signature = signature
        build.smoke_report = report
        session.add(build)
        # A newer request that already activated wins, however long this one
        # took. Read under the deployment lock, which its cutover held.
        newer = await session.scalar(
            select(DeploymentBuild.id)
            .where(
                DeploymentBuild.deployment_id == deployment_id,
                DeploymentBuild.created_at > build.created_at,
                DeploymentBuild.status == BuildStatus.ready,
            )
            .limit(1)
        )
        if newer is not None:
            build.status = BuildStatus.failed
            build.error = "Superseded: a newer build was activated while this one ran."
            await abandoned.release_deployment(session, deployment_id, build.created_at)
            await session.commit()
            return
        # Blue/green cutover: the previous active becomes previous_build.
        deployment.previous_build_id = deployment.active_build_id
        deployment.active_build_id = build.id
        deployment.registry_version_id = build.registry_version_id
        # Stopped during the build: take the new build, stay off. Redeploying a
        # stopped endpoint starts it, but that reads "building" here.
        if deployment.status != DeployStatus.stopped:
            deployment.status = DeployStatus.healthy
        status = deployment.status.value
        session.add(deployment)
        await session.commit()
    await emit(
        None, event="deployment.status_changed", project_id=project_id,
        payload={"deployment_id": str(deployment_id), "status": status},
        record_activity=False,
    )
