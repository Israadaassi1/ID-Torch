"""Deployment build job (FR-13.1/13.2): export the registered checkpoint to
TorchScript + ONNX, validate parity, then flip the endpoint to healthy
(blue/green). Runs on the `build` queue."""

import asyncio
import json
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api.deploy import bundle
from studio_api.deploy.build_script import EXPORT_SCRIPT
from studio_api.events.service import emit
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import (
    BuildStatus,
    Deployment,
    DeploymentBuild,
    DeployStatus,
    ModelVersion,
    RegistryVersion,
)
from studio_api.sandbox_env import child_env
from studio_api.storage import service as storage
from studio_api.training.executor import _embedding_vocab_size


def _sessions() -> tuple[Any, async_sessionmaker[AsyncSession]]:
    from studio_api.datasets.ingest import _sessions as make

    return make()


@job_handler("build.deployment")
async def build_deployment(ctx: JobContext) -> None:
    build_id = uuid.UUID(str(ctx.args["build_id"]))
    engine, sessions = _sessions()
    try:
        try:
            await _build(ctx, sessions, build_id)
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
        if build is None:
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
        # example would fail nn.Embedding during tracing/export.
        ir_nodes = (model_version.ir or {}).get("nodes", [])
        is_token_input = any(n.get("type") == "Embedding" for n in ir_nodes)
        vocab_size = _embedding_vocab_size(model_version.ir or {}) if is_token_input else None

    if not checkpoint_key:
        await _fail_build(sessions, ctx, build_id, "registry version has no checkpoint")
        return

    await _set_build(sessions, build_id, BuildStatus.building)

    with tempfile.TemporaryDirectory() as ws_str:
        workspace = Path(ws_str)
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

        await _set_build(sessions, build_id, BuildStatus.testing)
        report, stderr = await _run_export(workspace)
        if report is None or not report.get("ok"):
            await _fail_build(
                sessions, ctx, build_id,
                f"export/parity failed: report={report} stderr={stderr[-1500:]}",
            )
            return

        ts_key = f"{build.deployment_id}/{build_id}/model.ts"
        ts_path = workspace / "outputs" / "model.ts"
        await storage.upload_file("exports", ts_key, str(ts_path))
        onnx_key: str | None = None
        onnx_path = workspace / "outputs" / "model.onnx"
        if onnx_path.exists():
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
            onnx_bytes=onnx_path.read_bytes() if onnx_path.exists() else None,
        )
        bundle_path = workspace / "outputs" / "self-host.zip"
        bundle_path.write_bytes(bundle_bytes)
        await storage.upload_file("bundles", bundle_key, str(bundle_path))

    await _ready_and_activate(
        sessions, ctx, build_id, deployment.id, project_id,
        ts_key, onnx_key, bundle_key, signature, report,
    )


async def _run_export(workspace: Path) -> tuple[dict[str, Any] | None, str]:
    process = await asyncio.create_subprocess_exec(
        sys.executable, "export.py", str(workspace),
        cwd=str(workspace),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        # export.py imports the user's model code: no credentials in its environment.
        env=child_env(),
    )
    stdout_b, stderr_b = await process.communicate()
    stderr = stderr_b.decode(errors="replace")
    if process.returncode != 0:
        return None, stderr
    for line in reversed(stdout_b.decode(errors="replace").splitlines()):
        if line.startswith("STUDIO_EXPORT_REPORT "):
            return json.loads(line[len("STUDIO_EXPORT_REPORT "):]), stderr
    return None, stderr


async def _set_build(
    sessions: async_sessionmaker[AsyncSession], build_id: uuid.UUID, status: BuildStatus
) -> None:
    async with sessions() as session:
        await session.execute(
            update(DeploymentBuild).where(DeploymentBuild.id == build_id).values(status=status)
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
        build.status = BuildStatus.failed
        build.error = error[:2000]
        session.add(build)
        deployment = await session.get(Deployment, build.deployment_id)
        # A failed FIRST build fails the deployment; a failed re-deploy must
        # fall back to the still-healthy previous build rather than leaving
        # `redeploy()`'s `deploying` status stuck forever — `_load_active`
        # (the serving path) refuses to serve anything but `healthy`, so
        # without this an endpoint with a perfectly good previous build
        # would 503 indefinitely after any failed redeploy (R3.2).
        if deployment is not None:
            deployment.status = (
                DeployStatus.failed if deployment.active_build_id is None
                else DeployStatus.healthy
            )
            session.add(deployment)
        project_id = deployment.project_id if deployment else None
        deployment_id = build.deployment_id
        await session.commit()
    if project_id is not None:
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
    signature: dict[str, Any],
    report: dict[str, Any],
) -> None:
    async with sessions() as session:
        build = await session.get(DeploymentBuild, build_id)
        deployment = await session.get(Deployment, deployment_id)
        assert build is not None and deployment is not None
        build.status = BuildStatus.ready
        build.torchscript_key = ts_key
        build.onnx_key = onnx_key
        build.bundle_key = bundle_key
        build.signature = signature
        build.smoke_report = report
        session.add(build)
        # Blue/green cutover: the previous active becomes previous_build.
        deployment.previous_build_id = deployment.active_build_id
        deployment.active_build_id = build.id
        deployment.status = DeployStatus.healthy
        session.add(deployment)
        await session.commit()
    await emit(
        None, event="deployment.status_changed", project_id=project_id,
        payload={"deployment_id": str(deployment_id), "status": "healthy"},
        record_activity=False,
    )
