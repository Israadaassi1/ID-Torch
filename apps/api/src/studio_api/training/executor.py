"""Training run executor (roadmap P4.1/4.2, FR-7.1–7.5).

The trainer runs through the sandbox seam (`sandbox_runner`) on a scratch
workspace: a plain subprocess of the worker by default, or an isolated
container when `settings.sandbox_mode` is "container", which
docs/08-security.md §3 requires in production.

Pipeline per run:
  materialize workspace (model.py + train.py + config.json + data.csv)
  → subprocess → tail metrics.jsonl + stdout/stderr into run_metrics /
  run_logs (batched, published live) → checkpoints to storage →
  terminal status with failure detail on the run row.
"""

import asyncio
import contextlib
import json
import sys
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from studio_api import sandbox_runner
from studio_api.datasets.media import AUDIO_EXTENSIONS
from studio_api.events.service import project_channel, publish
from studio_api.jobs.runtime import JobCancelled, JobContext, job_handler
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import (
    Artifact,
    Dataset,
    DatasetVersion,
    MetricSplit,
    Modality,
    ModelVersion,
    Run,
    RunLog,
    RunMetric,
    RunStatus,
)
from studio_api.settings import get_settings
from studio_api.storage import service as storage
from studio_api.training.environment import collect_environment
from studio_api.training.train_script import (
    TRAIN_AUDIO,
    TRAIN_IMAGE,
    TRAIN_TABULAR,
    TRAIN_TEXT,
)

POLL_SECONDS = 0.5
LOG_TAIL_FOR_FAILURE = 30


def _sessions() -> tuple[Any, async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


def _checkpoint_key(run_id: uuid.UUID, name: str) -> str:
    return f"{run_id}/checkpoints/{name}"


async def _resume_state(
    sessions: async_sessionmaker[AsyncSession], run_id: uuid.UUID
) -> int | None:
    """Non-None (the last completed epoch) iff a checkpoint from a previous
    invocation exists — i.e. this execution is resuming a paused run."""
    stat = await storage.stat_object("runs", _checkpoint_key(run_id, "last.pt"))
    if stat is None:
        return None
    async with sessions() as session:
        last_epoch = await session.scalar(
            select(func.max(RunMetric.step)).where(
                RunMetric.run_id == run_id,
                RunMetric.split == MetricSplit.train,
                RunMetric.name == "loss",
            )
        )
    return int(last_epoch or 0)


def trainer_inputs(
    version: ModelVersion,
    dataset_version: DatasetVersion | None,
    modality: Modality | None,
    config: dict[str, Any],
) -> str:
    """Adds what the trainer needs to know about the model and data to `config`
    (in place) and returns the train script for this kind of data."""
    config["entrypoint"] = version.entrypoint
    if modality in (Modality.image, Modality.audio) and dataset_version is not None:
        config["input_shape"] = (version.shape_report or {}).get("input_shape")
        config["classes"] = (dataset_version.schema_info or {}).get("classes") or []
    if modality == Modality.text:
        shape_report = version.shape_report or {}
        config["seq_len"] = (shape_report.get("input_shape") or [32])[0]
        config["vocab_size"] = _embedding_vocab_size(version.ir or {})
    # R4.4: a dataset version created via "create splits" carries
    # real {seed, fractions, strategy} metadata — train_script.py's
    # _split_indices honors it deterministically instead of the
    # fresh random split every run used to do, ignoring it
    # entirely. A version with no configured splits (every
    # dataset before this feature, and any that never called
    # create_splits) is unaffected — splits stays unset.
    if dataset_version is not None and dataset_version.splits:
        config["splits"] = dataset_version.splits
    return (
        TRAIN_IMAGE if modality == Modality.image
        else TRAIN_AUDIO if modality == Modality.audio
        else TRAIN_TEXT if modality == Modality.text
        else TRAIN_TABULAR
    )


def write_workspace(
    workspace: Path, files: dict[str, str], train_script: str, config: dict[str, Any]
) -> None:
    """The model's code, the trainer and its config."""
    for path, content in files.items():
        target = workspace / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    (workspace / "train.py").write_text(train_script, encoding="utf-8")
    (workspace / "config.json").write_text(json.dumps(config), encoding="utf-8")


async def fetch_training_data(
    version: DatasetVersion, modality: Modality | None, workspace: Path
) -> None:
    """Puts the dataset where the trainer for `modality` looks for it."""
    if modality == Modality.image:
        await _fetch_dataset_images(version, workspace / "images")
    elif modality == Modality.audio:
        await _fetch_dataset_media(version, workspace / "audio", AUDIO_EXTENSIONS)
    elif modality == Modality.text:
        await _fetch_dataset_text(version, workspace / "data.jsonl")
    else:
        await _fetch_dataset_csv(version, workspace / "data.csv")


@job_handler("training.run")
async def execute_training(ctx: JobContext) -> None:
    run_id = uuid.UUID(str(ctx.args["run_id"]))
    engine, sessions = _sessions()
    try:
        async with sessions() as session:
            run = await session.get(Run, run_id)
            if run is None:
                raise ValueError("run disappeared")
            version = await session.get(ModelVersion, run.model_version_id)
            assert version is not None
            dataset_version = (
                await session.get(DatasetVersion, run.dataset_version_id)
                if run.dataset_version_id
                else None
            )
            dataset = (
                await session.get(Dataset, dataset_version.dataset_id)
                if dataset_version is not None
                else None
            )
            modality = dataset.modality if dataset is not None else None
            is_text = modality == Modality.text
            files = await load_snapshot(version.code_snapshot_key)
            config = dict(run.config)
            config.setdefault("seed", run.seed)
            train_script = trainer_inputs(version, dataset_version, modality, config)

        start_epoch = await _resume_state(sessions, run_id)
        if start_epoch is not None:
            config["start_epoch"] = start_epoch

        await _set_status(sessions, ctx, run_id, RunStatus.starting)
        # R2.4: the trainer subprocess inherits this same interpreter (see
        # _run_and_stream), so this is exactly what it will run under —
        # skipped on resume, since the environment was already recorded then.
        if start_epoch is None:
            async with sessions() as session:
                await session.execute(
                    update(Run).where(Run.id == run_id).values(environment=collect_environment())
                )
                await session.commit()

        with tempfile.TemporaryDirectory() as workspace_str:
            workspace = Path(workspace_str)
            write_workspace(workspace, files, train_script, config)
            if dataset_version is not None:
                await fetch_training_data(dataset_version, modality, workspace)
            if start_epoch is not None:
                await storage.download_to(
                    "runs", _checkpoint_key(run_id, "last.pt"), str(workspace / "resume.pt")
                )
                # Runs paused before optimizer state was saved have none.
                optimizer_key = _checkpoint_key(run_id, "optimizer.pt")
                if await storage.stat_object("runs", optimizer_key) is not None:
                    await storage.download_to(
                        "runs", optimizer_key, str(workspace / "resume_optimizer.pt")
                    )
                if is_text:
                    await storage.download_to(
                        "runs",
                        _checkpoint_key(run_id, "vocab.json"),
                        str(workspace / "resume_vocab.json"),
                    )

            outcome = await _run_and_stream(ctx, sessions, run_id, workspace)

            if outcome == "cancelled":
                async with sessions() as session:
                    current = await session.get(Run, run_id)
                    is_pause = current is not None and current.status == RunStatus.paused
                if is_pause:
                    # Checkpoint + suspend (FR-7.3): preserve whatever epochs
                    # completed so resume_run can continue from here.
                    await _collect_outputs(sessions, ctx, run_id, workspace)
                else:
                    await _set_status(sessions, ctx, run_id, RunStatus.stopped)
                raise JobCancelled()
            if outcome != 0:
                await _fail(sessions, ctx, run_id, outcome)
                return

            await _collect_outputs(sessions, ctx, run_id, workspace)
        await _set_status(sessions, ctx, run_id, RunStatus.succeeded)
    except sandbox_runner.UnsafeWorkspaceFile as exc:
        await _record_failure(sessions, run_id, "unsafe_output", str(exc))
        await _fail(sessions, ctx, run_id, "unsafe_output")
    finally:
        await engine.dispose()


async def _record_failure(
    sessions: async_sessionmaker[AsyncSession], run_id: uuid.UUID, code: str, message: str
) -> None:
    async with sessions() as session:
        await session.execute(
            update(Run)
            .where(Run.id == run_id)
            .values(failure={"exit_code": code, "tail": [message]})
        )
        await session.commit()


def _embedding_vocab_size(ir: dict[str, Any]) -> int:
    for node in ir.get("nodes", []):
        if node.get("type") == "Embedding":
            return int(node["params"]["num_embeddings"])
    return 5000


async def _fetch_dataset_csv(version: DatasetVersion, dest: Path) -> None:
    keys = await storage.list_keys("datasets", version.storage_prefix)
    csv_keys = [k for k in keys if k.endswith(".csv")]
    if not csv_keys:
        raise ValueError("dataset version has no CSV file (v1 trains tabular datasets)")
    await storage.download_to("datasets", csv_keys[0], str(dest))


async def _fetch_dataset_text(version: DatasetVersion, dest: Path) -> None:
    keys = await storage.list_keys("datasets", version.storage_prefix)
    jsonl_keys = [k for k in keys if k.endswith((".jsonl", ".json"))]
    if not jsonl_keys:
        raise ValueError('dataset version has no JSONL file (v1 trains {"text", "label"} records)')
    await storage.download_to("datasets", jsonl_keys[0], str(dest))


async def _fetch_dataset_images(version: DatasetVersion, dest: Path) -> None:
    from studio_api.datasets.ingest import IMAGE_EXTENSIONS

    await _fetch_dataset_media(version, dest, IMAGE_EXTENSIONS)


async def _fetch_dataset_media(version: DatasetVersion, dest: Path, extensions: set[str]) -> None:
    """Download the dataset zip and re-extract its `extensions` members as
    dest/<class>/<file>, matching datasets/ingest.py's folder-per-class
    convention regardless of how deeply the archive nested its class folders.
    Used for image and audio folders alike (R4.8)."""
    keys = await storage.list_keys("datasets", version.storage_prefix)
    zip_keys = [k for k in keys if k.endswith(".zip")]
    if not zip_keys:
        raise ValueError(
            "dataset version has no zip archive (training needs a folder-per-class zip)"
        )

    def _extract(zip_path: Path) -> None:
        import zipfile
        from pathlib import PurePosixPath

        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                entry = PurePosixPath(info.filename.replace("\\", "/"))
                if entry.suffix.lower() not in extensions or len(entry.parts) < 2:
                    continue
                # Independent re-check (defense in depth): don't assume the
                # ingest-time validate_zip_safety gate is the only way a
                # version ever reaches here. ".." in any segment could
                # otherwise write outside dest/<class>/ — e.g. into the
                # workspace root next to train.py.
                if entry.is_absolute() or ".." in entry.parts:
                    continue
                target = dest / entry.parts[-2] / entry.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as out:
                    out.write(src.read())

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "dataset.zip"
        await storage.download_to("datasets", zip_keys[0], str(zip_path))
        await asyncio.to_thread(_extract, zip_path)


async def _run_and_stream(
    ctx: JobContext,
    sessions: async_sessionmaker[AsyncSession],
    run_id: uuid.UUID,
    workspace: Path,
) -> int | str:
    """Runs the trainer, streaming metrics/logs. Returns exit code or 'cancelled'."""
    # No STUDIO_METRICS_FILE override: train_script.py already defaults to
    # the relative "metrics.jsonl", which resolves correctly against cwd in
    # both subprocess mode (cwd=workspace) and container mode (the image's
    # -w /workspace) — an absolute host path here would point nowhere
    # inside a container, which only ever sees the workspace at /workspace.
    try:
        launch = sandbox_runner.resolve_launch(
            workspace, [sys.executable, "train.py"], {"PYTHONUNBUFFERED": "1"}
        )
    except sandbox_runner.SandboxUnavailable as exc:
        await _record_failure(sessions, run_id, "sandbox_unavailable", str(exc))
        return "sandbox_unavailable"
    process = await asyncio.create_subprocess_exec(
        *launch.argv,
        cwd=launch.cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=launch.env(),
    )
    try:
        await _set_status(sessions, ctx, run_id, RunStatus.running)

        # A resumed run appends to the same run_logs (run_id, seq) space rather
        # than restarting it, so continue the sequence from where it left off.
        async with sessions() as session:
            log_seq = (
                await session.scalar(
                    select(func.max(RunLog.seq)).where(RunLog.run_id == run_id)
                )
                or 0
            )
        metrics_offset = 0
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []

        async def pump(stream: asyncio.StreamReader | None, name: str, sink: list[str]) -> None:
            nonlocal log_seq
            if stream is None:
                return
            while True:
                raw = await stream.readline()
                if not raw:
                    return
                line = raw.decode(errors="replace").rstrip()
                sink.append(line)
                log_seq += 1
                await _append_log(sessions, ctx, run_id, log_seq, name, line)

        pumps = [
            asyncio.create_task(pump(process.stdout, "stdout", stdout_lines)),
            asyncio.create_task(pump(process.stderr, "stderr", stderr_lines)),
        ]

        cancelled = False
        while True:
            metrics_offset = await _ingest_metrics(
                sessions, ctx, run_id, workspace, metrics_offset
            )
            if process.returncode is not None:
                break
            if await ctx.is_cancelled():
                cancelled = True
                await sandbox_runner.stop(process, launch)
                break
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), timeout=POLL_SECONDS)
    except BaseException as exc:
        # Killing the docker client would leave the container training on, and a
        # run rejected for what it wrote must not keep writing.
        rejected = isinstance(exc, sandbox_runner.UnsafeWorkspaceFile)
        if launch.container_name is not None or rejected:
            await sandbox_runner.stop(process, launch)
        if rejected:
            await process.wait()
            await asyncio.gather(*pumps, return_exceptions=True)
        raise

    await process.wait()
    await asyncio.gather(*pumps)
    await _ingest_metrics(sessions, ctx, run_id, workspace, metrics_offset)

    if cancelled:
        return "cancelled"
    if process.returncode != 0:
        # Preserve the tail for the failure record (FR-9.1 capture).
        tail = (stderr_lines or stdout_lines)[-LOG_TAIL_FOR_FAILURE:]
        async with sessions() as session:
            await session.execute(
                update(Run)
                .where(Run.id == run_id)
                .values(failure={"exit_code": process.returncode, "tail": tail})
            )
            await session.commit()
    return process.returncode or 0


async def _ingest_metrics(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    run_id: uuid.UUID,
    workspace: Path,
    offset: int,
) -> int:
    def _read_lines() -> list[str]:
        raw = sandbox_runner.read_output(workspace, "metrics.jsonl")
        # "replace": a poll can land halfway through a multi-byte character.
        return [] if raw is None else raw.decode("utf-8", errors="replace").splitlines()

    lines = await asyncio.to_thread(_read_lines)
    if not lines:
        return offset
    new = lines[offset:]
    if not new:
        return offset
    rows: list[RunMetric] = []
    points: list[dict[str, Any]] = []
    for line in new:
        try:
            item = json.loads(line)
            rows.append(
                RunMetric(
                    run_id=run_id,
                    split=MetricSplit(item["split"]),
                    name=str(item["name"])[:64],
                    step=int(item["step"]),
                    value=float(item["value"]),
                )
            )
            points.append(item)
        except (ValueError, KeyError):
            continue
    if rows:
        async with sessions() as session:
            session.add_all(rows)
            await session.commit()
        if ctx.project_id is not None:
            await publish(
                project_channel(ctx.project_id),
                "run.metrics",
                {"run_id": str(run_id), "points": points},
            )
    return len(lines)


async def _append_log(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    run_id: uuid.UUID,
    seq: int,
    stream: str,
    line: str,
) -> None:
    async with sessions() as session:
        session.add(RunLog(run_id=run_id, seq=seq, stream=stream, line=line[:4000]))
        await session.commit()
    if ctx.project_id is not None:
        await publish(
            project_channel(ctx.project_id),
            "run.log",
            {"run_id": str(run_id), "seq": seq, "stream": stream, "line": line[:500]},
        )


async def _collect_outputs(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    run_id: uuid.UUID,
    workspace: Path,
) -> None:
    with tempfile.TemporaryDirectory() as trusted_str:
        trusted = Path(trusted_str)
        # Read and copy out everything before uploading anything, so that one
        # rejected file leaves nothing behind.
        best: dict[str, Any] | None = None
        summary = sandbox_runner.read_output(workspace, "outputs/summary.json")
        if summary is not None:
            try:
                best = json.loads(summary)["best"]
            except (ValueError, KeyError):
                best = None
        copies: dict[str, Path] = {}
        for name in ("best.pt", "last.pt", "optimizer.pt", "vocab.json", "audio_features.json"):
            copy = await asyncio.to_thread(
                sandbox_runner.copy_output, workspace, f"outputs/{name}", trusted
            )
            if copy is not None:
                copies[name] = copy

        async with sessions() as session:
            run = await session.get(Run, run_id)
            assert run is not None
            # audio_features.json: the audio trainer's input recipe (R4.8), kept
            # beside the checkpoint because the model is meaningless without it.
            # optimizer.pt is resume state, not a model: it needs its own kind so
            # nothing picks it up as a checkpoint.
            kinds = {
                "vocab.json": "vocab",
                "audio_features.json": "preprocessing",
                "optimizer.pt": "optimizer",
            }
            for name, artifact_file in copies.items():
                key = f"{run_id}/checkpoints/{name}"
                await storage.upload_file("runs", key, str(artifact_file))
                session.add(
                    Artifact(
                        project_id=run.project_id,
                        run_id=run_id,
                        kind=kinds.get(name, "checkpoint"),
                        storage_key=key,
                        size_bytes=artifact_file.stat().st_size,
                        meta={"filename": name},
                    )
                )
            if best is not None:
                prev = run.best_metric
                # `score` is direction-normalized by train_script.py (higher is
                # always better), so a resumed segment's best only overwrites
                # the pre-pause best if it's a genuine improvement.
                worst = float("-inf")
                if prev is None or best.get("score", worst) > prev.get("score", worst):
                    run.best_metric = best
                    session.add(run)
            await session.commit()


async def _set_status(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    run_id: uuid.UUID,
    status: RunStatus,
) -> None:
    values: dict[str, Any] = {"status": status}
    if status == RunStatus.running:
        values["started_at"] = datetime.now(UTC)
    if status in (RunStatus.succeeded, RunStatus.failed, RunStatus.stopped):
        values["finished_at"] = datetime.now(UTC)
    async with sessions() as session:
        await session.execute(update(Run).where(Run.id == run_id).values(**values))
        await session.commit()
    if ctx.project_id is not None:
        await publish(
            project_channel(ctx.project_id),
            "run.status",
            {"run_id": str(run_id), "status": status.value},
        )


async def _fail(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    run_id: uuid.UUID,
    exit_code: int | str,
) -> None:
    await _set_status(sessions, ctx, run_id, RunStatus.failed)
    async with sessions() as session:
        run = await session.get(Run, run_id)
        if run is not None and run.failure is None:
            run.failure = {"exit_code": exit_code}
            session.add(run)
            await session.commit()

    # AI Debugger (FR-9): enqueue a diagnosis for the failure. Rule-based
    # classification runs even without a key; the LLM explanation is gated.
    from studio_api.jobs.service import enqueue_job

    async with sessions() as session:
        await enqueue_job(
            session,
            "analysis.diagnose_run",
            {"run_id": str(run_id)},
            project_id=ctx.project_id,
        )


async def get_run_failure(session: AsyncSession, run_id: uuid.UUID) -> dict[str, Any] | None:
    return await session.scalar(select(Run.failure).where(Run.id == run_id))
