"""Training run executor (roadmap P4.1/4.2, FR-7.1–7.5).

Dev-mode sandbox: the trainer runs as a subprocess of the worker with a
scratch workspace. This is the sandbox seam — docs/08-security.md §3
requires container isolation in production; `settings.sandbox_mode`
currently supports only "subprocess" and the Docker runner slots in
behind the same interface.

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

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from studio_api.events.service import project_channel, publish
from studio_api.jobs.runtime import JobCancelled, JobContext, job_handler
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import (
    Artifact,
    DatasetVersion,
    MetricSplit,
    ModelVersion,
    Run,
    RunLog,
    RunMetric,
    RunStatus,
)
from studio_api.settings import get_settings
from studio_api.storage import service as storage
from studio_api.training.train_script import TRAIN_TABULAR

POLL_SECONDS = 0.5
LOG_TAIL_FOR_FAILURE = 30


def _sessions() -> tuple[Any, async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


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
            files = await load_snapshot(version.code_snapshot_key)
            config = dict(run.config)
            config.setdefault("seed", run.seed)
            config["entrypoint"] = version.entrypoint

        await _set_status(sessions, ctx, run_id, RunStatus.starting)

        with tempfile.TemporaryDirectory() as workspace_str:
            workspace = Path(workspace_str)
            for path, content in files.items():
                target = workspace / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            (workspace / "train.py").write_text(TRAIN_TABULAR, encoding="utf-8")
            (workspace / "config.json").write_text(json.dumps(config), encoding="utf-8")
            if dataset_version is not None:
                await _fetch_dataset_csv(dataset_version, workspace / "data.csv")

            outcome = await _run_and_stream(ctx, sessions, run_id, workspace)

            if outcome == "cancelled":
                await _set_status(sessions, ctx, run_id, RunStatus.stopped)
                raise JobCancelled()
            if outcome != 0:
                await _fail(sessions, ctx, run_id, outcome)
                return

            await _collect_outputs(sessions, ctx, run_id, workspace)
        await _set_status(sessions, ctx, run_id, RunStatus.succeeded)
    finally:
        await engine.dispose()


async def _fetch_dataset_csv(version: DatasetVersion, dest: Path) -> None:
    keys = await storage.list_keys("datasets", version.storage_prefix)
    csv_keys = [k for k in keys if k.endswith(".csv")]
    if not csv_keys:
        raise ValueError("dataset version has no CSV file (v1 trains tabular datasets)")
    await storage.download_to("datasets", csv_keys[0], str(dest))


async def _run_and_stream(
    ctx: JobContext,
    sessions: async_sessionmaker[AsyncSession],
    run_id: uuid.UUID,
    workspace: Path,
) -> int | str:
    """Runs the trainer, streaming metrics/logs. Returns exit code or 'cancelled'."""
    metrics_path = workspace / "metrics.jsonl"
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "train.py",
        cwd=str(workspace),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={"STUDIO_METRICS_FILE": str(metrics_path), "PYTHONUNBUFFERED": "1",
             **_inherited_env()},
    )
    await _set_status(sessions, ctx, run_id, RunStatus.running)

    log_seq = 0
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
            sessions, ctx, run_id, metrics_path, metrics_offset
        )
        if process.returncode is not None:
            break
        if await ctx.is_cancelled():
            cancelled = True
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=10)
            except TimeoutError:
                process.kill()
            break
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=POLL_SECONDS)

    await process.wait()
    await asyncio.gather(*pumps)
    await _ingest_metrics(sessions, ctx, run_id, metrics_path, metrics_offset)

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


def _inherited_env() -> dict[str, str]:
    import os

    # The trainer needs the interpreter environment (torch import) but no
    # credentials: strip anything that looks like a secret.
    blocked = ("KEY", "SECRET", "TOKEN", "PASSWORD")
    return {
        k: v
        for k, v in os.environ.items()
        if not any(b in k.upper() for b in blocked)
    }


async def _ingest_metrics(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    run_id: uuid.UUID,
    path: Path,
    offset: int,
) -> int:
    def _read_lines() -> list[str]:
        if not path.exists():
            return []
        return path.read_text(encoding="utf-8").splitlines()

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
    outputs = workspace / "outputs"
    summary_path = outputs / "summary.json"
    best: dict[str, Any] | None = None
    if summary_path.exists():
        try:
            best = json.loads(summary_path.read_text())["best"]
        except (ValueError, KeyError):
            best = None

    async with sessions() as session:
        run = await session.get(Run, run_id)
        assert run is not None
        for name in ("best.pt", "last.pt"):
            checkpoint = outputs / name
            if not checkpoint.exists():
                continue
            key = f"{run_id}/checkpoints/{name}"
            await storage.upload_file("runs", key, str(checkpoint))
            session.add(
                Artifact(
                    project_id=run.project_id,
                    run_id=run_id,
                    kind="checkpoint",
                    storage_key=key,
                    size_bytes=checkpoint.stat().st_size,
                    meta={"filename": name},
                )
            )
        if best is not None:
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
