"""Training run executor (roadmap P4.1/4.2, FR-7.1–7.5).

The trainer runs through the sandbox seam (`sandbox_runner`) on a scratch
workspace: a plain subprocess of the worker by default, or an isolated
container when `settings.sandbox_mode` is "container", which
docs/08-security.md §3 requires in production.

Pipeline per run:
  materialize workspace (model.py + train.py + config.json + data.csv)
  → subprocess → tail metrics.jsonl + stdout/stderr into run_metrics /
  run_logs (batched, published live), and studio_progress.json as live-only
  `run.progress` events → checkpoints to storage →
  terminal status with failure detail on the run row.
"""

import asyncio
import contextlib
import json
import logging
import math
import re
import secrets
import sys
import tempfile
import uuid
from collections import Counter, deque
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from studio_api import sandbox_runner
from studio_api.datasets.media import AUDIO_EXTENSIONS
from studio_api.datasets.pairs import pair_columns
from studio_api.events.service import project_channel, publish
from studio_api.jobs.runtime import JobCancelled, JobContext, job_handler
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import (
    Artifact,
    Dataset,
    DatasetVersion,
    MetricSplit,
    MlModel,
    Modality,
    ModelTask,
    ModelVersion,
    Run,
    RunLog,
    RunMetric,
    RunStatus,
)
from studio_api.settings import get_settings
from studio_api.storage import service as storage
from studio_api.training.environment import (
    ENVIRONMENT_FILE,
    ENVIRONMENT_MAX_BYTES,
    collect_environment,
    parse_environment,
)
from studio_api.training.pretrained import PretrainedUnavailable, fetch_pretrained
from studio_api.training.train_script import (
    TRAIN_AUDIO,
    TRAIN_IMAGE,
    TRAIN_SEQ2SEQ,
    TRAIN_TABULAR,
    TRAIN_TEXT,
)
from studio_api.training.trainers import Trainer, layout_trainer

POLL_SECONDS = 0.5
LOG_TAIL_FOR_FAILURE = 30
LOG_LINE_MAX = 4000  # bytes kept of one output line
LOG_MAX_LINES = 200_000  # stored per run, resumes included; then one line says so
# After the trainer exits, something it started can still hold its pipes open:
# stop reading one that has been silent this long, or all of them after this
# much reading or this many lines. Waiting for the database counts for nothing.
DRAIN_IDLE_SECONDS = 10.0
DRAIN_MAX_SECONDS = 120.0
DRAIN_MAX_LINES = 200_000
# Output is read apart from being stored. Reading waits only for a full backlog.
LOG_BACKLOG_LINES = 2000
LOG_BATCH_LINES = 500
LOG_BATCH_SECONDS = 0.25
LOG_PUBLISH_SECONDS = 5.0  # per batch: the live view is best effort
PROGRESS_FILE = "studio_progress.json"  # written by train_script.py
PROGRESS_MAX_BYTES = 4096
PROGRESS_PUBLISH_SECONDS = 1.0  # the poll loop waits for it
PROGRESS_MAX_COUNT = 10**12  # epoch and step numbers beyond this are nonsense
WAITING_FILE = "studio_waiting"  # train_script.py's first statement deletes it
PRETRAINED_UNAVAILABLE = "pretrained_unavailable"  # the run's exit_code
TIME_LIMIT = "time_limit"  # _run_and_stream's outcome and the run's exit_code
logger = logging.getLogger("studio.training")

# The states a handler may move a run out of. Anything else was decided after
# the handler's view of the run (pause, stop, resume, reaper) and stands.
_MAY_FOLLOW = {
    RunStatus.starting: (RunStatus.queued, RunStatus.starting, RunStatus.running),
    RunStatus.running: (RunStatus.starting, RunStatus.running),
    RunStatus.stopped: (RunStatus.starting, RunStatus.running),
    RunStatus.succeeded: (RunStatus.starting, RunStatus.running, RunStatus.paused),
    RunStatus.failed: (RunStatus.starting, RunStatus.running, RunStatus.paused),
}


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


async def _known_best(
    sessions: async_sessionmaker[AsyncSession], run_id: uuid.UUID
) -> dict[str, Any] | None:
    """The best score behind the stored best.pt, for a run paused by a trainer
    that saved no progress: its summary was never written, so the metrics are
    often all there is."""
    async with sessions() as session:
        run = await session.get(Run, run_id)
        if run is not None and run.best_metric and "score" in run.best_metric:
            return run.best_metric
        rows = (
            await session.execute(
                select(RunMetric.name, RunMetric.value, RunMetric.step)
                .where(RunMetric.run_id == run_id, RunMetric.split == MetricSplit.val)
                .order_by(RunMetric.step)
            )
        ).all()
    # The headline and its direction, as train_script.py scores them.
    for name, metric, sign in (
        ("accuracy", "accuracy", 1.0),
        ("miou", "miou", 1.0),
        ("map50", "map50", 1.0),
        ("token_accuracy", "token_accuracy", 1.0),
        ("mse", "loss", -1.0),
    ):
        if not any(row.name == name for row in rows):
            continue
        best = max(
            (r for r in rows if r.name == metric), key=lambda r: sign * r.value, default=None
        )
        if best is None:  # sandboxed code wrote the metrics: one can be missing
            continue
        return {"score": sign * best.value, "name": f"val_{name}",
                "value": best.value, "step": best.step}
    return None


@contextlib.asynccontextmanager
async def _one_handler_per_run(
    engine: AsyncEngine, ctx: JobContext, run_id: uuid.UUID
) -> AsyncIterator[None]:
    """A resume can be claimed while the paused handler is still saving its
    checkpoint; wait for it. The lock goes with the connection, so a dead
    worker does not keep it."""
    key = func.hashtextextended(str(run_id), 0)
    async with engine.connect() as connection:
        connection = await connection.execution_options(isolation_level="AUTOCOMMIT")
        while not await connection.scalar(select(func.pg_try_advisory_lock(key))):
            if await ctx.is_cancelled():
                raise JobCancelled()
            await asyncio.sleep(POLL_SECONDS)
        yield


def trainer_inputs(
    version: ModelVersion,
    dataset_version: DatasetVersion | None,
    modality: Modality | None,
    config: dict[str, Any],
    task: ModelTask | None,
) -> str:
    """Adds what the trainer needs to know about the model and data to `config`
    (in place) and returns the train script for this kind of data."""
    config["entrypoint"] = version.entrypoint
    trainer = layout_trainer(dataset_version.schema_info) if dataset_version else None
    if trainer is not None:
        assert dataset_version is not None
        config["input_shape"] = (version.shape_report or {}).get("input_shape")
        config["output_shape"] = (version.shape_report or {}).get("output_shape")
        config["classes"] = (dataset_version.schema_info or {}).get("classes") or []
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
    if task == ModelTask.seq2seq and dataset_version is not None:
        pair = pair_columns(dataset_version.schema_info, config.get("label_column", "label"))
        if pair is None:  # launches check this first; a version re-ingested since would not be
            raise ValueError("this dataset version has no source and target text columns")
        shape_report = version.shape_report or {}
        config["source_column"], config["target_column"] = pair
        config["seq_len"] = shape_report["input_shape"][0]
        config["tgt_len"] = shape_report["output_shape"][0]
        return TRAIN_SEQ2SEQ
    if trainer is not None:
        return trainer.script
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
    """Puts the dataset where the trainer for it looks for it."""
    trainer = layout_trainer(version.schema_info)
    if trainer is not None:
        await _fetch_dataset_layout(version, workspace / trainer.folder, trainer)
    elif modality == Modality.image:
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
        async with _one_handler_per_run(engine, ctx, run_id):
            await _train(ctx, sessions, run_id)
    finally:
        await engine.dispose()


async def _train(
    ctx: JobContext, sessions: async_sessionmaker[AsyncSession], run_id: uuid.UUID
) -> None:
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
            model = await session.get(MlModel, version.ml_model_id)
            task = model.task if model is not None else None
            # The trainers that save a vocabulary need it back to resume.
            has_vocab = modality == Modality.text or task == ModelTask.seq2seq
            files = await load_snapshot(version.code_snapshot_key)
            config = dict(run.config)
            config.setdefault("seed", run.seed)
            train_script = trainer_inputs(version, dataset_version, modality, config, task)

        start_epoch = await _resume_state(sessions, run_id)
        if start_epoch is not None:
            config["start_epoch"] = start_epoch
            config["best_metric"] = await _known_best(sessions, run_id)

        if not await _set_status(sessions, ctx, run_id, RunStatus.starting):
            raise JobCancelled()  # stopped, or finished, before this job got here
        # R2.4: the trainer subprocess inherits this same interpreter (see
        # _run_and_stream), so this is exactly what it will run under —
        # skipped on resume, since the environment was already recorded then.
        if start_epoch is None:
            async with sessions() as session:
                await session.execute(
                    update(Run).where(Run.id == run_id).values(environment=collect_environment())
                )
                await session.commit()

        config["record_environment"] = start_epoch is None
        with sandbox_runner.workspace() as workspace:
            write_workspace(workspace, files, train_script, config)
            if dataset_version is not None:
                await fetch_training_data(dataset_version, modality, workspace)
            if start_epoch is None:  # else the checkpoint has the weights
                await fetch_pretrained(ctx, files, workspace)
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
                if has_vocab:
                    await storage.download_to(
                        "runs",
                        _checkpoint_key(run_id, "vocab.json"),
                        str(workspace / "resume_vocab.json"),
                    )

            outcome = await _run_and_stream(ctx, sessions, run_id, workspace)
            await _record_trainer_environment(sessions, run_id, workspace)

            if outcome == TIME_LIMIT:
                # Checkpoints first, as for a pause: if one has landed meanwhile,
                # the run stays paused and can resume from them.
                await _collect_outputs(sessions, ctx, run_id, workspace)
                if not await _time_out(sessions, ctx, run_id):
                    raise JobCancelled()
                return
            if outcome == "cancelled":
                async with sessions() as session:
                    current = await session.get(Run, run_id)
                    # "queued" is a pause already resumed: that job is waiting
                    # for this one's checkpoint.
                    is_pause = current is not None and current.status in (
                        RunStatus.paused, RunStatus.queued,
                    )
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
    except PretrainedUnavailable as exc:
        await _record_failure(sessions, run_id, PRETRAINED_UNAVAILABLE, str(exc))
        await _fail(sessions, ctx, run_id, PRETRAINED_UNAVAILABLE)


async def _record_failure(
    sessions: async_sessionmaker[AsyncSession], run_id: uuid.UUID, code: str, message: str
) -> None:
    async with sessions() as session:
        await session.execute(
            update(Run)
            .where(Run.id == run_id, Run.status.in_(_MAY_FOLLOW[RunStatus.failed]))
            .values(failure={"exit_code": code, "tail": [message]})
        )
        await session.commit()


async def _record_trainer_environment(
    sessions: async_sessionmaker[AsyncSession], run_id: uuid.UUID, workspace: Path
) -> None:
    """Adds what the trainer says it ran under. Only provenance: a file that
    can't be used is ignored, and a resume keeps what the first launch said."""
    try:
        raw = await asyncio.to_thread(
            sandbox_runner.read_output,
            workspace,
            ENVIRONMENT_FILE,
            max_bytes=ENVIRONMENT_MAX_BYTES,
        )
    except sandbox_runner.UnsafeWorkspaceFile:
        return
    reported = parse_environment(raw) if raw else {}
    if not reported:
        return
    async with sessions() as session:
        run = await session.get(Run, run_id)
        if run is not None and "packages" not in (run.environment or {}):
            run.environment = {**(run.environment or {}), **reported}
            await session.commit()


def _embedding_vocab_size(ir: dict[str, Any]) -> int:
    for node in ir.get("nodes", []):
        if node.get("type") == "Embedding":
            return int(node["params"]["num_embeddings"])
    return 5000


def _smallest_vocab_size(ir: dict[str, Any]) -> int:
    sizes = [
        int(node["params"]["num_embeddings"])
        for node in ir.get("nodes", [])
        if node.get("type") == "Embedding"
    ]
    return min(sizes, default=5000)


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


async def _fetch_dataset_layout(version: DatasetVersion, dest: Path, trainer: Trainer) -> None:
    assert trainer.extract is not None  # only layout trainers come here
    keys = await storage.list_keys("datasets", version.storage_prefix)
    zip_keys = [k for k in keys if k.endswith(".zip")]
    if not zip_keys:
        raise ValueError(f"dataset version has no zip archive (training needs {trainer.needs})")
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "dataset.zip"
        await storage.download_to("datasets", zip_keys[0], str(zip_path))
        await asyncio.to_thread(trainer.extract, zip_path, dest)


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


def _printable(raw: bytes | bytearray) -> str:
    # Postgres takes no NUL, in text or in JSONB.
    return raw.decode(errors="replace").replace("\x00", "\ufffd").rstrip()


class _Pipe:
    """One of the trainer's pipes. close() ends it as if at EOF, so that what
    was already read is still handed on."""

    def __init__(self, stream: asyncio.StreamReader) -> None:
        self._stream = stream
        self._read: asyncio.Task[bytes] | None = None
        self.closed = False
        self.blocked = False  # the pump is waiting for room in the backlog
        self.silent_since: float | None = None  # set while waiting for output

    async def read(self, size: int) -> bytes:
        if self.closed:
            return b""
        self.silent_since = asyncio.get_running_loop().time()
        self._read = asyncio.create_task(self._stream.read(size))
        try:
            await asyncio.wait([self._read])
            return b"" if self._read.cancelled() else self._read.result()
        finally:
            self.silent_since = None
            self._read.cancel()

    def close(self) -> None:
        self.closed = True
        if self._read is not None:
            self._read.cancel()


async def _log_lines(stream: "asyncio.StreamReader | _Pipe") -> AsyncIterator[str]:
    """The stream's lines, however they are written: read in chunks (readline
    gives up at 64 KiB), each cut at LOG_LINE_MAX, and of a line redrawn with
    \\r (a progress bar) only the last state."""
    line, drawn = bytearray(), b""
    while chunk := await stream.read(65536):
        for part in re.split(rb"([\r\n])", chunk):
            if part == b"\n":
                yield _printable(line or drawn)
                line, drawn = bytearray(), b""
            elif part == b"\r":
                if line:
                    drawn, line = bytes(line), bytearray()
            else:
                line += part[: LOG_LINE_MAX - len(line)]
    if line or drawn:
        yield _printable(line or drawn)


async def _run_and_stream(
    ctx: JobContext,
    sessions: async_sessionmaker[AsyncSession],
    run_id: uuid.UUID,
    workspace: Path,
) -> int | str:
    """Runs the trainer, streaming metrics/logs. Returns its exit code,
    'cancelled', TIME_LIMIT or 'sandbox_unavailable'."""
    # No STUDIO_METRICS_FILE override: train_script.py already defaults to
    # the relative "metrics.jsonl", which resolves correctly against cwd in
    # both subprocess mode (cwd=workspace) and container mode (the image's
    # -w /workspace) — an absolute host path here would point nowhere
    # inside a container, which only ever sees the workspace at /workspace.
    # A token for this launch, nowhere else the sandbox can read. Written before
    # resolve_launch, which may hand the workspace to the sandbox's user.
    token = secrets.token_hex(16).encode()
    (workspace / WAITING_FILE).write_bytes(token)
    try:
        launch = sandbox_runner.resolve_launch(
            workspace, [sys.executable, "train.py"], {"PYTHONUNBUFFERED": "1"}
        )
    except sandbox_runner.SandboxUnavailable as exc:
        await _record_failure(sessions, run_id, "sandbox_unavailable", str(exc))
        return "sandbox_unavailable"
    limit = get_settings().training_max_seconds
    process = await asyncio.create_subprocess_exec(
        *launch.argv,
        cwd=launch.cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=launch.env(),
    )
    loop = asyncio.get_running_loop()
    # Behind the broker the process may only be waiting for a sandbox slot: the
    # clock then starts when the trainer is seen to run.
    deadline = loop.time() + limit if limit and launch.broker_socket is None else None
    pumps: list[asyncio.Task[None]] = []
    writer: asyncio.Task[None] | None = None
    # (stream, line), then None once nothing more will come
    backlog: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue(LOG_BACKLOG_LINES)

    async def finish_log(writer: asyncio.Task[None]) -> None:
        await backlog.put(None)
        await asyncio.shield(writer)  # a cancel must not drop lines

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
        progress: bytes | None = None
        stdout_lines: deque[str] = deque(maxlen=LOG_TAIL_FOR_FAILURE)
        stderr_lines: deque[str] = deque(maxlen=LOG_TAIL_FOR_FAILURE)
        lines_read = 0
        pipes: list[_Pipe] = []

        async def pump(pipe: _Pipe, name: str, tail: deque[str]) -> None:
            nonlocal lines_read
            async for line in _log_lines(pipe):
                tail.append(line)
                lines_read += 1
                pipe.blocked = backlog.full()
                await backlog.put((name, line))
                pipe.blocked = False

        writer = asyncio.create_task(_store_logs(sessions, ctx, run_id, backlog, log_seq))
        for stream, name, kept in (
            (process.stdout, "stdout", stdout_lines),
            (process.stderr, "stderr", stderr_lines),
        ):
            if stream is not None:
                pipes.append(_Pipe(stream))
                pumps.append(asyncio.create_task(pump(pipes[-1], name, kept)))

        cancelled = timed_out = False
        while True:
            metrics_offset = await _ingest_metrics(
                sessions, ctx, run_id, workspace, metrics_offset
            )
            progress = await _publish_progress(ctx, run_id, workspace, progress)
            for task in pumps:
                if task.done():
                    task.result()  # nobody reading a pipe would hang the trainer
            if process.returncode is not None:
                break
            if await ctx.is_cancelled():
                cancelled = True
                await sandbox_runner.stop(process, launch)
                break
            if limit and deadline is None and not _still_waiting(workspace, token):
                deadline = loop.time() + limit
            # One that exited by itself keeps its own result.
            if deadline is not None and loop.time() >= deadline and process.returncode is None:
                timed_out = True
                await sandbox_runner.stop(process, launch)
                break
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), timeout=POLL_SECONDS)

        await process.wait()
        exited = checked = loop.time()
        reading = 0.0
        lines_at_exit = lines_read
        left = set(pumps)
        while left:
            done, left = await asyncio.wait(left, timeout=min(DRAIN_IDLE_SECONDS / 4, 1.0))
            for task in done:
                task.result()
            now = loop.time()
            if not any(pipe.blocked for pipe in pipes):
                reading += now - checked
            checked = now
            too_much = (
                reading > DRAIN_MAX_SECONDS or lines_read - lines_at_exit > DRAIN_MAX_LINES
            )
            for pipe, task in zip(pipes, pumps, strict=True):
                if task.done() or pipe.closed:
                    continue
                since = pipe.silent_since
                if too_much or (
                    since is not None and now - max(since, exited) >= DRAIN_IDLE_SECONDS
                ):
                    logger.warning(
                        "run %s: output pipe still open after the trainer exited", run_id
                    )
                    pipe.close()
        await finish_log(writer)
        await _ingest_metrics(sessions, ctx, run_id, workspace, metrics_offset)
    except BaseException:
        # Whatever went wrong, the trainer must not outlive its handler.
        await sandbox_runner.stop(process, launch)
        await process.wait()
        # A failed pump ends this at once; otherwise let the last output in.
        if pumps:
            await asyncio.wait(pumps, timeout=10, return_when=asyncio.FIRST_EXCEPTION)
        for task in pumps:
            task.cancel()
        await asyncio.gather(*pumps, return_exceptions=True)
        if writer is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(finish_log(writer), timeout=10)
            writer.cancel()  # still storing after that: the database is stuck
            await asyncio.gather(writer, return_exceptions=True)
        raise

    if cancelled:
        return "cancelled"
    if timed_out:
        return TIME_LIMIT
    if process.returncode != 0:
        unavailable = sandbox_runner.launch_failure(
            launch, process.returncode or 0, "\n".join(stderr_lines)
        )
        if unavailable:
            await _record_failure(sessions, run_id, "sandbox_unavailable", unavailable)
            return "sandbox_unavailable"
        # Preserve the tail for the failure record (FR-9.1 capture).
        tail = list(stderr_lines or stdout_lines)
        async with sessions() as session:
            await session.execute(
                update(Run)
                .where(Run.id == run_id, Run.status.in_(_MAY_FOLLOW[RunStatus.failed]))
                .values(failure={"exit_code": process.returncode, "tail": tail})
            )
            await session.commit()
    return process.returncode or 0


def _still_waiting(workspace: Path, token: bytes) -> bool:
    """Whether the trainer is still queued, which only the untouched file says.
    Sandboxed code can delete or change it: that only starts the clock."""
    try:
        raw = sandbox_runner.read_output(workspace, WAITING_FILE, max_bytes=len(token))
    except sandbox_runner.UnsafeWorkspaceFile:
        return False
    return raw == token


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
        # Whole lines only: a half-written one is counted once it is finished.
        return [] if raw is None else raw.decode("utf-8", errors="replace").split("\n")[:-1]

    lines = await asyncio.to_thread(_read_lines)
    if not lines:
        return offset
    new = lines[offset:]
    if not new:
        return offset
    # Keyed: a resume that replays or repeats an epoch overwrites it.
    rows: dict[tuple[MetricSplit, str, int], dict[str, Any]] = {}
    points: list[dict[str, Any]] = []
    for line in new:
        try:
            item = json.loads(line)
            split, name = MetricSplit(item["split"]), str(item["name"])[:64]
            step, value = int(item["step"]), float(item["value"])
            if not math.isfinite(value):
                continue  # NaN cannot be published or served as JSON
            rows[(split, name, step)] = {
                "run_id": run_id, "split": split, "name": name, "step": step, "value": value
            }
            points.append(item)
        except (ValueError, KeyError, TypeError):
            continue
    if rows:
        async with sessions() as session:
            statement = insert(RunMetric)
            await session.execute(
                statement.on_conflict_do_update(
                    index_elements=["run_id", "split", "name", "step"],
                    set_={"value": statement.excluded["value"]},
                ),
                list(rows.values()),
            )
            await session.commit()
        if ctx.project_id is not None:
            await publish(
                project_channel(ctx.project_id),
                "run.metrics",
                {"run_id": str(run_id), "points": points},
            )
    return len(lines)


async def _publish_progress(
    ctx: JobContext, run_id: uuid.UUID, workspace: Path, last: bytes | None
) -> bytes | None:
    """Announces the trainer's position in its epoch if it has changed, and
    returns what was read. Nothing is stored: a page that was not open misses it."""
    try:
        raw = await asyncio.to_thread(
            sandbox_runner.read_output, workspace, PROGRESS_FILE, max_bytes=PROGRESS_MAX_BYTES
        )
    except sandbox_runner.UnsafeWorkspaceFile:
        return last  # only the live view: not worth the run
    if raw is None or raw == last:
        return last
    point = _progress_point(raw)
    if point is not None and ctx.project_id is not None:
        announce = publish(
            project_channel(ctx.project_id), "run.progress", {"run_id": str(run_id), **point}
        )
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(announce, PROGRESS_PUBLISH_SECONDS)
    return raw


def _finite(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("not a finite number")
    return number


def _progress_point(raw: bytes) -> dict[str, Any] | None:
    """The fields of a progress file, or None if it is not one. Sandboxed code
    can write anything there, and a poll can land halfway through a write."""
    try:
        item = json.loads(raw)
        point: dict[str, Any] = {key: int(item[key]) for key in ("epoch", "step", "steps")}
        if not all(0 <= count <= PROGRESS_MAX_COUNT for count in point.values()):
            return None
        for key in ("samples_per_second", "eta_seconds"):
            point[key] = _finite(item[key])
        point["loss"] = None if item["loss"] is None else _finite(item["loss"])
        if "gpu_utilization" in item:
            point["gpu_utilization"] = _finite(item["gpu_utilization"])
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return None
    return point


async def _store_logs(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    run_id: uuid.UUID,
    backlog: "asyncio.Queue[tuple[str, str] | None]",
    seq: int,
) -> None:
    """Number and store the backlog in batches, until it yields None. Never
    stops on a failed write: the readers would fill up and stall the trainer.
    Past LOG_MAX_LINES the backlog is still taken, and dropped."""
    lost: Counter[str] = Counter()
    ended = False
    over: dict[str, Any] | None = None  # the marker, in the first dropped line's place
    noted = False
    while not ended:
        item = await backlog.get()
        if item is not None and seq <= LOG_MAX_LINES and backlog.qsize() < LOG_BATCH_LINES - 1:
            await asyncio.sleep(LOG_BATCH_SECONDS)  # let a batch build up
        rows: list[dict[str, Any]] = []
        while True:
            if item is None:
                ended = True
                break
            seq += 1
            if seq <= LOG_MAX_LINES:
                rows.append({"run_id": run_id, "seq": seq, "stream": item[0], "line": item[1]})
            elif over is None:
                marker = (f"[log limit of {LOG_MAX_LINES} lines reached: "
                          "further output is not stored]")
                over = {"run_id": run_id, "seq": seq, "stream": item[0], "line": marker}
            if len(rows) >= LOG_BATCH_LINES or backlog.empty():
                break
            item = backlog.get_nowait()
        if rows:
            try:
                await _append_log(sessions, ctx, run_id, rows)
            except Exception:  # noqa: BLE001
                if not lost:
                    logger.warning("could not log output of run %s", run_id, exc_info=True)
                lost.update(row["stream"] for row in rows)
        if over is not None and not noted:
            noted = await _note_log_limit(sessions, ctx, run_id, over)
    if over is not None and not (noted or await _note_log_limit(sessions, ctx, run_id, over)):
        logger.warning("run %s: the log limit was reached but could not be noted", run_id)
    for name, count in lost.items():
        logger.warning("run %s: %d %s lines were not logged", run_id, count, name)


async def _note_log_limit(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    run_id: uuid.UUID,
    row: dict[str, Any],
) -> bool:
    """Stores the line saying the log is full, unless an earlier launch already
    did. False if it could not, to be tried again."""
    try:
        async with sessions() as session:
            said = await session.scalar(
                select(RunLog.seq)
                .where(RunLog.run_id == run_id, RunLog.seq > LOG_MAX_LINES,
                       RunLog.line == row["line"])
                .limit(1)
            )
        if said is None:
            await _append_log(sessions, ctx, run_id, [row])
    except Exception:  # noqa: BLE001
        return False
    return True


async def _append_log(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    run_id: uuid.UUID,
    rows: list[dict[str, Any]],
) -> None:
    async with sessions() as session:
        await session.execute(insert(RunLog), rows)
        await session.commit()
    if ctx.project_id is None:
        return
    channel = project_channel(ctx.project_id)

    async def announce() -> None:
        for row in rows:
            await publish(
                channel,
                "run.log",
                {"run_id": str(run_id), "seq": row["seq"], "stream": row["stream"],
                 "line": row["line"][:500]},
            )

    with contextlib.suppress(TimeoutError):  # stored: only the live view misses out
        await asyncio.wait_for(announce(), LOG_PUBLISH_SECONDS)


def _not_json(constant: str) -> float:
    raise ValueError(f"{constant} cannot be stored")  # JSONB takes no NaN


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
                best = json.loads(summary, parse_constant=_not_json)["best"]
            except (ValueError, KeyError):
                best = None
        copies: dict[str, Path] = {}
        # Uploaded in this order, and a worker can die between any two.
        # last.pt is what makes a run resumable (_resume_state), so what a
        # resume needs goes first; optimizer.pt holds the best weights and
        # rewrites best.pt from them, so it goes ahead of best.pt.
        for name in ("vocab.json", "audio_features.json", "optimizer.pt", "best.pt", "last.pt"):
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
                size = artifact_file.stat().st_size
                # One row for one object, or the quota counts it at every pause.
                existing = await session.scalar(
                    select(Artifact)
                    .where(Artifact.run_id == run_id, Artifact.storage_key == key)
                    .limit(1)
                )
                if existing is not None:
                    existing.size_bytes = size
                    continue
                session.add(
                    Artifact(
                        project_id=run.project_id,
                        run_id=run_id,
                        kind=kinds.get(name, "checkpoint"),
                        storage_key=key,
                        size_bytes=size,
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
    only_from: tuple[RunStatus, ...] | None = None,
    **columns: Any,
) -> bool:
    """False, and nothing said, if the run has moved on (_MAY_FOLLOW, or the
    narrower `only_from`). `columns` are written by the same update."""
    values: dict[str, Any] = {"status": status, **columns}
    if status == RunStatus.running:
        values["started_at"] = datetime.now(UTC)
    if status in (RunStatus.succeeded, RunStatus.failed, RunStatus.stopped):
        values["finished_at"] = datetime.now(UTC)
    async with sessions() as session:
        moved = await session.execute(
            update(Run)
            .where(Run.id == run_id, Run.status.in_(only_from or _MAY_FOLLOW[status]))
            .values(**values)
        )
        await session.commit()
    if not getattr(moved, "rowcount", 0):
        return False
    if ctx.project_id is not None:
        await publish(
            project_channel(ctx.project_id),
            "run.status",
            {"run_id": str(run_id), "status": status.value},
        )
    return True


async def _fail(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    run_id: uuid.UUID,
    exit_code: int | str,
) -> None:
    if not await _set_status(sessions, ctx, run_id, RunStatus.failed):
        return
    async with sessions() as session:
        run = await session.get(Run, run_id)
        if run is not None and run.failure is None:
            run.failure = {"exit_code": exit_code}
            session.add(run)
            await session.commit()

    if exit_code in ("sandbox_unavailable", PRETRAINED_UNAVAILABLE):
        return  # the platform's fault: nothing in the run to diagnose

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


async def _time_out(
    sessions: async_sessionmaker[AsyncSession], ctx: JobContext, run_id: uuid.UUID
) -> bool:
    """Fails a run whose trainer used up its time. False if it was paused or
    stopped meanwhile, which stands. No diagnosis: the code did nothing wrong."""
    message = (
        f"training reached the time limit of {get_settings().training_max_seconds} seconds "
        "(STUDIO_TRAINING_MAX_SECONDS) and was stopped"
    )
    columns: dict[str, Any] = {"failure": {"exit_code": TIME_LIMIT, "tail": [message]}}
    # The trainer writes its summary at the end only, so the metrics say what
    # best.pt scored.
    if best := await _known_best(sessions, run_id):
        columns["best_metric"] = best
    return await _set_status(
        sessions, ctx, run_id, RunStatus.failed,
        only_from=(RunStatus.starting, RunStatus.running), **columns,
    )


async def get_run_failure(session: AsyncSession, run_id: uuid.UUID) -> dict[str, Any] | None:
    return await session.scalar(select(Run.failure).where(Run.id == run_id))
