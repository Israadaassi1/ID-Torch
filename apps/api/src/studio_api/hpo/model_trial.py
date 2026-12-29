"""One sweep trial on the user's own model: the normal trainer, run through the
sandbox in a throwaway workspace. User code is never imported into the worker.

Nothing from a trial is kept: its checkpoints and logs go with the workspace.
To get the weights of a configuration, promote it to a run."""

import asyncio
import contextlib
import json
import math
import shutil
import sys
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import sandbox_runner
from studio_api.errors import ApiError
from studio_api.jobs.runtime import JobContext
from studio_api.models import MlModel, ModelTask, ModelVersion
from studio_api.training.executor import POLL_SECONDS, write_workspace

_STDERR_KEPT = 4096
_REASON_LENGTH = 300


class TrialFailed(Exception):
    """The trainer crashed or diverged; the message is the trial's reason."""


class TrialCancelled(Exception):
    """The sweep's job was cancelled while this trial was training."""


async def project_model_version(
    session: AsyncSession, model_version_id: uuid.UUID, project_id: uuid.UUID
) -> tuple[ModelVersion, MlModel]:
    """A sweep may only train a model version of its own project."""
    version = await session.get(ModelVersion, model_version_id)
    model = None if version is None else await session.get(MlModel, version.ml_model_id)
    if version is None or model is None or model.project_id != project_id:
        raise ApiError("resource.not_found", "Model version not found.", 404)
    return version, model


def trainer_task(model: MlModel) -> str:
    """RunConfig.task for this model."""
    return "regression" if model.task == ModelTask.tabular_regression else "classification"


@dataclass
class TrialSetup:
    """What every trial of one study shares."""

    files: dict[str, str]  # the model version's code snapshot
    script: str
    config: dict[str, Any]  # a normal run's, before the trial's parameters
    data_dir: Path  # downloaded once; each trial gets its own copy
    metric: str  # "val_loss" or "val_accuracy"


async def run_trial(
    ctx: JobContext, trial: Any, setup: TrialSetup, params: dict[str, Any]
) -> float:
    """Trains once and returns the best epoch's metric, as a run would report."""
    import optuna

    with sandbox_runner.workspace() as workspace:
        write_workspace(workspace, setup.files, setup.script, {**setup.config, **params})
        await asyncio.to_thread(shutil.copytree, setup.data_dir, workspace, dirs_exist_ok=True)
        launch = sandbox_runner.resolve_launch(
            workspace, [sys.executable, "train.py"], {"PYTHONUNBUFFERED": "1"}
        )
        process = await asyncio.create_subprocess_exec(
            *launch.argv,
            cwd=launch.cwd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            env=launch.env(),
        )
        stderr = bytearray()
        drain = asyncio.create_task(_keep_tail(process.stderr, stderr))
        values: list[float] = []
        seen = 0
        try:
            while True:
                exited = process.returncode is not None
                lines = await asyncio.to_thread(_metric_lines, workspace)
                for step, value in _validation_values(lines[seen:], setup.metric):
                    if not math.isfinite(value):
                        raise TrialFailed(
                            f"training diverged: {setup.metric} was {value} at epoch {step}"
                        )
                    values.append(value)
                    trial.report(value, step)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                seen = len(lines)
                if exited:
                    break
                if await ctx.is_cancelled():
                    raise TrialCancelled()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(process.wait(), timeout=POLL_SECONDS)
        finally:
            # Pruned, cancelled, diverged or an error: stop the training now.
            if process.returncode is None:
                await sandbox_runner.stop(process, launch)
            await process.wait()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(drain, timeout=10)

        if process.returncode != 0:
            unavailable = sandbox_runner.launch_failure(
                launch, process.returncode or 0, stderr.decode(errors="replace")
            )
            if unavailable:
                raise sandbox_runner.SandboxUnavailable(unavailable)
            raise TrialFailed(_reason(stderr, process.returncode or -1))
        if not values:
            raise TrialFailed(f"the trainer reported no {setup.metric}")
        return min(values) if setup.metric == "val_loss" else max(values)


async def _keep_tail(stream: asyncio.StreamReader | None, tail: bytearray) -> None:
    """Read everything, so a chatty trainer never blocks on a full pipe."""
    assert stream is not None
    while chunk := await stream.read(65536):
        tail += chunk
        del tail[:-_STDERR_KEPT]


def _reason(stderr: bytearray, returncode: int) -> str:
    lines = [
        line
        for line in stderr.decode(errors="replace").splitlines()
        # The docker client ends its own errors with this hint.
        if line.strip() and not line.startswith("Run 'docker run")
    ]
    # The last line of a traceback, or the trainer's own SystemExit message.
    return lines[-1].strip()[:_REASON_LENGTH] if lines else f"trainer exited with {returncode}"


def _metric_lines(workspace: Path) -> list[str]:
    raw = sandbox_runner.read_output(workspace, "metrics.jsonl")
    if raw is None:
        return []
    # Only whole lines: a poll can land in the middle of one being written.
    return raw[: raw.rfind(b"\n") + 1].decode("utf-8", errors="replace").splitlines()


def _validation_values(lines: list[str], metric: str) -> Iterator[tuple[int, float]]:
    name = metric.removeprefix("val_")
    for line in lines:
        try:
            item = json.loads(line)
            if item["split"] == "val" and item["name"] == name:
                yield int(item["step"]), float(item["value"])
        except (ValueError, KeyError, TypeError, OverflowError):
            continue  # sandboxed code wrote it: anything can be in there
