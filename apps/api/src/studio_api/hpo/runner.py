"""HPO study runner (FR-10). Optuna searches the space; each trial trains the
study's model version with the real trainer (hpo/model_trial.py) or, without
one, a lightweight in-process MLP on the dataset CSV. The objective is
validation accuracy when maximizing and validation loss when minimizing. TPE
(default), random, or grid, with an optional AI recommendation of the best
config. Trials are saved and announced one by one as they finish."""

import asyncio
import logging
import math
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api import quotas
from studio_api.agent import llm_client
from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.hpo.model_trial import (
    TrialCancelled,
    TrialFailed,
    TrialSetup,
    project_model_version,
    run_trial,
    trainer_task,
)
from studio_api.jobs.runtime import JobCancelled, JobContext, job_handler
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import (
    Dataset,
    DatasetVersion,
    HpoStudy,
    HpoTrial,
    Job,
    JobStatus,
    StudyStatus,
    TrialState,
)
from studio_api.sandbox_runner import SandboxUnavailable
from studio_api.storage import service as storage
from studio_api.training.executor import fetch_training_data, trainer_inputs

logger = logging.getLogger("studio.hpo")

DEFAULT_SEARCH_SPACE: dict[str, Any] = {
    "lr": {"type": "loguniform", "low": 1e-4, "high": 1e-1},
    "hidden_dim": {"type": "categorical", "choices": [16, 32, 64, 128]},
    "epochs": {"type": "int", "low": 5, "high": 25},
}

# The stand-in's hidden_dim means nothing to a user's model.
DEFAULT_MODEL_SEARCH_SPACE: dict[str, Any] = {
    name: DEFAULT_SEARCH_SPACE[name] for name in ("lr", "epochs")
}
# Parameters a trial understands. All but hidden_dim are RunConfig fields.
STAND_IN_PARAMETERS = ("lr", "epochs", "batch_size", "hidden_dim")
MODEL_PARAMETERS = ("lr", "epochs", "batch_size")
INTEGER_PARAMETERS = ("epochs", "batch_size", "hidden_dim")
MAX_HIDDEN_DIM = 4096
# Far beyond anything trainable, and small enough for every float conversion.
MAX_BOUND = 1e12

# Grid search needs a finite set of values, so each numeric range is reduced to
# this many evenly spaced points (log-spaced for loguniform). max_trials still
# caps the sweep, so it may visit only part of the grid.
GRID_POINTS = 3
# Optuna materialises the whole grid in memory before the first trial.
MAX_GRID_SIZE = 10_000
# The Tune page (apps/web .../tune/page.tsx) tells a cancelled sweep by this start of summary_md.
CANCELLED_PREFIX = "Sweep cancelled"


class HpoRecommendation(BaseModel):
    summary: str = Field(description="2-3 sentences on what the sweep found")
    recommended_config: dict[str, Any] = Field(description="The best hyperparameters")


SYSTEM_PROMPT = """You are an ML optimization analyst inside ID-Torch. Summarize \
a completed hyperparameter sweep and recommend a config, grounded strictly in the trial \
results provided. Do not invent trials or values."""


def metric_for(direction: str) -> str:
    """The quantity a study optimizes, stored as objective["metric"].

    Studies created before this existed say "val_accuracy" even when their
    direction is "minimize". That label is accurate: those sweeps really did
    minimize accuracy, so their values are accuracies and their "best" trial is
    the worst one. They are left as they are (see promote.picked_worst_trial)."""
    return "val_loss" if direction == "minimize" else "val_accuracy"


async def _summarize(
    sessions: async_sessionmaker[AsyncSession],
    project_id: uuid.UUID,
    direction: str,
    trials: list[dict[str, Any]],
) -> str | None:
    """The AI's reading of a finished sweep, or None without a key or quota."""
    async with sessions() as session:
        quota_ok = await quotas.ai_quota_ok(session, project_id)
    if not (llm_client.is_configured() and quota_ok):
        return None
    rec, usage = await llm_client.generate_structured(
        HpoRecommendation,
        system=SYSTEM_PROMPT,
        user_content=(
            f"Objective: {direction} {study_objective(direction)} "
            f"({metric_for(direction)}). Trials:\n"
            + "\n".join(
                f"#{t['number']}: {t['params']} -> {t['value']} ({t['state']})" for t in trials
            )
        ),
    )
    async with sessions() as session:
        await llm_client.record_usage(session, usage, "hpo_summary", project_id=project_id)
    return f"**{rec.summary}**"


def study_objective(direction: str) -> str:
    return "validation accuracy" if direction == "maximize" else "validation loss"


def _is_number(value: Any) -> bool:
    # The comparison is exact for huge ints (math.isfinite overflows on them)
    # and false for inf and NaN.
    return (
        isinstance(value, int | float) and not isinstance(value, bool) and abs(value) <= MAX_BOUND
    )


def _spec_problem(spec: Any) -> str | None:
    if not isinstance(spec, dict):
        return "must be an object with a 'type'"
    kind = spec.get("type")
    if kind == "categorical":
        choices = spec.get("choices")
        if not isinstance(choices, list) or not choices:
            return "needs a non-empty 'choices' list"
        if not all(c is None or isinstance(c, str | bool) or _is_number(c) for c in choices):
            return f"choices must be strings, booleans, null or numbers up to {MAX_BOUND:g}"
        return None
    if kind not in ("loguniform", "uniform", "int"):
        return "has an unknown 'type' (use loguniform, uniform, int or categorical)"
    low, high = spec.get("low"), spec.get("high")
    if low is None or high is None or not (_is_number(low) and _is_number(high)):
        return f"needs finite numbers up to {MAX_BOUND:g} for 'low' and 'high'"
    if kind == "int" and not (isinstance(low, int) and isinstance(high, int)):
        return "needs whole numbers for 'low' and 'high'"
    if low >= high:
        return "needs 'low' below 'high'"
    if kind == "loguniform" and low <= 0:
        return "needs 'low' above 0 for a log scale"
    return None


def _training_problem(name: str, spec: dict[str, Any]) -> str | None:
    """Why the trainer (or the promoted run) would refuse this parameter's values."""
    from studio_api.runs.router import RunConfig

    categorical = spec["type"] == "categorical"
    values = spec["choices"] if categorical else [spec["low"], spec["high"]]
    if name in INTEGER_PARAMETERS:
        if spec["type"] not in ("int", "categorical") or not all(
            _is_number(v) and isinstance(v, int) for v in values
        ):
            return "needs type 'int' or 'categorical' with whole numbers"
    elif not all(_is_number(v) for v in values):
        return "needs numbers"
    for value in values:
        if name == "hidden_dim":
            if not 1 <= value <= MAX_HIDDEN_DIM:
                return f"must be between 1 and {MAX_HIDDEN_DIM}"
            continue
        try:
            RunConfig.model_validate({name: value})
        except ValidationError as exc:
            return f"value {value!r} is out of range: {exc.errors()[0]['msg']}"
    return None


def validate_search_space(search_space: Any, algorithm: str, *, on_model: bool = False) -> None:
    """Shared by the create endpoint and the agent tool, so a typo is a 422
    now rather than a failed background job (or a silently ignored
    parameter) later."""
    if not isinstance(search_space, dict) or not search_space:
        raise ApiError("validation.failed", "Search space needs at least one parameter.", 422)
    allowed = MODEL_PARAMETERS if on_model else STAND_IN_PARAMETERS
    for name, spec in search_space.items():
        if name not in allowed:
            raise ApiError(
                "validation.failed",
                f"Search space parameter {name!r} would have no effect; allowed: "
                f"{', '.join(allowed)}.",
                422,
                {"parameter": name},
            )
        problem = _spec_problem(spec) or _training_problem(name, spec)
        if problem:
            raise ApiError(
                "validation.failed",
                f"Search space parameter {name!r} {problem}.",
                422,
                {"parameter": name},
            )
    if algorithm == "grid":
        size = math.prod(
            len(spec["choices"]) if spec["type"] == "categorical" else GRID_POINTS
            for spec in search_space.values()
        )
        if size > MAX_GRID_SIZE:
            raise ApiError(
                "validation.failed",
                f"This search space makes a grid of {size} combinations (limit "
                f"{MAX_GRID_SIZE}); use tpe or random, or fewer parameters.",
                422,
            )


async def check_study_model(
    session: AsyncSession, model_version_id: uuid.UUID, project_id: uuid.UUID, direction: str
) -> None:
    """Shared by the create endpoint and the agent tool: what run creation
    checks. Trials are not runs, so they don't add to the training minutes the
    quota counts; a sweep is only refused once runs have used them up."""
    _version, model = await project_model_version(session, model_version_id, project_id)
    if direction == "maximize" and trainer_task(model) == "regression":
        raise ApiError(
            "validation.failed",
            "A regression model has no validation accuracy to maximize; use 'minimize'.",
            422,
        )
    await quotas.check_training_quota(session, project_id)


async def launch_study(session: AsyncSession, study: HpoStudy, actor_id: uuid.UUID) -> None:
    """Saves a checked study, queues its job and announces it. The one way in,
    for the create endpoint and the agent tool."""
    from studio_api.jobs import service as jobs_service

    session.add(study)
    await session.commit()
    await session.refresh(study)
    job = await jobs_service.enqueue_job(
        session,
        "training.hpo_study",
        {"study_id": str(study.id)},
        project_id=study.project_id,
        created_by=actor_id,
    )
    study.job_id = job.id
    session.add(study)
    await session.commit()
    await session.refresh(study)
    # After job_id is saved: the page refetches on this and offers Cancel.
    await emit(
        None,
        event="hpo.created",
        project_id=study.project_id,
        payload={"study_id": str(study.id)},
        record_activity=False,
    )


async def visible_status(
    session: AsyncSession, study: HpoStudy
) -> tuple[StudyStatus, str | None]:
    """The (status, summary_md) to show. A job cancelled before a worker picked
    it up never runs its handler, so nothing else would ever move the study on
    from "queued"."""
    if study.status == StudyStatus.queued and study.job_id is not None:
        job = await session.get(Job, study.job_id)
        if job is not None and job.status == JobStatus.cancelled:
            return StudyStatus.failed, f"{CANCELLED_PREFIX} before it started."
    return study.status, study.summary_md


@job_handler("training.hpo_study")
async def run_study(ctx: JobContext) -> None:
    from studio_api.datasets.ingest import _sessions

    study_id = uuid.UUID(str(ctx.args["study_id"]))
    engine, sessions = _sessions()
    try:
        failure = await _run(ctx, sessions, study_id)
    except JobCancelled:
        raise  # the job runtime owns the cancelled status
    except Exception as exc:  # noqa: BLE001 — record failure on the study
        failure = _db_text(f"{type(exc).__name__}: {exc}")
        async with sessions() as session:
            study = await session.get(HpoStudy, study_id)
            if study is not None:
                study.status = StudyStatus.failed
                study.summary_md = f"Study failed: {failure}"
                session.add(study)
                await session.commit()
                await _announce_end(study)
    finally:
        await engine.dispose()
    if failure is not None:
        # The study is already recorded and announced; this fails the job too.
        # "from None": the original message may hold bytes the job row refuses.
        raise StudyFailed(failure) from None


class StudyFailed(Exception):
    """The sweep ended without a result; the job fails with the reason."""


def _db_text(text: str) -> str:
    """Trainer output and library errors can carry NUL, which Postgres refuses."""
    return text.replace("\x00", "")


async def _announce_end(study: HpoStudy) -> None:
    await emit(
        None,
        event="hpo.failed" if study.status == StudyStatus.failed else "hpo.completed",
        project_id=study.project_id,
        payload={"study_id": str(study.id), "best_value": study.best_value},
        record_activity=False,
    )


async def _run(
    ctx: JobContext, sessions: async_sessionmaker[AsyncSession], study_id: uuid.UUID
) -> str | None:
    """Returns why the study failed, or None if it did not."""
    async with sessions() as session:
        study = await session.get(HpoStudy, study_id)
        if study is None or study.status in (StudyStatus.completed, StudyStatus.failed):
            return None
        if await ctx.is_cancelled():
            raise JobCancelled()
        direction = study.objective.get("direction", "maximize")
        # A redelivered job starts over: the samplers are seeded, and keeping
        # the dead attempt's rows would duplicate trial numbers.
        await session.execute(delete(HpoTrial).where(HpoTrial.study_id == study_id))
        study.status = StudyStatus.running
        study.objective = {**study.objective, "metric": metric_for(direction)}
        study.best_params = None
        study.best_value = None
        study.summary_md = None
        session.add(study)
        await session.commit()
        dataset_version = await session.get(DatasetVersion, study.dataset_version_id)
        assert dataset_version is not None
        # Studies queued before create_study checked this can point elsewhere.
        dataset = await session.get(Dataset, dataset_version.dataset_id)
        if dataset is None or dataset.project_id != study.project_id:
            raise ApiError("resource.not_found", "Dataset version not found.", 404)
        search_space = dict(study.search_space)
        pruner_name = study.objective.get("pruner", "none")
        max_trials = study.max_trials
        algorithm = study.algorithm
        label_column = study.label_column
        project_id = study.project_id
        on_model = None
        if study.model_version_id is not None:
            on_model = await project_model_version(session, study.model_version_id, project_id)
        modality = dataset.modality

    csv_text = "" if on_model else await _load_csv(dataset_version)

    total = max_trials
    if algorithm == "grid":
        total = min(max_trials, math.prod(len(v) for v in _grid(search_space).values()))
    trials_out: list[dict[str, Any]] = []
    cancelled = False

    async def save_trial(record: dict[str, Any]) -> bool:
        """Persists and announces one finished trial; True stops the sweep."""
        nonlocal cancelled
        async with sessions() as session:
            session.add(
                HpoTrial(
                    study_id=study_id,
                    number=record["number"],
                    params=record["params"],
                    value=record["value"],
                    state=TrialState(record["state"]),
                    reason=(record["error"] or "")[:500] or None
                    if record["state"] == "failed"
                    else None,
                )
            )
            study = await session.get(HpoStudy, study_id)
            assert study is not None
            value = record["value"]
            if record["state"] == "complete" and (
                study.best_value is None
                or (value < study.best_value if direction == "minimize"
                    else value > study.best_value)
            ):
                study.best_params = record["params"]
                study.best_value = value
            await session.commit()
        # Only after the commit: the page refetches as soon as it hears this.
        await emit(
            None,
            event="hpo.trial_completed",
            project_id=project_id,
            payload={
                "study_id": str(study_id),
                "number": record["number"],
                "value": record["value"],
                "state": record["state"],
            },
            record_activity=False,
        )
        await ctx.report_progress(len(trials_out) / total)
        cancelled = await ctx.is_cancelled()
        return cancelled

    loop = asyncio.get_running_loop()

    def on_trial(record: dict[str, Any]) -> bool:
        # Called from the Optuna thread. Waiting for the result keeps trials
        # in order and lets a database error end the sweep.
        return asyncio.run_coroutine_threadsafe(save_trial(record), loop).result()

    async def optimize(
        evaluate: Callable[[Any, dict[str, Any]], float] | None,
    ) -> dict[str, Any] | None:
        # Optuna runs synchronously, so it gets a thread of its own.
        return await asyncio.to_thread(
            _optimize, csv_text, label_column, search_space, direction, max_trials,
            algorithm, pruner_name, trials_out, on_trial, evaluate=evaluate,
        )

    if on_model is None:
        best = await optimize(None)
    else:
        from studio_api.runs.router import RunConfig

        version, model = on_model
        config = RunConfig(label_column=label_column, task=trainer_task(model)).model_dump()
        config["seed"] = 42  # a run's default, so that promoting reproduces a trial
        script = trainer_inputs(version, dataset_version, modality, config)
        files = await load_snapshot(version.code_snapshot_key)

        with tempfile.TemporaryDirectory() as data_dir:
            await fetch_training_data(dataset_version, modality, Path(data_dir))
            setup = TrialSetup(files, script, config, Path(data_dir), metric_for(direction))

            def evaluate(trial: Any, params: dict[str, Any]) -> float:
                nonlocal cancelled
                future = asyncio.run_coroutine_threadsafe(
                    run_trial(ctx, trial, setup, params), loop
                )
                try:
                    return future.result()
                except TrialCancelled:
                    cancelled = True
                    raise

            best = await optimize(evaluate)

    summary_md: str | None = None
    if cancelled:
        summary_md = f"{CANCELLED_PREFIX} after {len(trials_out)} of {total} trials." + (
            " The best result is from those trials only." if best else ""
        )
    elif best is None:
        failed = [t for t in trials_out if t["state"] == "failed"]
        summary_md = (
            f"No trial completed: {len(failed)} failed and "
            f"{len(trials_out) - len(failed)} were pruned, so there is no best config."
        )
        errors = [t["error"] for t in failed if t["error"]]
        if errors:
            summary_md += f" Last error: {errors[-1]}"
    else:
        try:
            summary_md = await _summarize(sessions, project_id, direction, trials_out)
        except Exception as exc:  # noqa: BLE001 — the sweep itself succeeded
            logger.warning("HPO summary failed", exc_info=True)
            summary_md = f"The AI summary was unavailable ({type(exc).__name__})."

    async with sessions() as session:
        study = await session.get(HpoStudy, study_id)
        assert study is not None
        # A cancelled sweep with results counts as completed so that its best
        # trial can still be promoted; summary_md says it was cut short.
        study.status = StudyStatus.completed if best else StudyStatus.failed
        summary_md = _db_text(summary_md or "") or None
        study.summary_md = summary_md
        session.add(study)
        await session.commit()
        await _announce_end(study)

    if cancelled:
        raise JobCancelled()
    return None if best else summary_md


async def _load_csv(dataset_version: DatasetVersion) -> str:
    import tempfile
    from pathlib import Path

    keys = await storage.list_keys("datasets", dataset_version.storage_prefix)
    csv_keys = [k for k in keys if k.endswith(".csv")]
    if not csv_keys:
        raise ValueError("HPO v1 requires a tabular (CSV) dataset version")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "data.csv"
        await storage.download_to("datasets", csv_keys[0], str(local))
        return local.read_text(encoding="utf-8")


def _optimize(
    csv_text: str,
    label_column: str,
    search_space: dict[str, Any],
    direction: str,
    max_trials: int,
    algorithm: str,
    pruner_name: str,
    trials_out: list[dict[str, Any]],
    on_trial: Callable[[dict[str, Any]], bool] | None = None,
    *,
    evaluate: Callable[[Any, dict[str, Any]], float] | None = None,
) -> dict[str, Any] | None:
    """Synchronous Optuna optimization. Appends a record to trials_out as each
    trial finishes, hands it to on_trial (True stops the sweep), and returns
    the best {params, value}, or None if no trial completed. `evaluate` trains
    one trial; without it the stand-in MLP is trained on csv_text."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    train = evaluate or _stand_in(csv_text, label_column, direction)
    # Why no trial can run at all, once that is known.
    unavailable: list[str] = []

    def objective(trial: "optuna.Trial") -> float:
        try:
            params = _suggest(trial, search_space)
            value = train(trial, params)
            # Optuna would accept inf as a result (and even as the best one).
            if not math.isfinite(value):
                raise ValueError(f"training diverged: {metric_for(direction)} was {value}")
            return value
        except optuna.TrialPruned:
            raise
        except TrialCancelled:
            trial.set_user_attr("cancelled", True)
            raise
        except TrialFailed as exc:
            trial.set_user_attr("error", str(exc))
            raise
        except SandboxUnavailable as exc:
            unavailable.append(str(exc))
            raise
        except Exception as exc:
            trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
            raise

    def finished(study: "optuna.Study", trial: "optuna.trial.FrozenTrial") -> None:
        if unavailable:
            study.stop()  # the platform failed, not these parameters
            return
        if trial.user_attrs.get("cancelled"):
            study.stop()  # interrupted, not a result: leave it unrecorded
            return
        if trial.state == optuna.trial.TrialState.COMPLETE:
            state = "complete"
        elif trial.state == optuna.trial.TrialState.PRUNED:
            state = "pruned"
        else:
            state = "failed"
        # A pruned trial carries its last reported value, which can be a
        # diverged loss; inf/NaN would break the JSON sent to the browser.
        value = trial.value if trial.value is not None and math.isfinite(trial.value) else None
        record = {
            "number": trial.number,
            "params": trial.params,
            "value": value,
            "state": state,
            "error": _db_text(trial.user_attrs.get("error") or "") or None,
        }
        trials_out.append(record)
        if on_trial is not None and on_trial(record):
            study.stop()

    sampler = _sampler(algorithm, search_space)
    pruner = _pruner(pruner_name)
    study = optuna.create_study(direction=direction, sampler=sampler, pruner=pruner)
    # catch: one crashing trial is recorded as failed, the sweep carries on.
    study.optimize(objective, n_trials=max_trials, catch=(Exception,), callbacks=[finished])
    if unavailable:
        raise SandboxUnavailable(unavailable[0])

    if not any(t["state"] == "complete" for t in trials_out):
        return None  # study.best_trial raises in this case
    return {"params": study.best_params, "value": study.best_value}


def _stand_in(
    csv_text: str, label_column: str, direction: str
) -> Callable[[Any, dict[str, Any]], float]:
    """The objective of a study without a model version: a small MLP trained
    in this process on the CSV's numeric columns."""
    import io

    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    frame = pd.read_csv(io.StringIO(csv_text))
    if label_column not in frame.columns:
        raise ValueError(f"label column {label_column!r} not in dataset")
    features = frame.select_dtypes(include="number").drop(
        columns=[label_column], errors="ignore"
    )
    if features.empty:
        raise ValueError("no numeric feature columns for HPO")
    x = features.to_numpy(dtype="float32")
    y_raw = frame[label_column]
    classes = sorted(y_raw.unique())
    class_index = {c: i for i, c in enumerate(classes)}
    y = np.array([class_index[v] for v in y_raw], dtype="int64")

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y if len(classes) > 1 else None
    )

    def train(trial: Any, params: dict[str, Any]) -> float:
        return _train_eval(
            trial, x_train, y_train, x_val, y_val, len(classes), params,
            metric=metric_for(direction),
        )

    return train


def _grid(search_space: dict[str, Any]) -> dict[str, list[Any]]:
    """Every parameter's grid values: a categorical's choices, or GRID_POINTS
    points from low to high of a numeric range (fewer if ints collide)."""
    import numpy as np

    grid: dict[str, list[Any]] = {}
    for name, spec in search_space.items():
        kind = spec["type"]
        if kind == "categorical":
            grid[name] = list(spec["choices"])
            continue
        space = np.geomspace if kind == "loguniform" else np.linspace
        points = space(spec["low"], spec["high"], GRID_POINTS).tolist()
        if kind == "int":
            grid[name] = sorted({round(p) for p in points})
        else:
            grid[name] = [min(max(p, spec["low"]), spec["high"]) for p in points]
    return grid


def _sampler(algorithm: str, search_space: dict[str, Any]) -> Any:
    import optuna

    if algorithm == "random":
        return optuna.samplers.RandomSampler(seed=42)
    if algorithm == "grid":
        return optuna.samplers.GridSampler(_grid(search_space), seed=42)
    return optuna.samplers.TPESampler(seed=42)


def _pruner(name: str) -> Any:
    """R5.6: early-stop a trial whose per-epoch validation metric
    (reported by _train_eval) is already clearly behind its peers, instead
    of always running every trial to its full, independently-sampled
    epoch count."""
    import optuna

    if name == "median":
        return optuna.pruners.MedianPruner()
    if name == "asha":
        # Asynchronous Successive Halving — Optuna's own name for this
        # algorithm is SuccessiveHalvingPruner.
        return optuna.pruners.SuccessiveHalvingPruner()
    return optuna.pruners.NopPruner()


def _suggest(trial: Any, search_space: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, spec in search_space.items():
        kind = spec["type"]
        if kind == "loguniform":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=True)
        elif kind == "uniform":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"])
        elif kind == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"])
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:  # rows saved before validate_search_space existed
            raise ValueError(f"parameter {name!r} has unknown type {kind!r}")
    return params


def _train_eval(
    trial: Any,
    x_train: Any,
    y_train: Any,
    x_val: Any,
    y_val: Any,
    num_classes: int,
    params: dict[str, Any],
    *,
    metric: str,
) -> float:
    """Trains the stand-in MLP and returns the final epoch's `metric`."""
    import optuna
    import torch
    from torch import nn

    torch.manual_seed(42)
    hidden = int(params.get("hidden_dim", 32))
    lr = float(params.get("lr", 1e-3))
    epochs = int(params.get("epochs", 10))

    model = nn.Sequential(
        nn.Linear(x_train.shape[1], hidden),
        nn.ReLU(),
        nn.Linear(hidden, num_classes),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.tensor(x_train)
    yt = torch.tensor(y_train)
    xv = torch.tensor(x_val)

    yv = torch.tensor(y_val)

    score = math.nan  # zero epochs: nothing was measured, so the trial fails
    for epoch in range(epochs):
        model.train()
        # Full batch, in order, unless the sweep tunes batch_size.
        order = torch.randperm(len(xt)) if "batch_size" in params else torch.arange(len(xt))
        for batch in torch.split(order, int(params.get("batch_size", len(xt)))):
            optimizer.zero_grad()
            loss = loss_fn(model(xt[batch]), yt[batch])
            loss.backward()
            optimizer.step()

        # R5.6: report this epoch's validation metric so a median/ASHA
        # pruner can cut a trial that's already clearly behind its peers,
        # instead of always running every trial to its full epoch count.
        model.eval()
        with torch.no_grad():
            logits = model(xv)
        if metric == "val_loss":
            score = float(loss_fn(logits, yv))
        else:
            score = float((torch.argmax(logits, dim=-1) == yv).float().mean())
        trial.report(score, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return score
