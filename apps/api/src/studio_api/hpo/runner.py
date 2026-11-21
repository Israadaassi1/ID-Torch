"""HPO study runner (FR-10). Optuna optimizes a lightweight in-process MLP
objective over the search space; each trial trains a few epochs on the
dataset CSV and returns validation accuracy. TPE (default), random, or
grid, with an optional AI recommendation of the best config."""

import uuid
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api import quotas
from studio_api.agent import llm_client
from studio_api.events.service import emit
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.models import (
    DatasetVersion,
    HpoStudy,
    HpoTrial,
    StudyStatus,
    TrialState,
)
from studio_api.storage import service as storage

DEFAULT_SEARCH_SPACE: dict[str, Any] = {
    "lr": {"type": "loguniform", "low": 1e-4, "high": 1e-1},
    "hidden_dim": {"type": "categorical", "choices": [16, 32, 64, 128]},
    "epochs": {"type": "int", "low": 5, "high": 25},
}


class HpoRecommendation(BaseModel):
    summary: str = Field(description="2-3 sentences on what the sweep found")
    recommended_config: dict[str, Any] = Field(description="The best hyperparameters")


SYSTEM_PROMPT = """You are an ML optimization analyst inside PyTorch Studio AI. Summarize \
a completed hyperparameter sweep and recommend a config, grounded strictly in the trial \
results provided. Do not invent trials or values."""


@job_handler("training.hpo_study")
async def run_study(ctx: JobContext) -> None:
    from studio_api.datasets.ingest import _sessions

    study_id = uuid.UUID(str(ctx.args["study_id"]))
    engine, sessions = _sessions()
    try:
        await _run(ctx, sessions, study_id)
    except Exception as exc:  # noqa: BLE001 — record failure on the study
        async with sessions() as session:
            study = await session.get(HpoStudy, study_id)
            if study is not None:
                study.status = StudyStatus.failed
                study.summary_md = f"Study failed: {type(exc).__name__}: {exc}"
                session.add(study)
                await session.commit()
    finally:
        await engine.dispose()


async def _run(
    ctx: JobContext, sessions: async_sessionmaker[AsyncSession], study_id: uuid.UUID
) -> None:
    async with sessions() as session:
        study = await session.get(HpoStudy, study_id)
        if study is None:
            return
        study.status = StudyStatus.running
        session.add(study)
        await session.commit()
        dataset_version = await session.get(DatasetVersion, study.dataset_version_id)
        assert dataset_version is not None
        search_space = dict(study.search_space)
        direction = study.objective.get("direction", "maximize")
        pruner_name = study.objective.get("pruner", "none")
        max_trials = study.max_trials
        algorithm = study.algorithm
        label_column = study.label_column
        project_id = study.project_id

    csv_text = await _load_csv(dataset_version)

    # Optuna runs synchronously; the objective is CPU-bound training. Collect
    # trial records to persist after the study (Optuna isn't async-aware).
    import asyncio

    trials_out: list[dict[str, Any]] = []
    best = await asyncio.to_thread(
        _optimize, csv_text, label_column, search_space, direction, max_trials,
        algorithm, pruner_name, trials_out,
    )

    async with sessions() as session:
        for t in trials_out:
            session.add(
                HpoTrial(
                    study_id=study_id,
                    number=t["number"],
                    params=t["params"],
                    value=t["value"],
                    state=TrialState(t["state"]),
                )
            )
        await session.commit()

    summary_md: str | None = None
    async with sessions() as session:
        quota_ok = await quotas.ai_quota_ok(session, project_id)
    if llm_client.is_configured() and best is not None and quota_ok:
        rec, usage = await llm_client.generate_structured(
            HpoRecommendation,
            system=SYSTEM_PROMPT,
            user_content=(
                f"Objective: {direction} {study_objective(direction)}. Trials:\n"
                + "\n".join(
                    f"#{t['number']}: {t['params']} -> {t['value']}" for t in trials_out
                )
            ),
        )
        summary_md = f"**{rec.summary}**"
        async with sessions() as session:
            await llm_client.record_usage(
                session, usage, "hpo_summary", project_id=project_id
            )

    async with sessions() as session:
        study = await session.get(HpoStudy, study_id)
        assert study is not None
        study.status = StudyStatus.completed
        study.best_params = best["params"] if best else None
        study.best_value = best["value"] if best else None
        study.summary_md = summary_md
        session.add(study)
        await session.commit()

    await emit(
        None,
        event="hpo.completed",
        project_id=project_id,
        payload={"study_id": str(study_id), "best_value": best["value"] if best else None},
        record_activity=False,
    )


def study_objective(direction: str) -> str:
    return "validation accuracy" if direction == "maximize" else "validation loss"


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
) -> dict[str, Any] | None:
    """Synchronous Optuna optimization. Appends per-trial records to
    trials_out and returns the best {params, value}."""
    import io

    import numpy as np
    import optuna
    import pandas as pd
    from sklearn.model_selection import train_test_split

    optuna.logging.set_verbosity(optuna.logging.WARNING)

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

    def objective(trial: "optuna.Trial") -> float:
        params = _suggest(trial, search_space)
        return _train_eval(trial, x_train, y_train, x_val, y_val, len(classes), params)

    sampler = _sampler(algorithm, search_space)
    pruner = _pruner(pruner_name)
    study = optuna.create_study(direction=direction, sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=max_trials)

    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            state = "complete"
        elif trial.state == optuna.trial.TrialState.PRUNED:
            state = "pruned"
        else:
            state = "failed"
        trials_out.append(
            {
                "number": trial.number,
                "params": trial.params,
                "value": trial.value,
                "state": state,
            }
        )
    if study.best_trial is None:
        return None
    return {"params": study.best_params, "value": study.best_value}


def _sampler(algorithm: str, search_space: dict[str, Any]) -> Any:
    import optuna

    if algorithm == "random":
        return optuna.samplers.RandomSampler(seed=42)
    if algorithm == "grid":
        grid = {
            k: v["choices"]
            for k, v in search_space.items()
            if v.get("type") == "categorical"
        }
        if grid:
            return optuna.samplers.GridSampler(grid)
    return optuna.samplers.TPESampler(seed=42)


def _pruner(name: str) -> Any:
    """R5.6: early-stop a trial whose per-epoch validation accuracy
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
    return params


def _train_eval(
    trial: Any,
    x_train: Any,
    y_train: Any,
    x_val: Any,
    y_val: Any,
    num_classes: int,
    params: dict[str, Any],
) -> float:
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

    accuracy = 0.0
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        optimizer.step()

        # R5.6: report this epoch's validation accuracy so a median/ASHA
        # pruner can cut a trial that's already clearly behind its peers,
        # instead of always running every trial to its full epoch count.
        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(xv), dim=-1).numpy()
        accuracy = float((preds == y_val).mean())
        trial.report(accuracy, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return accuracy
