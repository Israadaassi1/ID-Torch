"""Sweeps that train the user's own model: the real trainer in a real sandbox
process. Where a test needs a trial to misbehave on cue, a scripted trainer
stands in for train.py and runs through the same process and metrics file."""

import asyncio
import contextlib
import dataclasses
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from conftest import API_DIR, TEST_DB_URL
from studio_api import sandbox_runner
from studio_api.agent.tools import get_tool
from studio_api.db import dispose_engine, get_engine
from studio_api.hpo import budget, model_trial, runner
from studio_api.models import HpoStudy, JobStatus, ModelVersion, Project, Run
from studio_api.settings import get_settings
from test_datasets import create_dataset, image_zip, upload_and_complete
from test_hpo import _job, _post_study, _setup, _trials
from test_train_script_audio import two_pitch_clips
from test_training import _png, _sentiment_jsonl, docker_cannot_start


async def _model(
    client: httpx.AsyncClient,
    user: dict[str, Any],
    pid: str,
    task: str = "tabular_classification",
    template: str = "tabular_mlp",
    **params: Any,
) -> str:
    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={
            "name": "mine",
            "task": task,
            "template": template,
            "template_params": params or {"num_features": 2, "num_outputs": 2},
        },
        headers=user["headers"],
    )
    assert r.status_code == 201, r.text
    return str(r.json()["id"])


def _space(**choices: list[Any]) -> dict[str, Any]:
    return {name: {"type": "categorical", "choices": values} for name, values in choices.items()}


def _no_stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the stand-in network must not be trained")

    monkeypatch.setattr(runner, "_train_eval", refuse)


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
async def test_sweep_trains_the_model_and_promotes_what_it_measured(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, direction: str
) -> None:
    _no_stand_in(monkeypatch)
    configs: list[dict[str, Any]] = []
    write = model_trial.write_workspace

    def capture(workspace: Path, files: Any, script: str, config: dict[str, Any]) -> None:
        configs.append(config)
        write(workspace, files, script, config)

    monkeypatch.setattr(model_trial, "write_workspace", capture)
    async with client:
        user, pid, dsv = await _setup(client, f"real-{direction}")
        r = await client.post(
            f"/api/v1/dataset-versions/{dsv}/splits",
            json={"train": {"fraction": 0.6}, "val": {"fraction": 0.3}, "test": {"fraction": 0.1}},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        dsv = r.json()["id"]
        mv = await _model(client, user, pid)

        r = await _post_study(
            client, user, pid, dsv, model_version_id=mv, direction=direction,
            algorithm="grid", max_trials=2,
            search_space=_space(lr=[1e-7, 0.05], epochs=[8], batch_size=[8]),
        )
        assert r.status_code == 201, r.text
        study = r.json()
        assert study["status"] == "completed", study
        assert study["model_version_id"] == mv
        trials = await _trials(client, user, study["id"])
        assert [t["state"] for t in trials] == ["complete", "complete"], trials
        assert [t["reason"] for t in trials] == [None, None]
        assert study["best_params"]["lr"] == 0.05, trials
        pick = max if direction == "maximize" else min
        assert study["best_value"] == pick(t["value"] for t in trials)
        assert all(c["splits"]["fractions"]["val"] == 0.3 for c in configs)
        assert all(c["entrypoint"] and c["task"] == "classification" for c in configs)

        # No model_version_id: the study has its own.
        r = await client.post(
            f"/api/v1/hpo-studies/{study['id']}/promote", json={}, headers=user["headers"]
        )
        assert r.status_code == 201, r.text
        run = r.json()
        assert run["model_version_id"] == mv
        for key in ("lr", "epochs", "batch_size"):
            assert run["config"][key] == study["best_params"][key], key
        assert run["status"] == "succeeded", run
        if direction == "maximize":
            # Same code, data, splits, seed and config: the run repeats the trial.
            assert run["best_metric"]["value"] == pytest.approx(study["best_value"])


async def test_regression_model_minimizes_loss_and_cannot_maximize(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_stand_in(monkeypatch)
    async with client:
        user, pid, dsv = await _setup(client, "regressor")
        mv = await _model(
            client, user, pid, "tabular_regression", "tabular_regression_mlp",
            num_features=1, num_targets=1,
        )
        common = {"model_version_id": mv, "label_column": "f2", "max_trials": 1}
        # The CSV's text column is not numeric, so the model sees f1 only.

        r = await _post_study(client, user, pid, dsv, direction="maximize", **common)
        assert r.status_code == 422, r.text
        assert "minimize" in r.json()["error"]["message"]

        r = await _post_study(
            client, user, pid, dsv, direction="minimize",
            search_space=_space(lr=[0.05], epochs=[3]), **common,
        )
        study = r.json()
        assert study["status"] == "completed", study
        r = await client.post(
            f"/api/v1/hpo-studies/{study['id']}/promote", json={}, headers=user["headers"]
        )
        assert r.status_code == 201, r.text
        assert r.json()["config"]["task"] == "regression"


async def test_hidden_dim_is_refused_for_a_real_model_and_left_out_of_the_default(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user, pid, dsv = await _setup(client, "no-hidden")
        mv = await _model(client, user, pid)
        r = await _post_study(
            client, user, pid, dsv, model_version_id=mv,
            search_space=_space(hidden_dim=[16]),
        )
        assert r.status_code == 422, r.text
        assert "lr, epochs, batch_size" in r.json()["error"]["message"]
        assert sorted(runner.DEFAULT_MODEL_SEARCH_SPACE) == ["epochs", "lr"]


async def test_model_that_cannot_train_on_the_data_fails_the_study_with_the_reason(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user, pid, dsv = await _setup(client, "misfit")
        mv = await _model(client, user, pid, num_features=5, num_outputs=2)
        r = await _post_study(
            client, user, pid, dsv, model_version_id=mv, max_trials=2,
            search_space=_space(epochs=[1]),
        )
        study = r.json()
        assert study["status"] == "failed", study
        assert "shapes cannot be multiplied" in study["summary_md"]
        trials = await _trials(client, user, study["id"])
        assert [t["state"] for t in trials] == ["failed", "failed"]
        assert all("shapes cannot be multiplied" in t["reason"] for t in trials)
        job = await _job(study["id"])
        assert job.status == JobStatus.failed
        assert "shapes cannot be multiplied" in (job.error or "")


async def test_image_model(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_stand_in(monkeypatch)
    entries = {f"red/{i}.png": _png((220, 20, 20 + i)) for i in range(6)}
    entries |= {f"blue/{i}.png": _png((20, 20 + i, 220)) for i in range(6)}
    async with client:
        user, pid, _ = await _setup(client, "painter")
        dataset = await create_dataset(client, user["headers"], pid, "colours")
        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "c.zip", image_zip(entries)
        )
        assert r.status_code == 200, r.text
        dsv = r.json()["id"]
        mv = await _model(
            client, user, pid, "image_classification", "image_classification_cnn",
            input_shape=[3, 32, 32], num_classes=2,
        )
        r = await _post_study(
            client, user, pid, dsv, model_version_id=mv, max_trials=1,
            search_space=_space(epochs=[1], batch_size=[4]),
        )
        study = r.json()
        assert study["status"] == "completed", study
        assert 0 <= study["best_value"] <= 1


@pytest.mark.parametrize("modality", ["text", "audio"])
async def test_text_and_audio_models_are_tuned_and_promoted_within_budget(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, modality: str
) -> None:
    _no_stand_in(monkeypatch)
    async with client:
        user, pid, _ = await _setup(client, f"tune-{modality}")
        dataset = await create_dataset(client, user["headers"], pid, "extra")
        if modality == "text":
            data, name = _sentiment_jsonl(10), "r.jsonl"
            model = ("text_classification", "text_classification_transformer")
            params: dict[str, Any] = {
                "vocab_size": 200, "seq_len": 16, "num_classes": 2,
                "embed_dim": 16, "nhead": 2, "num_encoder_layers": 1,
            }
        else:
            data, name = image_zip(two_pitch_clips(8)), "clips.zip"
            model = ("audio_classification", "audio_classification_cnn")
            params = {"n_mels": 16, "frames": 21, "num_classes": 2}
        r = await upload_and_complete(client, user["headers"], dataset["id"], name, data)
        assert r.status_code == 200, r.text
        mv = await _model(client, user, pid, *model, **params)

        # Generous budgets: the real trainer has to report its memory to pass.
        r = await _post_study(
            client, user, pid, r.json()["id"], model_version_id=mv, max_trials=2,
            algorithm="grid", search_space=_space(lr=[0.001, 0.01], epochs=[1], batch_size=[8]),
            max_trial_seconds=600, max_trial_memory_mb=100_000,
        )
        study = r.json()
        assert study["status"] == "completed", study
        assert study["objective"]["max_trial_memory_mb"] == 100_000
        trials = await _trials(client, user, study["id"])
        assert [(t["state"], t["reason"]) for t in trials] == [("complete", None)] * 2
        assert 0 <= study["best_value"] <= 1
        r = await client.post(
            f"/api/v1/hpo-studies/{study['id']}/promote", json={}, headers=user["headers"]
        )
        assert r.status_code == 201, r.text
        assert r.json()["status"] == "succeeded", r.json()


# --- Budgets (FR-10.1) --------------------------------------------------------


def test_only_a_positive_finite_number_counts_as_a_memory_report(tmp_path: Path) -> None:
    for raw in ("", "junk", "[1]", '{"peak_mb": NaN}', '{"peak_mb": -5}', '{"peak_mb": "9"}',
                '{"peak_mb": true}', '{"peak_mb": Infinity}', "x" * 1000):
        (tmp_path / "studio_memory.json").write_text(raw, encoding="utf-8")
        assert budget.claimed_peak_mb(tmp_path) is None, raw[:30]
    (tmp_path / "studio_memory.json").write_text('{"peak_mb": 12.5}', encoding="utf-8")
    assert budget.claimed_peak_mb(tmp_path) == 12.5


@pytest.mark.skipif(sys.platform == "darwin", reason="no outside measurement there")
def test_outside_measurement_counts_the_whole_process_tree() -> None:
    child = "import time; x = b'x' * (200 * 1024 * 1024); print(1, flush=True); time.sleep(60)"
    parent = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
    process = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE)
    try:
        assert process.stdout is not None
        process.stdout.readline()
        assert budget.tree_memory_mb(process.pid) > 200
    finally:
        # Its child ends with the pipe's reader or on its own.
        for pid in reversed(budget._tree(process.pid, _parents())):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
        process.wait(timeout=30)


def _parents() -> dict[int, int]:
    if sys.platform == "win32":
        return budget._parents()
    out = subprocess.run(["ps", "-eo", "pid,ppid"], capture_output=True, text=True).stdout
    return {int(a): int(b) for a, b in (line.split() for line in out.splitlines()[1:])}


async def test_a_trial_over_its_time_budget_is_stopped_and_cannot_be_best(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = Scripted(monkeypatch, tmp_path, '''
if n == 0:
    emit(1, 0.01)
    time.sleep(120)
emit(1, 0.5)
''')
    async with client:
        user, pid, dsv, body = await _scripted_study(
            client, "too-slow", max_trials=2, max_trial_seconds=8
        )
        started = time.monotonic()
        study = (await _post_study(client, user, pid, dsv, **body)).json()

        assert time.monotonic() - started < 90
        trials = await _trials(client, user, study["id"])
        assert [t["state"] for t in trials] == ["pruned", "complete"], trials
        assert trials[0]["reason"] == "over the time budget of 8 seconds"
        assert study["best_value"] == 0.5
        assert fake.processes[0].returncode not in (None, 0)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        # Claims 1 MB while holding 600: only the outside figure can tell.
        pytest.param(
            '''
open("studio_memory.json", "w").write('{"peak_mb": 1}')
held = b"x" * (600 * 1024 * 1024)
emit(1, 0.01)
time.sleep(120)
''',
            "over the memory budget of 300 MB: used",
            marks=pytest.mark.skipif(sys.platform == "darwin", reason="claim only there"),
            id="measured",
        ),
        pytest.param(
            '''
open("studio_memory.json", "w").write('{"peak_mb": 5000}')
emit(1, 0.01)
''',
            "over the memory budget of 300 MB: used 5000 MB",
            id="reported",
        ),
        pytest.param("emit(1, 0.01)\n", "could not be measured", id="unreported"),
        pytest.param(
            '''
open("elsewhere", "w").write('{"peak_mb": 1}')
os.link("elsewhere", "studio_memory.json")
emit(1, 0.01)
''',
            "could not be measured",
            id="planted-link",
        ),
    ],
)
async def test_a_trial_not_shown_to_be_within_its_memory_budget_is_pruned(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    body: str, reason: str,
) -> None:
    Scripted(monkeypatch, tmp_path, body)
    async with client:
        user, pid, dsv, request = await _scripted_study(
            client, "too-big", max_trials=1, max_trial_memory_mb=300
        )
        study = (await _post_study(client, user, pid, dsv, **request)).json()

        [trial] = await _trials(client, user, study["id"])
        assert trial["state"] == "pruned", trial
        assert reason in trial["reason"]
        assert study["status"] == "failed", study
        assert study["best_params"] is None
        assert reason in study["summary_md"]


async def test_a_container_killed_at_the_lowered_limit_is_over_budget(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    Scripted(monkeypatch, tmp_path, "sys.exit(137)\n")
    real = sandbox_runner.resolve_launch

    def capped(*args: Any, memory_mb: int | None = None) -> sandbox_runner.Launch:
        return dataclasses.replace(real(*args), memory_capped=memory_mb is not None)

    monkeypatch.setattr(sandbox_runner, "resolve_launch", capped)
    async with client:
        user, pid, dsv, request = await _scripted_study(
            client, "oom", max_trials=1, max_trial_memory_mb=300
        )
        study = (await _post_study(client, user, pid, dsv, **request)).json()
        [trial] = await _trials(client, user, study["id"])
        assert (trial["state"], trial["reason"]) == (
            "pruned", "over the memory budget of 300 MB"
        )


@pytest.mark.parametrize(
    ("configured", "asked", "used", "capped"),
    [("2g", 300, "300m", True), ("2g", 4096, "2g", False), ("256m", 300, "256m", False),
     ("2g", None, "2g", False)],
)
def test_a_memory_budget_only_ever_lowers_the_containers_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    configured: str, asked: int | None, used: str, capped: bool,
) -> None:
    monkeypatch.setattr(get_settings(), "sandbox_mode", "container")
    monkeypatch.setattr(get_settings(), "sandbox_memory_limit", configured)
    monkeypatch.setattr(sandbox_runner.shutil, "which", lambda name: name)
    launch = sandbox_runner.resolve_launch(tmp_path, ["python", "train.py"], memory_mb=asked)
    assert launch.argv[launch.argv.index("--memory") + 1] == used
    assert launch.memory_capped is capped


async def test_agent_tool_sweeps_the_model_within_the_training_quota(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    tool = get_tool("create_hpo_study")
    assert tool is not None
    async with client:
        user, pid, dsv = await _setup(client, "agent-real")
        mv = await _model(client, user, pid)

        async def call(**more: Any) -> dict[str, Any]:
            return await tool.handler(
                db_session,
                uuid.UUID(pid),
                uuid.UUID(user["id"]),
                {
                    "name": "s", "dataset_version_id": dsv, "model_version_id": mv,
                    "max_trials": 1, "search_space": _space(epochs=[1]), **more,
                },
            )

        for bad in (
            {"max_trial_seconds": 0},
            {"max_trial_memory_mb": 1},
            {"max_trial_memory_mb": 4000, "model_version_id": None},
        ):
            refused = await call(**bad)
            assert refused.get("error") is True and "max_trial" in refused["summary"], refused

        result = await call(max_trial_seconds=600, max_trial_memory_mb=8000)
        assert result.get("error") is not True, result
        study = await db_session.scalar(
            select(HpoStudy)
            .where(HpoStudy.id == uuid.UUID(result["refs"]["study_id"]))
            .execution_options(populate_existing=True)
        )
        assert study is not None
        assert str(study.model_version_id) == mv
        assert study.status.value == "completed", study.summary_md
        assert study.objective["max_trial_seconds"] == 600
        assert study.objective["max_trial_memory_mb"] == 8000

        # Use up today's training minutes.
        version = await db_session.get(ModelVersion, uuid.UUID(mv))
        assert version is not None
        now = datetime.now(UTC)
        db_session.add(
            Run(
                project_id=uuid.UUID(pid), ml_model_id=version.ml_model_id,
                model_version_id=version.id, name="long", config={},
                started_at=now - timedelta(minutes=5), finished_at=now,
            )
        )
        await db_session.execute(
            update(Project)
            .where(Project.id == uuid.UUID(pid))
            .values(settings={"quota_training_minutes_per_day": 1})
        )
        await db_session.commit()
        result = await call()
        assert result.get("error") is True and "quota" in result["summary"], result
        r = await _post_study(client, user, pid, dsv, model_version_id=mv)
        assert r.status_code == 429, r.text


# --- Trials that misbehave on cue --------------------------------------------

_PRELUDE = '''
import json, os, sys, time

COUNTER = {counter!r}
n = int(open(COUNTER).read()) if os.path.exists(COUNTER) else 0
open(COUNTER, "w").write(str(n + 1))


def emit(step, value):
    with open("metrics.jsonl", "a") as fh:
        line = {{"step": step, "split": "val", "name": "loss", "value": value}}
        fh.write(json.dumps(line) + "\\n")

'''


class Scripted:
    """Replaces train.py and keeps every trainer process that gets started."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: str) -> None:
        self.marker = tmp_path / "started"
        script = _PRELUDE.format(counter=str(tmp_path / "n")) + body.replace(
            "MARKER", repr(str(self.marker))
        )
        real_inputs = runner.trainer_inputs

        def inputs(*args: Any) -> str:
            real_inputs(*args)
            return script

        monkeypatch.setattr(runner, "trainer_inputs", inputs)
        self.processes: list[asyncio.subprocess.Process] = []
        self.commands: list[tuple[Any, ...]] = []
        spawn = asyncio.create_subprocess_exec

        async def record(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            process = await spawn(*args, **kwargs)
            self.processes.append(process)
            self.commands.append(args)
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", record)


async def _scripted_study(
    client: httpx.AsyncClient, label: str, **body: Any
) -> tuple[dict[str, Any], str, str, dict[str, Any]]:
    user, pid, dsv = await _setup(client, label)
    mv = await _model(client, user, pid)
    body = {"model_version_id": mv, "direction": "minimize", **body}
    return user, pid, dsv, body


async def test_pruning_stops_the_trials_process(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = Scripted(monkeypatch, tmp_path, '''
if n < 5:
    for step in (1, 2):
        emit(step, 0.1)
else:
    emit(1, 10.0)
    time.sleep(120)
''')
    async with client:
        user, pid, dsv, body = await _scripted_study(
            client, "pruner-real", pruner="median", max_trials=6
        )
        started = time.monotonic()
        study = (await _post_study(client, user, pid, dsv, **body)).json()

        assert time.monotonic() - started < 90
        assert study["status"] == "completed", study
        trials = await _trials(client, user, study["id"])
        assert [t["state"] for t in trials] == ["complete"] * 5 + ["pruned"], trials
        assert study["best_value"] == 0.1
        assert len(fake.processes) == 6
        assert all(p.returncode is not None for p in fake.processes)
        assert fake.processes[-1].returncode != 0  # stopped, not left to finish


async def test_cancel_stops_the_running_trial(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = Scripted(monkeypatch, tmp_path, '''
emit(1, 0.5)
if n:
    open(MARKER, "w").close()
    time.sleep(120)
''')
    async with client:
        user, pid, dsv, body = await _scripted_study(client, "stopper", max_trials=4)
        posting = asyncio.create_task(_post_study(client, user, pid, dsv, **body))
        for _ in range(600):
            if fake.marker.exists():
                break
            await asyncio.sleep(0.1)
        assert fake.marker.exists()
        r = await client.get(f"/api/v1/projects/{pid}/hpo-studies", headers=user["headers"])
        job_id = (await _job(r.json()[0]["id"])).id
        r = await client.post(f"/api/v1/jobs/{job_id}/cancel", headers=user["headers"])
        assert r.status_code == 200, r.text
        cancelled_at = time.monotonic()
        study = (await asyncio.wait_for(posting, timeout=60)).json()

        assert time.monotonic() - cancelled_at < 30
        assert study["status"] == "completed", study
        assert "cancelled after 1 of 4" in study["summary_md"]
        # The interrupted trial is not a result.
        assert [t["number"] for t in await _trials(client, user, study["id"])] == [0]
        assert len(fake.processes) == 2
        assert fake.processes[-1].returncode is not None


async def test_crashed_diverged_and_unsafe_trials_are_recorded_and_the_sweep_goes_on(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    Scripted(monkeypatch, tmp_path, '''
if n == 0:
    emit(1, 0.2)
    raise SystemExit("boom: the layer is broken")
if n == 1:
    emit(1, float("nan"))
    time.sleep(120)
if n == 2:
    open("elsewhere", "w").close()
    os.link("elsewhere", "metrics.jsonl")
    time.sleep(120)
if n == 4:
    sys.exit(0)
emit(1, 0.3)
''')
    async with client:
        user, pid, dsv, body = await _scripted_study(client, "crashy", max_trials=5)
        study = (await _post_study(client, user, pid, dsv, **body)).json()

        assert study["status"] == "completed", study
        trials = await _trials(client, user, study["id"])
        assert [t["state"] for t in trials] == ["failed"] * 3 + ["complete", "failed"], trials
        reasons = [t["reason"] for t in trials]
        assert reasons[0] == "boom: the layer is broken"
        assert "diverged" in reasons[1]
        assert "hard-linked" in reasons[2]
        assert reasons[3] is None
        assert "reported no val_loss" in reasons[4]
        assert [t["value"] for t in trials] == [None, None, None, 0.3, None]


async def test_a_sandbox_that_cannot_start_ends_the_sweep_at_once(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async with client:
        user, pid, dsv, body = await _scripted_study(client, "no-sandbox", max_trials=5)
        workspaces = docker_cannot_start(monkeypatch, tmp_path)
        study = (await _post_study(client, user, pid, dsv, **body)).json()

        assert study["status"] == "failed", study
        assert "docker: Error response from daemon: no such path." in study["summary_md"]
        assert await _trials(client, user, study["id"]) == []
        assert (await _job(study["id"])).status == JobStatus.failed
        assert [w.parent for w in workspaces] == [tmp_path]


def test_failure_reason_is_the_error_not_the_docker_hint() -> None:
    stderr = b"docker: no such image.\n\nRun 'docker run --help' for more information\n"
    assert model_trial._reason(bytearray(stderr), 125) == "docker: no such image."
    assert model_trial._reason(bytearray(), 3) == "trainer exited with 3"


# --- Container mode ----------------------------------------------------------

IMAGE = os.environ.get("STUDIO_TEST_SANDBOX_IMAGE", "")


def _containers(name: str) -> str:
    return subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name={name}"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


@pytest.mark.skipif(not IMAGE, reason="STUDIO_TEST_SANDBOX_IMAGE is not set")
async def test_container_mode_trains_prunes_and_cancels_leaving_no_container(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(get_settings(), "sandbox_mode", "container")
    monkeypatch.setattr(get_settings(), "sandbox_image", IMAGE)
    async with client:
        user, pid, dsv, body = await _scripted_study(
            client, "in-a-box", max_trials=1, search_space=_space(epochs=[2])
        )
        started = time.monotonic()
        study = (await _post_study(client, user, pid, dsv, **body)).json()
        assert study["status"] == "completed", study
        print(f"one real trial in a container: {time.monotonic() - started:.1f}s")

        # Prune: the trials read their number from config.json, since a counter
        # file on the host is out of a container's reach.
        written: list[None] = []
        write = model_trial.write_workspace

        def numbered(workspace: Path, files: Any, script: str, config: dict[str, Any]) -> None:
            write(workspace, files, script, {**config, "trial_index": len(written)})
            written.append(None)

        monkeypatch.setattr(model_trial, "write_workspace", numbered)
        pruned = Scripted(monkeypatch, tmp_path, '''
if json.load(open("config.json"))["trial_index"] < 5:
    emit(1, 0.1)
    emit(2, 0.1)
else:
    emit(1, 10.0)
    time.sleep(120)
''')
        r = await _post_study(client, user, pid, dsv, **{**body, "max_trials": 6,
                                                         "pruner": "median"})
        trials = await _trials(client, user, r.json()["id"])
        assert [t["state"] for t in trials] == ["complete"] * 5 + ["pruned"], trials
        names = [c[c.index("--name") + 1] for c in pruned.commands if "--name" in c]
        assert len(names) == 6
        assert not any(_containers(n) for n in names)

        fake = Scripted(monkeypatch, tmp_path, "emit(1, 0.5)\ntime.sleep(120)\n")
        posting = asyncio.create_task(_post_study(client, user, pid, dsv, **body))
        name = ""
        for _ in range(600):
            if fake.commands:
                command_line = fake.commands[0]
                name = command_line[command_line.index("--name") + 1]
                if _containers(name):
                    break
            await asyncio.sleep(0.1)
        assert name and _containers(name)
        r = await client.get(f"/api/v1/projects/{pid}/hpo-studies", headers=user["headers"])
        running = next(x for x in r.json() if x["status"] == "running")
        job_id = (await _job(running["id"])).id
        r = await client.post(f"/api/v1/jobs/{job_id}/cancel", headers=user["headers"])
        assert r.status_code == 200, r.text
        study = (await asyncio.wait_for(posting, timeout=60)).json()

        assert "cancelled after 0 of 1" in study["summary_md"], study
        assert not _containers(name)


# --- Migration ----------------------------------------------------------------


async def test_migration_downgrades_and_upgrades() -> None:
    cfg = Config(str(API_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(API_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", TEST_DB_URL)

    async def columns() -> set[tuple[str, str]]:
        async with get_engine().connect() as connection:
            rows = await connection.execute(
                text(
                    "SELECT table_name, column_name FROM information_schema.columns "
                    "WHERE table_name IN ('hpo_studies', 'hpo_trials')"
                )
            )
            found = {(str(t), str(c)) for t, c in rows}
        await dispose_engine()
        return found

    added = {("hpo_studies", "model_version_id"), ("hpo_trials", "reason")}
    assert added <= await columns()
    await asyncio.to_thread(command.downgrade, cfg, "a7c3e91d4f20")
    try:
        assert not added & await columns()
    finally:
        await asyncio.to_thread(command.upgrade, cfg, "head")
    assert added <= await columns()
