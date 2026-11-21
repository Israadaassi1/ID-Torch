"""HPO tests (FR-10): a real Optuna sweep runs trials in-process and picks
a best config; AI recommendation is stubbed."""

import random
from typing import Any

import httpx
import pytest

from helpers import make_project, make_user
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.hpo.runner import HpoRecommendation
from test_datasets import create_dataset, upload_and_complete


def separable_csv(rows: int = 60, seed: int = 3) -> bytes:
    rng = random.Random(seed)
    lines = ["f1,f2,label"]
    for _ in range(rows // 2):
        lines.append(f"{rng.uniform(0, 1):.3f},{rng.uniform(0, 1):.3f},a")
        lines.append(f"{rng.uniform(4, 5):.3f},{rng.uniform(4, 5):.3f},b")
    return ("\n".join(lines) + "\n").encode()


async def _dataset(client: httpx.AsyncClient, user: dict[str, Any], pid: str) -> str:
    dataset = await create_dataset(client, user["headers"], pid, "blobs")
    r = await upload_and_complete(
        client, user["headers"], dataset["id"], "blobs.csv", separable_csv()
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


# --- Pruning (R5.6), pure — no DB, direct calls into the Optuna runner ------


def test_optimize_with_median_pruner_cuts_unpromising_trials_short() -> None:
    """Not just accepted and ignored: the pruner actually does something,
    verified against a fixed (seeded, deterministic) sweep."""
    from studio_api.hpo.runner import _optimize

    csv_text = separable_csv(rows=120, seed=7).decode()
    search_space = {
        "lr": {"type": "loguniform", "low": 1e-4, "high": 1e-1},
        "hidden_dim": {"type": "categorical", "choices": [16, 32, 64]},
        "epochs": {"type": "int", "low": 10, "high": 30},
    }
    trials_out: list[dict[str, Any]] = []
    best = _optimize(
        csv_text, "label", search_space, "maximize", 15, "tpe", "median", trials_out
    )
    assert best is not None
    states = {t["state"] for t in trials_out}
    assert states <= {"complete", "pruned"}
    assert "pruned" in states


def test_optimize_with_no_pruner_never_prunes() -> None:
    from studio_api.hpo.runner import _optimize

    csv_text = separable_csv(rows=60, seed=3).decode()
    search_space = {"lr": {"type": "loguniform", "low": 1e-4, "high": 1e-1}}
    trials_out: list[dict[str, Any]] = []
    _optimize(csv_text, "label", search_space, "maximize", 5, "tpe", "none", trials_out)
    assert all(t["state"] == "complete" for t in trials_out)


def test_optimize_with_asha_pruner_cuts_unpromising_trials_short() -> None:
    from studio_api.hpo.runner import _optimize

    csv_text = separable_csv(rows=120, seed=7).decode()
    search_space = {
        "lr": {"type": "loguniform", "low": 1e-4, "high": 1e-1},
        "hidden_dim": {"type": "categorical", "choices": [16, 32, 64]},
        "epochs": {"type": "int", "low": 10, "high": 30},
    }
    trials_out: list[dict[str, Any]] = []
    _optimize(csv_text, "label", search_space, "maximize", 10, "tpe", "asha", trials_out)
    states = {t["state"] for t in trials_out}
    assert "pruned" in states


async def test_hpo_study_with_median_pruner_persists_pruned_trials(
    client: httpx.AsyncClient,
) -> None:
    """End-to-end: the pruner choice travels from the create request through
    the study's objective JSONB to the real Optuna run and back out as
    persisted trial rows — not just accepted and dropped along the way."""
    async with client:
        user = await make_user(client, "pruner-user")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "blobs2")
        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "blobs2.csv", separable_csv(rows=120, seed=7)
        )
        assert r.status_code == 200, r.text
        dsv = r.json()["id"]

        r = await client.post(
            f"/api/v1/projects/{pid}/hpo-studies",
            json={
                "name": "pruned-sweep",
                "dataset_version_id": dsv,
                "algorithm": "tpe",
                "pruner": "median",
                "max_trials": 15,
                "search_space": {
                    "lr": {"type": "loguniform", "low": 1e-4, "high": 1e-1},
                    "hidden_dim": {"type": "categorical", "choices": [16, 32, 64]},
                    "epochs": {"type": "int", "low": 10, "high": 30},
                },
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        study = r.json()
        assert study["status"] == "completed"
        assert study["objective"]["pruner"] == "median"

        r = await client.get(
            f"/api/v1/hpo-studies/{study['id']}/trials", headers=user["headers"]
        )
        trials = r.json()
        assert any(t["state"] == "pruned" for t in trials)
        assert any(t["state"] == "complete" for t in trials)


async def test_hpo_study_runs_trials_and_picks_best(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "sweeper")
        pid = await make_project(client, user)
        dsv = await _dataset(client, user, pid)

        r = await client.post(
            f"/api/v1/projects/{pid}/hpo-studies",
            json={
                "name": "lr-sweep",
                "dataset_version_id": dsv,
                "direction": "maximize",
                "algorithm": "tpe",
                "max_trials": 4,
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        study = r.json()
        # Eager: the sweep already ran to completion.
        assert study["status"] == "completed", study
        assert study["best_params"] is not None
        assert "lr" in study["best_params"]
        # Separable data → the best trial should classify well.
        assert study["best_value"] >= 0.7

        r = await client.get(
            f"/api/v1/hpo-studies/{study['id']}/trials", headers=user["headers"]
        )
        trials = r.json()
        assert len(trials) == 4
        assert all(t["state"] == "complete" for t in trials)
        # Best value matches the max over trials.
        best = max(t["value"] for t in trials)
        assert abs(best - study["best_value"]) < 1e-9


async def test_hpo_summary_with_stubbed_llm(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kw: Any
    ) -> tuple[Any, LlmUsage]:
        assert "Trials:" in user_content  # grounded in real trial results
        return (
            HpoRecommendation(
                summary="Higher learning rates converged fastest.",
                recommended_config={"lr": 0.05, "hidden_dim": 64},
            ),
            LlmUsage(
                model="claude-opus-4-8", input_tokens=100, output_tokens=40,
                cache_read_tokens=0, cache_write_tokens=0,
            ),
        )

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "sweeper2")
        pid = await make_project(client, user)
        dsv = await _dataset(client, user, pid)

        r = await client.post(
            f"/api/v1/projects/{pid}/hpo-studies",
            json={"name": "s", "dataset_version_id": dsv, "max_trials": 3},
            headers=user["headers"],
        )
        study = r.json()
        assert study["status"] == "completed"
        assert "converged fastest" in study["summary_md"]


async def test_list_studies_scoped_to_project(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "lister")
        outsider = await make_user(client, "peeker")
        pid = await make_project(client, user)
        dsv = await _dataset(client, user, pid)

        r = await client.post(
            f"/api/v1/projects/{pid}/hpo-studies",
            json={"name": "sweep-a", "dataset_version_id": dsv, "max_trials": 2},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        r = await client.get(
            f"/api/v1/projects/{pid}/hpo-studies", headers=user["headers"]
        )
        assert r.status_code == 200
        studies = r.json()
        assert len(studies) == 1
        assert studies[0]["name"] == "sweep-a"

        # Outsider cannot list — project existence is not leaked.
        r = await client.get(
            f"/api/v1/projects/{pid}/hpo-studies", headers=outsider["headers"]
        )
        assert r.status_code == 404


async def test_promote_launches_a_real_run_with_transferable_params(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "promoter")
        pid = await make_project(client, user)
        dsv = await _dataset(client, user, pid)

        r = await client.post(
            f"/api/v1/projects/{pid}/hpo-studies",
            json={"name": "sweep", "dataset_version_id": dsv, "max_trials": 3},
            headers=user["headers"],
        )
        study = r.json()
        assert study["status"] == "completed"

        # A real model matching the dataset's 2 features — HPO itself only
        # ever tuned its own fixed stand-in MLP, never this one.
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "mlp", "task": "tabular_classification", "template": "tabular_mlp",
                "template_params": {"num_features": 2, "num_outputs": 2},
            },
            headers=user["headers"],
        )
        model_version_id = r.json()["id"]

        r = await client.post(
            f"/api/v1/hpo-studies/{study['id']}/promote",
            json={"model_version_id": model_version_id},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        run = r.json()
        assert run["model_version_id"] == model_version_id
        assert run["dataset_version_id"] == dsv
        # lr transferred from the study's best trial; hidden_dim never could.
        assert run["config"]["lr"] == study["best_params"]["lr"]
        assert "hidden_dim" not in run["config"]
        assert run["config"]["label_column"] == "label"


async def test_promote_requires_a_completed_study_with_a_best_config(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "impatient")
        pid = await make_project(client, user)
        dsv = await _dataset(client, user, pid)

        r = await client.post(
            f"/api/v1/projects/{pid}/hpo-studies",
            json={"name": "s", "dataset_version_id": dsv, "max_trials": 2},
            headers=user["headers"],
        )
        study_id = r.json()["id"]

        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "mlp", "task": "tabular_classification", "template": "tabular_mlp",
                "template_params": {"num_features": 2, "num_outputs": 2},
            },
            headers=user["headers"],
        )
        model_version_id = r.json()["id"]

        # Force the study back to a non-terminal state to exercise the gate.
        import uuid as uuid_mod

        from sqlalchemy import update
        from sqlalchemy.ext.asyncio import async_sessionmaker

        from studio_api.db import get_engine
        from studio_api.models import HpoStudy, StudyStatus

        maker = async_sessionmaker(get_engine(), expire_on_commit=False)
        async with maker() as session:
            await session.execute(
                update(HpoStudy)
                .where(HpoStudy.id == uuid_mod.UUID(study_id))
                .values(status=StudyStatus.running, best_params=None)
            )
            await session.commit()

        r = await client.post(
            f"/api/v1/hpo-studies/{study_id}/promote",
            json={"model_version_id": model_version_id},
            headers=user["headers"],
        )
        assert r.status_code == 409


async def test_hpo_requires_ready_dataset(client: httpx.AsyncClient) -> None:
    import uuid

    async with client:
        user = await make_user(client, "sweeper3")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/hpo-studies",
            json={"name": "s", "dataset_version_id": str(uuid.uuid4()), "max_trials": 2},
            headers=user["headers"],
        )
        assert r.status_code == 422
