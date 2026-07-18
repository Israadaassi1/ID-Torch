"""Experiment intelligence tests (FR-8.2-8.5).

Deterministic parts (config diff, metric deltas, NL filter execution) run
against real data; the AI narrative / query translation are stubbed.
"""

import uuid
from typing import Any

import httpx
import pytest

from helpers import make_project, make_user
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.experiments.compare import ComparisonNarrative
from studio_api.experiments.search import Condition, NlQuery, matches
from studio_api.models import Run, RunStatus
from test_datasets import create_dataset, upload_and_complete

USAGE = LlmUsage(
    model="claude-opus-4-8", input_tokens=100, output_tokens=40,
    cache_read_tokens=0, cache_write_tokens=0,
)


async def _model_and_dataset(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str
) -> tuple[str, str]:
    dataset = await create_dataset(client, user["headers"], pid, "ds")
    csv = b"f1,f2,label\n0,0,a\n1,1,b\n3,3,a\n4,4,b\n"
    r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", csv)
    dsv = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "mlp", "task": "tabular_classification", "template": "tabular_mlp",
              "template_params": {"num_features": 2, "num_outputs": 2}},
        headers=user["headers"],
    )
    return r.json()["id"], dsv


async def test_reproduce_pins_identical_config(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    async with client:
        user = await make_user(client, "repro")
        pid = await make_project(client, user)
        mv, dsv = await _model_and_dataset(client, user, pid)
        r = await client.post(
            f"/api/v1/projects/{pid}/runs",
            json={"model_version_id": mv, "dataset_version_id": dsv,
                  "seed": 123, "config": {"epochs": 2, "lr": 0.05}},
            headers=user["headers"],
        )
        source = r.json()

        r = await client.post(
            f"/api/v1/runs/{source['id']}/reproduce", headers=user["headers"]
        )
        assert r.status_code == 201, r.text
        repro = r.json()
        assert repro["id"] != source["id"]
        assert repro["seed"] == source["seed"] == 123
        assert repro["config"] == source["config"]
        assert repro["model_version_id"] == source["model_version_id"]
        assert "(reproduce)" in repro["name"]


def test_nl_filter_execution_is_pure() -> None:
    """The structured filter runs deterministically without the model."""
    run = Run(
        project_id=uuid.uuid4(),
        ml_model_id=uuid.uuid4(),
        model_version_id=uuid.uuid4(),
        name="high-lr sweep",
        config={"lr": 0.1, "epochs": 20, "task": "classification"},
        best_metric={"value": 0.95},
    )
    run.status = RunStatus.succeeded

    assert matches(run, NlQuery(conditions=[Condition(field="config.lr", op="gt", value=0.01)]))
    assert not matches(
        run, NlQuery(conditions=[Condition(field="config.lr", op="lt", value=0.01)])
    )
    assert matches(
        run, NlQuery(conditions=[Condition(field="best_value", op="gte", value=0.9)])
    )
    # AND semantics: both must hold.
    assert matches(run, NlQuery(conditions=[
        Condition(field="config.lr", op="gt", value=0.01),
        Condition(field="status", op="eq", value="succeeded"),
    ]))
    assert not matches(run, NlQuery(conditions=[
        Condition(field="config.lr", op="gt", value=0.01),
        Condition(field="status", op="eq", value="failed"),
    ]))
    # name contains
    assert matches(run, NlQuery(conditions=[Condition(field="name", op="eq", value="sweep")]))
    # unknown config key is not filterable → never matches
    assert not matches(
        run, NlQuery(conditions=[Condition(field="config.secret", op="eq", value="x")])
    )


async def test_compare_diff_and_deltas_with_stubbed_narrative(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kw: Any
    ) -> tuple[Any, LlmUsage]:
        assert "comparison_data" in user_content
        return (
            ComparisonNarrative(
                summary="The run with the higher learning rate converged faster.",
                changed_hyperparameters=["lr"],
                overfitting_notes="Not enough validation data to assess.",
            ),
            USAGE,
        )

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "comparer")
        pid = await make_project(client, user)
        mv, dsv = await _model_and_dataset(client, user, pid)

        run_ids = []
        for lr in (0.01, 0.1):
            r = await client.post(
                f"/api/v1/projects/{pid}/runs",
                json={"model_version_id": mv, "dataset_version_id": dsv,
                      "config": {"epochs": 2, "lr": lr}},
                headers=user["headers"],
            )
            run_ids.append(r.json()["id"])

        r = await client.post(
            f"/api/v1/projects/{pid}/runs/compare",
            json={"run_ids": run_ids},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        body = r.json()
        # Config diff isolates the one key that changed.
        diff_keys = {d["key"] for d in body["config_diff"]}
        assert "lr" in diff_keys
        assert "epochs" not in diff_keys  # identical → not in diff
        # Real metric deltas exist (the runs actually trained).
        assert len(body["metric_deltas"]) > 0
        assert body["narrative"]["changed_hyperparameters"] == ["lr"]


async def test_nl_search_translates_and_filters(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kw: Any
    ) -> tuple[Any, LlmUsage]:
        # "runs with lr above 0.05" → structured filter
        return NlQuery(conditions=[Condition(field="config.lr", op="gt", value=0.05)]), USAGE

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "searcher")
        pid = await make_project(client, user)
        mv, dsv = await _model_and_dataset(client, user, pid)
        for lr in (0.01, 0.1):
            await client.post(
                f"/api/v1/projects/{pid}/runs",
                json={"model_version_id": mv, "dataset_version_id": dsv,
                      "config": {"epochs": 1, "lr": lr}},
                headers=user["headers"],
            )

        r = await client.post(
            f"/api/v1/projects/{pid}/nl-search",
            json={"question": "runs with learning rate above 0.05"},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["runs"]) == 1
        assert body["runs"][0]["config"]["lr"] == 0.1
        assert body["conditions"][0]["field"] == "config.lr"


async def test_nl_search_without_key_degrades(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "nokey")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/nl-search",
            json={"question": "anything"},
            headers=user["headers"],
        )
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "ai.not_configured"
