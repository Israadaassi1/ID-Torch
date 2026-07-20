"""XAI tests (FR-11): permutation feature importance on a registered model.

Trains on data where feature 0 is informative and feature 1 is noise;
permutation importance must rank feature 0 higher."""

import random
from typing import Any

import httpx

from helpers import make_project, make_user
from test_datasets import create_dataset, upload_and_complete


def informative_csv(rows: int = 80, seed: int = 5) -> bytes:
    """f1 determines the class; f2 is pure noise."""
    rng = random.Random(seed)
    lines = ["f1,f2,label"]
    for _ in range(rows):
        cls = rng.choice([0, 1])
        f1 = rng.uniform(0, 1) if cls == 0 else rng.uniform(4, 5)  # separates classes
        f2 = rng.uniform(0, 5)  # noise, unrelated to class
        lines.append(f"{f1:.3f},{f2:.3f},{'a' if cls == 0 else 'b'}")
    return ("\n".join(lines) + "\n").encode()


async def _registered(client: httpx.AsyncClient, user: dict[str, Any], pid: str) -> str:
    dataset = await create_dataset(client, user["headers"], pid, "inf")
    r = await upload_and_complete(
        client, user["headers"], dataset["id"], "inf.csv", informative_csv()
    )
    dsv = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "mlp", "task": "tabular_classification", "template": "tabular_mlp",
              "template_params": {"num_features": 2, "num_outputs": 2}},
        headers=user["headers"],
    )
    mv = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/runs",
        json={"model_version_id": mv, "dataset_version_id": dsv, "config": {"epochs": 30}},
        headers=user["headers"],
    )
    run_id = r.json()["id"]
    assert r.json()["status"] == "succeeded", r.text
    model_id = (await client.post(
        f"/api/v1/projects/{pid}/registry",
        json={"name": "inf-clf"}, headers=user["headers"],
    )).json()["id"]
    return (await client.post(
        f"/api/v1/registry/{model_id}/versions",
        json={"run_id": run_id}, headers=user["headers"],
    )).json()["id"]


async def test_permutation_importance_ranks_informative_feature(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "explainer")
        pid = await make_project(client, user)
        version_id = await _registered(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain", headers=user["headers"]
        )
        assert r.status_code == 201, r.text
        # Eager: computation already ran.
        r = await client.get(
            f"/api/v1/registry-versions/{version_id}/explanations",
            headers=user["headers"],
        )
        explanations = r.json()
        assert len(explanations) == 1
        result = explanations[0]
        assert result["status"] == "ready", result
        importances = {f["feature"]: f["importance"] for f in result["result"]["features"]}
        # f1 is informative; shuffling it should hurt accuracy more than f2.
        assert importances["f1"] >= importances["f2"]
        assert result["result"]["baseline_accuracy"] >= 0.7


async def test_explain_rbac(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        outsider = await make_user(client, "outsider")
        pid = await make_project(client, owner)
        version_id = await _registered(client, owner, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain",
            headers=outsider["headers"],
        )
        assert r.status_code == 404  # existence not leaked
