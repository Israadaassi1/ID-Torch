"""Training pipeline E2E (FR-7.1, 7.2, 7.5; P4 exit-criteria subset).

Real PyTorch (CPU) trains a template MLP on an uploaded CSV through the
full stack: upload → ingest → model from template → run → subprocess
trainer → metrics/logs/artifacts. Small on purpose (~seconds).
"""

import random
import uuid
from typing import Any

import httpx

from helpers import make_project, make_user
from test_datasets import create_dataset, upload_and_complete


def separable_csv(rows: int = 80, seed: int = 7) -> bytes:
    """Two linearly separable blobs → the MLP must learn it fast."""
    rng = random.Random(seed)
    lines = ["f1,f2,label"]
    for _ in range(rows // 2):
        lines.append(f"{rng.uniform(0, 1):.4f},{rng.uniform(0, 1):.4f},a")
        lines.append(f"{rng.uniform(3, 4):.4f},{rng.uniform(3, 4):.4f},b")
    return ("\n".join(lines) + "\n").encode()


async def prepare(client: httpx.AsyncClient) -> dict[str, Any]:
    user = await make_user(client, "trainer")
    pid = await make_project(client, user)
    dataset = await create_dataset(client, user["headers"], pid, "blobs")
    r = await upload_and_complete(
        client, user["headers"], dataset["id"], "blobs.csv", separable_csv()
    )
    assert r.status_code == 200, r.text
    dataset_version_id = r.json()["id"]

    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={
            "name": "mlp",
            "task": "tabular_classification",
            "template": "tabular_mlp",
            "template_params": {"num_features": 2, "num_outputs": 2},
        },
        headers=user["headers"],
    )
    assert r.status_code == 201, r.text
    return {
        "user": user,
        "pid": pid,
        "dataset_version_id": dataset_version_id,
        "model_version_id": r.json()["id"],
    }


async def test_training_run_end_to_end(client: httpx.AsyncClient) -> None:
    async with client:
        setup = await prepare(client)
        user = setup["user"]

        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": setup["dataset_version_id"],
                "seed": 1,
                "config": {"epochs": 4, "lr": 0.05, "batch_size": 16},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        run_id = r.json()["id"]

        # Eager mode: the trainer already ran during the POST.
        r = await client.get(f"/api/v1/runs/{run_id}", headers=user["headers"])
        run = r.json()
        assert run["status"] == "succeeded", run
        assert run["best_metric"] is not None
        assert run["best_metric"]["name"] == "val_accuracy"
        assert run["best_metric"]["value"] > 0.8  # separable data
        assert run["started_at"] is not None and run["finished_at"] is not None

        # Metrics: train loss decreases across epochs (FR behavioral check).
        r = await client.get(f"/api/v1/runs/{run_id}/metrics", headers=user["headers"])
        series = {(s["split"], s["name"]): s["points"] for s in r.json()}
        train_loss = series[("train", "loss")]
        assert len(train_loss) == 4
        assert train_loss[-1][1] < train_loss[0][1]
        assert ("val", "accuracy") in series
        assert ("sys", "epoch_seconds") in series

        # Logs captured with the progress lines.
        r = await client.get(f"/api/v1/runs/{run_id}/logs", headers=user["headers"])
        logs = r.json()
        assert any("epoch 1/4" in item["line"] for item in logs["lines"])
        assert any("training complete" in item["line"] for item in logs["lines"])

        # Incremental fetch contract (reconnect backfill).
        r = await client.get(
            f"/api/v1/runs/{run_id}/metrics?after_step=3", headers=user["headers"]
        )
        partial = {(s["split"], s["name"]): s["points"] for s in r.json()}
        assert all(p[0] > 3 for pts in partial.values() for p in pts)


async def test_failed_training_captures_detail(client: httpx.AsyncClient) -> None:
    async with client:
        setup = await prepare(client)
        user = setup["user"]

        # Wrong label column → trainer exits with an error.
        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": setup["dataset_version_id"],
                "config": {"epochs": 1, "label_column": "nope"},
            },
            headers=user["headers"],
        )
        run_id = r.json()["id"]

        r = await client.get(f"/api/v1/runs/{run_id}", headers=user["headers"])
        run = r.json()
        assert run["status"] == "failed"
        assert run["failure"] is not None
        tail = " ".join(run["failure"].get("tail", []))
        assert "nope" in tail  # the user-facing reason survives


async def test_run_validation(client: httpx.AsyncClient) -> None:
    async with client:
        setup = await prepare(client)
        user = setup["user"]

        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": str(uuid.uuid4()),
            },
            headers=user["headers"],
        )
        assert r.status_code == 422
