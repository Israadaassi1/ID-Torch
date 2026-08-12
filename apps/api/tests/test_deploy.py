"""Deployment E2E (FR-13): register → deploy → real TorchScript export +
parity → live /predict → blue/green redeploy → instant rollback.

Uses real torch export in a subprocess (like training tests) — a few
seconds. The endpoint serves genuine predictions from the artifact.
"""

import uuid
from typing import Any

import httpx

from helpers import make_project, make_user
from test_datasets import create_dataset, upload_and_complete


async def _registered_version(client: httpx.AsyncClient, user: dict[str, Any], pid: str) -> str:
    dataset = await create_dataset(client, user["headers"], pid, "ds")
    csv = b"f1,f2,label\n0,0,a\n1,1,b\n3,3,a\n4,4,b\n0.2,0.1,a\n3.8,3.9,b\n"
    r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", csv)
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
        json={"model_version_id": mv, "dataset_version_id": dsv, "config": {"epochs": 2}},
        headers=user["headers"],
    )
    run_id = r.json()["id"]
    assert r.json()["status"] == "succeeded", r.text
    r = await client.post(
        f"/api/v1/projects/{pid}/registry",
        json={"name": f"clf-{uuid.uuid4().hex[:8]}"},
        headers=user["headers"],
    )
    assert r.status_code == 201, r.text
    model_id = r.json()["id"]
    version = (await client.post(
        f"/api/v1/registry/{model_id}/versions",
        json={"run_id": run_id}, headers=user["headers"],
    )).json()
    return version["id"]


async def test_deploy_predict_rollback(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "deployer")
        pid = await make_project(client, user)
        version_a = await _registered_version(client, user, pid)

        # Deploy (build runs eagerly: real export + parity check).
        r = await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version_a, "name": "iris-api"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        deployment = r.json()
        assert deployment["status"] == "healthy", deployment  # build completed inline
        assert deployment["active_build_id"] is not None
        slug = deployment["slug"]

        # Endpoint health is public; predict requires a key.
        r = await client.get(f"/api/v1/endpoints/{slug}/health")
        assert r.status_code == 200 and r.json()["status"] == "healthy"

        r = await client.post(
            f"/api/v1/endpoints/{slug}/predict", json={"inputs": [0.0, 0.0]}
        )
        assert r.status_code == 401  # no key

        key = (await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys",
            json={"name": "prod"}, headers=user["headers"],
        )).json()["key"]

        # Real prediction from the exported TorchScript.
        r = await client.post(
            f"/api/v1/endpoints/{slug}/predict",
            json={"inputs": [0.0, 0.0]},
            headers={"x-endpoint-key": key},
        )
        assert r.status_code == 200, r.text
        pred = r.json()
        assert len(pred["output"][0]) == 2  # 2-class output
        assert pred["argmax"][0] in (0, 1)
        # A batch works too.
        r = await client.post(
            f"/api/v1/endpoints/{slug}/predict",
            json={"inputs": [[0.0, 0.0], [4.0, 4.0]]},
            headers={"x-endpoint-key": key},
        )
        assert len(r.json()["output"]) == 2

        # metadata exposes the signature.
        r = await client.get(f"/api/v1/endpoints/{slug}/metadata")
        assert r.json()["signature"]["input_shape"] == [2]

        # Redeploy a second version → blue/green (new build becomes active,
        # old becomes previous).
        version_b = await _registered_version(client, user, pid)
        r = await client.post(
            f"/api/v1/deployments/{deployment['id']}/redeploy",
            json={"registry_version_id": version_b}, headers=user["headers"],
        )
        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}", headers=user["headers"]
        )
        after = r.json()
        assert after["status"] == "healthy"
        assert after["active_build_id"] != deployment["active_build_id"]
        assert after["previous_build_id"] == deployment["active_build_id"]

        # Instant rollback swaps active/previous.
        r = await client.post(
            f"/api/v1/deployments/{deployment['id']}/rollback", headers=user["headers"]
        )
        rolled = r.json()
        assert rolled["active_build_id"] == deployment["active_build_id"]

        # Endpoint still serves after rollback.
        r = await client.post(
            f"/api/v1/endpoints/{slug}/predict",
            json={"inputs": [3.9, 3.9]},
            headers={"x-endpoint-key": key},
        )
        assert r.status_code == 200


async def test_rollback_without_previous_conflicts(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "solo")
        pid = await make_project(client, user)
        version = await _registered_version(client, user, pid)
        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "single"},
            headers=user["headers"],
        )).json()

        r = await client.post(
            f"/api/v1/deployments/{deployment['id']}/rollback", headers=user["headers"]
        )
        assert r.status_code == 409  # nothing to roll back to


async def test_stopped_endpoint_refuses_predictions(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "stopper")
        pid = await make_project(client, user)
        version = await _registered_version(client, user, pid)
        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "temp"},
            headers=user["headers"],
        )).json()
        key = (await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys",
            json={"name": "k"}, headers=user["headers"],
        )).json()["key"]

        await client.post(
            f"/api/v1/deployments/{deployment['id']}/stop", headers=user["headers"]
        )
        r = await client.post(
            f"/api/v1/endpoints/{deployment['slug']}/predict",
            json={"inputs": [0.0, 0.0]},
            headers={"x-endpoint-key": key},
        )
        assert r.status_code == 503


async def _registered_text_version(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str
) -> str:
    from test_training import _sentiment_jsonl

    dataset = await create_dataset(client, user["headers"], pid, "reviews")
    r = await upload_and_complete(
        client, user["headers"], dataset["id"], "reviews.jsonl", _sentiment_jsonl()
    )
    dsv = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={
            "name": "sentiment-transformer",
            "task": "text_classification",
            "template": "text_classification_transformer",
            "template_params": {
                "vocab_size": 200, "seq_len": 16, "num_classes": 2,
                "embed_dim": 16, "nhead": 2,
            },
        },
        headers=user["headers"],
    )
    mv = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/runs",
        json={
            "model_version_id": mv,
            "dataset_version_id": dsv,
            "config": {"epochs": 2, "batch_size": 8, "val_fraction": 0.25},
        },
        headers=user["headers"],
    )
    run_id = r.json()["id"]
    assert r.json()["status"] == "succeeded", r.text
    model_id = (
        await client.post(
            f"/api/v1/projects/{pid}/registry",
            json={"name": f"sentiment-{uuid.uuid4().hex[:8]}"},
            headers=user["headers"],
        )
    ).json()["id"]
    version = (
        await client.post(
            f"/api/v1/registry/{model_id}/versions",
            json={"run_id": run_id}, headers=user["headers"],
        )
    ).json()
    return version["id"]


async def test_text_model_deploys_and_serves_token_inputs(client: httpx.AsyncClient) -> None:
    """Text models take integer token ids, not floats — export/serving must
    trace and run with torch.long, not the float32 every other modality
    uses. This is the regression test for that dtype path."""
    async with client:
        user = await make_user(client, "nlp-deployer")
        pid = await make_project(client, user)
        version = await _registered_text_version(client, user, pid)

        r = await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "sentiment-api"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        deployment = r.json()
        assert deployment["status"] == "healthy", deployment
        slug = deployment["slug"]

        r = await client.get(f"/api/v1/endpoints/{slug}/metadata")
        assert r.json()["signature"]["dtype"] == "long"

        key = (
            await client.post(
                f"/api/v1/deployments/{deployment['id']}/keys",
                json={"name": "prod"}, headers=user["headers"],
            )
        ).json()["key"]

        token_ids = [1] * 16  # any ids in [0, vocab_size) — just needs to run
        r = await client.post(
            f"/api/v1/endpoints/{slug}/predict",
            json={"inputs": token_ids},
            headers={"x-endpoint-key": key},
        )
        assert r.status_code == 200, r.text
        pred = r.json()
        assert len(pred["output"][0]) == 2  # 2-class output
