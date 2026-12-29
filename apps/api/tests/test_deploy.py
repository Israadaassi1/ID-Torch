"""Deployment E2E (FR-13): register → deploy → real TorchScript export +
parity → live /predict → blue/green redeploy → instant rollback.

Uses real torch export in a subprocess (like training tests) — a few
seconds. The endpoint serves genuine predictions from the artifact.
"""

import io
import runpy
import uuid
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from studio_ir import render_model_code

from helpers import make_project, make_user
from studio_api.deploy.bundle import build_bundle_zip
from studio_api.mlmodels.templates import tabular_mlp, text_classification_transformer
from test_datasets import create_dataset, upload_and_complete
from test_serving import no_model_servers, serve_model  # noqa: F401 (a fixture)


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


async def test_endpoint_key_list_and_revoke(client: httpx.AsyncClient) -> None:
    """R3.5: authenticate_endpoint has checked revoked_at since the key was
    first minted — only the list/revoke endpoints were missing."""
    async with client:
        user = await make_user(client, "keymgr")
        pid = await make_project(client, user)
        version = await _registered_version(client, user, pid)
        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "keyed"},
            headers=user["headers"],
        )).json()
        slug = deployment["slug"]

        created = (await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys",
            json={"name": "prod"}, headers=user["headers"],
        )).json()
        plain_key = created["key"]

        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/keys", headers=user["headers"]
        )
        assert r.status_code == 200, r.text
        listed = r.json()
        assert len(listed) == 1
        assert listed[0]["id"] == created["id"]
        assert listed[0]["name"] == "prod"
        assert listed[0]["revoked_at"] is None
        assert "key" not in listed[0] and "key_hash" not in listed[0]  # never leaked

        # The key works until revoked.
        r = await client.post(
            f"/api/v1/endpoints/{slug}/predict",
            json={"inputs": [0.0, 0.0]},
            headers={"x-endpoint-key": plain_key},
        )
        assert r.status_code == 200, r.text

        r = await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys/{created['id']}/revoke",
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["revoked_at"] is not None

        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/keys", headers=user["headers"]
        )
        assert r.json()[0]["revoked_at"] is not None

        # Revoked keys no longer authenticate.
        r = await client.post(
            f"/api/v1/endpoints/{slug}/predict",
            json={"inputs": [0.0, 0.0]},
            headers={"x-endpoint-key": plain_key},
        )
        assert r.status_code == 401, r.text

        # Revoking twice is a conflict, not a silent no-op.
        r = await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys/{created['id']}/revoke",
            headers=user["headers"],
        )
        assert r.status_code == 409, r.text

        # A key id that isn't real (or belongs elsewhere) 404s, existence not leaked.
        r = await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys/{uuid.uuid4()}/revoke",
            headers=user["headers"],
        )
        assert r.status_code == 404, r.text


async def test_bundle_download_redirects_to_a_presigned_zip(
    client: httpx.AsyncClient,
) -> None:
    """FR-13.6: every successful build now produces a self-host bundle
    alongside the managed endpoint, not gated behind a separate deploy
    target — so it's always available as a downloadable alternative."""
    async with client:
        user = await make_user(client, "bundler")
        pid = await make_project(client, user)
        version = await _registered_version(client, user, pid)
        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "bundled"},
            headers=user["headers"],
        )).json()
        assert deployment["status"] == "healthy"

        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/bundle",
            headers=user["headers"],
            follow_redirects=False,
        )
        assert r.status_code == 307, r.text
        assert "self-host.zip" in r.headers["location"]

        # An outsider gets 404 — existence not leaked.
        outsider = await make_user(client, "bundle-outsider")
        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/bundle",
            headers=outsider["headers"],
        )
        assert r.status_code == 404


async def test_torchserve_archive_download_redirects_to_a_presigned_mar(
    client: httpx.AsyncClient,
) -> None:
    """R3.3, FR-13.2: a `.mar` for an operator who already runs TorchServe.

    Per-build rather than active-build-only, like the TorchScript and ONNX
    downloads and unlike the self-host bundle: someone registering a model
    with TorchServe may want the build they already validated."""
    async with client:
        user = await make_user(client, "archiver")
        pid = await make_project(client, user)
        version = await _registered_version(client, user, pid)
        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "archived"},
            headers=user["headers"],
        )).json()
        assert deployment["status"] == "healthy"

        builds = (await client.get(
            f"/api/v1/deployments/{deployment['id']}/builds", headers=user["headers"],
        )).json()
        build_id = builds[0]["id"]

        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/builds/{build_id}/mar",
            headers=user["headers"],
            follow_redirects=False,
        )
        assert r.status_code == 307, r.text
        assert "model.mar" in r.headers["location"]

        # An outsider gets 404 — existence not leaked.
        outsider = await make_user(client, "mar-outsider")
        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/builds/{build_id}/mar",
            headers=outsider["headers"],
        )
        assert r.status_code == 404


async def test_build_history_reports_the_parity_smoke_report_and_artifact_flags(
    client: httpx.AsyncClient,
) -> None:
    """R3.3 export UI: build.py has always computed a parity report
    (torchscript_parity_max_abs, onnx_parity_max_abs, onnx_included,
    output_shape) and stored it on the build row — this is the first time
    anything has ever read it back out."""
    async with client:
        user = await make_user(client, "exportdetails")
        pid = await make_project(client, user)
        version = await _registered_version(client, user, pid)
        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "exported"},
            headers=user["headers"],
        )).json()
        assert deployment["status"] == "healthy"

        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/builds", headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        builds = r.json()
        assert len(builds) == 1
        build = builds[0]
        assert build["status"] == "ready"
        assert build["has_torchscript"] is True
        report = build["smoke_report"]
        assert report is not None
        assert report["ok"] is True
        assert isinstance(report["torchscript_parity_max_abs"], float)
        assert report["torchscript_parity_max_abs"] < 1e-4
        # A plain Linear-based tabular MLP exports to ONNX cleanly — this is
        # the real export/parity pipeline (R3.3), not mocked.
        assert build["has_onnx"] is True
        assert isinstance(report["onnx_parity_max_abs"], float)
        assert report["onnx_included"] is True
        # R3.3: a TorchServe archive is built from the same TorchScript
        # artifact, so it exists for exactly the builds that export cleanly.
        assert build["has_mar"] is True


async def test_torchscript_and_onnx_download_redirect_to_presigned_urls(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "artifactdl")
        pid = await make_project(client, user)
        version = await _registered_version(client, user, pid)
        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "artifacts"},
            headers=user["headers"],
        )).json()
        build_id = (await client.get(
            f"/api/v1/deployments/{deployment['id']}/builds", headers=user["headers"],
        )).json()[0]["id"]

        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/builds/{build_id}/torchscript",
            headers=user["headers"], follow_redirects=False,
        )
        assert r.status_code == 307, r.text
        assert "model.ts" in r.headers["location"]

        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/builds/{build_id}/onnx",
            headers=user["headers"], follow_redirects=False,
        )
        assert r.status_code == 307, r.text
        assert "model.onnx" in r.headers["location"]

        # An outsider gets 404 — same existence-not-leaked rule as the bundle.
        outsider = await make_user(client, "artifact-outsider")
        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/builds/{build_id}/torchscript",
            headers=outsider["headers"],
        )
        assert r.status_code == 404

        # A build id from a different deployment must not resolve either,
        # even for a member of this project.
        other = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "other-artifacts"},
            headers=user["headers"],
        )).json()
        r = await client.get(
            f"/api/v1/deployments/{other['id']}/builds/{build_id}/torchscript",
            headers=user["headers"],
        )
        assert r.status_code == 404


async def test_failed_redeploy_falls_back_to_the_still_healthy_previous_build(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3.2: a failed redeploy must not leave the endpoint stuck at
    `deploying` forever — the previous build is still healthy and must keep
    serving. (Before the fix, `_fail_build` only ever reset a *first* build's
    failure back to a terminal status; a redeploy's failure left
    `deployment.status` wedged at `deploying`, and the serving path refuses
    anything but `healthy` — so a perfectly good endpoint would 503
    indefinitely after one bad redeploy.)"""
    async with client:
        user = await make_user(client, "redeploy-fail")
        pid = await make_project(client, user)
        version_a = await _registered_version(client, user, pid)

        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version_a, "name": "flaky"},
            headers=user["headers"],
        )).json()
        assert deployment["status"] == "healthy"
        key = (await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys",
            json={"name": "k"}, headers=user["headers"],
        )).json()["key"]

        version_b = await _registered_version(client, user, pid)

        from studio_api.deploy import build as build_module

        async def _broken_export(workspace: Any) -> tuple[None, str]:
            return None, "simulated export failure"

        monkeypatch.setattr(build_module, "_run_export", _broken_export)

        r = await client.post(
            f"/api/v1/deployments/{deployment['id']}/redeploy",
            json={"registry_version_id": version_b}, headers=user["headers"],
        )
        assert r.status_code == 200, r.text

        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}", headers=user["headers"]
        )
        after = r.json()
        # Not stuck at "deploying" — fell back to healthy on the old build.
        assert after["status"] == "healthy"
        assert after["active_build_id"] == deployment["active_build_id"]

        # Serving is uninterrupted throughout.
        r = await client.post(
            f"/api/v1/endpoints/{deployment['slug']}/predict",
            json={"inputs": [0.0, 0.0]},
            headers={"x-endpoint-key": key},
        )
        assert r.status_code == 200, r.text

        # The failure is visible in build history, not silently swallowed.
        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/builds", headers=user["headers"]
        )
        builds = r.json()
        assert len(builds) == 2
        failed = [b for b in builds if b["status"] == "failed"]
        assert len(failed) == 1
        assert "simulated export failure" in failed[0]["error"]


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


async def test_rate_limit_caps_endpoint_traffic_regardless_of_key(
    client: httpx.AsyncClient,
) -> None:
    """R3.5: a deployment-specific cap, independent of the platform-wide
    limiter — bucketed by deployment id, so it bounds total load even
    across multiple distinct endpoint keys (unlike the platform limiter,
    which buckets by caller identity/IP)."""
    async with client:
        user = await make_user(client, "capped")
        pid = await make_project(client, user)
        version = await _registered_version(client, user, pid)
        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "capped-api"},
            headers=user["headers"],
        )).json()

        r = await client.patch(
            f"/api/v1/deployments/{deployment['id']}/rate-limit",
            json={"rate_limit_per_minute": 2},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["rate_limit_per_minute"] == 2

        key_a = (await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys",
            json={"name": "a"}, headers=user["headers"],
        )).json()["key"]
        key_b = (await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys",
            json={"name": "b"}, headers=user["headers"],
        )).json()["key"]

        # Two different keys share the same deployment-level budget.
        r = await client.post(
            f"/api/v1/endpoints/{deployment['slug']}/predict",
            json={"inputs": [0.0, 0.0]},
            headers={"x-endpoint-key": key_a},
        )
        assert r.status_code == 200, r.text
        r = await client.post(
            f"/api/v1/endpoints/{deployment['slug']}/predict",
            json={"inputs": [0.0, 0.0]},
            headers={"x-endpoint-key": key_b},
        )
        assert r.status_code == 200, r.text

        r = await client.post(
            f"/api/v1/endpoints/{deployment['slug']}/predict",
            json={"inputs": [0.0, 0.0]},
            headers={"x-endpoint-key": key_a},
        )
        assert r.status_code == 429, r.text
        body = r.json()
        assert body["error"]["code"] == "rate.limited"
        assert body["error"]["details"]["retry_after_seconds"] >= 1

        # Clearing the cap lets traffic through again.
        r = await client.patch(
            f"/api/v1/deployments/{deployment['id']}/rate-limit",
            json={"rate_limit_per_minute": None},
            headers=user["headers"],
        )
        assert r.status_code == 200
        assert r.json()["rate_limit_per_minute"] is None
        r = await client.post(
            f"/api/v1/endpoints/{deployment['slug']}/predict",
            json={"inputs": [0.0, 0.0]},
            headers={"x-endpoint-key": key_a},
        )
        assert r.status_code == 200, r.text


async def test_rate_limit_requires_editor_role(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner2")
        viewer = await make_user(client, "viewer2")
        pid = await make_project(client, owner)
        from helpers import add_member

        await add_member(client, pid, owner, viewer, "viewer")
        version = await _registered_version(client, owner, pid)
        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "rbac-api"},
            headers=owner["headers"],
        )).json()

        r = await client.patch(
            f"/api/v1/deployments/{deployment['id']}/rate-limit",
            json={"rate_limit_per_minute": 10},
            headers=viewer["headers"],
        )
        assert r.status_code == 403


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

        # Right shape, but ids the embedding has no row for: the caller's error.
        for bad_id in (200, -1):
            r = await client.post(
                f"/api/v1/endpoints/{slug}/predict",
                json={"inputs": [bad_id] + [1] * 15},
                headers={"x-endpoint-key": key},
            )
            assert r.status_code == 422, r.text
            error = r.json()["error"]
            assert error["code"] == "validation.failed"
            assert "between 0 and 199" in error["message"]
            assert error["details"]["vocab_size"] == 200
        r = await client.post(
            f"/api/v1/endpoints/{slug}/predict",
            json={"inputs": [0, 199] * 8},  # the two ends of the vocabulary
            headers={"x-endpoint-key": key},
        )
        assert r.status_code == 200, r.text


async def test_wrong_sized_input_is_a_422_and_is_still_logged_as_an_error(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "badshape")
        pid = await make_project(client, user)
        version = await _registered_version(client, user, pid)
        deployment = (await client.post(
            f"/api/v1/projects/{pid}/deployments",
            json={"registry_version_id": version, "name": "shape-api"},
            headers=user["headers"],
        )).json()
        key = (await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys",
            json={"name": "k"}, headers=user["headers"],
        )).json()["key"]

        # Too many values, too few, ragged rows, and nothing at all.
        bad: list[Any] = [[0.0, 0.0, 0.0, 0.0], [[0.0]], [[0.0, 0.0], [0.0]], []]
        for inputs in bad:
            r = await client.post(
                f"/api/v1/endpoints/{deployment['slug']}/predict",
                json={"inputs": inputs},
                headers={"x-endpoint-key": key},
            )
            assert r.status_code == 422, (inputs, r.text)
            error = r.json()["error"]
            assert error["code"] == "validation.failed"
            assert "shape [2]" in error["message"]
            assert error["details"]["expected_shape"] == [2]

        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/metrics", headers=user["headers"]
        )
        assert r.json()["errors_window"] == len(bad)


async def test_a_model_failure_on_well_shaped_input_is_not_reported_as_bad_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from studio_api.deploy import inference

    class Broken(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.numel() > 0:
                raise RuntimeError("corrupt weights")
            return x

    serve_model(monkeypatch, Broken())
    with pytest.raises(RuntimeError, match="corrupt weights"):
        await inference.predict(uuid.uuid4(), "k", [0.0, 0.0], "float32", [2])


async def test_a_model_failure_on_valid_token_ids_is_not_reported_as_bad_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from studio_api.deploy import inference

    class Broken(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(200, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.embed(x)
            if y.numel() > 0:
                raise RuntimeError("corrupt weights")
            return y

    serve_model(monkeypatch, Broken())
    with pytest.raises(RuntimeError, match="corrupt weights"):
        await inference.predict(uuid.uuid4(), "k", [0.0, 199.0], "long", [2])


def _serve_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: Any, example: Any,
    signature: dict[str, Any],
) -> TestClient:
    """Unzip a real bundle for a traced model and run its server.py."""
    import torch

    torch.jit.trace(model, example, check_trace=False).save(str(tmp_path / "traced.ts"))
    data = build_bundle_zip(
        slug="m", model_bytes=(tmp_path / "traced.ts").read_bytes(), signature=signature
    )
    zipfile.ZipFile(io.BytesIO(data)).extractall(tmp_path / "bundle")
    monkeypatch.chdir(tmp_path / "bundle")  # server.py loads "model.ts"
    return TestClient(runpy.run_path("server.py")["app"])


def _self_host_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ir: Any, example: Any, dtype: str
) -> TestClient:
    namespace: dict[str, Any] = {}
    exec(render_model_code(ir), namespace)  # noqa: S102 — our own codegen
    return _serve_bundle(
        tmp_path, monkeypatch, namespace[ir.name]().eval(), example,
        {"input_shape": ir.input_shape, "dtype": dtype},
    )


def _assert_invalid(server: TestClient, inputs: Any, message: str) -> None:
    r = server.post("/predict", json={"inputs": inputs})
    assert r.status_code == 422, (inputs, r.text)
    assert r.json()["error"]["code"] == "validation.failed"
    assert message in r.json()["error"]["message"], r.text


def test_self_host_server_rejects_wrong_sized_ragged_and_empty_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    server = _self_host_client(
        tmp_path, monkeypatch, tabular_mlp(num_features=2, num_outputs=2),
        torch.randn(2, 2), "float32",
    )
    assert server.post("/predict", json={"inputs": [0.0, 0.0]}).status_code == 200
    batch = server.post("/predict", json={"inputs": [[0.0, 0.0], [1.0, 1.0]]})
    assert len(batch.json()["output"]) == 2
    for inputs in ([0.0, 0.0, 0.0, 0.0], [[0.0]]):
        _assert_invalid(server, inputs, "do not fit this model")
    _assert_invalid(server, [], "Inputs are empty")
    _assert_invalid(server, [[0.0, 0.0], [0.0]], "not a rectangular array")


# Models that accept an empty tensor: without a check, argmax is what fails.
_TAKES_EMPTY = [("relu", "float32"), ("embedding", "long")]


def _taking_empty(kind: str) -> tuple[Any, Any]:
    import torch

    if kind == "relu":
        return torch.nn.ReLU(), torch.zeros(1, 2)
    return torch.nn.Embedding(5, 2), torch.zeros(1, 2, dtype=torch.long)


@pytest.mark.parametrize("empty", [[], [[]]])
@pytest.mark.parametrize(("kind", "dtype"), _TAKES_EMPTY)
async def test_hosted_predict_rejects_empty_input(
    monkeypatch: pytest.MonkeyPatch, kind: str, dtype: str, empty: Any
) -> None:
    from studio_api.deploy import inference
    from studio_api.errors import ApiError

    serve_model(monkeypatch, _taking_empty(kind)[0])
    with pytest.raises(ApiError) as raised:
        await inference.predict(uuid.uuid4(), "k", empty, dtype, [2])
    assert (raised.value.status, raised.value.code) == (422, "validation.failed")
    assert raised.value.message == (
        "Inputs are empty. Expected one sample of shape [2], or a batch of them."
    )


@pytest.mark.parametrize(("kind", "dtype"), _TAKES_EMPTY)
def test_self_host_server_rejects_empty_input_a_model_would_accept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, dtype: str
) -> None:
    model, example = _taking_empty(kind)
    server = _serve_bundle(
        tmp_path, monkeypatch, model, example, {"input_shape": [2], "dtype": dtype}
    )
    for empty in ([], [[]]):
        _assert_invalid(server, empty, "Inputs are empty. Expected one sample of shape [2]")


def test_self_host_server_rejects_ids_outside_the_vocabulary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    ir = text_classification_transformer(vocab_size=50, seq_len=4, embed_dim=16, nhead=2)
    server = _self_host_client(
        tmp_path, monkeypatch, ir, torch.randint(0, 50, (2, 4)), "long"
    )
    assert server.post("/predict", json={"inputs": [0, 49, 1, 2]}).status_code == 200
    for bad_id in (50, -1):
        _assert_invalid(server, [bad_id, 1, 1, 1], "between 0 and 49")


# JSON has no NaN, but Python's parser (and so the API) accepts these.
NON_FINITE_BODIES = (
    '{"inputs": [NaN, 0]}', '{"inputs": [[0, Infinity]]}', '{"inputs": [1e39, 0]}'
)
JSON = {"content-type": "application/json"}


def test_self_host_server_rejects_non_finite_input_and_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    class Divide(torch.nn.Module):
        def forward(self, x: Any) -> Any:
            return x / x

    server = _serve_bundle(
        tmp_path, monkeypatch, Divide(), torch.ones(2, 2),
        {"input_shape": [2], "dtype": "float32"},
    )
    for body in NON_FINITE_BODIES:
        r = server.post("/predict", content=body, headers=JSON)
        assert r.status_code == 422, (body, r.text)
        assert "finite" in r.json()["error"]["message"]
    r = server.post("/predict", json={"inputs": [0.0, 0.0]})  # 0/0
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "model.non_finite_output"


async def _deployed(client: httpx.AsyncClient, label: str) -> tuple[Any, str, str, dict[str, Any]]:
    """(user, project id, registry version id, deployment) for a live endpoint."""
    user = await make_user(client, label)
    pid = await make_project(client, user)
    version = await _registered_version(client, user, pid)
    r = await client.post(
        f"/api/v1/projects/{pid}/deployments",
        json={"registry_version_id": version, "name": f"{label}-api"},
        headers=user["headers"],
    )
    assert r.json()["status"] == "healthy", r.text
    return user, pid, version, r.json()


async def test_non_finite_values_are_answered_and_logged_not_crashed_on(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with client:
        user, _pid, _version, deployment = await _deployed(client, "nonfinite")
        key = (await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys",
            json={"name": "k"}, headers=user["headers"],
        )).json()["key"]
        url = f"/api/v1/endpoints/{deployment['slug']}/predict"
        for body in NON_FINITE_BODIES:
            r = await client.post(url, content=body, headers={**JSON, "x-endpoint-key": key})
            assert r.status_code == 422, (body, r.text)
            assert r.json()["error"]["code"] == "validation.failed"

        import torch

        class Gone(torch.nn.Module):  # a model gone wrong
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * float("nan")

        serve_model(monkeypatch, Gone())
        r = await client.post(url, json={"inputs": [0.0, 0.0]}, headers={"x-endpoint-key": key})
        assert r.status_code == 500, r.text
        assert r.json()["error"]["code"] == "model.non_finite_output"

        r = await client.get(
            f"/api/v1/deployments/{deployment['id']}/metrics", headers=user["headers"]
        )
        assert r.json()["errors_window"] == len(NON_FINITE_BODIES) + 1


@pytest.mark.parametrize("when", ["_run_export", "_ready_and_activate"])
async def test_a_cancelled_build_never_activates(
    client: httpx.AsyncClient, db_session: Any, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    from sqlalchemy import select, update
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import NullPool

    from studio_api.deploy import build as build_job
    from studio_api.models import BuildStatus, DeploymentBuild, Job, JobStatus
    from studio_api.settings import get_settings

    async with client:
        user, pid, version, deployment = await _deployed(client, f"cancel{when}".replace("_", ""))
        real = getattr(build_job, when)

        async def cancel_then_continue(*args: Any) -> Any:
            # The job runs on its own event loop, where db_session can't be used.
            engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
            async with engine.begin() as connection:
                cancelled = await connection.execute(
                    update(Job)
                    .where(
                        Job.project_id == uuid.UUID(pid),  # other tests leave jobs behind
                        Job.kind == "build.deployment",
                        Job.status == JobStatus.running,
                    )
                    .values(status=JobStatus.cancelled)
                )
            await engine.dispose()
            assert cancelled.rowcount == 1
            return await real(*args)

        monkeypatch.setattr(build_job, when, cancel_then_continue)
        r = await client.post(
            f"/api/v1/deployments/{deployment['id']}/redeploy",
            json={"registry_version_id": version}, headers=user["headers"],
        )
        assert r.status_code == 200, r.text

        # The build that was serving still is.
        assert r.json()["status"] == "healthy"
        assert r.json()["active_build_id"] == deployment["active_build_id"]
        newest = await db_session.scalar(
            select(DeploymentBuild)
            .where(DeploymentBuild.deployment_id == uuid.UUID(deployment["id"]))
            .order_by(DeploymentBuild.created_at.desc())
            .limit(1)
        )
        assert newest.status == BuildStatus.failed and "Cancelled" in newest.error
