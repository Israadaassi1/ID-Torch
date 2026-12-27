"""XAI tests (FR-11): permutation feature importance on a registered model.

Trains on data where feature 0 is informative and feature 1 is noise;
permutation importance must rank feature 0 higher."""

import io
import random
from typing import Any

import httpx
import pytest
from PIL import Image

from helpers import make_project, make_user
from test_datasets import create_dataset, image_zip, upload_and_complete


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


async def test_shap_explanation_global_and_local(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "shapper")
        pid = await make_project(client, user)
        version_id = await _registered(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain",
            json={"method": "shap"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        r = await client.get(
            f"/api/v1/registry-versions/{version_id}/explanations",
            headers=user["headers"],
        )
        explanations = r.json()
        assert len(explanations) == 1
        result = explanations[0]
        assert result["status"] == "ready", result
        assert result["method"] == "shap"

        importances = {
            f["feature"]: f["importance"] for f in result["result"]["global_importance"]
        }
        assert set(importances) == {"f1", "f2"}
        # f1 is informative; f2 is pure noise — SHAP should reflect that too.
        assert importances["f1"] >= importances["f2"]

        local = result["result"]["local_explanations"]
        assert len(local) > 0
        assert {c["feature"] for c in local[0]["contributions"]} == {"f1", "f2"}


def _png(color: tuple[int, int, int], size: int = 32) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buffer, format="PNG")
    return buffer.getvalue()


async def _registered_image_model(
    client: httpx.AsyncClient, user: dict[str, Any], pid: str
) -> str:
    dataset = await create_dataset(client, user["headers"], pid, "colors")
    entries = {f"red/r{i}.png": _png((220, 20, 20)) for i in range(6)}
    entries |= {f"blue/b{i}.png": _png((20, 20, 220)) for i in range(6)}
    r = await upload_and_complete(
        client, user["headers"], dataset["id"], "colors.zip", image_zip(entries)
    )
    dsv = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={
            "name": "cnn",
            "task": "image_classification",
            "template": "image_classification_cnn",
            "template_params": {"input_shape": [3, 32, 32], "num_classes": 2},
        },
        headers=user["headers"],
    )
    mv = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/runs",
        json={
            "model_version_id": mv,
            "dataset_version_id": dsv,
            "config": {"epochs": 2, "batch_size": 4},
        },
        headers=user["headers"],
    )
    run_id = r.json()["id"]
    assert r.json()["status"] == "succeeded", r.text
    model_id = (
        await client.post(
            f"/api/v1/projects/{pid}/registry", json={"name": "colors-cnn"},
            headers=user["headers"],
        )
    ).json()["id"]
    return (
        await client.post(
            f"/api/v1/registry/{model_id}/versions",
            json={"run_id": run_id}, headers=user["headers"],
        )
    ).json()["id"]


async def _registered_text_model(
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
            f"/api/v1/projects/{pid}/registry", json={"name": "sentiment-registry"},
            headers=user["headers"],
        )
    ).json()["id"]
    return (
        await client.post(
            f"/api/v1/registry/{model_id}/versions",
            json={"run_id": run_id}, headers=user["headers"],
        )
    ).json()["id"]


async def test_attention_explanation_on_text_model(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "attention")
        pid = await make_project(client, user)
        version_id = await _registered_text_model(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain",
            json={"method": "attention"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        result = (
            await client.get(
                f"/api/v1/registry-versions/{version_id}/explanations",
                headers=user["headers"],
            )
        ).json()[0]
        assert result["status"] == "ready", result
        assert result["method"] == "attention"
        assert result["result"]["layer"] == "TransformerEncoderLayer"

        samples = result["result"]["samples"]
        assert len(samples) == 4  # 2 classes x 2 samples each
        for sample in samples:
            assert sample["true_class"] in {"positive", "negative"}
            assert sample["predicted_class"] in {"positive", "negative"}
            assert len(sample["tokens"]) == 16  # seq_len
            assert len(sample["attention"]) == 16
            # Attention weights are a distribution: non-negative, roughly sum to 1.
            assert all(v >= 0 for v in sample["attention"])
            assert abs(sum(sample["attention"]) - 1.0) < 1e-2


async def test_attention_explanation_covers_every_layer_and_head(
    client: httpx.AsyncClient,
) -> None:
    """FR-11.3: attention used to only report the last layer, averaged over
    heads. A 2-layer model now gets a full per-layer, per-head breakdown,
    with the single-vector "attention" field kept as the back-compat
    default (the last layer's across-heads mean)."""
    async with client:
        from test_training import _sentiment_jsonl

        user = await make_user(client, "attention2")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "reviews")
        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "reviews.jsonl", _sentiment_jsonl()
        )
        dsv = r.json()["id"]
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "deep-sentiment-transformer",
                "task": "text_classification",
                "template": "text_classification_transformer",
                "template_params": {
                    "vocab_size": 200, "seq_len": 16, "num_classes": 2,
                    "embed_dim": 16, "nhead": 2, "num_encoder_layers": 2,
                },
            },
            headers=user["headers"],
        )
        mv = r.json()["id"]
        r = await client.post(
            f"/api/v1/projects/{pid}/runs",
            json={"model_version_id": mv, "dataset_version_id": dsv, "config": {"epochs": 2}},
            headers=user["headers"],
        )
        run_id = r.json()["id"]
        r = await client.post(
            f"/api/v1/projects/{pid}/registry",
            json={"name": "deep-sentiment-registry"},
            headers=user["headers"],
        )
        registry_id = r.json()["id"]
        r = await client.post(
            f"/api/v1/registry/{registry_id}/versions",
            json={"run_id": run_id},
            headers=user["headers"],
        )
        version_id = r.json()["id"]

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain",
            json={"method": "attention"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        result = (
            await client.get(
                f"/api/v1/registry-versions/{version_id}/explanations",
                headers=user["headers"],
            )
        ).json()[0]
        assert result["status"] == "ready", result
        assert result["result"]["num_layers"] == 2

        for sample in result["result"]["samples"]:
            layers = sample["layers"]
            assert len(layers) == 2
            assert sample["attention"] == layers[-1]["attention_mean"]
            for layer in layers:
                assert len(layer["heads"]) == 2  # nhead=2
                for head in layer["heads"]:
                    assert len(head["attention"]) == 16  # seq_len
                    assert abs(sum(head["attention"]) - 1.0) < 1e-2
                manual_mean = [
                    sum(h["attention"][i] for h in layer["heads"]) / len(layer["heads"])
                    for i in range(16)
                ]
                for a, b in zip(manual_mean, layer["attention_mean"], strict=True):
                    assert abs(a - b) < 1e-2


async def test_embedding_projection_text(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "embedder3")
        pid = await make_project(client, user)
        version_id = await _registered_text_model(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain",
            json={"method": "embedding_projection"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        result = (
            await client.get(
                f"/api/v1/registry-versions/{version_id}/explanations",
                headers=user["headers"],
            )
        ).json()[0]
        assert result["status"] == "ready", result
        points = result["result"]["points"]
        assert len(points) == 16  # 8 per class, capped
        assert {p["label"] for p in points} == {"positive", "negative"}


async def test_text_methods_reject_non_text_dataset(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "mismatcher2")
        pid = await make_project(client, user)
        tabular_version = await _registered(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{tabular_version}/explain",
            json={"method": "attention"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        result = (
            await client.get(
                f"/api/v1/registry-versions/{tabular_version}/explanations",
                headers=user["headers"],
            )
        ).json()[0]
        assert result["status"] == "failed"
        assert "tabular" in result["error"]


async def test_grad_cam_explanation_on_image_model(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "gradcam")
        pid = await make_project(client, user)
        version_id = await _registered_image_model(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain",
            json={"method": "grad_cam"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        r = await client.get(
            f"/api/v1/registry-versions/{version_id}/explanations",
            headers=user["headers"],
        )
        explanations = r.json()
        assert len(explanations) == 1
        result = explanations[0]
        assert result["status"] == "ready", result
        assert result["method"] == "grad_cam"

        samples = result["result"]["samples"]
        assert len(samples) == 4  # 2 classes x 2 samples each
        for sample in samples:
            assert sample["true_class"] in {"red", "blue"}
            assert sample["predicted_class"] in {"red", "blue"}
            assert sample["original_png"].startswith("data:image/png;base64,")
            assert sample["heatmap_png"].startswith("data:image/png;base64,")


async def test_saliency_explanation_on_image_model(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "saliency")
        pid = await make_project(client, user)
        version_id = await _registered_image_model(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain",
            json={"method": "saliency"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        result = (
            await client.get(
                f"/api/v1/registry-versions/{version_id}/explanations",
                headers=user["headers"],
            )
        ).json()[0]
        assert result["status"] == "ready", result
        assert result["method"] == "saliency"
        assert result["result"]["layer"] == "input_gradient"

        samples = result["result"]["samples"]
        assert len(samples) == 4
        for sample in samples:
            assert sample["heatmap_png"].startswith("data:image/png;base64,")


async def test_activation_maps_on_image_model(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "activations")
        pid = await make_project(client, user)
        version_id = await _registered_image_model(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain",
            json={"method": "activation_maps"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        result = (
            await client.get(
                f"/api/v1/registry-versions/{version_id}/explanations",
                headers=user["headers"],
            )
        ).json()[0]
        assert result["status"] == "ready", result
        assert result["method"] == "activation_maps"

        samples = result["result"]["samples"]
        assert len(samples) == 2  # one sample per class
        for sample in samples:
            assert sample["true_class"] in {"red", "blue"}
            assert sample["original_png"].startswith("data:image/png;base64,")
            layers = sample["layers"]
            # image_classification_cnn has two Conv2d layers (conv1, conv2).
            assert [layer_entry["layer"] for layer_entry in layers] == ["conv1", "conv2"]
            for layer_entry in layers:
                assert layer_entry["heatmap_png"].startswith("data:image/png;base64,")


async def test_explain_method_must_match_dataset_modality(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "mismatcher")
        pid = await make_project(client, user)

        tabular_version = await _registered(client, user, pid)
        r = await client.post(
            f"/api/v1/registry-versions/{tabular_version}/explain",
            json={"method": "grad_cam"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        result = (
            await client.get(
                f"/api/v1/registry-versions/{tabular_version}/explanations",
                headers=user["headers"],
            )
        ).json()[0]
        assert result["status"] == "failed"
        assert "tabular" in result["error"]

        image_version = await _registered_image_model(client, user, pid)
        r = await client.post(
            f"/api/v1/registry-versions/{image_version}/explain",
            json={"method": "shap"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        result = (
            await client.get(
                f"/api/v1/registry-versions/{image_version}/explanations",
                headers=user["headers"],
            )
        ).json()[0]
        assert result["status"] == "failed"
        assert "image" in result["error"]


async def test_embedding_projection_tabular(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "embedder")
        pid = await make_project(client, user)
        version_id = await _registered(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain",
            json={"method": "embedding_projection"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        result = (
            await client.get(
                f"/api/v1/registry-versions/{version_id}/explanations",
                headers=user["headers"],
            )
        ).json()[0]
        assert result["status"] == "ready", result
        points = result["result"]["points"]
        assert len(points) == 80  # the full informative_csv sample
        assert {p["label"] for p in points} == {"a", "b"}
        for p in points:
            assert isinstance(p["x"], float)
            assert isinstance(p["y"], float)


async def test_embedding_projection_image(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "embedder2")
        pid = await make_project(client, user)
        version_id = await _registered_image_model(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/explain",
            json={"method": "embedding_projection"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        result = (
            await client.get(
                f"/api/v1/registry-versions/{version_id}/explanations",
                headers=user["headers"],
            )
        ).json()[0]
        assert result["status"] == "ready", result
        points = result["result"]["points"]
        assert len(points) == 12  # 6 red + 6 blue
        assert {p["label"] for p in points} == {"red", "blue"}


async def test_predict_sample_tabular(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "inspector")
        pid = await make_project(client, user)
        version_id = await _registered(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={"inputs": [0.1, 2.5]},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert isinstance(body["predicted_class"], int)
        assert len(body["probabilities"]) == 2
        assert abs(sum(body["probabilities"]) - 1.0) < 1e-3
        assert body["probabilities"][body["predicted_class"]] == body["confidence"]

        # Missing the required field for a tabular model → clear 422.
        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={},
            headers=user["headers"],
        )
        assert r.status_code == 422

        # Oversized payloads are rejected before any decode/inference work.
        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={"inputs": [0.0] * 10_001},
            headers=user["headers"],
        )
        assert r.status_code == 422
        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={"text": "x" * 20_001},
            headers=user["headers"],
        )
        assert r.status_code == 422
        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={"image_base64": "x" * 8_000_001},
            headers=user["headers"],
        )
        assert r.status_code == 422


async def test_predict_sample_image(client: httpx.AsyncClient) -> None:
    import base64

    async with client:
        user = await make_user(client, "inspector2")
        pid = await make_project(client, user)
        version_id = await _registered_image_model(client, user, pid)

        red_b64 = base64.b64encode(_png((220, 20, 20))).decode()
        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={"image_base64": red_b64},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["predicted_class"] in {"red", "blue"}
        assert body["classes"] == ["blue", "red"]
        assert len(body["probabilities"]) == 2
        # FR-11.5: no explanation was asked for, so none is computed.
        assert body["original_png"] is None
        assert body["heatmap_png"] is None


@pytest.mark.parametrize("method", ["grad_cam", "saliency"])
async def test_predict_sample_image_with_explanation(
    client: httpx.AsyncClient, method: str
) -> None:
    """FR-11.5: explaining the exact sample just uploaded, not a stored
    dataset sample — opt-in via explain_method, reusing the same
    attribution core as the dataset-sample Grad-CAM/saliency explainer."""
    import base64

    async with client:
        user = await make_user(client, f"inspector-{method}")
        pid = await make_project(client, user)
        version_id = await _registered_image_model(client, user, pid)

        red_b64 = base64.b64encode(_png((220, 20, 20))).decode()
        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={"image_base64": red_b64, "explain_method": method},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["predicted_class"] in {"red", "blue"}
        images = {}
        for key in ("original_png", "heatmap_png"):
            assert body[key].startswith("data:image/png;base64,"), body[key][:40]
            decoded = base64.b64decode(body[key].split(",", 1)[1])
            assert decoded[:4] == b"\x89PNG", "not a PNG (bad magic bytes)"
            # Flat colours compress to ~100 bytes, so check pixels, not size.
            images[key] = Image.open(io.BytesIO(decoded)).convert("RGB")
            assert images[key].size == (32, 32)  # the model's input size
        assert images["original_png"].getcolors() == [(32 * 32, (220, 20, 20))]
        # The overlay is 60% of the original with the attribution added in red.
        red, green, blue = images["heatmap_png"].split()
        assert green.getextrema() == (12, 12) and blue.getextrema() == (12, 12)
        low, high = red.getextrema()
        assert low >= 132 and high > 132, "no attribution in the heatmap"


async def test_predict_sample_rejects_unknown_explain_method(
    client: httpx.AsyncClient,
) -> None:
    import base64

    async with client:
        user = await make_user(client, "inspector-bad-method")
        pid = await make_project(client, user)
        version_id = await _registered_image_model(client, user, pid)

        red_b64 = base64.b64encode(_png((220, 20, 20))).decode()
        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={"image_base64": red_b64, "explain_method": "nonsense"},
            headers=user["headers"],
        )
        assert r.status_code == 422


async def test_predict_sample_text_with_attention_explanation(
    client: httpx.AsyncClient,
) -> None:
    """FR-11.3/11.5: explaining the exact text sample just typed in, not a
    stored dataset sample — the same per-layer, per-head attention core
    the dataset-sample explainer uses, now also reachable via
    predict-sample's opt-in explain_method."""
    async with client:
        user = await make_user(client, "inspector-attention")
        pid = await make_project(client, user)
        version_id = await _registered_text_model(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={
                "text": "this was a wonderful and excellent experience",
                "explain_method": "attention",
            },
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["predicted_class"] in {"positive", "negative"}
        assert len(body["tokens"]) == 16  # seq_len
        assert len(body["layers"]) == 1  # default num_encoder_layers
        assert body["attention"] == body["layers"][-1]["attention_mean"]
        for head in body["layers"][0]["heads"]:
            assert len(head["attention"]) == 16
            assert abs(sum(head["attention"]) - 1.0) < 1e-2


async def test_predict_sample_text(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "inspector3")
        pid = await make_project(client, user)
        version_id = await _registered_text_model(client, user, pid)

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={"text": "this was a wonderful and excellent experience"},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["predicted_class"] in {"positive", "negative"}
        assert body["classes"] == ["negative", "positive"]
        assert len(body["probabilities"]) == 2

        r = await client.post(
            f"/api/v1/registry-versions/{version_id}/predict-sample",
            json={},
            headers=user["headers"],
        )
        assert r.status_code == 422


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
