"""Prediction inspector (FR-11.5): run any registered model on a single
sample and return its confidence distribution. Deliberately lighter than
the explain worker — no background job, no full dataset re-download, just
the checkpoint + model.py + (for images) the class list already sitting on
the dataset version row."""

import base64
import importlib.util
import io
import tempfile
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import Dataset, DatasetVersion, Modality, ModelVersion, RegistryVersion
from studio_api.storage import service as storage


def _load_model(workspace: Path, entrypoint: str) -> Any:
    import torch

    entry_file, entry_attr = entrypoint.split(":")
    spec = importlib.util.spec_from_file_location("usermodel", workspace / entry_file)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = getattr(module, entry_attr)()
    state = torch.load(workspace / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _predict_tabular(workspace: Path, entrypoint: str, inputs: list[float]) -> dict[str, Any]:
    import torch

    model = _load_model(workspace, entrypoint)
    with torch.no_grad():
        logits = model(torch.tensor([inputs], dtype=torch.float32))
        probs = torch.softmax(logits, dim=-1)[0].tolist()
    predicted = int(max(range(len(probs)), key=lambda i: probs[i]))
    return {
        "predicted_class": predicted,
        "confidence": round(probs[predicted], 4),
        "probabilities": [round(p, 4) for p in probs],
    }


def _explain_image_sample(
    model: Any, tensor: Any, original_rgb_image: Any, method: str
) -> tuple[int, list[float], dict[str, str]]:
    """Grad-CAM / saliency for the exact uploaded sample (FR-11.5) — the same
    attribution core as explain/worker.py's dataset-sample explainer
    (_image_attribution_explain), against this one ad-hoc tensor instead of
    walking stored dataset images. Needs a version of the tensor that
    requires grad, so the caller must not have run this under
    torch.no_grad()."""
    import numpy as np
    import torch
    from captum.attr import LayerAttribution, LayerGradCam, Saliency

    from studio_api.explain.worker import (
        _last_conv_layer,
        _normalize_heat,
        _overlay,
        _png_data_uri,
    )

    height, width = tensor.shape[-2], tensor.shape[-1]
    grad_tensor = tensor.clone().requires_grad_()
    target_layer = _last_conv_layer(model) if method == "grad_cam" else None
    attributor = LayerGradCam(model, target_layer) if method == "grad_cam" else Saliency(model)

    logits = model(grad_tensor)
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    predicted = int(max(range(len(probs)), key=lambda i: probs[i]))

    if method == "grad_cam":
        cam = attributor.attribute(grad_tensor, target=predicted, relu_attributions=True)
        cam = LayerAttribution.interpolate(cam, (height, width))
        heat = cam[0, 0].detach().numpy()
    else:
        grads = attributor.attribute(grad_tensor, target=predicted, abs=True)
        heat = grads[0].detach().numpy().max(axis=0)  # max over channels

    heat = _normalize_heat(heat)
    base_rgb = np.asarray(original_rgb_image, dtype="float32")
    overlay = _overlay(base_rgb, heat)
    png = {
        "original_png": _png_data_uri(np.asarray(original_rgb_image)),
        "heatmap_png": _png_data_uri(overlay),
    }
    return predicted, probs, png


def _predict_image(
    workspace: Path, entrypoint: str, image_base64: str,
    input_shape: list[int], classes: list[str], explain_method: str | None = None,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image

    channels, height, width = input_shape
    raw = base64.b64decode(image_base64)
    mode = "L" if channels == 1 else "RGB"
    image = Image.open(io.BytesIO(raw)).convert(mode).resize((width, height))
    array = np.asarray(image, dtype="float32") / 255.0
    array = array[None, :, :] if channels == 1 else array.transpose(2, 0, 1)
    x = torch.from_numpy(array.copy()).unsqueeze(0)

    model = _load_model(workspace, entrypoint)
    png: dict[str, str] = {}
    if explain_method:
        predicted, probs, png = _explain_image_sample(
            model, x, image.convert("RGB"), explain_method
        )
    else:
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=-1)[0].tolist()
        predicted = int(max(range(len(probs)), key=lambda i: probs[i]))
    label = classes[predicted] if predicted < len(classes) else str(predicted)
    return {
        "predicted_class": label,
        "confidence": round(probs[predicted], 4),
        "probabilities": [round(p, 4) for p in probs],
        "classes": classes,
        **png,
    }


def _tokenize(text: str) -> list[str]:
    import re

    return re.findall(r"[a-z0-9]+", text.lower())


def _predict_text(workspace: Path, entrypoint: str, text: str) -> dict[str, Any]:
    import json

    import torch

    state = json.loads((workspace / "vocab.json").read_text(encoding="utf-8"))
    vocab, classes, seq_len = state["vocab"], state["classes"], state["seq_len"]
    unk, pad = vocab.get("<unk>", 1), vocab.get("<pad>", 0)
    ids = [vocab.get(tok, unk) for tok in _tokenize(text)][:seq_len]
    ids += [pad] * (seq_len - len(ids))

    model = _load_model(workspace, entrypoint)
    with torch.no_grad():
        logits = model(torch.tensor([ids], dtype=torch.long))
        probs = torch.softmax(logits, dim=-1)[0].tolist()
    predicted = int(max(range(len(probs)), key=lambda i: probs[i]))
    label = classes[predicted] if predicted < len(classes) else str(predicted)
    return {
        "predicted_class": label,
        "confidence": round(probs[predicted], 4),
        "probabilities": [round(p, 4) for p in probs],
        "classes": classes,
    }


async def predict_sample(
    session: AsyncSession, registry_version: RegistryVersion, payload: dict[str, Any]
) -> dict[str, Any]:
    model_version = await session.get(ModelVersion, registry_version.model_version_id)
    if model_version is None or not registry_version.checkpoint_key:
        raise ApiError("resource.conflict", "This version has no checkpoint to run.", 409)
    dataset_version = (
        await session.get(DatasetVersion, registry_version.dataset_version_id)
        if registry_version.dataset_version_id
        else None
    )
    dataset = (
        await session.get(Dataset, dataset_version.dataset_id)
        if dataset_version is not None
        else None
    )
    is_image = dataset is not None and dataset.modality == Modality.image
    is_text = dataset is not None and dataset.modality == Modality.text

    files = await load_snapshot(model_version.code_snapshot_key)

    import asyncio

    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        for path, content in files.items():
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        await storage.download_to(
            "runs", registry_version.checkpoint_key, str(workspace / "checkpoint.pt")
        )

        if is_image:
            image_base64 = payload.get("image_base64")
            if not image_base64:
                raise ApiError(
                    "validation.failed", "image_base64 is required for image models.", 422
                )
            input_shape = (model_version.shape_report or {}).get("input_shape") or [3, 32, 32]
            classes = (
                (dataset_version.schema_info or {}).get("classes")
                if dataset_version is not None
                else None
            ) or []
            explain_method = payload.get("explain_method")
            try:
                return await asyncio.to_thread(
                    _predict_image, workspace, model_version.entrypoint,
                    image_base64, input_shape, classes, explain_method,
                )
            except ValueError as exc:
                # e.g. grad_cam requested on a model with no Conv2d layer.
                raise ApiError("validation.failed", str(exc), 422) from exc

        if is_text:
            text = payload.get("text")
            if not text:
                raise ApiError("validation.failed", "text is required for text models.", 422)
            vocab_key = registry_version.checkpoint_key.rsplit("/", 1)[0] + "/vocab.json"
            await storage.download_to("runs", vocab_key, str(workspace / "vocab.json"))
            return await asyncio.to_thread(
                _predict_text, workspace, model_version.entrypoint, str(text)
            )

        inputs = payload.get("inputs")
        if not inputs:
            raise ApiError("validation.failed", "inputs is required for tabular models.", 422)
        return await asyncio.to_thread(
            _predict_tabular, workspace, model_version.entrypoint, [float(v) for v in inputs]
        )
