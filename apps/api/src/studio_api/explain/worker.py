"""Explainability worker (FR-11). Methods:
- permutation_importance (tabular): shuffle each feature and measure the
  drop in validation accuracy. Higher drop => the model relies on that
  feature more.
- shap (tabular): global (mean |SHAP value| per feature) and local
  (per-row feature contributions) via a model-agnostic permutation
  explainer.
- grad_cam / saliency (image): pixel-attribution heatmaps for a few sample
  images per class, via captum — works on any CNN the platform scaffolds,
  found generically (no template-specific layer names needed).
- activation_maps (image, FR-11.1): what each Conv2d layer's filters
  actually fire on for one sample per class — every Conv2d found
  generically via forward hooks, channel-averaged into a heatmap per layer.
- embedding_projection (tabular + image + text, FR-11.4): 2-D t-SNE
  projection of penultimate-layer embeddings, colored by true label. The
  "penultimate layer" is found generically too: whatever feeds the model's
  last Linear layer, captured via a forward hook — no architecture-specific
  wiring.
- attention (text, FR-11.3): per-token attention weights from the last
  TransformerEncoderLayer's self-attention, for a few sample texts —
  found generically (last TransformerEncoderLayer in the model), with
  need_weights forced on via a direct call rather than relying on whatever
  the encoder layer's own forward happened to request internally.
"""

import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import (
    Dataset,
    DatasetVersion,
    Explanation,
    ExplanationStatus,
    Modality,
    ModelVersion,
    RegistryVersion,
)
from studio_api.storage import service as storage

TABULAR_METHODS = {"permutation_importance", "shap", "embedding_projection"}
IMAGE_METHODS = {"grad_cam", "saliency", "activation_maps", "embedding_projection"}
TEXT_METHODS = {"attention", "embedding_projection"}
METHODS_BY_MODALITY = {
    Modality.tabular: TABULAR_METHODS,
    Modality.image: IMAGE_METHODS,
    Modality.text: TEXT_METHODS,
}


@job_handler("analysis.explain")
async def compute_explanation(ctx: JobContext) -> None:
    from studio_api.datasets.ingest import _sessions

    explanation_id = uuid.UUID(str(ctx.args["explanation_id"]))
    engine, sessions = _sessions()
    try:
        await _run(ctx, sessions, explanation_id)
    except Exception as exc:  # noqa: BLE001 — record failure on the explanation
        async with sessions() as session:
            explanation = await session.get(Explanation, explanation_id)
            if explanation is not None:
                explanation.status = ExplanationStatus.failed
                explanation.error = f"{type(exc).__name__}: {exc}"
                session.add(explanation)
                await session.commit()
    finally:
        await engine.dispose()


async def _run(
    ctx: JobContext,
    sessions: async_sessionmaker[AsyncSession],
    explanation_id: uuid.UUID,
) -> None:
    async with sessions() as session:
        explanation = await session.get(Explanation, explanation_id)
        if explanation is None:
            return
        registry_version = await session.get(
            RegistryVersion, explanation.registry_version_id
        )
        assert registry_version is not None
        model_version = await session.get(ModelVersion, registry_version.model_version_id)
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
        assert model_version is not None
        if dataset_version is None or dataset is None or not registry_version.checkpoint_key:
            explanation.status = ExplanationStatus.failed
            explanation.error = "registered version lacks a checkpoint or dataset"
            session.add(explanation)
            await session.commit()
            return

        method = explanation.method
        modality = dataset.modality or Modality.tabular
        valid_methods = METHODS_BY_MODALITY.get(modality, TABULAR_METHODS)
        if method not in valid_methods:
            explanation.status = ExplanationStatus.failed
            explanation.error = (
                f"{method!r} does not apply to a {modality.value} dataset "
                f"(valid here: {sorted(valid_methods)})"
            )
            session.add(explanation)
            await session.commit()
            return

        files = await load_snapshot(model_version.code_snapshot_key)
        entrypoint = model_version.entrypoint
        checkpoint_key = registry_version.checkpoint_key
        input_shape = (model_version.shape_report or {}).get("input_shape")
        classes = (dataset_version.schema_info or {}).get("classes") or []
        label_column = (
            (dataset_version.schema_info or {}).get("label_column") or "label"
        )

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        for path, content in files.items():
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        await storage.download_to("runs", checkpoint_key, str(workspace / "checkpoint.pt"))

        import asyncio

        if modality == Modality.image:
            from studio_api.training.executor import _fetch_dataset_images

            await _fetch_dataset_images(dataset_version, workspace / "images")
            if method == "embedding_projection":
                result = await asyncio.to_thread(
                    _embedding_projection_image, workspace, entrypoint, input_shape, classes
                )
            elif method == "activation_maps":
                result = await asyncio.to_thread(
                    _activation_maps_explain, workspace, entrypoint, input_shape, classes
                )
            else:
                result = await asyncio.to_thread(
                    _image_attribution_explain,
                    workspace, entrypoint, input_shape, classes, method,
                )
        elif modality == Modality.text:
            from studio_api.training.executor import _fetch_dataset_text

            await _fetch_dataset_text(dataset_version, workspace / "data.jsonl")
            vocab_key = checkpoint_key.rsplit("/", 1)[0] + "/vocab.json"
            await storage.download_to("runs", vocab_key, str(workspace / "vocab.json"))
            seq_len = int((input_shape or [32])[0])
            if method == "attention":
                result = await asyncio.to_thread(
                    _attention_explain, workspace, entrypoint, seq_len
                )
            else:
                result = await asyncio.to_thread(
                    _embedding_projection_text, workspace, entrypoint, seq_len
                )
        else:
            keys = await storage.list_keys("datasets", dataset_version.storage_prefix)
            csv_keys = [k for k in keys if k.endswith(".csv")]
            if not csv_keys:
                raise ValueError("explanation requires a tabular dataset version")
            await storage.download_to("datasets", csv_keys[0], str(workspace / "data.csv"))
            tabular_fns = {
                "shap": _shap_explain,
                "embedding_projection": _embedding_projection_tabular,
            }
            fn = tabular_fns.get(method, _permutation_importance)
            result = await asyncio.to_thread(fn, workspace, entrypoint, label_column)

    async with sessions() as session:
        explanation = await session.get(Explanation, explanation_id)
        assert explanation is not None
        explanation.status = ExplanationStatus.ready
        explanation.result = result
        session.add(explanation)
        await session.commit()


def _load_model_and_features(
    workspace: Any, entrypoint: str, label_column: str
) -> tuple[Any, list[str], Any, Any, list[str]]:
    """Shared setup: load the checkpointed model + the numeric feature
    matrix/labels from the registered version's dataset. Returns
    (model, feature_names, x, y, classes) — classes[y[i]] is row i's label."""
    import importlib.util

    import numpy as np
    import pandas as pd
    import torch

    frame = pd.read_csv(workspace / "data.csv")
    features = frame.select_dtypes(include="number").drop(
        columns=[label_column], errors="ignore"
    )
    feature_names = [str(c) for c in features.columns]
    x = features.to_numpy(dtype="float32")
    classes = [str(c) for c in sorted(frame[label_column].unique())]
    class_index = {c: i for i, c in enumerate(sorted(frame[label_column].unique()))}
    y = np.array([class_index[v] for v in frame[label_column]], dtype="int64")

    entry_file, entry_attr = entrypoint.split(":")
    spec = importlib.util.spec_from_file_location("usermodel", workspace / entry_file)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = getattr(module, entry_attr)()
    state = torch.load(workspace / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, feature_names, x, y, classes


def _permutation_importance(
    workspace: Any, entrypoint: str, label_column: str
) -> dict[str, Any]:
    import numpy as np
    import torch

    model, feature_names, x, y, _classes = _load_model_and_features(
        workspace, entrypoint, label_column
    )

    def accuracy(features_matrix: np.ndarray) -> float:
        with torch.no_grad():
            preds = torch.argmax(model(torch.tensor(features_matrix)), dim=-1).numpy()
        return float((preds == y).mean())

    baseline = accuracy(x)
    rng = np.random.default_rng(42)
    importances: list[dict[str, Any]] = []
    for i, name in enumerate(feature_names):
        permuted = x.copy()
        rng.shuffle(permuted[:, i])
        drop = baseline - accuracy(permuted)
        importances.append({"feature": name, "importance": round(drop, 4)})

    importances.sort(key=lambda d: d["importance"], reverse=True)
    return {
        "method": "permutation_importance",
        "baseline_accuracy": round(baseline, 4),
        "features": importances,
    }


def _shap_explain(workspace: Any, entrypoint: str, label_column: str) -> dict[str, Any]:
    """Global (mean |SHAP value| per feature) + local (per-row contribution)
    explanations via a model-agnostic permutation explainer (FR-11.2/11.3).
    Works for any torch classifier: only calls its forward pass through a
    plain numpy predict function, so it needs no torch-specific plumbing."""
    import numpy as np
    import shap
    import torch

    model, feature_names, x, _y, _classes = _load_model_and_features(
        workspace, entrypoint, label_column
    )

    def predict(batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = model(torch.tensor(batch, dtype=torch.float32))
            return torch.softmax(logits, dim=-1).numpy()

    background = shap.sample(x, min(50, len(x)), random_state=42)
    explainer = shap.explainers.Permutation(predict, background, seed=42)
    sample = x[: min(30, len(x))]
    explanation = explainer(sample, max_evals=max(2 * len(feature_names) + 1, 500))

    values = np.asarray(explanation.values)
    # (n_samples, n_features, n_classes) for multi-output predict fns.
    per_class_abs = np.abs(values).mean(axis=2) if values.ndim == 3 else np.abs(values)
    signed = values.mean(axis=2) if values.ndim == 3 else values

    global_importance: list[dict[str, Any]] = [
        {"feature": name, "importance": round(float(v), 4)}
        for name, v in zip(feature_names, per_class_abs.mean(axis=0), strict=True)
    ]
    global_importance.sort(key=lambda d: d["importance"], reverse=True)
    local_explanations = [
        {
            "row": i,
            "contributions": [
                {"feature": name, "contribution": round(float(v), 4)}
                for name, v in zip(feature_names, signed[i], strict=True)
            ],
        }
        for i in range(len(sample))
    ]
    return {
        "method": "shap",
        "global_importance": global_importance,
        "local_explanations": local_explanations,
    }


def _load_checkpointed_model(workspace: Any, entrypoint: str) -> Any:
    import importlib.util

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


def _last_conv_layer(model: Any) -> Any:
    from torch import nn

    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("model has no Conv2d layer — Grad-CAM requires a CNN")
    return conv_layers[-1]


def _png_data_uri(array: Any) -> str:
    """uint8 HxW or HxWx3 array -> a data: URI PNG, small enough for JSONB."""
    import base64
    import io

    from PIL import Image

    image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _normalize_heat(heat: Any) -> Any:
    heat = heat - heat.min()
    if heat.max() > 0:
        heat = heat / heat.max()
    return heat


def _overlay(base_rgb: Any, heat: Any) -> Any:
    import numpy as np

    heat_rgb = np.zeros_like(base_rgb)
    heat_rgb[:, :, 0] = heat * 255  # red overlay
    return np.clip(base_rgb * 0.6 + heat_rgb * 0.4, 0, 255).astype("uint8")


def _image_attribution_explain(
    workspace: Any,
    entrypoint: str,
    input_shape: list[int] | None,
    classes: list[str],
    method: str,
) -> dict[str, Any]:
    """Shared scaffolding for the per-pixel vision explainers (FR-11.1):
    grad_cam (LayerGradCam over the last conv layer) and saliency (plain
    input-gradient saliency) — same sampling, same heatmap-overlay output,
    different captum attribution method."""
    import numpy as np
    import torch
    from captum.attr import LayerAttribution, LayerGradCam, Saliency
    from PIL import Image

    if not classes:
        raise ValueError("dataset has no known classes for this explanation")
    channels, height, width = input_shape or [3, 32, 32]
    model = _load_checkpointed_model(workspace, entrypoint)
    target_layer = _last_conv_layer(model) if method == "grad_cam" else None
    attributor = (
        LayerGradCam(model, target_layer) if method == "grad_cam" else Saliency(model)
    )

    samples: list[dict[str, Any]] = []
    for class_name in classes:
        class_dir = workspace / "images" / class_name
        if not class_dir.is_dir():
            continue
        paths = sorted(p for p in class_dir.iterdir() if p.is_file())[:2]
        for path in paths:
            mode = "L" if channels == 1 else "RGB"
            original = Image.open(path).convert(mode).resize((width, height))
            array = np.asarray(original, dtype="float32") / 255.0
            array = array[None, :, :] if channels == 1 else array.transpose(2, 0, 1)
            tensor = torch.from_numpy(array.copy()).unsqueeze(0)
            tensor.requires_grad_()

            logits = model(tensor)
            predicted = int(logits.argmax(dim=-1).item())
            confidence = float(torch.softmax(logits, dim=-1)[0, predicted].detach())

            if method == "grad_cam":
                cam = attributor.attribute(tensor, target=predicted, relu_attributions=True)
                cam = LayerAttribution.interpolate(cam, (height, width))
                heat = cam[0, 0].detach().numpy()
            else:
                grads = attributor.attribute(tensor, target=predicted, abs=True)
                heat = grads[0].detach().numpy().max(axis=0)  # max over channels

            heat = _normalize_heat(heat)
            base_rgb = np.asarray(original.convert("RGB"), dtype="float32")
            overlay = _overlay(base_rgb, heat)

            samples.append(
                {
                    "true_class": class_name,
                    "predicted_class": classes[predicted]
                    if predicted < len(classes)
                    else str(predicted),
                    "confidence": round(confidence, 4),
                    "original_png": _png_data_uri(np.asarray(original.convert("RGB"))),
                    "heatmap_png": _png_data_uri(overlay),
                }
            )

    layer_name = type(target_layer).__name__ if target_layer is not None else "input_gradient"
    return {"method": method, "layer": layer_name, "samples": samples}


def _make_activation_hook(captured: dict[str, Any], name: str) -> Any:
    """A forward-hook factory, not an inline closure: each call gets its own
    (captured, name) pair bound by value, so this is safe to create fresh
    per Conv2d layer inside a loop (unlike a lambda closing over a loop
    variable directly)."""

    def hook(_module: Any, _input: Any, output: Any) -> None:
        captured[name] = output.detach()

    return hook


def _activation_maps_explain(
    workspace: Any, entrypoint: str, input_shape: list[int] | None, classes: list[str]
) -> dict[str, Any]:
    """What every Conv2d layer's filters fire on, for one sample image per
    class (FR-11.1). Every Conv2d in the model is hooked generically (in
    forward order) — no template-specific layer names — and its output is
    channel-averaged into a single heatmap per layer, showing how features
    get more abstract deeper into the network."""
    import numpy as np
    import torch
    from PIL import Image
    from torch import nn

    if not classes:
        raise ValueError("dataset has no known classes for this explanation")
    channels, height, width = input_shape or [3, 32, 32]
    model = _load_checkpointed_model(workspace, entrypoint)
    conv_layers = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("model has no Conv2d layer — activation maps require a CNN")

    samples: list[dict[str, Any]] = []
    for class_name in classes:
        class_dir = workspace / "images" / class_name
        if not class_dir.is_dir():
            continue
        paths = sorted(p for p in class_dir.iterdir() if p.is_file())[:1]
        for path in paths:
            mode = "L" if channels == 1 else "RGB"
            original = Image.open(path).convert(mode).resize((width, height))
            array = np.asarray(original, dtype="float32") / 255.0
            array = array[None, :, :] if channels == 1 else array.transpose(2, 0, 1)
            tensor = torch.from_numpy(array.copy()).unsqueeze(0)

            captured: dict[str, Any] = {}
            handles = [
                layer.register_forward_hook(_make_activation_hook(captured, name))
                for name, layer in conv_layers
            ]
            try:
                with torch.no_grad():
                    model(tensor)
            finally:
                for handle in handles:
                    handle.remove()

            base_rgb = np.asarray(original.convert("RGB"), dtype="float32")
            layers_out = []
            for name, _layer in conv_layers:
                activation = captured[name][0]  # (out_channels, h, w)
                heat = activation.mean(dim=0).numpy()
                heat = _normalize_heat(heat)
                heat_img = Image.fromarray((heat * 255).astype("uint8")).resize((width, height))
                heat_resized = np.asarray(heat_img, dtype="float32") / 255.0
                overlay = _overlay(base_rgb, heat_resized)
                layers_out.append({"layer": name, "heatmap_png": _png_data_uri(overlay)})

            samples.append({
                "true_class": class_name,
                "original_png": _png_data_uri(np.asarray(original.convert("RGB"))),
                "layers": layers_out,
            })

    return {"method": "activation_maps", "samples": samples}


def _last_linear_layer(model: Any) -> Any:
    from torch import nn

    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not linear_layers:
        raise ValueError("model has no Linear layer to use as the classifier head")
    return linear_layers[-1]


def _penultimate_embeddings(model: Any, batch: Any) -> Any:
    """Whatever feeds the model's last Linear layer, for any architecture —
    captured via a forward hook rather than assuming a specific structure."""
    import torch

    head = _last_linear_layer(model)
    captured: dict[str, Any] = {}

    def hook(_module: Any, hook_input: Any, _output: Any) -> None:
        captured["embedding"] = hook_input[0].detach()

    handle = head.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(batch)
    finally:
        handle.remove()
    return captured["embedding"].numpy()


def _project_2d(embeddings: Any, seed: int = 42) -> Any:
    """2-D projection for the embedding explorer (FR-11.4). t-SNE needs
    perplexity < n_samples; PCA is the robust fallback for the small
    samples typical of quick explorations."""
    n_samples = embeddings.shape[0]
    if n_samples < 4:
        from sklearn.decomposition import PCA

        n_components = min(2, embeddings.shape[1], n_samples)
        points = PCA(n_components=n_components, random_state=seed).fit_transform(embeddings)
    else:
        from sklearn.manifold import TSNE

        perplexity = min(30, n_samples - 1)
        points = TSNE(
            n_components=2, perplexity=perplexity, random_state=seed, init="pca"
        ).fit_transform(embeddings)
    if points.shape[1] == 1:
        import numpy as np

        points = np.concatenate([points, np.zeros((n_samples, 1))], axis=1)
    return points


def _embedding_projection_tabular(
    workspace: Any, entrypoint: str, label_column: str
) -> dict[str, Any]:
    import torch

    model, _feature_names, x, y, classes = _load_model_and_features(
        workspace, entrypoint, label_column
    )
    n = min(200, len(x))
    embeddings = _penultimate_embeddings(model, torch.tensor(x[:n]))
    points_2d = _project_2d(embeddings)

    points = [
        {
            "x": round(float(px), 4),
            "y": round(float(py), 4),
            "label": classes[label] if label < len(classes) else str(label),
        }
        for (px, py), label in zip(points_2d, y[:n], strict=True)
    ]
    return {"method": "embedding_projection", "points": points}


def _embedding_projection_image(
    workspace: Any, entrypoint: str, input_shape: list[int] | None, classes: list[str]
) -> dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image

    if not classes:
        raise ValueError("dataset has no known classes for the embedding explorer")
    channels, height, width = input_shape or [3, 32, 32]
    model = _load_checkpointed_model(workspace, entrypoint)

    arrays: list[Any] = []
    labels: list[str] = []
    for class_name in classes:
        class_dir = workspace / "images" / class_name
        if not class_dir.is_dir():
            continue
        for path in sorted(p for p in class_dir.iterdir() if p.is_file())[:8]:
            mode = "L" if channels == 1 else "RGB"
            image = Image.open(path).convert(mode).resize((width, height))
            array = np.asarray(image, dtype="float32") / 255.0
            array = array[None, :, :] if channels == 1 else array.transpose(2, 0, 1)
            arrays.append(array)
            labels.append(class_name)

    if not arrays:
        raise ValueError("no images found under the extracted dataset")
    batch = torch.from_numpy(np.stack(arrays))
    embeddings = _penultimate_embeddings(model, batch)
    points_2d = _project_2d(embeddings)

    points = [
        {"x": round(float(px), 4), "y": round(float(py), 4), "label": label}
        for (px, py), label in zip(points_2d, labels, strict=True)
    ]
    return {"method": "embedding_projection", "points": points}


# --- Text (FR-11.3, FR-11.4 text case) ----------------------------------------


def _tokenize(text: str) -> list[str]:
    import re

    return re.findall(r"[a-z0-9]+", text.lower())


def _load_text_samples(
    workspace: Any, max_per_class: int = 2
) -> tuple[dict[str, int], list[str], list[tuple[str, str]]]:
    """Loads the persisted vocab/classes and a few (text, true_class) pairs
    per class from the training JSONL — same file datasets/ingest.py stores,
    same tokenizer/vocab train_script.py used, so encoding matches exactly
    what the checkpoint was trained on."""
    import json

    vocab_state = json.loads((workspace / "vocab.json").read_text(encoding="utf-8"))
    vocab, classes = vocab_state["vocab"], vocab_state["classes"]

    per_class: dict[str, list[str]] = {c: [] for c in classes}
    with (workspace / "data.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            label = str(record["label"])
            if label in per_class and len(per_class[label]) < max_per_class:
                per_class[label].append(str(record["text"]))

    samples = [(text, label) for label, texts in per_class.items() for text in texts]
    return vocab, classes, samples


def _encode_text(text: str, vocab: dict[str, int], seq_len: int) -> list[int]:
    unk = vocab.get("<unk>", 1)
    pad = vocab.get("<pad>", 0)
    ids = [vocab.get(tok, unk) for tok in _tokenize(text)][:seq_len]
    ids += [pad] * (seq_len - len(ids))
    return ids


def _last_transformer_encoder_layer(model: Any) -> Any:
    from torch import nn

    layers = [m for m in model.modules() if isinstance(m, nn.TransformerEncoderLayer)]
    if not layers:
        raise ValueError(
            "model has no TransformerEncoderLayer — attention visualization requires one"
        )
    return layers[-1]


def _attention_explain(workspace: Any, entrypoint: str, seq_len: int) -> dict[str, Any]:
    """Per-token attention weights from the last TransformerEncoderLayer's
    self-attention (FR-11.3). need_weights is forced on by calling
    self_attn directly on the captured input, rather than trusting whatever
    the encoder layer's own forward requested internally (recent PyTorch
    versions default that to False for the fused fast path)."""
    import torch

    vocab, classes, samples = _load_text_samples(workspace)
    model = _load_checkpointed_model(workspace, entrypoint)
    target_layer = _last_transformer_encoder_layer(model)
    id_to_token = {i: tok for tok, i in vocab.items()}

    results: list[dict[str, Any]] = []
    for text, true_class in samples:
        ids = _encode_text(text, vocab, seq_len)
        tensor = torch.tensor([ids], dtype=torch.long)

        captured: dict[str, Any] = {}

        def pre_hook(_module: Any, args: Any, _captured: dict[str, Any] = captured) -> None:
            _captured["input"] = args[0]

        handle = target_layer.register_forward_pre_hook(pre_hook)
        try:
            with torch.no_grad():
                logits = model(tensor)
        finally:
            handle.remove()

        with torch.no_grad():
            _, attn_weights = target_layer.self_attn(
                captured["input"], captured["input"], captured["input"],
                need_weights=True, average_attn_weights=True,
            )
        # attn_weights: (batch=1, seq_len, seq_len) averaged over heads.
        # Per-token "attention received": mean over the query dimension.
        received = attn_weights[0].mean(dim=0).tolist()

        predicted_idx = int(logits.argmax(dim=-1).item())
        predicted = classes[predicted_idx] if predicted_idx < len(classes) else str(predicted_idx)
        tokens = [id_to_token.get(i, "<unk>") for i in ids]
        results.append(
            {
                "text": text,
                "true_class": true_class,
                "predicted_class": predicted,
                "tokens": tokens,
                "attention": [round(float(v), 4) for v in received],
            }
        )

    return {"method": "attention", "layer": type(target_layer).__name__, "samples": results}


def _embedding_projection_text(workspace: Any, entrypoint: str, seq_len: int) -> dict[str, Any]:
    import torch

    vocab, _classes, samples = _load_text_samples(workspace, max_per_class=8)
    if not samples:
        raise ValueError("no text samples found for the embedding explorer")
    model = _load_checkpointed_model(workspace, entrypoint)

    ids_batch = [_encode_text(text, vocab, seq_len) for text, _label in samples]
    batch = torch.tensor(ids_batch, dtype=torch.long)
    embeddings = _penultimate_embeddings(model, batch)
    points_2d = _project_2d(embeddings)

    points = [
        {"x": round(float(px), 4), "y": round(float(py), 4), "label": label}
        for (px, py), (_text, label) in zip(points_2d, samples, strict=True)
    ]
    return {"method": "embedding_projection", "points": points}
