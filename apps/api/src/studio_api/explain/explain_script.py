"""The explainability-worker script (R1.1), written out into the job's
workspace and executed as a subprocess by `explain/worker.py` through the
same `sandbox_runner.resolve_launch` seam as training, agent snippets and
the prediction inspector.

This closes the second, harder half of docs/11-remaining-roadmap.md finding
#1: every one of FR-11's methods used to `exec_module` the registered
`model.py` straight into the Celery worker process — ~15 functions across
four modalities, each loading a user-authored module and running its
forward/backward pass in-process. The compute itself is unchanged and moved
here verbatim (same captum attributions, same generic layer discovery, same
output dicts); only *where it runs* is different.

Deliberately has no `studio_api` import of its own kind (mirrors
`training/train_script.py` and `explain/predict_script.py`): a script that
imported `studio_api.explain.*` would drag SQLAlchemy and the job runtime
into what should be a minimal, auditable subprocess, and inside a container
sandbox image those packages may not even be installed.

Reads inputs.json, writes result.json — the same convention as
`train_script.py`'s outputs/summary.json and `predict_script.py`'s
result.json, chosen over parsing stdout so that output size and incidental
`print()`s from user code can never corrupt the structured result. A
`ValueError` (the deliberate "this model can't support this method" class of
failure, e.g. Grad-CAM on a model with no Conv2d) is reported *through*
result.json so the caller can re-raise it with its original message and keep
the explanation row's recorded error text unchanged; anything else exits
nonzero and surfaces as a subprocess failure with a stderr tail.

The sandbox image this runs in needs the explainability stack the methods
import: torch, numpy, pandas, pillow, captum, shap and scikit-learn.
"""

EXPLAIN_SCRIPT = '''
import json
import re
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
INPUTS = json.loads((WORKSPACE / "inputs.json").read_text(encoding="utf-8"))


# --- Shared model/data loading ------------------------------------------------


def load_model_and_features(entrypoint, label_column):
    """Shared setup: load the checkpointed model + the numeric feature
    matrix/labels from the registered version's dataset. Returns
    (model, feature_names, x, y, classes) — classes[y[i]] is row i's label."""
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(WORKSPACE / "data.csv")
    features = frame.select_dtypes(include="number").drop(
        columns=[label_column], errors="ignore"
    )
    feature_names = [str(c) for c in features.columns]
    x = features.to_numpy(dtype="float32")
    classes = [str(c) for c in sorted(frame[label_column].unique())]
    class_index = {c: i for i, c in enumerate(sorted(frame[label_column].unique()))}
    y = np.array([class_index[v] for v in frame[label_column]], dtype="int64")

    model = load_checkpointed_model(entrypoint)
    return model, feature_names, x, y, classes


def load_checkpointed_model(entrypoint):
    import importlib.util

    import torch

    entry_file, entry_attr = entrypoint.split(":")
    spec = importlib.util.spec_from_file_location("usermodel", WORKSPACE / entry_file)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = getattr(module, entry_attr)()
    state = torch.load(WORKSPACE / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


# --- Tabular ------------------------------------------------------------------


def permutation_importance(entrypoint, label_column):
    import numpy as np
    import torch

    model, feature_names, x, y, _classes = load_model_and_features(entrypoint, label_column)

    def accuracy(features_matrix):
        with torch.no_grad():
            preds = torch.argmax(model(torch.tensor(features_matrix)), dim=-1).numpy()
        return float((preds == y).mean())

    baseline = accuracy(x)
    rng = np.random.default_rng(42)
    importances = []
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


def shap_explain(entrypoint, label_column):
    """Global (mean |SHAP value| per feature) + local (per-row contribution)
    explanations via a model-agnostic permutation explainer (FR-11.2/11.3).
    Works for any torch classifier: only calls its forward pass through a
    plain numpy predict function, so it needs no torch-specific plumbing."""
    import numpy as np
    import shap
    import torch

    model, feature_names, x, _y, _classes = load_model_and_features(entrypoint, label_column)

    def predict(batch):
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

    global_importance = [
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


# --- Image --------------------------------------------------------------------


def last_conv_layer(model):
    from torch import nn

    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("model has no Conv2d layer — Grad-CAM requires a CNN")
    return conv_layers[-1]


def png_data_uri(array):
    """uint8 HxW or HxWx3 array -> a data: URI PNG, small enough for JSONB."""
    import base64
    import io

    from PIL import Image

    image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def normalize_heat(heat):
    heat = heat - heat.min()
    if heat.max() > 0:
        heat = heat / heat.max()
    return heat


def overlay_heat(base_rgb, heat):
    import numpy as np

    heat_rgb = np.zeros_like(base_rgb)
    heat_rgb[:, :, 0] = heat * 255  # red overlay
    return np.clip(base_rgb * 0.6 + heat_rgb * 0.4, 0, 255).astype("uint8")


def _load_image(path, channels, width, height):
    from PIL import Image

    mode = "L" if channels == 1 else "RGB"
    return Image.open(path).convert(mode).resize((width, height))


def _image_tensor(original, channels):
    import numpy as np
    import torch

    array = np.asarray(original, dtype="float32") / 255.0
    array = array[None, :, :] if channels == 1 else array.transpose(2, 0, 1)
    return torch.from_numpy(array.copy()).unsqueeze(0)


def _class_image_paths(class_name, limit):
    class_dir = WORKSPACE / "images" / class_name
    if not class_dir.is_dir():
        return []
    return sorted(p for p in class_dir.iterdir() if p.is_file())[:limit]


def grad_cam_pp_heat(model, tensor, target_layer, predicted, size):
    """Grad-CAM++ (Chattopadhay et al., WACV 2018) over `target_layer`.

    Hand-rolled because captum ships `LayerGradCam` but has no
    `LayerGradCamPlusPlus`. Where Grad-CAM weights each channel by the
    *mean* of its gradients, Grad-CAM++ weights each spatial position
    within a channel as well — which is what lets it light up several
    instances of an object instead of fixating on whichever one activates
    most strongly, the single thing plain Grad-CAM is worst at.

    Uses the paper's own closed form for an exponential score: with
    Y = exp(S), the second and third derivatives of Y collapse to powers of
    dS/dA, so one backward pass is enough and no second-order autograd
    (which many user-authored models would not support) is needed.
    """
    import torch

    captured = {}

    def forward_hook(_module, _inputs, output):
        captured["activations"] = output
        # retain_grad, not a tensor hook: the activations are a
        # non-leaf tensor, so .grad is discarded after backward unless
        # asked for. Needs the forward to be under grad, which it is —
        # `tensor` requires grad.
        output.retain_grad()

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        logits[0, predicted].backward()
    finally:
        handle.remove()

    activations = captured.get("activations")
    if activations is None or activations.grad is None:
        raise ValueError(
            "Grad-CAM++ could not read gradients from this model's last "
            "convolution; its forward pass may not actually use that layer"
        )
    acts = activations[0].detach()
    grads = activations.grad[0].detach()

    grads_2 = grads * grads
    grads_3 = grads_2 * grads
    channel_sums = acts.sum(dim=(1, 2), keepdim=True)
    denominator = 2.0 * grads_2 + channel_sums * grads_3
    # A vanishing denominator means that position carries no weight: it is
    # a 0/0, not an infinity, so keep it at zero rather than letting an
    # inf/nan propagate into the whole heatmap.
    alpha = torch.where(
        denominator != 0, grads_2 / denominator, torch.zeros_like(denominator)
    )
    weights = (alpha * torch.relu(grads)).sum(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * acts).sum(dim=0))
    cam = torch.nn.functional.interpolate(
        cam[None, None], size=size, mode="bilinear", align_corners=False
    )
    return cam[0, 0].numpy()


def image_attribution_explain(entrypoint, input_shape, classes, method):
    """Shared scaffolding for the per-pixel vision explainers (FR-11.1):
    grad_cam (LayerGradCam over the last conv layer), grad_cam_pp
    (Grad-CAM++ over the same layer, hand-rolled above) and saliency (plain
    input-gradient saliency) — same sampling, same heatmap-overlay output,
    different attribution method."""
    import numpy as np
    import torch
    from captum.attr import LayerAttribution, LayerGradCam, Saliency

    if not classes:
        raise ValueError("dataset has no known classes for this explanation")
    channels, height, width = input_shape or [3, 32, 32]
    model = load_checkpointed_model(entrypoint)
    needs_conv = method in ("grad_cam", "grad_cam_pp")
    target_layer = last_conv_layer(model) if needs_conv else None
    if method == "grad_cam":
        attributor = LayerGradCam(model, target_layer)
    elif method == "grad_cam_pp":
        attributor = None  # hand-rolled; captum has no Grad-CAM++
    else:
        attributor = Saliency(model)

    samples = []
    for class_name in classes:
        for path in _class_image_paths(class_name, 2):
            original = _load_image(path, channels, width, height)
            tensor = _image_tensor(original, channels)
            tensor.requires_grad_()

            logits = model(tensor)
            predicted = int(logits.argmax(dim=-1).item())
            confidence = float(torch.softmax(logits, dim=-1)[0, predicted].detach())

            if method == "grad_cam":
                cam = attributor.attribute(tensor, target=predicted, relu_attributions=True)
                cam = LayerAttribution.interpolate(cam, (height, width))
                heat = cam[0, 0].detach().numpy()
            elif method == "grad_cam_pp":
                heat = grad_cam_pp_heat(
                    model, tensor, target_layer, predicted, (height, width)
                )
            else:
                grads = attributor.attribute(tensor, target=predicted, abs=True)
                heat = grads[0].detach().numpy().max(axis=0)  # max over channels

            heat = normalize_heat(heat)
            base_rgb = np.asarray(original.convert("RGB"), dtype="float32")
            overlay = overlay_heat(base_rgb, heat)

            samples.append(
                {
                    "true_class": class_name,
                    "predicted_class": classes[predicted]
                    if predicted < len(classes)
                    else str(predicted),
                    "confidence": round(confidence, 4),
                    "original_png": png_data_uri(np.asarray(original.convert("RGB"))),
                    "heatmap_png": png_data_uri(overlay),
                }
            )

    layer_name = type(target_layer).__name__ if target_layer is not None else "input_gradient"
    return {"method": method, "layer": layer_name, "samples": samples}


def make_activation_hook(captured, name):
    """A forward-hook factory, not an inline closure: each call gets its own
    (captured, name) pair bound by value, so this is safe to create fresh
    per Conv2d layer inside a loop (unlike a lambda closing over a loop
    variable directly)."""

    def hook(_module, _input, output):
        captured[name] = output.detach()

    return hook


def activation_maps_explain(entrypoint, input_shape, classes):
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
    model = load_checkpointed_model(entrypoint)
    conv_layers = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("model has no Conv2d layer — activation maps require a CNN")

    samples = []
    for class_name in classes:
        for path in _class_image_paths(class_name, 1):
            original = _load_image(path, channels, width, height)
            tensor = _image_tensor(original, channels)

            captured = {}
            handles = [
                layer.register_forward_hook(make_activation_hook(captured, name))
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
                heat = normalize_heat(heat)
                heat_img = Image.fromarray((heat * 255).astype("uint8")).resize((width, height))
                heat_resized = np.asarray(heat_img, dtype="float32") / 255.0
                overlay = overlay_heat(base_rgb, heat_resized)
                layers_out.append({"layer": name, "heatmap_png": png_data_uri(overlay)})

            samples.append({
                "true_class": class_name,
                "original_png": png_data_uri(np.asarray(original.convert("RGB"))),
                "layers": layers_out,
            })

    return {"method": "activation_maps", "samples": samples}


# --- Embedding projection (FR-11.4) -------------------------------------------


def last_linear_layer(model):
    from torch import nn

    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not linear_layers:
        raise ValueError("model has no Linear layer to use as the classifier head")
    return linear_layers[-1]


def penultimate_embeddings(model, batch):
    """Whatever feeds the model's last Linear layer, for any architecture —
    captured via a forward hook rather than assuming a specific structure."""
    import torch

    head = last_linear_layer(model)
    captured = {}

    def hook(_module, hook_input, _output):
        captured["embedding"] = hook_input[0].detach()

    handle = head.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(batch)
    finally:
        handle.remove()
    return captured["embedding"].numpy()


def project_2d(embeddings, seed=42):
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


def embedding_projection_tabular(entrypoint, label_column):
    import torch

    model, _feature_names, x, y, classes = load_model_and_features(entrypoint, label_column)
    n = min(200, len(x))
    embeddings = penultimate_embeddings(model, torch.tensor(x[:n]))
    points_2d = project_2d(embeddings)

    points = [
        {
            "x": round(float(px), 4),
            "y": round(float(py), 4),
            "label": classes[label] if label < len(classes) else str(label),
        }
        for (px, py), label in zip(points_2d, y[:n], strict=True)
    ]
    return {"method": "embedding_projection", "points": points}


def embedding_projection_image(entrypoint, input_shape, classes):
    import numpy as np
    import torch

    if not classes:
        raise ValueError("dataset has no known classes for the embedding explorer")
    channels, height, width = input_shape or [3, 32, 32]
    model = load_checkpointed_model(entrypoint)

    arrays = []
    labels = []
    for class_name in classes:
        for path in _class_image_paths(class_name, 8):
            image = _load_image(path, channels, width, height)
            array = np.asarray(image, dtype="float32") / 255.0
            array = array[None, :, :] if channels == 1 else array.transpose(2, 0, 1)
            arrays.append(array)
            labels.append(class_name)

    if not arrays:
        raise ValueError("no images found under the extracted dataset")
    batch = torch.from_numpy(np.stack(arrays))
    embeddings = penultimate_embeddings(model, batch)
    points_2d = project_2d(embeddings)

    points = [
        {"x": round(float(px), 4), "y": round(float(py), 4), "label": label}
        for (px, py), label in zip(points_2d, labels, strict=True)
    ]
    return {"method": "embedding_projection", "points": points}


# --- Text (FR-11.3, FR-11.4 text case) ----------------------------------------


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_text_samples(max_per_class=2):
    """Loads the persisted vocab/classes and a few (text, true_class) pairs
    per class from the training JSONL — same file datasets/ingest.py stores,
    same tokenizer/vocab train_script.py used, so encoding matches exactly
    what the checkpoint was trained on."""
    vocab_state = json.loads((WORKSPACE / "vocab.json").read_text(encoding="utf-8"))
    vocab, classes = vocab_state["vocab"], vocab_state["classes"]

    per_class = {c: [] for c in classes}
    with (WORKSPACE / "data.jsonl").open(encoding="utf-8") as fh:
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


def encode_text(text, vocab, seq_len):
    unk = vocab.get("<unk>", 1)
    pad = vocab.get("<pad>", 0)
    ids = [vocab.get(tok, unk) for tok in tokenize(text)][:seq_len]
    ids += [pad] * (seq_len - len(ids))
    return ids


def all_transformer_encoder_layers(model):
    from torch import nn

    layers = [m for m in model.modules() if isinstance(m, nn.TransformerEncoderLayer)]
    if not layers:
        raise ValueError(
            "model has no TransformerEncoderLayer — attention visualization requires one"
        )
    return layers


def attention_for_sample(model, target_layers, tensor):
    """Per-token, per-head, per-layer attention weights from every
    TransformerEncoderLayer's self-attention (FR-11.3), for one already-
    encoded (batch=1, seq_len) sample. need_weights is forced on by calling
    self_attn directly on each layer's captured input, rather than trusting
    whatever the encoder layer's own forward requested internally (recent
    PyTorch versions default that to False for the fused fast path). One
    forward pass captures every layer's real input at once — pre-hooks on
    all layers fire in order as that single pass reaches each of them.

    Returns (logits, layer_results) — layer_results[i] is
    {"layer_index", "heads": [{"head_index", "attention"}, ...], "attention_mean"},
    "attention" and "attention_mean" each a per-key-token vector (mean over
    queries; "attention_mean" also averages over heads)."""
    import torch

    captured = {}
    handles = []
    for layer_idx, layer in enumerate(target_layers):
        def pre_hook(_module, args, _i=layer_idx):
            captured[_i] = args[0]

        handles.append(layer.register_forward_pre_hook(pre_hook))
    try:
        with torch.no_grad():
            logits = model(tensor)
    finally:
        for handle in handles:
            handle.remove()

    layer_results = []
    for layer_idx, layer in enumerate(target_layers):
        with torch.no_grad():
            _, attn_weights = layer.self_attn(
                captured[layer_idx], captured[layer_idx], captured[layer_idx],
                need_weights=True, average_attn_weights=False,
            )
        # attn_weights: (batch=1, num_heads, query_len, key_len).
        num_heads = int(attn_weights.shape[1])
        heads = [
            {
                "head_index": head_idx,
                "attention": [
                    round(float(v), 4) for v in attn_weights[0, head_idx].mean(dim=0).tolist()
                ],
            }
            for head_idx in range(num_heads)
        ]
        mean_received = attn_weights[0].mean(dim=(0, 1)).tolist()
        layer_results.append(
            {
                "layer_index": layer_idx,
                "heads": heads,
                "attention_mean": [round(float(v), 4) for v in mean_received],
            }
        )
    return logits, layer_results


def attention_explain(entrypoint, seq_len):
    import torch

    vocab, classes, samples = load_text_samples()
    model = load_checkpointed_model(entrypoint)
    target_layers = all_transformer_encoder_layers(model)
    id_to_token = {i: tok for tok, i in vocab.items()}

    results = []
    for text, true_class in samples:
        ids = encode_text(text, vocab, seq_len)
        tensor = torch.tensor([ids], dtype=torch.long)
        logits, layer_results = attention_for_sample(model, target_layers, tensor)

        predicted_idx = int(logits.argmax(dim=-1).item())
        predicted = classes[predicted_idx] if predicted_idx < len(classes) else str(predicted_idx)
        tokens = [id_to_token.get(i, "<unk>") for i in ids]
        results.append(
            {
                "text": text,
                "true_class": true_class,
                "predicted_class": predicted,
                "tokens": tokens,
                # Backward-compatible default view: the last layer's across-heads mean.
                "attention": layer_results[-1]["attention_mean"],
                "layers": layer_results,
            }
        )

    return {
        "method": "attention",
        "layer": type(target_layers[-1]).__name__,
        "num_layers": len(target_layers),
        "samples": results,
    }


def embedding_projection_text(entrypoint, seq_len):
    import torch

    vocab, _classes, samples = load_text_samples(max_per_class=8)
    if not samples:
        raise ValueError("no text samples found for the embedding explorer")
    model = load_checkpointed_model(entrypoint)

    ids_batch = [encode_text(text, vocab, seq_len) for text, _label in samples]
    batch = torch.tensor(ids_batch, dtype=torch.long)
    embeddings = penultimate_embeddings(model, batch)
    points_2d = project_2d(embeddings)

    points = [
        {"x": round(float(px), 4), "y": round(float(py), 4), "label": label}
        for (px, py), (_text, label) in zip(points_2d, samples, strict=True)
    ]
    return {"method": "embedding_projection", "points": points}


# --- Dispatch -----------------------------------------------------------------


def compute():
    """Mirrors the modality/method branching the worker used to do in-process
    (explain/worker.py::_run); the worker still decides which inputs to stage
    into the workspace, this only decides which function consumes them."""
    modality = INPUTS["modality"]
    method = INPUTS["method"]
    entrypoint = INPUTS["entrypoint"]

    if modality == "image":
        input_shape = INPUTS.get("input_shape")
        classes = INPUTS.get("classes") or []
        if method == "embedding_projection":
            return embedding_projection_image(entrypoint, input_shape, classes)
        if method == "activation_maps":
            return activation_maps_explain(entrypoint, input_shape, classes)
        return image_attribution_explain(entrypoint, input_shape, classes, method)

    if modality == "text":
        seq_len = int(INPUTS["seq_len"])
        if method == "attention":
            return attention_explain(entrypoint, seq_len)
        return embedding_projection_text(entrypoint, seq_len)

    label_column = INPUTS.get("label_column") or "label"
    if method == "shap":
        return shap_explain(entrypoint, label_column)
    if method == "embedding_projection":
        return embedding_projection_tabular(entrypoint, label_column)
    return permutation_importance(entrypoint, label_column)


def main():
    try:
        result = compute()
    except ValueError as exc:
        # The deliberate "this model can't support this method" class of
        # failure (no Conv2d for Grad-CAM, no TransformerEncoderLayer for
        # attention, no classes/samples). Reported through result.json so the
        # caller re-raises it with this exact message — the explanation row's
        # recorded error text stays what it was before R1.1's conversion.
        (WORKSPACE / "result.json").write_text(
            json.dumps({"error": str(exc), "validation_error": True}), encoding="utf-8"
        )
        return
    (WORKSPACE / "result.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
'''
