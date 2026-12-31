"""The prediction-inspector trainer-style script (R1.1), written out into
the run workspace and executed as a subprocess by `explain/predict.py` —
the same `sandbox_runner.resolve_launch` seam as training and agent
snippets, so running untrusted `model.py` here gets a real process
boundary instead of `exec_module`-ing it straight into the API process.

Deliberately has no `studio_api` import of its own kind (mirrors
`training/train_script.py`): a script that imported `studio_api.explain.*`
would drag in that package's heavier dependency chain (SQLAlchemy, the job
runtime, …) into what should be a minimal, auditable subprocess, and inside
a container sandbox those packages may not even be installed. Reads
inputs.json, writes result.json — the same convention `training/
train_script.py` uses for its own outputs/summary.json, chosen over
parsing stdout so output size and incidental print()s from user code never
corrupt the structured result.
"""

from studio_api.training.audio_features import AUDIO_FEATURES_SOURCE
from studio_api.training.seq2seq_text import SEQ2SEQ_SOURCE
from studio_api.training.train_script import DETECTION_DECODE

_PREDICT_BODY = '''
import base64
import importlib.util
import io
import json
import re
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
INPUTS = json.loads((WORKSPACE / "inputs.json").read_text(encoding="utf-8"))


def _load_model(entrypoint):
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


def _last_conv_layer(model):
    from torch import nn

    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("model has no Conv2d layer — Grad-CAM requires a CNN")
    return conv_layers[-1]


def _png_data_uri(array):
    from PIL import Image

    image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _normalize_heat(heat):
    heat = heat - heat.min()
    if heat.max() > 0:
        heat = heat / heat.max()
    return heat


def _overlay(base_rgb, heat):
    import numpy as np

    heat_rgb = np.zeros_like(base_rgb)
    heat_rgb[:, :, 0] = heat * 255  # red overlay
    return np.clip(base_rgb * 0.6 + heat_rgb * 0.4, 0, 255).astype("uint8")


def predict_tabular(entrypoint, inputs):
    import torch

    model = _load_model(entrypoint)
    with torch.no_grad():
        logits = model(torch.tensor([inputs], dtype=torch.float32))
        probs = torch.softmax(logits, dim=-1)[0].tolist()
    predicted = int(max(range(len(probs)), key=lambda i: probs[i]))
    return {
        "predicted_class": predicted,
        "confidence": round(probs[predicted], 4),
        "probabilities": [round(p, 4) for p in probs],
    }


def _grad_cam_pp_heat(model, tensor, target_layer, predicted, size):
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


def _explain_image_sample(model, tensor, original_rgb_image, method):
    import numpy as np
    import torch
    from captum.attr import LayerAttribution, LayerGradCam, Saliency

    height, width = tensor.shape[-2], tensor.shape[-1]
    grad_tensor = tensor.clone().requires_grad_()
    needs_conv = method in ("grad_cam", "grad_cam_pp")
    target_layer = _last_conv_layer(model) if needs_conv else None
    if method == "grad_cam":
        attributor = LayerGradCam(model, target_layer)
    elif method == "grad_cam_pp":
        attributor = None  # hand-rolled; captum has no Grad-CAM++
    else:
        attributor = Saliency(model)

    logits = model(grad_tensor)
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    predicted = int(max(range(len(probs)), key=lambda i: probs[i]))

    if method == "grad_cam":
        cam = attributor.attribute(grad_tensor, target=predicted, relu_attributions=True)
        cam = LayerAttribution.interpolate(cam, (height, width))
        heat = cam[0, 0].detach().numpy()
    elif method == "grad_cam_pp":
        heat = _grad_cam_pp_heat(
            model, grad_tensor, target_layer, predicted, (height, width)
        )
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


def predict_image(entrypoint, image_base64, input_shape, classes, explain_method):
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

    model = _load_model(entrypoint)
    png = {}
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


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _all_transformer_encoder_layers(model):
    from torch import nn

    layers = [m for m in model.modules() if isinstance(m, nn.TransformerEncoderLayer)]
    if not layers:
        raise ValueError("model has no TransformerEncoderLayer — attention requires one")
    return layers


def _explain_text_sample(model, tensor):
    """Per-token, per-head, per-layer attention for one inspected sample
    (FR-11.3/11.5) — same algorithm as explain/worker.py's _attention_for_sample,
    duplicated rather than imported (this script has no studio_api import of
    its own kind; see the module docstring), cross-checked against it in
    tests/test_predict_script.py."""
    import torch

    target_layers = _all_transformer_encoder_layers(model)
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
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    return probs, layer_results


def predict_text(entrypoint, text, explain_method):
    import torch

    state = json.loads((WORKSPACE / "vocab.json").read_text(encoding="utf-8"))
    vocab, classes, seq_len = state["vocab"], state["classes"], state["seq_len"]
    unk, pad = vocab.get("<unk>", 1), vocab.get("<pad>", 0)
    ids = [vocab.get(tok, unk) for tok in _tokenize(text)][:seq_len]
    ids += [pad] * (seq_len - len(ids))

    model = _load_model(entrypoint)
    extra = {}
    if explain_method == "attention":
        probs, layer_results = _explain_text_sample(model, torch.tensor([ids], dtype=torch.long))
        id_to_token = {i: tok for tok, i in vocab.items()}
        extra = {
            "tokens": [id_to_token.get(i, "<unk>") for i in ids],
            "attention": layer_results[-1]["attention_mean"],
            "layers": layer_results,
        }
    else:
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
        **extra,
    }


def main():
    mode = INPUTS["mode"]
    entrypoint = INPUTS["entrypoint"]
    try:
        if mode == "image":
            result = predict_image(
                entrypoint, INPUTS["image_base64"], INPUTS["input_shape"],
                INPUTS["classes"], INPUTS.get("explain_method"),
            )
        elif mode == "text":
            result = predict_text(entrypoint, INPUTS["text"], INPUTS.get("explain_method"))
        elif mode == "seq2seq":
            result = predict_seq2seq(entrypoint, INPUTS["text"])
        elif mode in ("segmentation", "detection"):
            result = predict_regions(
                mode, entrypoint, INPUTS["image_base64"], INPUTS["input_shape"], INPUTS["classes"]
            )
        elif mode == "audio":
            result = predict_audio(entrypoint, INPUTS["audio_base64"], INPUTS["recipe"])
        else:
            result = predict_tabular(entrypoint, INPUTS["inputs"])
    except ValueError as exc:
        # Caller maps this to a 422 (e.g. grad_cam on a model with no Conv2d).
        (WORKSPACE / "result.json").write_text(
            json.dumps({"error": str(exc), "validation_error": True}), encoding="utf-8"
        )
        return
    (WORKSPACE / "result.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


# Audio (R4.8): the trainer's own feature code, included verbatim — see
# training/audio_features.py for why it is shared as source, not imported.
_PREDICT_AUDIO = r'''

SUPPORTED_AUDIO_RECIPE = {"feature": "log_mel", "normalization": "per_clip_standardize",
                          "window": "hann", "mel_scale": "htk"}


def predict_audio(entrypoint, audio_base64, recipe):
    import torch

    for key, expected in SUPPORTED_AUDIO_RECIPE.items():
        if recipe.get(key) != expected:
            raise ValueError(
                f"this model's audio features ({key}={recipe.get(key)!r}) are not ones "
                "this inspector can compute"
            )
    decoded = read_wav_mono(io.BytesIO(base64.b64decode(audio_base64)))
    if decoded is None:
        raise ValueError(
            "the clip must be a PCM WAV file — the only format this model's trainer reads"
        )
    samples, rate = decoded
    if len(samples) == 0:
        raise ValueError("the clip contains no audio samples")
    target_rate = int(recipe["sample_rate"])
    n_fft, hop = int(recipe["n_fft"]), int(recipe["hop_length"])
    n_mels, frames = int(recipe["n_mels"]), int(recipe["frames"])
    features = log_mel(
        resample(samples, rate, target_rate), n_mels, frames,
        mel_filterbank(n_mels, n_fft, target_rate), n_fft, hop,
    ).unsqueeze(0)
    model = _load_model(entrypoint)
    with torch.no_grad():
        probs = torch.softmax(model(features), dim=-1)[0].tolist()
    predicted = int(max(range(len(probs)), key=lambda i: probs[i]))
    classes = list(recipe.get("classes") or [])
    label = classes[predicted] if predicted < len(classes) else str(predicted)
    return {
        "predicted_class": label,
        "confidence": round(probs[predicted], 4),
        "probabilities": [round(p, 4) for p in probs],
        "classes": classes,
    }
'''

# Text to text: the trainer's own tokens and greedy decoding, as for audio.
_PREDICT_SEQ2SEQ = r'''

def predict_seq2seq(entrypoint, text):
    global torch  # greedy_decode reads it as a module name
    import torch

    state = json.loads((WORKSPACE / "vocab.json").read_text(encoding="utf-8"))
    src_vocab, tgt_vocab = state["src_vocab"], state["tgt_vocab"]
    src_len, tgt_len = state["src_len"], state["tgt_len"]
    source = torch.tensor([pad(encode_ids(tokenize(text), src_vocab), src_len)])
    model = _load_model(entrypoint)
    with torch.no_grad():
        answer = greedy_decode(model, source, tgt_len, len(tgt_vocab))
        fed = torch.cat([torch.tensor([[BOS]]), answer[:, :-1]], dim=1)
        scores = model(torch.cat([source, fed], dim=1))[0, :, : len(tgt_vocab)]
        scores[:, [PAD, UNK, BOS]] = float("-inf")
        chances = torch.softmax(scores, dim=-1)
    ids = answer[0].tolist()
    # The answer's words and the end mark, which was a choice too.
    chosen = [i for i in ids if i != PAD]
    confidence = 1.0
    for step, i in enumerate(chosen):
        confidence *= float(chances[step, i])
    words = {i: tok for tok, i in tgt_vocab.items()}
    tokens = [words[i] for i in until_eos(ids)]
    output = " ".join(tokens)
    return {
        "predicted_class": output,
        "output_text": output,
        "confidence": round(confidence, 4),
        "probabilities": [],
        "tokens": tokens,
    }
'''

# Masks and boxes: the detection trainer's own decoding, as for audio.
_PREDICT_REGIONS = r'''

REGION_COLORS = [(124, 92, 255), (34, 211, 238), (52, 211, 153), (251, 191, 36),
                 (248, 113, 113), (244, 114, 182), (163, 230, 53), (96, 165, 250)]
MIN_BOX_SCORE = 0.25
MAX_BOXES = 50


def _hex(index):
    return "#%02x%02x%02x" % REGION_COLORS[index % len(REGION_COLORS)]


def _class_name(classes, index):
    return classes[index] if index < len(classes) else str(index)


def _mask_answer(out, picture, classes):
    """Class 0 is the background, as in the dataset layout: listed, not painted."""
    import numpy as np

    scores, winner = out.softmax(dim=0).max(dim=0)
    winner = winner.numpy()
    base = np.asarray(picture, dtype="float32")
    painted = base.copy()
    regions = []
    for index in np.unique(winner).tolist():
        here = winner == index
        if index > 0:
            painted[here] = (
                base[here] * 0.45
                + np.array(REGION_COLORS[index % len(REGION_COLORS)], dtype="float32") * 0.55
            )
        regions.append({
            "label": _class_name(classes, index),
            "color": _hex(index) if index > 0 else None,
            "share": round(float(here.mean()), 4),
            "confidence": round(float(scores.numpy()[here].mean()), 4),
        })
    regions.sort(key=lambda region: -region["share"])
    return {
        "predicted_class": regions[0]["label"],
        "confidence": round(float(scores.mean()), 4),
        "regions": regions,
        "overlay_png": _png_data_uri(painted.clip(0, 255).astype("uint8")),
    }


def _box_answer(out, classes):
    boxes = []
    for score, label, box in zip(*_decode(out)):
        if float(score) < MIN_BOX_SCORE or len(boxes) == MAX_BOXES:
            break  # surest first
        index = int(label)
        boxes.append({
            "label": _class_name(classes, index),
            "color": _hex(index),
            "confidence": round(float(score), 4),
            "box": [round(v, 4) for v in box.clamp(0, 1).tolist()],
        })
    return {
        "predicted_class": boxes[0]["label"] if boxes else None,
        "confidence": boxes[0]["confidence"] if boxes else 0.0,
        "boxes": boxes,
    }


def predict_regions(kind, entrypoint, image_base64, input_shape, classes):
    global torch  # _decode reads it as a module name
    import numpy as np
    import torch
    from PIL import Image

    channels, height, width = input_shape
    try:
        picture = Image.open(io.BytesIO(base64.b64decode(image_base64)))
        picture = picture.convert("L" if channels == 1 else "RGB").resize((width, height))
    except (OSError, ValueError) as exc:
        raise ValueError("the file is not an image that can be read") from exc
    array = np.asarray(picture, dtype="float32") / 255.0
    array = array[None] if channels == 1 else array.transpose(2, 0, 1)
    model = _load_model(entrypoint)
    with torch.no_grad():
        out = model(torch.from_numpy(array.copy()).unsqueeze(0))[0].detach().float()
    if not torch.isfinite(out).all():
        raise ValueError("the model answered with infinite or missing numbers")
    picture = picture.convert("RGB")
    answer = _mask_answer(out, picture, classes) if kind == "segmentation" \
        else _box_answer(out, classes)
    return {"probabilities": [], "original_png": _png_data_uri(np.asarray(picture)), **answer}
'''

_MAIN_ANCHOR = "\n\ndef main():"
if _PREDICT_BODY.count(_MAIN_ANCHOR) != 1:
    raise RuntimeError("predict_script: expected exactly one main() to insert audio before")
PREDICT_SCRIPT = _PREDICT_BODY.replace(
    _MAIN_ANCHOR,
    AUDIO_FEATURES_SOURCE + _PREDICT_AUDIO + SEQ2SEQ_SOURCE + _PREDICT_SEQ2SEQ
    + "\n\n" + DETECTION_DECODE + _PREDICT_REGIONS + _MAIN_ANCHOR,
    1,
)
