"""Template gallery (FR-5.6, v1 subset). Templates produce IR; codegen
renders the code, so template models are round-trip-safe by construction."""

from studio_ir import LayerNode, ModelIR
from studio_ir.backbones import BACKBONES

from studio_api.errors import ApiError
from studio_api.models import ModelTask


def image_classification_cnn(
    input_shape: list[int] | None = None, num_classes: int = 10
) -> ModelIR:
    shape = input_shape or [3, 32, 32]
    channels, height, width = shape
    pooled_h, pooled_w = height // 4, width // 4  # two 2x pools
    return ModelIR(
        name="ImageClassifier",
        input_shape=shape,
        nodes=[
            LayerNode(
                id="conv1", type="Conv2d",
                params={"in_channels": channels, "out_channels": 32, "kernel_size": 3,
                        "padding": 1},
            ),
            LayerNode(id="bn1", type="BatchNorm2d", params={"num_features": 32},
                      inputs=["conv1"]),
            LayerNode(id="act1", type="ReLU", inputs=["bn1"]),
            LayerNode(id="pool1", type="MaxPool2d", params={"kernel_size": 2},
                      inputs=["act1"]),
            LayerNode(
                id="conv2", type="Conv2d",
                params={"in_channels": 32, "out_channels": 64, "kernel_size": 3,
                        "padding": 1},
                inputs=["pool1"],
            ),
            LayerNode(id="bn2", type="BatchNorm2d", params={"num_features": 64},
                      inputs=["conv2"]),
            LayerNode(id="act2", type="ReLU", inputs=["bn2"]),
            LayerNode(id="pool2", type="MaxPool2d", params={"kernel_size": 2},
                      inputs=["act2"]),
            LayerNode(id="flatten", type="Flatten", inputs=["pool2"]),
            LayerNode(
                id="fc1", type="Linear",
                params={"in_features": 64 * pooled_h * pooled_w, "out_features": 128},
                inputs=["flatten"],
            ),
            LayerNode(id="act3", type="ReLU", inputs=["fc1"]),
            LayerNode(id="drop", type="Dropout", params={"p": 0.3}, inputs=["act3"]),
            LayerNode(
                id="head", type="Linear",
                params={"in_features": 128, "out_features": num_classes},
                inputs=["drop"],
            ),
        ],
        output="head",
    )


def segmentation_fcn(
    input_shape: list[int] | None = None, num_classes: int = 2
) -> ModelIR:
    """A fully-convolutional encoder/decoder for dense per-pixel labels, trained
    from scratch (there are no pretrained weights):
    the output is (num_classes, H, W) — one logit per class per pixel at the
    input resolution — not a single per-image label.

    Two deliberate limitations, both to stay inside what the IR guarantees:

    * No U-Net skip connections. They would need `Concat` nodes, and a
      merge graph renders as a named-variable forward() that parse.py
      re-reads as opaque custom code (see codegen._forward_lines_dag) —
      i.e. it would break the round trip templates promise. A plain FCN
      encoder/decoder is purely sequential, so code <-> IR stays exact.
    * A fixed input_shape whose spatial dims must divide by 4 (two 2x
      pools, two 2x transposed convs). Unlike the classifier's flatten —
      where a bad size surfaces as a shape error anyway — a stride
      mismatch here would silently return a mask at the wrong resolution,
      so it is rejected up front instead.
    """
    shape = input_shape or [3, 64, 64]
    channels, height, width = shape
    if height % 4 or width % 4:
        raise ApiError(
            "validation.failed",
            f"segmentation_fcn needs height and width divisible by 4 (got {height}x{width}) "
            "so the decoder restores the input resolution exactly.",
            422,
        )
    return ModelIR(
        name="SegmentationFcn",
        input_shape=shape,
        nodes=[
            LayerNode(
                id="enc1", type="Conv2d",
                params={"in_channels": channels, "out_channels": 32, "kernel_size": 3,
                        "padding": 1},
            ),
            LayerNode(id="enc1_norm", type="BatchNorm2d", params={"num_features": 32},
                      inputs=["enc1"]),
            LayerNode(id="enc1_act", type="ReLU", inputs=["enc1_norm"]),
            LayerNode(id="pool1", type="MaxPool2d", params={"kernel_size": 2},
                      inputs=["enc1_act"]),
            LayerNode(
                id="enc2", type="Conv2d",
                params={"in_channels": 32, "out_channels": 64, "kernel_size": 3,
                        "padding": 1},
                inputs=["pool1"],
            ),
            LayerNode(id="enc2_norm", type="BatchNorm2d", params={"num_features": 64},
                      inputs=["enc2"]),
            LayerNode(id="enc2_act", type="ReLU", inputs=["enc2_norm"]),
            LayerNode(id="pool2", type="MaxPool2d", params={"kernel_size": 2},
                      inputs=["enc2_act"]),
            LayerNode(
                id="bottleneck", type="Conv2d",
                params={"in_channels": 64, "out_channels": 128, "kernel_size": 3,
                        "padding": 1},
                inputs=["pool2"],
            ),
            LayerNode(id="bottleneck_norm", type="BatchNorm2d", params={"num_features": 128},
                      inputs=["bottleneck"]),
            LayerNode(id="bottleneck_act", type="ReLU", inputs=["bottleneck_norm"]),
            # kernel_size=stride=2 doubles H and W exactly: out = (in-1)*2 + 2.
            LayerNode(
                id="up1", type="ConvTranspose2d",
                params={"in_channels": 128, "out_channels": 64, "kernel_size": 2,
                        "stride": 2},
                inputs=["bottleneck_act"],
            ),
            LayerNode(id="up1_norm", type="BatchNorm2d", params={"num_features": 64},
                      inputs=["up1"]),
            LayerNode(id="up1_act", type="ReLU", inputs=["up1_norm"]),
            LayerNode(
                id="up2", type="ConvTranspose2d",
                params={"in_channels": 64, "out_channels": 32, "kernel_size": 2,
                        "stride": 2},
                inputs=["up1_act"],
            ),
            LayerNode(id="up2_norm", type="BatchNorm2d", params={"num_features": 32},
                      inputs=["up2"]),
            LayerNode(id="up2_act", type="ReLU", inputs=["up2_norm"]),
            # 1x1 classifier over channels, applied at every pixel: the
            # segmentation equivalent of the classifier's Linear head.
            LayerNode(
                id="head", type="Conv2d",
                params={"in_channels": 32, "out_channels": num_classes, "kernel_size": 1},
                inputs=["up2_act"],
            ),
        ],
        output="head",
    )


def object_detection_grid(
    input_shape: list[int] | None = None, num_classes: int = 3
) -> ModelIR:
    """A small anchor-free grid detector, trained from scratch (there are no
    pretrained weights). The output is (5 + num_classes, H/8, W/8): for each
    cell an objectness logit, the box centre within the cell, the box size as a
    share of the image, and one score per class. See the detection trainer."""
    shape = input_shape or [3, 64, 64]
    channels, height, width = shape
    if height % 8 or width % 8:
        raise ApiError(
            "validation.failed",
            f"object_detection_grid needs height and width divisible by 8 (got {height}x{width}).",
            422,
        )
    nodes: list[LayerNode] = []
    previous: list[str] = []
    widths = [channels, 16, 32, 64, 64]
    for i, (c_in, c_out) in enumerate(zip(widths, widths[1:], strict=False), start=1):
        nodes += [
            LayerNode(
                id=f"conv{i}", type="Conv2d",
                params={"in_channels": c_in, "out_channels": c_out, "kernel_size": 3,
                        "padding": 1},
                inputs=previous,
            ),
            LayerNode(id=f"bn{i}", type="BatchNorm2d", params={"num_features": c_out},
                      inputs=[f"conv{i}"]),
            LayerNode(id=f"act{i}", type="ReLU", inputs=[f"bn{i}"]),
        ]
        previous = [f"act{i}"]
        if i < len(widths) - 1:  # three pools: one cell per 8x8 pixels
            nodes.append(LayerNode(id=f"pool{i}", type="MaxPool2d",
                                   params={"kernel_size": 2}, inputs=previous))
            previous = [f"pool{i}"]
    nodes.append(
        LayerNode(
            id="head", type="Conv2d",
            params={"in_channels": widths[-1], "out_channels": 5 + num_classes, "kernel_size": 1},
            inputs=previous,
        )
    )
    return ModelIR(name="GridDetector", input_shape=shape, nodes=nodes, output="head")


def tabular_mlp(num_features: int = 20, num_outputs: int = 2) -> ModelIR:
    return ModelIR(
        name="TabularMlp",
        input_shape=[num_features],
        nodes=[
            LayerNode(
                id="fc1", type="Linear",
                params={"in_features": num_features, "out_features": 64},
            ),
            LayerNode(id="act1", type="ReLU", inputs=["fc1"]),
            LayerNode(id="drop1", type="Dropout", params={"p": 0.2}, inputs=["act1"]),
            LayerNode(
                id="fc2", type="Linear", params={"in_features": 64, "out_features": 32},
                inputs=["drop1"],
            ),
            LayerNode(id="act2", type="ReLU", inputs=["fc2"]),
            LayerNode(
                id="head", type="Linear",
                params={"in_features": 32, "out_features": num_outputs},
                inputs=["act2"],
            ),
        ],
        output="head",
    )


def tabular_regression_mlp(num_features: int = 20, num_targets: int = 1) -> ModelIR:
    """A regression MLP, deliberately NOT tabular_mlp with a renamed head:
    the head emits `num_targets` continuous values (one by default, which is
    the shape the tabular trainer's MSELoss target has — a (N, 1) column of
    floats, see training/train_script.py), with no activation after it, so
    the output is an unbounded prediction rather than class logits waiting
    for a softmax/CrossEntropyLoss.

    The hidden stack also differs where regression actually demands it:
    BatchNorm1d after each Linear (unstandardized tabular features otherwise
    make squared-error gradients explode, which classification's
    log-softmax largely absorbs) and lighter dropout, since dropout noise
    biases a conditional-mean estimate more than it does an argmax.
    """
    return ModelIR(
        name="TabularRegressor",
        input_shape=[num_features],
        nodes=[
            LayerNode(
                id="fc1", type="Linear",
                params={"in_features": num_features, "out_features": 64},
            ),
            LayerNode(id="norm1", type="BatchNorm1d", params={"num_features": 64},
                      inputs=["fc1"]),
            LayerNode(id="act1", type="ReLU", inputs=["norm1"]),
            LayerNode(id="drop1", type="Dropout", params={"p": 0.1}, inputs=["act1"]),
            LayerNode(
                id="fc2", type="Linear", params={"in_features": 64, "out_features": 32},
                inputs=["drop1"],
            ),
            LayerNode(id="norm2", type="BatchNorm1d", params={"num_features": 32},
                      inputs=["fc2"]),
            LayerNode(id="act2", type="ReLU", inputs=["norm2"]),
            # No activation on the head: a regression output is unbounded.
            LayerNode(
                id="head", type="Linear",
                params={"in_features": 32, "out_features": num_targets},
                inputs=["act2"],
            ),
        ],
        output="head",
    )


def text_classification_transformer(
    vocab_size: int = 5000,
    seq_len: int = 32,
    num_classes: int = 2,
    embed_dim: int = 64,
    nhead: int = 4,
    num_encoder_layers: int = 1,
) -> ModelIR:
    """A real (small) self-attention text classifier: token embeddings ->
    N TransformerEncoderLayers -> flatten -> MLP head. Fixed seq_len (the
    dataset pipeline pads/truncates to it) keeps the head's input size
    static, same tradeoff the CNN template makes with a fixed input_shape."""
    ff_dim = embed_dim * 2
    nodes = [
        LayerNode(
            id="emb", type="Embedding",
            params={"num_embeddings": vocab_size, "embedding_dim": embed_dim},
        ),
    ]
    previous = "emb"
    for i in range(max(1, num_encoder_layers)):
        node_id = f"enc{i + 1}"
        nodes.append(
            LayerNode(
                id=node_id, type="TransformerEncoderLayer",
                params={"d_model": embed_dim, "nhead": nhead, "dim_feedforward": ff_dim},
                inputs=[previous],
            )
        )
        previous = node_id
    nodes += [
        LayerNode(id="flatten", type="Flatten", inputs=[previous]),
        LayerNode(
            id="fc1", type="Linear",
            params={"in_features": seq_len * embed_dim, "out_features": 128},
            inputs=["flatten"],
        ),
        LayerNode(id="act1", type="ReLU", inputs=["fc1"]),
        LayerNode(id="drop", type="Dropout", params={"p": 0.3}, inputs=["act1"]),
        LayerNode(
            id="head", type="Linear",
            params={"in_features": 128, "out_features": num_classes},
            inputs=["drop"],
        ),
    ]
    return ModelIR(name="TextTransformerClassifier", input_shape=[seq_len], nodes=nodes,
                    output="head")


def seq2seq_transformer(
    vocab_size: int = 5000,
    src_len: int = 32,
    tgt_len: int = 32,
    embed_dim: int = 128,
    nhead: int = 4,
) -> ModelIR:
    """Encoder-decoder for text to text. One input of src_len + tgt_len token
    ids (the source, then the target so far), one score per target position and
    word.

    The attention layers have no notion of order, so the source embeddings go
    through a 1x1 convolution over the positions, which mixes them by where they
    are. The decoder needs no such layer: its causal mask lets it tell the
    positions apart, and mixing positions there would show it later words.
    """
    if src_len < 1 or tgt_len < 1:
        raise ApiError("validation.failed", "src_len and tgt_len must be at least 1.", 422)
    layer = {"d_model": embed_dim, "nhead": nhead, "dim_feedforward": embed_dim * 2}
    embedding = {"num_embeddings": vocab_size, "embedding_dim": embed_dim}
    return ModelIR(
        name="Seq2SeqTransformer",
        input_shape=[src_len + tgt_len],
        nodes=[
            LayerNode(id="src", type="Slice", params={"dim": 0, "start": 0, "length": src_len}),
            LayerNode(id="src_emb", type="Embedding", params=embedding, inputs=["src"]),
            LayerNode(
                id="src_pos", type="Conv1d",
                params={"in_channels": src_len, "out_channels": src_len, "kernel_size": 1},
                inputs=["src_emb"],
            ),
            LayerNode(id="encoder", type="TransformerEncoderLayer", params=layer,
                      inputs=["src_pos"]),
            LayerNode(
                id="tgt", type="Slice",
                params={"dim": 0, "start": src_len, "length": tgt_len},
            ),
            LayerNode(id="tgt_emb", type="Embedding", params=embedding, inputs=["tgt"]),
            # No dropout: the decoder reads its position off the words before
            # it, and dropout there stops it learning to count.
            LayerNode(id="decoder", type="TransformerDecoderLayer",
                      params={**layer, "dropout": 0.0}, inputs=["tgt_emb", "encoder"]),
            LayerNode(
                id="head", type="Linear",
                params={"in_features": embed_dim, "out_features": vocab_size},
                inputs=["decoder"],
            ),
        ],
        output="head",
    )


def audio_classification_cnn(
    n_mels: int = 64, frames: int = 101, num_classes: int = 10
) -> ModelIR:
    """A spectrogram CNN for clip classification (R4.8, FR-5.6).

    The model sees a one-channel log-mel spectrogram, [1, n_mels, frames],
    not raw samples: the audio trainer (train_script.py's TRAIN_AUDIO)
    computes it, reading n_mels and the clip length straight off this input
    shape, so the shape *is* the preprocessing contract. A raw-waveform
    network (M5 and friends) would need 1-D pooling the IR doesn't have;
    treating the spectrogram as an image keeps every layer round-trippable.

    The defaults are the speech-commands convention: 16 kHz, 25 ms windows
    at a 10 ms hop, so 101 frames is one second. The head sits behind a
    global average pool, so a different `frames` changes nothing after it.
    """
    channels = [1, 16, 32, 64]
    nodes: list[LayerNode] = []
    previous: list[str] = []
    for i, (c_in, c_out) in enumerate(zip(channels, channels[1:], strict=False), start=1):
        nodes += [
            LayerNode(
                id=f"conv{i}", type="Conv2d",
                params={"in_channels": c_in, "out_channels": c_out, "kernel_size": 3,
                        "padding": 1},
                inputs=previous,
            ),
            LayerNode(id=f"bn{i}", type="BatchNorm2d", params={"num_features": c_out},
                      inputs=[f"conv{i}"]),
            LayerNode(id=f"act{i}", type="ReLU", inputs=[f"bn{i}"]),
        ]
        previous = [f"act{i}"]
        if i < len(channels) - 1:  # pool between blocks, not after the last
            nodes.append(LayerNode(id=f"pool{i}", type="MaxPool2d",
                                   params={"kernel_size": 2}, inputs=previous))
            previous = [f"pool{i}"]
    nodes += [
        LayerNode(id="gap", type="AdaptiveAvgPool2d", params={"output_size": 1},
                  inputs=previous),
        LayerNode(id="flatten", type="Flatten", inputs=["gap"]),
        LayerNode(id="drop", type="Dropout", params={"p": 0.3}, inputs=["flatten"]),
        LayerNode(
            id="head", type="Linear",
            params={"in_features": channels[-1], "out_features": num_classes},
            inputs=["drop"],
        ),
    ]
    return ModelIR(name="AudioClassifier", input_shape=[1, n_mels, frames], nodes=nodes,
                   output="head")


def image_classification_pretrained(
    name: str, input_shape: list[int] | None = None, num_classes: int = 10
) -> ModelIR:
    """A new classifier on an ImageNet network. The network is frozen: only the
    head is trained, which suits a small dataset and a CPU."""
    return ModelIR(
        name="PretrainedClassifier",
        input_shape=input_shape or [3, 224, 224],
        nodes=[
            LayerNode(id="backbone", type="PretrainedBackbone",
                      params={"name": name, "trainable": False}),
            LayerNode(id="gap", type="AdaptiveAvgPool2d", params={"output_size": 1},
                      inputs=["backbone"]),
            LayerNode(id="flatten", type="Flatten", inputs=["gap"]),
            LayerNode(id="drop", type="Dropout", params={"p": 0.2}, inputs=["flatten"]),
            LayerNode(
                id="head", type="Linear",
                params={"in_features": BACKBONES[name].channels, "out_features": num_classes},
                inputs=["drop"],
            ),
        ],
        output="head",
    )


def build_template(
    template: str, task: ModelTask, params: dict[str, int | list[int]] | None
) -> ModelIR:
    params = params or {}
    if template == "image_classification_cnn":
        input_shape = params.get("input_shape")
        num_classes = params.get("num_classes", 10)
        return image_classification_cnn(
            input_shape if isinstance(input_shape, list) else None,
            int(num_classes) if isinstance(num_classes, int) else 10,
        )
    if template in _PRETRAINED:
        pre_shape = params.get("input_shape")
        pre_classes = params.get("num_classes", 10)
        return image_classification_pretrained(
            _PRETRAINED[template],
            pre_shape if isinstance(pre_shape, list) else None,
            int(pre_classes) if isinstance(pre_classes, int) else 10,
        )
    if template == "segmentation_fcn":
        seg_shape = params.get("input_shape")
        seg_classes = params.get("num_classes", 2)
        return segmentation_fcn(
            seg_shape if isinstance(seg_shape, list) else None,
            int(seg_classes) if isinstance(seg_classes, int) else 2,
        )
    if template == "object_detection_grid":
        det_shape = params.get("input_shape")
        det_classes = params.get("num_classes", 3)
        return object_detection_grid(
            det_shape if isinstance(det_shape, list) else None,
            int(det_classes) if isinstance(det_classes, int) else 3,
        )
    if template == "audio_classification_cnn":
        audio = {k: v for k, v in params.items() if isinstance(v, int)}
        return audio_classification_cnn(
            n_mels=audio.get("n_mels", 64),
            frames=audio.get("frames", 101),
            num_classes=audio.get("num_classes", 10),
        )
    if template == "seq2seq_transformer":
        sizes = {k: v for k, v in params.items() if isinstance(v, int)}
        return seq2seq_transformer(
            vocab_size=sizes.get("vocab_size", 5000),
            src_len=sizes.get("src_len", 32),
            tgt_len=sizes.get("tgt_len", 32),
            embed_dim=sizes.get("embed_dim", 128),
            nhead=sizes.get("nhead", 4),
        )
    if template == "tabular_mlp":
        num_features = params.get("num_features", 20)
        num_outputs = params.get("num_outputs", 2)
        return tabular_mlp(
            int(num_features) if isinstance(num_features, int) else 20,
            int(num_outputs) if isinstance(num_outputs, int) else 2,
        )
    if template == "tabular_regression_mlp":
        num_features = params.get("num_features", 20)
        num_targets = params.get("num_targets", 1)
        return tabular_regression_mlp(
            int(num_features) if isinstance(num_features, int) else 20,
            int(num_targets) if isinstance(num_targets, int) else 1,
        )
    if template == "text_classification_transformer":
        int_params = {k: v for k, v in params.items() if isinstance(v, int)}
        return text_classification_transformer(
            vocab_size=int_params.get("vocab_size", 5000),
            seq_len=int_params.get("seq_len", 32),
            num_classes=int_params.get("num_classes", 2),
            embed_dim=int_params.get("embed_dim", 64),
            nhead=int_params.get("nhead", 4),
            num_encoder_layers=int_params.get("num_encoder_layers", 1),
        )
    raise ApiError(
        "validation.failed",
        f"Unknown template {template!r}.",
        422,
        {"available": TEMPLATES},
    )


_PRETRAINED = {f"image_classification_{name}": name for name in BACKBONES}

TEMPLATES = [
    "audio_classification_cnn",
    "image_classification_cnn",
    *_PRETRAINED,
    "object_detection_grid",
    "segmentation_fcn",
    "seq2seq_transformer",
    "tabular_mlp",
    "tabular_regression_mlp",
    "text_classification_transformer",
]
