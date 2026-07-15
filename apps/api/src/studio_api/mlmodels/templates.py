"""Template gallery (FR-5.6, v1 subset). Templates produce IR; codegen
renders the code, so template models are round-trip-safe by construction."""

from studio_ir import LayerNode, ModelIR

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
    if template == "tabular_mlp":
        num_features = params.get("num_features", 20)
        num_outputs = params.get("num_outputs", 2)
        return tabular_mlp(
            int(num_features) if isinstance(num_features, int) else 20,
            int(num_outputs) if isinstance(num_outputs, int) else 2,
        )
    raise ApiError(
        "validation.failed",
        f"Unknown template {template!r}.",
        422,
        {"available": TEMPLATES},
    )


TEMPLATES = ["image_classification_cnn", "tabular_mlp"]
