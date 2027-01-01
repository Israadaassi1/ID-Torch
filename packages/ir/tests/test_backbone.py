"""The PretrainedBackbone layer: an ImageNet network without its classifier."""

import pytest

from studio_ir import (
    IrValidationError,
    LayerNode,
    ModelIR,
    ShapeError,
    build_cost_report,
    build_shape_report,
    parse_model_code,
    render_model_code,
)
from studio_ir.backbones import BACKBONES, pretrained_names


def classifier(
    name: object = "resnet18", trainable: object = False, shape: tuple[int, ...] = (3, 64, 96)
) -> ModelIR:
    channels = BACKBONES[name].channels if name in list(BACKBONES) else 512  # type: ignore[index]
    return ModelIR(
        name="Classifier",
        input_shape=list(shape),
        nodes=[
            LayerNode(id="backbone", type="PretrainedBackbone",
                      params={"name": name, "trainable": trainable}),
            LayerNode(id="gap", type="AdaptiveAvgPool2d", params={"output_size": 1},
                      inputs=["backbone"]),
            LayerNode(id="flatten", type="Flatten", inputs=["gap"]),
            LayerNode(id="head", type="Linear",
                      params={"in_features": channels, "out_features": 4}, inputs=["flatten"]),
        ],
        output="head",
    )


@pytest.mark.parametrize("name", BACKBONES)
@pytest.mark.parametrize("trainable", [False, True])
def test_code_and_ir_round_trip(name: str, trainable: bool) -> None:
    ir = classifier(name, trainable)
    assert parse_model_code(render_model_code(ir)) == ir


def test_other_models_do_not_carry_the_class() -> None:
    ir = ModelIR(name="M", input_shape=[4], output="fc", nodes=[
        LayerNode(id="fc", type="Linear", params={"in_features": 4, "out_features": 2})])
    code = render_model_code(ir)
    assert "torchvision" not in code and "PretrainedBackbone" not in code


@pytest.mark.parametrize(
    "edit",
    [
        ("self.net.eval()", "pass"),  # the class was changed
        ("name='resnet18'", "name='resnet34'"),  # not one of ours
        ("trainable=False", "trainable=FLAG"),
    ],
)
def test_what_the_builder_would_overwrite_stays_opaque(edit: tuple[str, str]) -> None:
    code = render_model_code(classifier())
    assert edit[0] in code
    parsed = parse_model_code(code.replace(*edit))
    assert parsed is not None
    assert parsed.nodes[0].type == "Custom"
    assert parsed.nodes[-1].type == "Linear"


@pytest.mark.parametrize(
    ("name", "trainable"),
    [("resnet34", False), ("x'); import os", False), (["resnet18"], False), ("resnet18", 1)],
)
def test_params_are_checked(name: object, trainable: object) -> None:
    with pytest.raises(IrValidationError, match="needs a name out of resnet18, resnet50"):
        render_model_code(classifier(name, trainable))


def test_the_model_cannot_take_the_class_name() -> None:
    with pytest.raises(IrValidationError, match="can't be named"):
        classifier().model_copy(update={"name": "PretrainedBackbone"}).validate_structure()


@pytest.mark.parametrize("shape", [(1, 64, 64), (64,), (3, 64)])
def test_needs_a_colour_image(shape: tuple[int, ...]) -> None:
    with pytest.raises(ShapeError, match="colour image"):
        build_shape_report(classifier(shape=shape))


def test_needs_a_large_enough_image() -> None:
    with pytest.raises(ShapeError, match="at least 64 x 64, got 32 x 64"):
        build_shape_report(classifier(shape=(3, 32, 64)))


def test_training_cost_depends_on_freezing() -> None:
    frozen = build_cost_report(classifier(trainable=False))
    tuned = build_cost_report(classifier(trainable=True))
    assert frozen.flops_per_sample == tuned.flops_per_sample
    assert tuned.train_flops_per_sample == 3 * tuned.flops_per_sample
    backbone_flops = 72_480 * 64 * 96
    assert (
        tuned.train_flops_per_sample - frozen.train_flops_per_sample == 2 * backbone_flops
    )
    kept = 32 * 118 * 64 * 96 * 4  # batch, values, float32
    assert tuned.activation_bytes - frozen.activation_bytes == kept
    assert tuned.training_bytes - frozen.training_bytes == kept + 3 * 11_176_512 * 4


def test_pretrained_names_come_from_the_code() -> None:
    assert pretrained_names(render_model_code(classifier("resnet50"))) == {"resnet50"}
    assert pretrained_names("a = PretrainedBackbone('resnet18', True)") == {"resnet18"}
    assert pretrained_names("a = PretrainedBackbone(name, True)") == set()
    assert pretrained_names("a = PretrainedBackbone(name=['x'], trainable=True)") == set()
    assert pretrained_names("def broken(") == set()
