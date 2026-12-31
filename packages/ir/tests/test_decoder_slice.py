"""Slice and TransformerDecoderLayer: an encoder-decoder built from one token input."""

import json
from pathlib import Path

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

SRC, TGT, D, VOCAB = 5, 4, 8, 11


def node(id_: str, type_: str, inputs: list[str] | None = None, **params: object) -> LayerNode:
    return LayerNode(id=id_, type=type_, params=params, inputs=inputs or [])


def seq2seq() -> ModelIR:
    layer = {"d_model": D, "nhead": 2, "dim_feedforward": 16, "dropout": 0.0}
    return ModelIR(
        name="Seq2Seq",
        input_shape=[SRC + TGT],
        nodes=[
            node("src", "Slice", dim=0, start=0, length=SRC),
            node("src_emb", "Embedding", ["src"], num_embeddings=VOCAB, embedding_dim=D),
            node("enc", "TransformerEncoderLayer", ["src_emb"], **layer),
            node("tgt", "Slice", dim=0, start=SRC, length=TGT),
            node("tgt_emb", "Embedding", ["tgt"], num_embeddings=VOCAB, embedding_dim=D),
            node("dec", "TransformerDecoderLayer", ["tgt_emb", "enc"], **layer),
            node("head", "Linear", ["dec"], in_features=D, out_features=VOCAB),
        ],
        output="head",
    )


def with_node(ir: ModelIR, id_: str, **changes: object) -> ModelIR:
    return ir.model_copy(
        update={"nodes": [n.model_copy(update=changes) if n.id == id_ else n for n in ir.nodes]}
    )


def test_encoder_decoder_shapes_params_and_cost() -> None:
    report = build_shape_report(seq2seq())
    by_id = {n.id: n for n in report.nodes}
    assert by_id["src"].output_shape == [SRC]
    assert by_id["tgt"].output_shape == [TGT]
    assert by_id["tgt"].param_count == 0
    assert by_id["dec"].output_shape == [TGT, D]
    # self + cross attention, feed-forward, three norms
    assert by_id["dec"].param_count == 2 * (4 * D * D + 4 * D) + (2 * D * 16 + 16 + D) + 6 * D
    assert report.output_shape == [TGT, VOCAB]

    flops = {n.id: n.flops for n in build_cost_report(seq2seq()).per_node}
    self_attn = 8 * TGT * D * D + 4 * TGT * TGT * D
    cross = 4 * TGT * D * D + 4 * SRC * D * D + 4 * TGT * SRC * D
    assert flops["dec"] == self_attn + cross + 4 * TGT * D * 16 + 6 * TGT * D
    assert flops["src"] == 0


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"dim": 1, "start": 0, "length": 1}, "src: Slice dim=1 is out of range"),
        ({"dim": 0, "start": 6, "length": 4}, "src: Slice takes positions 6 to 10 of dim 0"),
    ],
)
def test_slice_outside_the_incoming_shape(params: dict[str, int], message: str) -> None:
    with pytest.raises(ShapeError, match=message):
        build_shape_report(with_node(seq2seq(), "src", params=params))


@pytest.mark.parametrize(
    "params",
    [
        {"dim": -1, "start": 0, "length": 1},
        {"dim": 10**9, "start": 0, "length": 1},
        {"dim": 0, "start": -1, "length": 1},
        {"dim": 0, "start": 0, "length": 0},
        {"dim": 0, "start": "0]; import os #", "length": 1},
        {"dim": 0, "start": True, "length": 1},
    ],
)
def test_slice_params_are_small_non_negative_ints(params: dict[str, object]) -> None:
    with pytest.raises(IrValidationError, match="Slice"):
        render_model_code(with_node(seq2seq(), "src", params=params))


@pytest.mark.parametrize(
    "inputs", [[], ["enc"], ["enc", "enc"], ["tgt_emb", "enc", "src_emb"], ["enc", "head"]]
)
def test_decoder_needs_two_declared_and_different_inputs(inputs: list[str]) -> None:
    with pytest.raises(IrValidationError, match="dec"):
        with_node(seq2seq(), "dec", inputs=inputs).validate_structure()


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (["flat", "seq"], "dec: TransformerDecoderLayer target expects"),
        (["seq", "flat"], "dec: TransformerDecoderLayer memory expects"),
    ],
)
def test_decoder_rank_errors_name_the_role(inputs: list[str], message: str) -> None:
    ir = ModelIR(
        input_shape=[D],
        nodes=[
            node("flat", "Identity"),
            node("seq", "Embedding", num_embeddings=VOCAB, embedding_dim=D),
            node("dec", "TransformerDecoderLayer", inputs, d_model=D, nhead=2),
        ],
        output="dec",
    )
    with pytest.raises(ShapeError, match=message):
        build_shape_report(ir)


def test_decoder_d_model_mismatch_names_the_role() -> None:
    ir = with_node(seq2seq(), "tgt_emb", params={"num_embeddings": VOCAB, "embedding_dim": 6})
    with pytest.raises(ShapeError, match="d_model=8 but the target feature size is 6"):
        build_shape_report(ir)
    ir = with_node(seq2seq(), "enc", params={"d_model": D, "nhead": 3})
    with pytest.raises(ShapeError, match="enc: d_model=8 must be divisible"):
        build_shape_report(ir)


def test_code_round_trips() -> None:
    code = render_model_code(seq2seq())
    assert "v_src = x[:, 0:5]" in code
    assert "v_tgt = x[:, 5:9]" in code
    assert 'float("-inf")' in code and "tgt_mask=torch.triu(" in code
    assert "batch_first=True" in code.split("self.dec = ")[1].split("\n")[0]
    assert "self.src = " not in code
    parsed = parse_model_code(code)
    assert parsed == seq2seq()
    assert render_model_code(parsed) == code


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("diagonal=1", "diagonal=0"),
        ("v_tgt_emb.size(1), v_tgt_emb.size(1)", "4, 4"),
        ("v_src = x[:, 0:5]", "v_src = x[:, -5:]"),
        ("return v_head", "return v_head + 1"),
    ],
)
def test_altered_forward_is_not_read_as_this_model(old: str, new: str) -> None:
    code = render_model_code(seq2seq())
    assert old in code
    assert parse_model_code(code.replace(old, new)) is None


def test_decoder_call_without_a_mask_is_not_read_as_this_model() -> None:
    code = render_model_code(seq2seq())
    head, rest = code.split("            tgt_mask=", 1)
    _mask, tail = rest.split("        v_head", 1)
    assert parse_model_code(head + "        )\n        v_head" + tail) is None


def test_slice_in_a_chain() -> None:
    code = """
import torch
from torch import nn


class Tail(nn.Module):
    \"\"\"Input shape: (3, 8).\"\"\"

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features=4, out_features=2)

    def forward(self, x):
        x = x[:, :, 4:8]
        x = self.fc(x)
        return x
"""
    ir = parse_model_code(code)
    assert ir is not None
    assert [(n.id, n.type, n.inputs) for n in ir.nodes] == [
        ("slice_1", "Slice", []),
        ("fc", "Linear", ["slice_1"]),
    ]
    assert ir.nodes[0].params == {"dim": 1, "start": 4, "length": 4}
    regenerated = render_model_code(ir)
    assert "v_slice_1 = x[:, :, 4:8]" in regenerated
    assert parse_model_code(regenerated) == ir


def test_decoder_layer_in_a_hand_written_chain_stays_opaque() -> None:
    code = """
from torch import nn


class M(nn.Module):
    \"\"\"Input shape: (4, 8).\"\"\"

    def __init__(self) -> None:
        super().__init__()
        self.dec = nn.TransformerDecoderLayer(d_model=8, nhead=2)

    def forward(self, x):
        x = self.dec(x)
        return x
"""
    ir = parse_model_code(code)
    assert ir is not None
    assert [(n.type, n.params) for n in ir.nodes] == [
        ("Custom", {"class_name": "nn.TransformerDecoderLayer"})
    ]


def test_fixtures_shared_with_the_web_builder_match_this_package() -> None:
    path = Path(__file__).parents[3] / "apps/web/src/lib/ir.fixtures.json"
    fixtures = json.loads(path.read_text(encoding="utf-8"))
    assert {"encoder_decoder", "slice_last_dim"} <= set(fixtures["valid"])
    for name, case in fixtures["valid"].items():
        report = build_shape_report(ModelIR.model_validate(case["ir"]))
        expected = case["report"]
        assert report.total_params == expected["total_params"], name
        assert report.output_shape == expected["output_shape"], name
        assert [n.model_dump() for n in report.nodes] == expected["nodes"], name
        if "flops" in case:
            cost = build_cost_report(ModelIR.model_validate(case["ir"]))
            assert {n.id: n.flops for n in cost.per_node} == case["flops"], name
    for name, case in fixtures["errors"].items():
        with pytest.raises(ShapeError) as caught:
            build_shape_report(ModelIR.model_validate(case["ir"]))
        assert str(caught.value) == case["message"], name


# --- the generated code, run ------------------------------------------------


def build_module():  # type: ignore[no-untyped-def]
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    namespace: dict[str, object] = {}
    exec(render_model_code(seq2seq()), namespace)  # our own generated code
    return torch, namespace["Seq2Seq"]().eval()  # type: ignore[operator]


def test_generated_code_runs_and_is_causal() -> None:
    torch, model = build_module()
    x = torch.randint(0, VOCAB, (2, SRC + TGT))
    with torch.no_grad():
        out = model(x)
        assert out.shape == (2, TGT, VOCAB)
        report = build_shape_report(seq2seq())
        assert sum(p.numel() for p in model.parameters()) == report.total_params
        for t in range(TGT - 1):
            changed = x.clone()
            changed[:, SRC + t + 1 :] = (changed[:, SRC + t + 1 :] + 1) % VOCAB
            again = model(changed)
            torch.testing.assert_close(again[:, : t + 1], out[:, : t + 1])
            assert not torch.allclose(again[:, t + 1 :], out[:, t + 1 :])
        source = x.clone()
        source[:, 0] = (source[:, 0] + 1) % VOCAB
        assert not torch.allclose(model(source), out)


def test_generated_code_traces_and_the_mask_follows_the_target_length() -> None:
    torch, model = build_module()
    x = torch.randint(0, VOCAB, (2, SRC + TGT))
    with torch.no_grad():
        traced = torch.jit.trace(model, x, check_trace=False)
        torch.testing.assert_close(traced(x), model(x))
        # A shorter input leaves a shorter target.
        short = x[:, : SRC + TGT - 2]
        assert model(short).shape == (2, TGT - 2, VOCAB)
        torch.testing.assert_close(traced(short), model(short))


def test_generated_code_exports_to_onnx(tmp_path: Path) -> None:
    torch, model = build_module()
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    x = torch.randint(0, VOCAB, (2, SRC + TGT))
    path = tmp_path / "m.onnx"
    # The same arguments as apps/api deploy/build_script.py.
    torch.onnx.export(
        model, x, str(path), input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}, dynamo=False,
    )
    session = ort.InferenceSession(str(path))
    other = torch.randint(0, VOCAB, (3, SRC + TGT))
    with torch.no_grad():
        expected = model(other).numpy()
    got = session.run(None, {"input": other.numpy()})[0]
    assert abs(got - expected).max() < 1e-4
