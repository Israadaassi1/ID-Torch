"""Learning-mode layer explainers (FR-17.2, R7.8): every layer in the
supported IR set (and the rest of SRS Appendix A) has curated content, so
none of them silently falls through to a slower, non-deterministic
AI-generated explainer. Pure module — no DB, no event loop needed beyond
asyncio.run for the async `get_explainer`."""

import asyncio
from typing import cast

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.learning import explainers

# Curated lookups short-circuit before touching the session (verified below),
# so a real DB session is never needed to exercise this path.
_NO_SESSION = cast(AsyncSession, None)

# SRS Appendix A, verbatim (docs/01-srs.md). Composite blocks (Sequential/
# Residual/Concat) and backbone nodes aren't individual nn.* layer types, so
# they're intentionally excluded here.
APPENDIX_A = [
    "Linear",
    "Conv1d",
    "Conv2d",
    "ConvTranspose2d",
    "BatchNorm1d",
    "BatchNorm2d",
    "LayerNorm",
    "GroupNorm",
    "Dropout",
    "ReLU",
    "LeakyReLU",
    "GELU",
    "SiLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "MaxPool2d",
    "AvgPool2d",
    "AdaptiveAvgPool2d",
    "Flatten",
    "Embedding",
    "LSTM",
    "GRU",
    "MultiheadAttention",
    "TransformerEncoderLayer",
    "TransformerDecoderLayer",
    "Upsample",
    "Identity",
]


def test_every_appendix_a_layer_has_curated_content() -> None:
    missing = [name for name in APPENDIX_A if name not in explainers._CURATED]
    assert missing == [], f"no curated explainer for: {missing}"


@pytest.mark.parametrize("layer_type", APPENDIX_A)
def test_curated_explainer_shape(layer_type: str) -> None:
    data = asyncio.run(explainers.get_explainer(_NO_SESSION, layer_type))
    assert data["source"] == "curated"
    assert data["layer_type"] == layer_type
    assert data["docs_url"] == explainers.DOCS_BASE.format(name=layer_type)
    assert data["purpose"]
    assert data["operation"]
    assert data["computational_cost"]
    assert isinstance(data["alternatives"], list) and data["alternatives"]
    assert isinstance(data["best_practices"], list) and data["best_practices"]
    # None is a valid, deliberate value (no sensible closed-form formula);
    # anything else must be a non-empty raw LaTeX string.
    latex = data["operation_latex"]
    assert latex is None or (isinstance(latex, str) and latex.strip())


def test_curated_lookup_never_touches_the_ai_fallback_path() -> None:
    # get_explainer only reaches _ai_explainer (and its `anthropic` import) for
    # a layer type outside _CURATED; every Appendix A name must short-circuit
    # before that, so this suite stays runnable without the AI client installed.
    for layer_type in APPENDIX_A:
        assert layer_type in explainers._CURATED


@pytest.mark.parametrize(
    ("layer_type", "docs_page"),
    [
        ("TransformerDecoderLayer", "torch.nn.TransformerDecoderLayer"),
        ("Add", "torch.add"),
        ("Concat", "torch.cat"),
        ("Slice", "torch.narrow"),
        ("PretrainedBackbone", "resnet"),
    ],
)
def test_builder_graph_layers_have_curated_explainers(layer_type: str, docs_page: str) -> None:
    data = asyncio.run(explainers.get_explainer(_NO_SESSION, layer_type))
    assert data["source"] == "curated"
    assert data["docs_url"].endswith(f"/{docs_page}.html")
    assert data["purpose"] and data["operation"] and data["best_practices"]
