"""Learning-mode layer explainers (FR-17).

Curated content for the supported IR layer set (SRS Appendix A); unknown
layers fall back to an AI-generated explainer clearly labeled `source:
"ai"`. Every explainer links to the official PyTorch docs."""

from typing import Any

DOCS_BASE = "https://pytorch.org/docs/stable/generated/torch.nn.{name}.html"

_CURATED: dict[str, dict[str, Any]] = {
    "Linear": {
        "purpose": "A fully-connected layer: every output is a weighted sum of all inputs.",
        "operation": "y = x @ Wᵀ + b",
        "operation_latex": r"y = xW^\top + b",
        "computational_cost": "O(in_features × out_features) multiply-adds per sample.",
        "alternatives": ["Conv1d (local connectivity)", "Embedding (for token ids)"],
        "best_practices": [
            "Flatten spatial tensors before a Linear layer.",
            "Pair with a normalization layer + nonlinearity for deep stacks.",
        ],
    },
    "Conv2d": {
        "purpose": "A 2-D convolution that slides learnable kernels over an image to "
        "detect local spatial patterns.",
        "operation": "Cross-correlation of the input with out_channels kernels.",
        "operation_latex": r"y_{c} = b_c + \sum_{k} W_{c,k} \star x_k",
        "computational_cost": "O(out_ch × in_ch × kH × kW × outH × outW) — the dominant "
        "cost in CNNs.",
        "alternatives": ["Depthwise-separable conv (cheaper)", "Linear (after flatten)"],
        "best_practices": [
            "Use padding to preserve spatial size when stacking.",
            "Follow with BatchNorm2d + ReLU (the classic conv block).",
        ],
    },
    "BatchNorm2d": {
        "purpose": "Normalizes activations per channel across the batch to stabilize and "
        "speed up training.",
        "operation": "Normalize to zero mean / unit variance, then scale (γ) and shift (β).",
        "operation_latex": r"y = \gamma \frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}} + \beta",
        "computational_cost": "Cheap — O(features); adds 2×num_features learnable params.",
        "alternatives": ["LayerNorm", "GroupNorm (batch-size independent)"],
        "best_practices": [
            "Place between the conv and its activation.",
            "Prefer GroupNorm for very small batch sizes.",
        ],
    },
    "ReLU": {
        "purpose": "The default nonlinearity: passes positives, zeros negatives.",
        "operation": "y = max(0, x)",
        "operation_latex": r"y = \max(0, x)",
        "computational_cost": "Negligible; no parameters.",
        "alternatives": ["GELU (smoother)", "LeakyReLU (avoids dead units)", "SiLU"],
        "best_practices": [
            "A safe default between layers.",
            "Switch to GELU/SiLU in transformers and modern CNNs.",
        ],
    },
    "Dropout": {
        "purpose": "Regularization: randomly zeros a fraction of activations during "
        "training to reduce overfitting.",
        "operation": "During training, each activation is kept with probability 1-p.",
        "operation_latex": r"y = \frac{1}{1-p}\, m \odot x,\quad m \sim \text{Bernoulli}(1-p)",
        "computational_cost": "Negligible; no parameters. Disabled at eval time.",
        "alternatives": ["Weight decay", "Data augmentation", "BatchNorm (mild reg. effect)"],
        "best_practices": [
            "Common values: 0.1–0.5.",
            "Place before the final classifier, not after every layer.",
        ],
    },
    "MaxPool2d": {
        "purpose": "Downsamples feature maps by taking the maximum in each window — keeps "
        "the strongest activations and shrinks spatial size.",
        "operation": "y[i,j] = max over the kernel window at (i,j).",
        "operation_latex": r"y_{i,j} = \max_{(a,b)\in \text{window}} x_{i+a,\,j+b}",
        "computational_cost": "Cheap; no parameters.",
        "alternatives": ["AvgPool2d", "Strided Conv2d (learnable downsampling)"],
        "best_practices": [
            "kernel_size=2, stride=2 halves each spatial dimension.",
            "Use AdaptiveAvgPool2d before the classifier for size-agnostic heads.",
        ],
    },
    "Flatten": {
        "purpose": "Collapses spatial/feature dimensions into a single vector so a Linear "
        "layer can consume them.",
        "operation": "Reshape (C,H,W) → (C·H·W,).",
        "operation_latex": None,
        "computational_cost": "Free; a view/reshape with no parameters.",
        "alternatives": ["AdaptiveAvgPool2d + squeeze (global pooling)"],
        "best_practices": ["Insert between the conv stack and the classifier head."],
    },
    "Embedding": {
        "purpose": "A learnable lookup table mapping integer token ids to dense vectors.",
        "operation": "y = W[token_ids]",
        "operation_latex": r"y_i = W[\text{id}_i]",
        "computational_cost": "O(1) lookup per token; num_embeddings×embedding_dim params.",
        "alternatives": ["One-hot + Linear (equivalent but wasteful)"],
        "best_practices": [
            "Size embedding_dim to the vocabulary and task.",
            "Consider tying input/output embeddings in language models.",
        ],
    },
    "LayerNorm": {
        "purpose": "Normalizes across features within each sample — the transformer "
        "normalization of choice, independent of batch size.",
        "operation": "Normalize over the last dimension(s), then scale and shift.",
        "operation_latex": r"y = \gamma \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta",
        "computational_cost": "Cheap; 2×normalized_shape params.",
        "alternatives": ["BatchNorm (batch-dependent)", "RMSNorm"],
        "best_practices": ["Standard in transformer blocks; pre-norm is common."],
    },
}

_AI_CACHE: dict[str, dict[str, Any]] = {}


async def get_explainer(layer_type: str) -> dict[str, Any]:
    if layer_type in _CURATED:
        data = dict(_CURATED[layer_type])
        data.update(
            layer_type=layer_type,
            docs_url=DOCS_BASE.format(name=layer_type),
            source="curated",
        )
        return data
    return await _ai_explainer(layer_type)


async def _ai_explainer(layer_type: str) -> dict[str, Any]:
    if layer_type in _AI_CACHE:
        return _AI_CACHE[layer_type]

    from pydantic import BaseModel, Field

    from studio_api.agent import llm_client
    from studio_api.errors import ApiError

    if not llm_client.is_configured():
        raise ApiError(
            "resource.not_found",
            f"No curated explainer for {layer_type!r} and no AI key to generate one.",
            404,
        )

    class AiExplainer(BaseModel):
        purpose: str = Field(description="One sentence: what this layer does")
        operation: str = Field(description="The math operation in plain text")
        computational_cost: str
        alternatives: list[str]
        best_practices: list[str]

    result, usage = await llm_client.generate_structured(
        AiExplainer,
        system="You explain PyTorch nn layers for a learner. Be precise and concise. "
        "Only describe the real behavior of the named layer.",
        user_content=f"Explain the PyTorch layer nn.{layer_type}.",
        max_tokens=1500,
    )
    data = {
        "layer_type": layer_type,
        "purpose": result.purpose,
        "operation": result.operation,
        "operation_latex": None,
        "computational_cost": result.computational_cost,
        "alternatives": result.alternatives,
        "best_practices": result.best_practices,
        "docs_url": DOCS_BASE.format(name=layer_type),
        "source": "ai",
    }
    _AI_CACHE[layer_type] = data
    return data
