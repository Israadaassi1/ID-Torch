"""Learning-mode layer explainers (FR-17).

Curated content for the supported IR layer set (SRS Appendix A); unknown
layers fall back to an AI-generated explainer clearly labeled `source:
"ai"`. Every explainer links to the official PyTorch docs. AI-generated
explainers are persisted (R7.8) in `LayerExplainer` so a generation survives
a restart instead of being silently regenerated (and billed for) again."""

from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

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
    "BatchNorm1d": {
        "purpose": "Normalizes activations per feature across the batch — the 1-D "
        "counterpart to BatchNorm2d, used after Linear or Conv1d layers.",
        "operation": "Normalize to zero mean / unit variance per feature, then scale (γ) "
        "and shift (β).",
        "operation_latex": r"y = \gamma \frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}} + \beta",
        "computational_cost": "Cheap — O(features); adds 2×num_features learnable params.",
        "alternatives": ["LayerNorm", "GroupNorm (batch-size independent)"],
        "best_practices": [
            "Place between a Linear/Conv1d layer and its activation.",
            "Prefer LayerNorm for very small batch sizes or sequence models.",
        ],
    },
    "GroupNorm": {
        "purpose": "Normalizes activations within groups of channels, per sample — "
        "independent of batch size, unlike BatchNorm.",
        "operation": "Split channels into groups; normalize each group to zero mean / "
        "unit variance, then scale and shift.",
        "operation_latex": r"y = \gamma \frac{x-\mu_g}{\sqrt{\sigma_g^2+\epsilon}} + \beta",
        "computational_cost": "Cheap — O(features); adds 2×num_channels learnable params.",
        "alternatives": [
            "BatchNorm2d (needs a large batch size)",
            "LayerNorm (normalizes all channels together)",
        ],
        "best_practices": [
            "Preferred over BatchNorm2d when batch size is small (e.g. detection/segmentation).",
            "num_groups must divide num_channels.",
        ],
    },
    "LeakyReLU": {
        "purpose": "A ReLU variant that lets a small negative slope through instead of "
        'zeroing negatives, avoiding permanently "dead" units.',
        "operation": "y = x if x > 0, else negative_slope × x.",
        "operation_latex": r"y = \begin{cases} x & x>0 \\ \alpha x & x \le 0 \end{cases}",
        "computational_cost": "Negligible; no parameters.",
        "alternatives": ["ReLU (simpler default)", "GELU / SiLU (smoother)"],
        "best_practices": [
            "negative_slope defaults to 0.01 — rarely needs tuning.",
            "Use when ReLU units are dying (stuck at zero) during training.",
        ],
    },
    "GELU": {
        "purpose": "A smooth nonlinearity that weights inputs by their value under the "
        "standard normal CDF — the default activation in transformers.",
        "operation": "y = x · Φ(x), where Φ is the standard normal CDF.",
        "operation_latex": r"y = x \, \Phi(x) = \tfrac{x}{2}\left[1+\mathrm{erf}\!"
        r"\left(\tfrac{x}{\sqrt{2}}\right)\right]",
        "computational_cost": "Negligible; no parameters, slightly costlier per-element than ReLU.",
        "alternatives": ["SiLU (very similar shape)", "ReLU (cheaper, less smooth)"],
        "best_practices": [
            "Standard choice for transformer feed-forward blocks.",
            "No hyperparameters to tune.",
        ],
    },
    "SiLU": {
        "purpose": "Also called Swish: x times its own sigmoid — a smooth, self-gated "
        "nonlinearity common in modern CNNs and transformers.",
        "operation": "y = x · sigmoid(x).",
        "operation_latex": r"y = x \cdot \sigma(x) = \frac{x}{1+e^{-x}}",
        "computational_cost": "Negligible; no parameters.",
        "alternatives": ["GELU (very similar shape)", "ReLU (cheaper)"],
        "best_practices": [
            "Used throughout EfficientNet and many modern backbones.",
            "No hyperparameters to tune.",
        ],
    },
    "Sigmoid": {
        "purpose": "Squashes any input to (0, 1) — used for binary classification "
        "outputs or as a gate in recurrent cells.",
        "operation": "y = 1 / (1 + e^-x).",
        "operation_latex": r"y = \frac{1}{1+e^{-x}}",
        "computational_cost": "Negligible; no parameters.",
        "alternatives": ["Tanh (zero-centered)", "Softmax (for multi-class)"],
        "best_practices": [
            "Pair with BCEWithLogitsLoss rather than Sigmoid + BCELoss (numerically safer).",
            "Saturates for large |x| — avoid stacking many Sigmoid layers deep in a network.",
        ],
    },
    "Tanh": {
        "purpose": "Squashes any input to (-1, 1) — zero-centered, historically common "
        "in RNN cells.",
        "operation": "y = tanh(x).",
        "operation_latex": r"y = \tanh(x) = \frac{e^x - e^{-x}}{e^x+e^{-x}}",
        "computational_cost": "Negligible; no parameters.",
        "alternatives": ["Sigmoid (0–1 range)", "ReLU family (for feed-forward nets)"],
        "best_practices": [
            "Still used inside LSTM/GRU gates.",
            "Saturates for large |x|, same caveat as Sigmoid.",
        ],
    },
    "Softmax": {
        "purpose": "Turns a vector of scores into a probability distribution that sums "
        "to 1 — the standard output layer for multi-class classification.",
        "operation": "y_i = exp(x_i) / Σ_j exp(x_j).",
        "operation_latex": r"y_i = \frac{e^{x_i}}{\sum_j e^{x_j}}",
        "computational_cost": "O(n) over the softmax dimension; no parameters.",
        "alternatives": [
            "Sigmoid (independent per-class / multi-label)",
            "LogSoftmax (paired with NLLLoss)",
        ],
        "best_practices": [
            "Set dim explicitly — it is not inferred from the tensor shape.",
            "Prefer CrossEntropyLoss (applies log-softmax internally) over Softmax + NLLLoss.",
        ],
    },
    "AvgPool2d": {
        "purpose": "Downsamples feature maps by averaging each window — smoother than "
        "max pooling, keeps more background information.",
        "operation": "y[i,j] = mean over the kernel window at (i,j).",
        "operation_latex": r"y_{i,j} = \frac{1}{|W|}\sum_{(a,b)\in \text{window}} x_{i+a,\,j+b}",
        "computational_cost": "Cheap; no parameters.",
        "alternatives": [
            "MaxPool2d (keeps strongest activation)",
            "AdaptiveAvgPool2d (size-agnostic)",
        ],
        "best_practices": [
            "kernel_size=2, stride=2 halves each spatial dimension.",
            "Use AdaptiveAvgPool2d for a fixed-size output regardless of input resolution.",
        ],
    },
    "AdaptiveAvgPool2d": {
        "purpose": "Averages each feature map down to a fixed output size, regardless "
        "of the input's spatial resolution — the standard way to end a conv stack "
        "before a classifier.",
        "operation": "Average-pool the input to exactly output_size, choosing the "
        "window automatically.",
        "operation_latex": None,
        "computational_cost": "Cheap; no parameters.",
        "alternatives": [
            "Flatten (keeps full spatial detail, larger Linear layer)",
            "AvgPool2d (fixed kernel/stride)",
        ],
        "best_practices": [
            'output_size=(1, 1) then Flatten is the common "global average pooling" head.',
            "Makes the model robust to variable input image sizes.",
        ],
    },
    "Conv1d": {
        "purpose": "A 1-D convolution that slides learnable kernels along a sequence — "
        "used for audio, time series, or token sequences.",
        "operation": "Cross-correlation of the input with out_channels 1-D kernels.",
        "operation_latex": r"y_{c} = b_c + \sum_{k} W_{c,k} \star x_k",
        "computational_cost": "O(out_ch × in_ch × kernel_size × out_length) — the "
        "sequence-length analogue of Conv2d.",
        "alternatives": [
            "Conv2d (for 2-D data)",
            "TransformerEncoderLayer (global receptive field)",
        ],
        "best_practices": [
            "Use padding to preserve sequence length when stacking.",
            "Follow with BatchNorm1d + an activation, the same pattern as Conv2d blocks.",
        ],
    },
    "ConvTranspose2d": {
        "purpose": "A learnable upsampling convolution — the standard way to increase "
        "spatial resolution in decoders and generators.",
        "operation": "The transpose of Conv2d's operation: spreads each input value "
        "across a kernel-sized output region.",
        "operation_latex": None,
        "computational_cost": "O(out_ch × in_ch × kH × kW × outH × outW), the same "
        "order as Conv2d.",
        "alternatives": [
            "Upsample + Conv2d (avoids checkerboard artifacts)",
            "Upsample alone (no learnable parameters)",
        ],
        "best_practices": [
            "Can produce checkerboard artifacts — Upsample followed by a regular "
            "Conv2d is often preferred.",
            "stride controls the upsampling factor.",
        ],
    },
    "Upsample": {
        "purpose": "Increases spatial resolution by interpolation (nearest, bilinear, "
        "...) — no learnable parameters.",
        "operation": "Resample the input to a larger size using the chosen interpolation mode.",
        "operation_latex": None,
        "computational_cost": "Cheap; no parameters.",
        "alternatives": [
            "ConvTranspose2d (learnable upsampling)",
            "Upsample + Conv2d (interpolate, then refine)",
        ],
        "best_practices": [
            "mode='nearest' is fastest; 'bilinear' with align_corners=False is the "
            "common smooth default.",
            "Pairing with a Conv2d afterwards avoids the checkerboard artifacts "
            "ConvTranspose2d can produce.",
        ],
    },
    "Identity": {
        "purpose": "Passes its input through unchanged — a placeholder used where a "
        "layer is optionally skipped, or as the shortcut branch of a residual block.",
        "operation": "y = x.",
        "operation_latex": r"y = x",
        "computational_cost": "Free; no computation, no parameters.",
        "alternatives": [
            "A real layer (Conv2d, Linear, ...) when the branch should transform the input",
            "Dropout(p=0) (also a no-op, but signals intent differently)",
        ],
        "best_practices": [
            "Common as the shortcut branch of a residual block when input/output "
            "shapes already match.",
            "Useful for conditionally disabling a layer without changing the model's structure.",
        ],
    },
    "LSTM": {
        "purpose": "A recurrent layer with input/forget/output gates and a separate "
        "cell state, designed to retain information over long sequences.",
        "operation": "At each step, gates control what to forget, what to write to "
        "the cell state, and what to output.",
        "operation_latex": r"f_t,i_t,o_t = \sigma(\dots),\ \tilde c_t=\tanh(\dots),\ "
        r"c_t=f_t c_{t-1}+i_t\tilde c_t,\ h_t=o_t\tanh(c_t)",
        "computational_cost": "O(4 × hidden_size × (input_size + hidden_size)) per "
        "step — the 4 is for the four gates.",
        "alternatives": [
            "GRU (fewer gates, cheaper, similar accuracy)",
            "TransformerEncoderLayer (parallelizable, no recurrence)",
        ],
        "best_practices": [
            "This platform always renders it batch-first.",
            "bidirectional=True doubles the parameter count and output width.",
        ],
    },
    "GRU": {
        "purpose": "A recurrent layer with reset/update gates and no separate cell "
        "state — simpler and cheaper than an LSTM with similar accuracy on most tasks.",
        "operation": "Update and reset gates blend the previous hidden state with a "
        "candidate new state.",
        "operation_latex": r"z_t,r_t=\sigma(\dots),\ \tilde h_t=\tanh(\dots),\ "
        r"h_t=(1-z_t)h_{t-1}+z_t\tilde h_t",
        "computational_cost": "O(3 × hidden_size × (input_size + hidden_size)) per "
        "step — three gates vs. the LSTM's four.",
        "alternatives": [
            "LSTM (more expressive, more parameters)",
            "TransformerEncoderLayer (parallelizable)",
        ],
        "best_practices": [
            "A reasonable default recurrent layer when training speed matters more "
            "than the last bit of accuracy.",
            "bidirectional=True doubles the parameter count and output width.",
        ],
    },
    "MultiheadAttention": {
        "purpose": "Lets every position in a sequence attend to every other position, "
        'in parallel across multiple learned "heads" — the core building block of '
        "transformers.",
        "operation": "Scaled dot-product attention computed independently per head, "
        "then concatenated and projected.",
        "operation_latex": r"\mathrm{Attention}(Q,K,V)="
        r"\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V",
        "computational_cost": "O(sequence_length² × embed_dim) — quadratic in "
        "sequence length, the main transformer bottleneck.",
        "alternatives": [
            "LSTM/GRU (linear in sequence length, less parallel)",
            "Sparse/linear attention variants (for very long sequences)",
        ],
        "best_practices": [
            "embed_dim must be divisible by num_heads.",
            "This platform always renders it batch-first.",
        ],
    },
    "TransformerEncoderLayer": {
        "purpose": "One transformer block: self-attention followed by a "
        "position-wise feed-forward network, each wrapped in a residual connection "
        "and normalization.",
        "operation": "x = x + SelfAttention(x); x = x + FeedForward(x), each "
        "followed by LayerNorm.",
        "operation_latex": None,
        "computational_cost": "Dominated by its internal MultiheadAttention: "
        "O(sequence_length² × d_model).",
        "alternatives": [
            "A single MultiheadAttention (for custom block arrangements)",
            "LSTM/GRU stack (for shorter sequences)",
        ],
        "best_practices": [
            "Stack several to build a full encoder — TransformerEncoder does this for you.",
            "dim_feedforward is typically 2–4× d_model.",
        ],
    },
    "TransformerDecoderLayer": {
        "purpose": "One decoder block: masked self-attention over the target "
        "sequence, cross-attention to the encoder's output (the memory), then a "
        "feed-forward network. It takes two inputs, Target and Memory.",
        "operation": "x = x + MaskedSelfAttention(x); x = x + CrossAttention(x, "
        "memory); x = x + FeedForward(x), each followed by LayerNorm.",
        "operation_latex": None,
        "computational_cost": "Dominated by two MultiheadAttention calls: "
        "O(target_len² × d_model + target_len × source_len × d_model).",
        "alternatives": [
            "TransformerEncoderLayer (encoder-only architectures)",
            "An encoder-decoder RNN (cheaper, less accurate on long sequences)",
        ],
        "best_practices": [
            "Generated code always applies a causal mask (no attending to future "
            "target tokens) and is batch-first.",
            "Target and Memory need the same d_model; their lengths may differ.",
            "To stack, feed one decoder layer into the next one's Target, all reading "
            "the same Memory.",
        ],
    },
    "Add": {
        "purpose": "Adds two or more branches element by element, as at the end of a "
        "residual (skip) connection.",
        "operation": "y = x1 + x2 + ...",
        "operation_latex": r"y = \sum_i x_i",
        "computational_cost": "One addition per element per extra branch; no parameters.",
        "alternatives": ["Concat (keeps the branches side by side)"],
        "best_practices": [
            "Every branch must have exactly the same shape.",
            "Project the shortcut (a 1x1 convolution or a Linear) when sizes differ.",
        ],
        "docs_url": "https://pytorch.org/docs/stable/generated/torch.add.html",
    },
    "Concat": {
        "purpose": "Joins two or more branches end to end along one dimension.",
        "operation": "y = torch.cat([x1, x2, ...], dim)",
        "operation_latex": r"y = [x_1, x_2, \ldots]",
        "computational_cost": "A memory copy; no arithmetic and no parameters.",
        "alternatives": ["Add (keeps the size, mixes the branches)"],
        "best_practices": [
            "Branches must match on every dimension except the one joined.",
            "The builder's dim does not count the batch dimension: 0 is the channel "
            "dimension of an image.",
        ],
        "docs_url": "https://pytorch.org/docs/stable/generated/torch.cat.html",
    },
    "PretrainedBackbone": {
        "purpose": "A ResNet that already learned to see on ImageNet, without its classifier. "
        "Your own layers turn its features into your classes.",
        "operation": "features = resnet((x - mean) / std)",
        "operation_latex": None,
        "computational_cost": "The largest part of the model. About 3.6 GFLOPs for one 224 x 224 "
        "image with resnet18, 8.2 with resnet50.",
        "alternatives": ["Your own Conv2d blocks, trained from scratch (needs more data)"],
        "best_practices": [
            "With few images, leave trainable off: only the layers after it learn.",
            "With trainable on, use a lower learning rate, such as 0.0001, or the "
            "pretrained weights are quickly lost.",
            "Photos of 224 x 224 are what it was trained on. Smaller images work, less well.",
        ],
        "docs_url": "https://pytorch.org/vision/stable/models/resnet.html",
    },
    "Slice": {
        "purpose": "Keeps one contiguous range of one dimension, for example to split "
        "one token sequence into its source and target parts.",
        "operation": "y = x[:, start:start + length]",
        "operation_latex": None,
        "computational_cost": "Free; a view with no parameters.",
        "alternatives": ["A second model input (not supported by the builder)"],
        "best_practices": [
            "dim does not count the batch dimension.",
            "The range must fit inside the incoming size.",
        ],
        "docs_url": "https://pytorch.org/docs/stable/generated/torch.narrow.html",
    },
}

def _serialize(row: Any, layer_type: str) -> dict[str, Any]:
    return {
        "layer_type": layer_type,
        "purpose": row.purpose,
        "operation": row.operation,
        "operation_latex": row.operation_latex,
        "computational_cost": row.computational_cost,
        "alternatives": row.alternatives,
        "best_practices": row.best_practices,
        "docs_url": DOCS_BASE.format(name=layer_type),
        "source": "ai",
    }


async def get_explainer(session: AsyncSession, layer_type: str) -> dict[str, Any]:
    if layer_type in _CURATED:
        data = dict(_CURATED[layer_type])
        # The tensor ops have no torch.nn page, so they name their own.
        data.setdefault("docs_url", DOCS_BASE.format(name=layer_type))
        data.update(layer_type=layer_type, source="curated")
        return data
    return await _ai_explainer(session, layer_type)


async def _ai_explainer(session: AsyncSession, layer_type: str) -> dict[str, Any]:
    from studio_api.models import LayerExplainer

    cached = await session.get(LayerExplainer, layer_type)
    if cached is not None:
        return _serialize(cached, layer_type)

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
    row: LayerExplainer | None = LayerExplainer(
        layer_type=layer_type,
        purpose=result.purpose,
        operation=result.operation,
        operation_latex=None,
        computational_cost=result.computational_cost,
        alternatives=result.alternatives,
        best_practices=result.best_practices,
    )
    session.add(row)
    try:
        await session.commit()
    except IntegrityError:
        # Another request generated and persisted the same layer_type first.
        await session.rollback()
        row = await session.get(LayerExplainer, layer_type)
    assert row is not None
    return _serialize(row, layer_type)
