"""Networks that start from published ImageNet weights: the `PretrainedBackbone`
layer. Generated code carries the class below, since a model file can import only
torch and torchvision. It never downloads: the trainer loads the weights once,
and everything after that reads a checkpoint."""

import ast
from dataclasses import dataclass

BACKBONE_LAYER_TYPE = "PretrainedBackbone"
STRIDE = 32
MIN_SIZE = 64  # smaller images leave the last feature map almost empty


@dataclass(frozen=True)
class Backbone:
    channels: int  # of the feature map
    params: int  # without the classifier
    # Per input pixel, measured on the torchvision model (exact for sizes
    # divisible by 32): a multiply-accumulate counts as 2 FLOPs, as in cost.py.
    flops_per_pixel: int
    activations_per_pixel: int  # values kept for the backward pass


BACKBONES = {
    "resnet18": Backbone(512, 11_176_512, 72_480, 118),
    "resnet50": Backbone(2048, 23_508_032, 163_688, 557),
}

BACKBONE_IMPORT = "from torchvision import models"

BACKBONE_SOURCE = '''\
class PretrainedBackbone(nn.Module):
    """An ImageNet network up to its last feature map, for images scaled to 0..1.

    The trainer loads its ImageNet weights before the first epoch. Everywhere
    else they come from a checkpoint, so nothing is downloaded here.
    """

    def __init__(self, name: str, trainable: bool) -> None:
        super().__init__()
        self.name = name
        self.trainable = trainable
        self.net = getattr(models, name)(weights=None)
        self.net.avgpool = nn.Identity()
        self.net.fc = nn.Identity()
        # The colour scaling the weights were trained with.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True) -> "PretrainedBackbone":
        super().train(mode)
        if not self.trainable:
            self.net.eval()  # keeps the BatchNorm statistics as they are
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        frozen = self.training and not self.trainable
        with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen):
            for layer in list(self.net.children())[:-2]:  # not avgpool and fc
                x = layer(x)
        return x
'''


def feature_size(size: int) -> int:
    """Each of the five halvings rounds up."""
    return -(-size // STRIDE)


def has_backbone_class(tree: ast.Module) -> bool:
    """Whether this file's class is the generated one, unedited."""
    generated = ast.dump(ast.parse(BACKBONE_SOURCE).body[0])
    return any(
        isinstance(stmt, ast.ClassDef)
        and stmt.name == BACKBONE_LAYER_TYPE
        and ast.dump(stmt) == generated
        for stmt in tree.body
    )


def pretrained_names(source: str) -> set[str]:
    """The networks a model file asks for. Read from the code, not the IR: code
    edited by hand can have no IR and still start from pretrained weights."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == BACKBONE_LAYER_TYPE
        ):
            named = [k.value for k in node.keywords if k.arg == "name"]
            for value in (node.args[:1] or named):
                if isinstance(value, ast.Constant) and value.value in BACKBONES:
                    names.add(str(value.value))
    return names
