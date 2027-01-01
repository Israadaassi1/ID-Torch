"""The ImageNet weights a `PretrainedBackbone` layer starts from.

The worker fetches them, since a sandbox has no network, and puts them in the
workspace for the trainer (train_script.py, `load_pretrained`). They come from
PyTorch's own server once, and from object storage after that. Every copy is
checked against the checksum below before it is used.
"""

import hashlib
import logging
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import httpx
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import BotoCoreError, ClientError
from studio_ir.backbones import pretrained_names

from studio_api.jobs.runtime import JobContext
from studio_api.safe_http import public_client
from studio_api.storage import service as storage

logger = logging.getLogger("studio.training")

_CHUNK = 1024 * 1024
_TIMEOUT_SECONDS = 60.0  # one connect or read


@dataclass(frozen=True)
class Weights:
    url: str
    sha256: str
    size: int


# One entry per studio_ir.backbones.BACKBONES: torchvision's IMAGENET1K_V1.
WEIGHTS = {
    "resnet18": Weights(
        "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
        46_830_571,
    ),
    "resnet50": Weights(
        "https://download.pytorch.org/models/resnet50-0676ba61.pth",
        "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a",
        102_530_333,
    ),
}


class PretrainedUnavailable(Exception):
    """The weights could not be fetched. The message is safe to show."""


def storage_key(name: str) -> str:
    # In the "runs" bucket, beside the folders named after a run's id.
    return f"pretrained/{WEIGHTS[name].sha256}.pth"


async def fetch_pretrained(ctx: JobContext, files: dict[str, str], workspace: Path) -> None:
    """Puts the weights that this model's code asks for into `workspace`."""
    names: set[str] = set()
    for path, content in files.items():
        if path.endswith(".py"):
            names |= pretrained_names(content)
    for name in sorted(names):
        target = workspace / f"pretrained_{name}.pth"

        def fetch(stop: threading.Event, name: str = name, target: Path = target) -> None:
            _fetch(name, target, stop)

        await ctx.run_in_thread(fetch)


def _fetch(name: str, target: Path, stop: threading.Event) -> None:
    weights, key = WEIGHTS[name], storage_key(name)
    try:
        body = storage.s3().get_object(Bucket="runs", Key=key)["Body"]
        if _save(body.iter_chunks(_CHUNK), target, weights, stop):
            return
        logger.warning("stored weights of %s are damaged; downloading them again", name)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in ("404", "NoSuchKey", "NotFound"):
            raise
    if stop.is_set():
        return
    try:
        with (
            public_client(timeout=_TIMEOUT_SECONDS) as client,
            client.stream("GET", weights.url) as response,
        ):
            response.raise_for_status()
            good = _save(response.iter_bytes(_CHUNK), target, weights, stop)
    except httpx.HTTPError as exc:
        logger.warning("could not download the weights of %s", name, exc_info=True)
        raise PretrainedUnavailable(
            f"The pretrained weights of {name} could not be downloaded from "
            "download.pytorch.org. Check that the worker can reach the internet, then "
            "start the training again."
        ) from exc
    if stop.is_set():
        return
    if not good:
        raise PretrainedUnavailable(
            f"The downloaded weights of {name} do not match their checksum, so they were not used."
        )
    try:
        storage.s3().upload_file(str(target), "runs", key)
    except (BotoCoreError, ClientError, S3UploadFailedError):
        logger.warning("could not store the weights of %s", name, exc_info=True)


def _save(
    chunks: Iterable[bytes], target: Path, weights: Weights, stop: threading.Event
) -> bool:
    """False, with nothing left behind, unless these are exactly the weights."""
    digest, size = hashlib.sha256(), 0
    with target.open("wb") as out:
        for chunk in chunks:
            size += len(chunk)
            if stop.is_set() or size > weights.size:
                break
            digest.update(chunk)
            out.write(chunk)
    if size == weights.size and digest.hexdigest() == weights.sha256:
        return True
    target.unlink()
    return False
