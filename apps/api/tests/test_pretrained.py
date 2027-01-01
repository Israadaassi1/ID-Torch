"""Pretrained backbones: fetching the weights, and a model with one through
training, explanation, prediction and export. The scripts run for real, on
stand-in weights (random, in the published file's format): no test downloads."""

import asyncio
import base64
import hashlib
import io
import json
import random
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import torch
from botocore.exceptions import ClientError
from PIL import Image
from studio_ir import build_shape_report, render_model_code
from studio_ir.backbones import BACKBONES
from torchvision import models

from helpers import make_project, make_user
from studio_api.deploy.build_script import EXPORT_SCRIPT
from studio_api.explain.explain_script import EXPLAIN_SCRIPT
from studio_api.explain.predict_script import PREDICT_SCRIPT
from studio_api.mlmodels.templates import image_classification_pretrained
from studio_api.training import pretrained
from studio_api.training.pretrained import PretrainedUnavailable, Weights
from studio_api.training.train_script import TRAIN_IMAGE
from test_datasets import create_dataset, image_zip, upload_and_complete

SHAPE = [3, 64, 64]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _module(name: str = "resnet18", shape: list[int] | None = None) -> torch.nn.Module:
    namespace: dict[str, Any] = {}
    code = render_model_code(image_classification_pretrained(name, shape or SHAPE, 2))
    exec(compile(code, "model.py", "exec"), namespace)
    module = namespace["PretrainedClassifier"]()
    assert isinstance(module, torch.nn.Module)
    return module


# --- the layer ----------------------------------------------------------------


@pytest.mark.parametrize("shape", [[3, 64, 64], [3, 65, 97], [3, 224, 160]])
@pytest.mark.parametrize("name", BACKBONES)
def test_the_layer_is_the_torchvision_network_on_normalized_images(
    name: str, shape: list[int]
) -> None:
    model = _module(name, shape).eval()
    reference = getattr(models, name)(weights=None).eval()
    model.backbone.net.load_state_dict(
        {k: v for k, v in reference.state_dict().items() if not k.startswith("fc.")}
    )
    reference.fc = torch.nn.Identity()
    images = torch.rand(2, *shape)
    with torch.no_grad():
        features = model.backbone(images)
        # torchvision pools and flattens where the template has layers of its own.
        torch.testing.assert_close(
            features.mean(dim=(2, 3)), reference((images - MEAN) / STD), atol=1e-5, rtol=1e-4
        )
    report = build_shape_report(image_classification_pretrained(name, shape, 2))
    assert report.nodes[0].output_shape == list(features.shape[1:])
    assert report.total_params == sum(p.numel() for p in model.parameters())


# --- fetching the weights -----------------------------------------------------


class _Storage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        assert Bucket == "runs"
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        from botocore.response import StreamingBody

        body = self.objects[Key]
        return {"Body": StreamingBody(io.BytesIO(body), len(body))}

    def upload_file(self, path: str, bucket: str, key: str) -> None:
        assert bucket == "runs"
        self.objects[key] = Path(path).read_bytes()


GOOD = b"weights" * 1000


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Object storage and the download server, both in memory."""
    state: dict[str, Any] = {"storage": _Storage(), "requests": 0}
    state["reply"] = lambda: httpx.Response(200, content=GOOD)

    def handle(request: httpx.Request) -> httpx.Response:
        state["requests"] += 1
        answer = state["reply"]()
        assert isinstance(answer, httpx.Response)
        return answer

    monkeypatch.setattr(
        pretrained, "public_client",
        lambda **kwargs: httpx.Client(transport=httpx.MockTransport(handle), **kwargs),
    )
    monkeypatch.setattr(pretrained.storage, "s3", lambda: state["storage"])
    monkeypatch.setitem(
        pretrained.WEIGHTS, "resnet18",
        Weights("https://example.org/w.pth", hashlib.sha256(GOOD).hexdigest(), len(GOOD)),
    )
    return state


def _fetch(target: Path) -> None:
    pretrained._fetch("resnet18", target, threading.Event())


def test_every_network_has_torchvisions_weights() -> None:
    assert set(pretrained.WEIGHTS) == set(BACKBONES)
    for name, weights in pretrained.WEIGHTS.items():
        assert weights.url == models.get_model_weights(name)["IMAGENET1K_V1"].url
        # torchvision puts the first 8 digits of the checksum in the file name.
        assert weights.url.endswith(f"-{weights.sha256[:8]}.pth")


def test_weights_are_downloaded_once(server: dict[str, Any], tmp_path: Path) -> None:
    for copy in ("a.pth", "b.pth"):
        _fetch(tmp_path / copy)
        assert (tmp_path / copy).read_bytes() == GOOD
    assert server["requests"] == 1


def test_a_damaged_stored_copy_is_replaced(server: dict[str, Any], tmp_path: Path) -> None:
    key = pretrained.storage_key("resnet18")
    server["storage"].objects[key] = GOOD[:-1] + b"!"
    _fetch(tmp_path / "w.pth")
    assert (tmp_path / "w.pth").read_bytes() == GOOD
    assert server["storage"].objects[key] == GOOD


@pytest.mark.parametrize("body", [GOOD[:-1], GOOD + b"x", b"x" * len(GOOD)])
def test_other_bytes_are_refused_and_not_kept(
    server: dict[str, Any], tmp_path: Path, body: bytes
) -> None:
    server["reply"] = lambda: httpx.Response(200, content=body)
    with pytest.raises(PretrainedUnavailable, match="do not match their checksum"):
        _fetch(tmp_path / "w.pth")
    assert not (tmp_path / "w.pth").exists()
    assert server["storage"].objects == {}


def _refused() -> httpx.Response:
    raise httpx.ConnectError("10.0.0.7 refused")


@pytest.mark.parametrize("reply", [lambda: httpx.Response(503), _refused])
def test_a_failed_download_says_what_to_do(
    server: dict[str, Any], tmp_path: Path, reply: Callable[[], httpx.Response]
) -> None:
    server["reply"] = reply
    with pytest.raises(PretrainedUnavailable, match="Check that the worker can reach") as caught:
        _fetch(tmp_path / "w.pth")
    assert "10.0.0.7" not in str(caught.value)


def test_only_what_the_code_asks_for_is_fetched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Context:
        async def run_in_thread(self, work: Callable[[threading.Event], None]) -> None:
            work(threading.Event())

    fetched: list[str] = []
    monkeypatch.setattr(pretrained, "_fetch", lambda name, target, stop: fetched.append(name))

    def fetch(files: dict[str, str]) -> list[str]:
        fetched.clear()
        asyncio.run(pretrained.fetch_pretrained(Context(), files, tmp_path))  # type: ignore[arg-type]
        return list(fetched)

    code = render_model_code(image_classification_pretrained("resnet50", SHAPE, 2))
    assert fetch({"model.py": code, "README.md": "PretrainedBackbone('resnet18', True)"}) == [
        "resnet50"
    ]
    assert fetch({"model.py": "import torch"}) == []


# --- a model with a backbone, through every script ------------------------------


def _images(root: Path, count: int = 12) -> None:
    rng = random.Random(0)
    for name, colour in (("blue", (40, 60, 200)), ("red", (200, 50, 40))):
        (root / name).mkdir(parents=True)
        for i in range(count):
            shade = tuple(min(255, c + rng.randrange(50)) for c in colour)
            Image.new("RGB", (70, 66), shade).save(root / name / f"{i}.png")


def _python(workspace: Path, script: str, source: str) -> subprocess.CompletedProcess[str]:
    (workspace / script).write_text(source, encoding="utf-8")
    return subprocess.run(
        [sys.executable, script, "."], cwd=workspace, capture_output=True, text=True, timeout=300
    )


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(7)
    path = tmp_path_factory.mktemp("weights") / "resnet18.pth"
    torch.save(models.resnet18(weights=None).state_dict(), path)
    return path


def _workspace(root: Path, stand_in: Path | None, trainable: bool = False) -> Path:
    ir = image_classification_pretrained("resnet18", SHAPE, 2)
    ir.nodes[0].params["trainable"] = trainable
    (root / "model.py").write_text(render_model_code(ir), encoding="utf-8")
    if stand_in is not None:
        (root / "pretrained_resnet18.pth").write_bytes(stand_in.read_bytes())
    _images(root / "images")
    return root


def _train(workspace: Path, **config: Any) -> subprocess.CompletedProcess[str]:
    (workspace / "config.json").write_text(json.dumps({
        "entrypoint": "model.py:PretrainedClassifier", "classes": ["blue", "red"],
        "input_shape": SHAPE, "epochs": 2, "batch_size": 8, "lr": 0.01, "seed": 1, **config,
    }))
    return _python(workspace, "train.py", TRAIN_IMAGE)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory, stand_in: Path) -> Path:
    workspace = _workspace(tmp_path_factory.mktemp("frozen"), stand_in)
    done = _train(workspace)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "starting from the ImageNet weights of resnet18" in done.stdout
    (workspace / "checkpoint.pt").write_bytes((workspace / "outputs/last.pt").read_bytes())
    (workspace / "pretrained_resnet18.pth").unlink()  # nothing after training has it
    return workspace


def _backbone(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k.removeprefix("backbone.net."): v for k, v in state.items()
        if k.startswith("backbone.net.")
    }


def test_a_frozen_backbone_does_not_change(trained: Path, stand_in: Path) -> None:
    start = torch.load(stand_in, weights_only=True)
    end = _backbone(torch.load(trained / "checkpoint.pt", weights_only=True))
    # BatchNorm statistics too, which training would move without any gradient.
    assert set(end) == {k for k in start if not k.startswith("fc.")}
    assert [k for k in end if not torch.equal(end[k], start[k])] == []


def test_a_trainable_backbone_learns(tmp_path: Path, stand_in: Path) -> None:
    done = _train(_workspace(tmp_path, stand_in, trainable=True), epochs=1, lr=0.0001)
    assert done.returncode == 0, done.stderr[-2000:]
    start = torch.load(stand_in, weights_only=True)
    end = _backbone(torch.load(tmp_path / "outputs/last.pt", weights_only=True))
    assert not torch.equal(end["conv1.weight"], start["conv1.weight"])
    assert not torch.equal(end["bn1.running_mean"], start["bn1.running_mean"])
    # Small steps from the given weights, not a fresh start.
    assert (end["conv1.weight"] - start["conv1.weight"]).abs().max() < 0.01


def test_missing_weights_stop_training(tmp_path: Path) -> None:
    done = _train(_workspace(tmp_path, None))
    assert done.returncode != 0
    assert "no pretrained weights for 'resnet18' (layer 'backbone')" in done.stderr
    assert not (tmp_path / "outputs/last.pt").exists()


def test_a_resumed_run_does_not_need_the_weights(tmp_path: Path, trained: Path) -> None:
    _workspace(tmp_path, None)
    (tmp_path / "resume.pt").write_bytes((trained / "outputs/last.pt").read_bytes())
    (tmp_path / "resume_optimizer.pt").write_bytes(
        (trained / "outputs/optimizer.pt").read_bytes()
    )
    done = _train(tmp_path, epochs=3, start_epoch=2)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "epoch 3/3" in done.stdout


@pytest.mark.parametrize("method", [
    "grad_cam", "grad_cam_pp", "saliency", "activation_maps", "embedding_projection",
])
def test_every_image_explanation_works(tmp_path: Path, trained: Path, method: str) -> None:
    for name in ("model.py", "checkpoint.pt"):
        (tmp_path / name).write_bytes((trained / name).read_bytes())
    _images(tmp_path / "images", 3)
    (tmp_path / "inputs.json").write_text(json.dumps({
        "method": method, "entrypoint": "model.py:PretrainedClassifier",
        "input_shape": SHAPE, "classes": ["blue", "red"], "modality": "image",
    }))
    done = _python(tmp_path, "explain_runner.py", EXPLAIN_SCRIPT)
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads((tmp_path / "result.json").read_text())
    assert "error" not in result, result


@pytest.mark.parametrize("method", ["grad_cam", "grad_cam_pp", "saliency"])
def test_the_inspector_works(tmp_path: Path, trained: Path, method: str) -> None:
    for name in ("model.py", "checkpoint.pt"):
        (tmp_path / name).write_bytes((trained / name).read_bytes())
    image = io.BytesIO()
    Image.new("RGB", (90, 70), (210, 60, 50)).save(image, "PNG")
    (tmp_path / "inputs.json").write_text(json.dumps({
        "mode": "image", "explain_method": method, "input_shape": SHAPE,
        "entrypoint": "model.py:PretrainedClassifier", "classes": ["blue", "red"],
        "image_base64": base64.b64encode(image.getvalue()).decode(),
    }))
    done = _python(tmp_path, "predict_runner.py", PREDICT_SCRIPT)
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads((tmp_path / "result.json").read_text())
    model = _module()
    model.load_state_dict(torch.load(trained / "checkpoint.pt", weights_only=True))
    colour = torch.tensor([210, 60, 50]).view(1, 3, 1, 1) / 255
    with torch.no_grad():
        expected = model.eval()(colour.expand(1, *SHAPE)).softmax(dim=1)[0].tolist()
    assert result["probabilities"] == pytest.approx(expected, abs=1e-3)
    assert any(key.endswith("png") for key in result), result


def test_the_export_agrees_with_the_model(tmp_path: Path, trained: Path) -> None:
    for name in ("model.py", "checkpoint.pt"):
        (tmp_path / name).write_bytes((trained / name).read_bytes())
    (tmp_path / "outputs").mkdir()
    (tmp_path / "export_config.json").write_text(json.dumps({
        "entrypoint": "model.py:PretrainedClassifier", "input_shape": SHAPE, "vocab_size": None,
    }))
    done = _python(tmp_path, "export.py", EXPORT_SCRIPT)
    assert done.returncode == 0, done.stderr[-2000:]
    line = next(x for x in done.stdout.splitlines() if x.startswith("STUDIO_EXPORT_REPORT "))
    report = json.loads(line.removeprefix("STUDIO_EXPORT_REPORT "))
    assert report["ok"] and report["onnx_included"], report


# --- through the API (these need the database) --------------------------------


async def _prepare(client: httpx.AsyncClient) -> tuple[dict[str, str], str, dict[str, str]]:
    user = await make_user(client, "pretrained")
    headers, pid = user["headers"], await make_project(client, user)
    entries: dict[str, bytes] = {}
    for name, colour in (("blue", (40, 60, 200)), ("red", (200, 50, 40))):
        for i in range(8):
            out = io.BytesIO()
            Image.new("RGB", (64, 64), (colour[0] + i, colour[1], colour[2])).save(out, "PNG")
            entries[f"{name}/{i}.png"] = out.getvalue()
    dataset = await create_dataset(client, headers, pid, "colours")
    r = await upload_and_complete(client, headers, dataset["id"], "c.zip", image_zip(entries))
    assert r.status_code == 200, r.text
    version = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={
            "name": "m", "task": "image_classification",
            "template": "image_classification_resnet18",
            "template_params": {"input_shape": SHAPE, "num_classes": 2},
        },
        headers=headers,
    )
    assert r.status_code == 201, r.text
    return headers, pid, {"model_version_id": r.json()["id"], "dataset_version_id": version}


async def test_a_run_and_a_sweep_start_from_the_weights(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, stand_in: Path
) -> None:
    fetched: list[str] = []

    def copy(name: str, target: Path, stop: threading.Event) -> None:
        fetched.append(name)
        target.write_bytes(stand_in.read_bytes())

    monkeypatch.setattr(pretrained, "_fetch", copy)
    async with client:
        headers, pid, ids = await _prepare(client)
        r = await client.post(
            f"/api/v1/projects/{pid}/runs", headers=headers,
            json={**ids, "config": {"epochs": 1, "batch_size": 8}},
        )
        assert r.status_code == 201, r.text
        run = (await client.get(f"/api/v1/runs/{r.json()['id']}", headers=headers)).json()
        assert run["status"] == "succeeded", run
        assert fetched == ["resnet18"]

        r = await client.post(
            f"/api/v1/projects/{pid}/hpo-studies", headers=headers,
            json={
                **ids, "name": "s", "algorithm": "grid", "max_trials": 2,
                "search_space": {
                    "lr": {"type": "categorical", "choices": [0.01, 0.001]},
                    "epochs": {"type": "categorical", "choices": [1]},
                },
            },
        )
        assert r.status_code == 201, r.text
        assert r.json()["status"] == "completed", r.json()
        assert fetched == ["resnet18"] * 2  # once for the run, once for both trials


async def test_a_run_without_its_weights_fails_with_the_reason(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(name: str, target: Path, stop: threading.Event) -> None:
        raise PretrainedUnavailable("no internet here")

    monkeypatch.setattr(pretrained, "_fetch", unavailable)
    async with client:
        headers, pid, ids = await _prepare(client)
        r = await client.post(
            f"/api/v1/projects/{pid}/runs", headers=headers, json={**ids, "config": {}}
        )
        assert r.status_code == 201, r.text
        run = (await client.get(f"/api/v1/runs/{r.json()['id']}", headers=headers)).json()
        assert run["status"] == "failed"
        assert run["failure"] == {
            "exit_code": "pretrained_unavailable", "tail": ["no internet here"]
        }
