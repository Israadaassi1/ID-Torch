"""Segmentation and detection (FR-5.6): the two dataset layouts, the trainers
that learn from them, and what refuses them.

The datasets are tiny and made here: bright squares on noise for segmentation,
red and green squares for detection. A trainer that pairs the wrong mask with
an image, or decodes a box wrongly, stays near zero on them.
"""

import base64
import io
import json
import random
import uuid
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from sqlalchemy import update

from helpers import make_project, make_user
from studio_api.agent.tools import create_training_run_tool
from studio_api.datasets import layouts
from studio_api.datasets.ingest import IngestError, analyze_file, profile_file
from studio_api.deploy.openapi_doc import build_endpoint_openapi
from studio_api.errors import ApiError
from studio_api.mlmodels.service import _default_template
from studio_api.models import Modality, ModelTask, Run
from studio_api.monitor.drift import flatten_argmax
from studio_api.monitor.service import _flatten_samples
from studio_api.training.executor import _known_best, _sessions
from studio_api.training.trainers import check_fit
from test_datasets import create_dataset, image_zip, upload_and_complete

SIZE = 32


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def scene(rng: random.Random, colour: tuple[int, int, int]) -> tuple[Image.Image, list[int]]:
    """A square of `colour` on dim noise, and its [x, y, width, height]."""
    image = Image.new("RGB", (SIZE, SIZE))
    image.putdata([(rng.randrange(40),) * 3 for _ in range(SIZE * SIZE)])
    side = rng.randrange(10, 15)
    x, y = rng.randrange(SIZE - side), rng.randrange(SIZE - side)
    image.paste(colour, (x, y, x + side, y + side))
    return image, [x, y, side, side]


def segmentation_entries(count: int = 32, seed: int = 3) -> dict[str, bytes]:
    rng = random.Random(seed)
    entries: dict[str, bytes] = {}
    for i in range(count):
        image, (x, y, w, h) = scene(rng, (230, 230, 230))
        mask = Image.new("L", (SIZE, SIZE), 0)
        mask.paste(1, (x, y, x + w, y + h))
        entries[f"images/{i:02}.png"] = png(image)
        entries[f"masks/{i:02}.png"] = png(mask)
    return entries


def detection_entries(count: int = 40, seed: int = 5) -> dict[str, bytes]:
    rng = random.Random(seed)
    entries: dict[str, bytes] = {}
    images, annotations = [], []
    for i in range(count):
        label = i % 2
        image, box = scene(rng, ((230, 30, 30), (30, 230, 30))[label])
        entries[f"images/{i:02}.png"] = png(image)
        images.append({"id": i + 1, "file_name": f"{i:02}.png", "width": SIZE, "height": SIZE})
        # Category ids as COCO has them: not from zero, not contiguous.
        annotations.append(
            {"id": i + 1, "image_id": i + 1, "category_id": (3, 9)[label], "bbox": box}
        )
    entries["annotations.json"] = json.dumps(
        {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": 9, "name": "green"}, {"id": 3, "name": "red"}],
        }
    ).encode()
    return entries


def analyze(tmp_path: Path, entries: dict[str, bytes]) -> tuple[Any, int, dict[str, Any]]:
    path = tmp_path / "data.zip"
    path.write_bytes(image_zip(entries))
    return analyze_file(path)


# --- Ingest ------------------------------------------------------------------


@pytest.mark.parametrize("folder", ["", "my_dataset/"])
def test_images_and_masks_are_recognised_as_segmentation(tmp_path: Path, folder: str) -> None:
    entries = {folder + name: data for name, data in segmentation_entries(4).items()}
    _modality, samples, info = analyze(tmp_path, entries)
    assert samples == 4  # pairs, not files
    assert info["kind"] == layouts.SEGMENTATION
    assert info["classes"] == ["0", "1"] and info["num_classes"] == 2
    assert "class_counts" not in info


def test_a_coco_file_is_recognised_as_detection(tmp_path: Path) -> None:
    _modality, samples, info = analyze(tmp_path, detection_entries(4))
    assert samples == 4
    assert info["kind"] == layouts.DETECTION
    assert info["classes"] == ["red", "green"]  # in category id order
    assert info["num_boxes"] == 4


def test_image_folders_are_still_image_folders(tmp_path: Path) -> None:
    picture = png(Image.new("RGB", (4, 4)))
    for entries in (
        {"cats/a.png": picture, "dogs/b.png": picture},
        # Class folders that merely have these names: no file pairs up.
        {"images/a.png": picture, "masks/b.png": picture},
        # A stray file of that name which is not COCO.
        {"cats/a.png": picture, "annotations.json": b'{"note": "mine"}'},
    ):
        _modality, _samples, info = analyze(tmp_path, entries)
        assert info["kind"] == "image_folder", entries.keys()


def _coco(**changes: Any) -> bytes:
    document: dict[str, Any] = {
        "images": [{"id": 1, "file_name": "a.png"}],
        "categories": [{"id": 1, "name": "thing"}],
        "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 2, 2]}],
    }
    return json.dumps(document | changes).encode()


@pytest.mark.parametrize(
    ("annotations", "message"),
    [
        (b"{not json", "not valid JSON"),
        (b"[" * 100_000, "not valid JSON"),
        (_coco(categories=[]), "no categories"),
        (_coco(images=[{"id": 1, "file_name": "../../etc/passwd"}]), "not an image"),
        (_coco(images=[{"id": True, "file_name": "a.png"}]), "whole-number"),
        (_coco(images=[3]), "must be an object"),
        (_coco(annotations=[{"image_id": 2, "category_id": 1, "bbox": [0, 0, 1, 1]}]),
         "not listed"),
        (_coco(annotations=[{"image_id": 1, "category_id": 1, "bbox": [0, 0, -1, 1]}]),
         "no negative size"),
        (_coco(annotations=[{"image_id": 1, "category_id": 1, "bbox": [0, 0, 0, 1]}]),
         "no usable bounding boxes"),
        (_coco(annotations=[{"image_id": 1, "category_id": 1, "bbox": [0, 0, float("nan"), 1]}]),
         "no negative size"),
        (_coco(annotations=[{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10**400, 1]}]),
         "no negative size"),
        (_coco(annotations=[{"image_id": 1, "category_id": 1, "bbox": [50, 50, 1, 1]}]),
         "no usable bounding boxes"),
    ],
    ids=lambda value: value if isinstance(value, str) else "annotations",
)
def test_bad_annotations_fail_ingest_in_words(
    tmp_path: Path, annotations: bytes, message: str
) -> None:
    picture = png(Image.new("RGB", (4, 4)))
    with pytest.raises(IngestError, match=message):
        analyze(tmp_path, {"a.png": picture, "annotations.json": annotations})


def test_a_box_without_width_or_height_is_skipped(tmp_path: Path) -> None:
    boxes = [[0, 0, 2, 2], [1, 1, 0, 2], [1, 1, 2, 0]]
    annotations = _coco(
        annotations=[{"image_id": 1, "category_id": 1, "bbox": box} for box in boxes]
    )
    picture = png(Image.new("RGB", (4, 4)))
    info = analyze(tmp_path, {"a.png": picture, "annotations.json": annotations})[2]
    assert info["kind"] == layouts.DETECTION and info["num_boxes"] == 1


def test_bad_masks_fail_ingest_in_words(tmp_path: Path) -> None:
    picture = png(Image.new("RGB", (4, 4)))
    black_and_white = Image.new("L", (4, 4), 0)
    black_and_white.putpixel((0, 0), 255)
    for mask, message in (
        (png(black_and_white), "not 0 and 255"),
        (png(Image.new("RGB", (4, 4))), "one channel"),
        (png(Image.new("L", (5, 4))), "its image is"),
        (b"not a picture", "not an image"),
    ):
        with pytest.raises(IngestError, match=message):
            analyze(tmp_path, {"images/a.png": picture, "masks/a.png": mask})
    with pytest.raises(IngestError, match="no partner"):
        analyze(tmp_path, {
            "images/a.png": picture, "images/b.png": picture,
            "masks/a.png": png(Image.new("L", (4, 4))),
        })


def test_a_palette_mask_keeps_its_indexes(tmp_path: Path) -> None:
    mask = Image.new("P", (4, 4), 2)
    mask.putpalette([255, 255, 255] * 3)  # greyscale conversion would give 255
    entries = {"images/a.png": png(Image.new("RGB", (4, 4))), "masks/a.png": png(mask)}
    assert analyze(tmp_path, entries)[2]["num_classes"] == 3


def test_extracted_files_use_our_names_only(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in detection_entries(2).items():
            zf.writestr(name, data)
    layouts.extract_layout(archive, tmp_path / "vision")
    items = json.loads((tmp_path / "vision" / "items.json").read_text())
    assert [item["image"] for item in items] == ["image_0.png", "image_1.png"]
    assert items[0]["boxes"][0][0] == 0 and items[1]["boxes"][0][0] == 1


def test_masks_are_not_profiled_as_pictures(tmp_path: Path) -> None:
    path = tmp_path / "data.zip"
    path.write_bytes(image_zip(segmentation_entries(4)))
    _modality, _samples, info = analyze_file(path)
    summary, _findings, _charts = profile_file(Modality.image, path, info)
    assert summary["profiled_images"] == 4


def test_a_dense_task_gets_its_own_default_template() -> None:
    assert _default_template(ModelTask.segmentation) == "segmentation_fcn"
    assert _default_template(ModelTask.object_detection) == "object_detection_grid"


# --- Which model trains on what ----------------------------------------------


def test_a_model_and_dataset_that_do_not_fit_are_refused_in_words() -> None:
    seg = {"kind": layouts.SEGMENTATION, "num_classes": 3}
    det = {"kind": layouts.DETECTION, "num_classes": 2}
    folder = {"kind": "image_folder"}
    mask_model = {"input_shape": [3, 32, 32], "output_shape": [3, 32, 32]}
    grid_model = {"input_shape": [3, 32, 32], "output_shape": [7, 4, 4]}
    scores = {"input_shape": [3, 32, 32], "output_shape": [3]}

    check_fit(ModelTask.segmentation, mask_model, seg)
    check_fit(ModelTask.custom, mask_model, seg)
    check_fit(ModelTask.object_detection, grid_model, det)
    check_fit(ModelTask.image_classification, scores, folder)
    check_fit(ModelTask.tabular_classification, None, {"kind": "tabular"})

    for task, shapes, info, message in (
        (ModelTask.segmentation, mask_model, folder, "images/ and masks/"),
        (ModelTask.object_detection, grid_model, seg, "COCO annotations.json"),
        (ModelTask.image_classification, scores, det, "can't train"),
        (ModelTask.segmentation, scores, seg, "per class per pixel"),
        (ModelTask.segmentation, {**mask_model, "output_shape": [2, 32, 32]}, seg, "3 classes"),
        (ModelTask.object_detection, {**grid_model, "output_shape": [6, 4, 4]}, det, "7"),
    ):
        with pytest.raises(ApiError, match=message):
            check_fit(task, shapes, info)


def test_monitoring_skips_what_it_cannot_read() -> None:
    logged = [{"argmax": None}, {"argmax": [[1, 2], [0, 1]]}, {"argmax": [3]}]
    assert flatten_argmax(logged) == [1, 2, 0, 1, 3]
    assert _flatten_samples([[[0.1]]]) == []
    assert _flatten_samples([[1, 2]]) == [[1.0, 2.0]]


def test_an_image_endpoint_documents_nested_inputs() -> None:
    document = build_endpoint_openapi("s", {"input_shape": [3, 8, 8]}, "http://x")
    body = document["paths"]["/api/v1/endpoints/s/predict"]["post"]["requestBody"]
    one = body["content"]["application/json"]["schema"]["properties"]["inputs"]["oneOf"][0]
    assert one["items"]["items"]["items"] == {"type": "number"}


# --- End to end ---------------------------------------------------------------


async def prepare(
    client: httpx.AsyncClient, entries: dict[str, bytes], task: str, classes: int
) -> dict[str, Any]:
    user = await make_user(client, "dense")
    headers = user["headers"]
    pid = await make_project(client, user)
    dataset = await create_dataset(client, headers, pid, "squares")
    r = await upload_and_complete(
        client, headers, dataset["id"], "squares.zip", image_zip(entries)
    )
    assert r.status_code == 200, r.text
    dataset_version_id = r.json()["id"]
    template = "segmentation_fcn" if task == "segmentation" else "object_detection_grid"
    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={
            "name": "dense", "task": task, "template": template,
            "template_params": {"input_shape": [3, SIZE, SIZE], "num_classes": classes},
        },
        headers=headers,
    )
    assert r.status_code == 201, r.text
    return {
        "headers": headers, "pid": pid, "dataset_id": dataset["id"],
        "dataset_version_id": dataset_version_id, "model_version_id": r.json()["id"],
    }


async def train(
    client: httpx.AsyncClient, setup: dict[str, Any], config: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    r = await client.post(
        f"/api/v1/projects/{setup['pid']}/runs",
        json={
            "model_version_id": setup["model_version_id"],
            "dataset_version_id": setup["dataset_version_id"],
            "seed": 1, "config": config,
        },
        headers=setup["headers"],
    )
    assert r.status_code == 201, r.text
    run_id = r.json()["id"]
    run = (await client.get(f"/api/v1/runs/{run_id}", headers=setup["headers"])).json()
    assert run["status"] == "succeeded", run
    rows = (await client.get(f"/api/v1/runs/{run_id}/metrics", headers=setup["headers"])).json()
    series = {
        f"{s['split']}/{s['name']}": [value for _step, value in s["points"]] for s in rows
    }
    return run, series


async def deploy(client: httpx.AsyncClient, setup: dict[str, Any], run_id: str) -> dict[str, Any]:
    headers = setup["headers"]
    r = await client.post(
        f"/api/v1/projects/{setup['pid']}/registry", json={"name": "squares"}, headers=headers
    )
    assert r.status_code == 201, r.text
    r = await client.post(
        f"/api/v1/registry/{r.json()['id']}/versions", json={"run_id": run_id}, headers=headers
    )
    assert r.status_code == 201, r.text
    version_id = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{setup['pid']}/deployments",
        json={"registry_version_id": version_id, "name": "squares"},
        headers=headers,
    )
    assert r.status_code == 201, r.text
    deployment = r.json()
    assert deployment["status"] == "healthy", deployment
    key = (
        await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys", json={"name": "k"}, headers=headers
        )
    ).json()["key"]
    return {**deployment, "key": key, "version_id": version_id}


def sample(data: bytes) -> list[list[list[float]]]:
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return [
        [[image.getpixel((x, y))[c] / 255 for x in range(SIZE)] for y in range(SIZE)]
        for c in range(3)
    ]


async def predict(
    client: httpx.AsyncClient, deployment: dict[str, Any], inputs: Any
) -> httpx.Response:
    return await client.post(
        f"/api/v1/endpoints/{deployment['slug']}/predict",
        json={"inputs": inputs},
        headers={"x-endpoint-key": deployment["key"]},
    )


async def assert_other_routes_refuse(
    client: httpx.AsyncClient, setup: dict[str, Any], run_id: str, classifier: str
) -> None:
    """The agent's launch tool, and a relaunch of a run whose pair never fitted."""
    engine, sessions = _sessions()
    async with sessions() as session:
        run = await session.get(Run, uuid.UUID(run_id))
        assert run is not None
        answer = await create_training_run_tool(
            session, uuid.UUID(setup["pid"]), run.created_by,
            {"model_version_id": classifier,
             "dataset_version_id": setup["dataset_version_id"]},
        )
        assert answer["error"] and "can't train" in answer["summary"], answer
        right = run.model_version_id
        run.model_version_id = uuid.UUID(classifier)
        await session.commit()
        r = await client.post(f"/api/v1/runs/{run_id}/reproduce", headers=setup["headers"])
        assert r.status_code == 422, r.text
        run.model_version_id = right
        await session.commit()
    await engine.dispose()


async def test_segmentation_trains_deploys_and_is_refused_where_it_must_be(
    client: httpx.AsyncClient,
) -> None:
    entries = segmentation_entries()
    async with client:
        setup = await prepare(client, entries, "segmentation", 2)
        headers = setup["headers"]
        run, series = await train(client, setup, {"epochs": 8, "lr": 0.01, "batch_size": 8})

        assert run["best_metric"]["name"] == "val_miou"
        assert run["best_metric"]["score"] == run["best_metric"]["value"]
        assert run["best_metric"]["value"] > 0.85, series["val/miou"]
        assert series["val/miou"][-1] > series["val/miou"][0] + 0.2
        assert series["val/pixel_accuracy"][-1] > 0.9
        assert len(series["val/loss"]) == 8
        assert "val/accuracy" not in series
        assert run["environment"]["packages"]

        deployment = await deploy(client, setup, run["id"])
        one = sample(entries["images/00.png"])
        r = await predict(client, deployment, one)
        assert r.status_code == 200, r.text
        out = r.json()["output"]
        assert (len(out), len(out[0]), len(out[0][0]), len(out[0][0][0])) == (1, 2, SIZE, SIZE)
        assert r.json()["argmax"] is None
        r = await predict(client, deployment, [one, one])
        assert r.status_code == 200 and len(r.json()["output"]) == 2, r.text
        for bad in ([[[0.0, 1.0]]], [[["a"]]], [[[{}]]]):
            r = await predict(client, deployment, bad)
            assert r.status_code == 422, r.text

        # Monitoring reads the logged masks without falling over.
        base = f"/api/v1/deployments/{deployment['id']}"
        r = await client.get(f"{base}/feature-statistics", headers=headers)
        assert r.status_code == 200 and r.json() == [], r.text
        r = await client.post(f"{base}/drift-check", headers=headers)
        assert r.status_code == 202, r.text
        job = await client.get(f"/api/v1/jobs/{r.json()['job_id']}", headers=headers)
        assert job.json()["status"] == "succeeded", job.text

        # The inspector shows the mask; explanations stay refused.
        encoded = base64.b64encode(entries["images/00.png"]).decode()
        inspect = f"/api/v1/registry-versions/{deployment['version_id']}/predict-sample"
        r = await client.post(inspect, json={"image_base64": encoded}, headers=headers)
        assert r.status_code == 200, r.text
        shares = {region["label"]: region["share"] for region in r.json()["regions"]}
        mask = Image.open(io.BytesIO(entries["masks/00.png"]))
        assert shares["1"] == pytest.approx(mask.histogram()[1] / SIZE**2, abs=0.05)
        assert r.json()["overlay_png"].startswith("data:image/png;base64,")
        assert r.json()["boxes"] is None
        for url, body in (
            (inspect, {"image_base64": encoded, "explain_method": "grad_cam"}),
            (f"/api/v1/registry-versions/{deployment['version_id']}/explain",
             {"method": "grad_cam"}),
        ):
            r = await client.post(url, json=body, headers=headers)
            assert r.status_code == 422, r.text
            assert "segmentation" in r.json()["error"]["message"]

        # A classifier can't be trained on this data, by either route.
        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/models",
            json={"name": "clf", "task": "image_classification",
                  "template": "image_classification_cnn"},
            headers=headers,
        )
        classifier = r.json()["id"]
        for url, body in (
            ("runs", {}),
            ("hpo-studies", {"name": "s"}),
        ):
            r = await client.post(
                f"/api/v1/projects/{setup['pid']}/{url}",
                json={"model_version_id": classifier,
                      "dataset_version_id": setup["dataset_version_id"], **body},
                headers=headers,
            )
            assert r.status_code == 422, r.text
            assert "can't train" in r.json()["error"]["message"]
        await assert_other_routes_refuse(client, setup, run["id"], classifier)

        # A sweep on the segmentation model tunes mIoU, not accuracy.
        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/hpo-studies",
            json={
                "name": "sweep", "model_version_id": setup["model_version_id"],
                "dataset_version_id": setup["dataset_version_id"], "max_trials": 1,
                "search_space": {"epochs": {"type": "categorical", "choices": [2]}},
            },
            headers=headers,
        )
        assert r.status_code == 201, r.text
        study = (await client.get(f"/api/v1/hpo-studies/{r.json()['id']}", headers=headers)).json()
        assert study["status"] == "completed", study
        assert study["objective"]["metric"] == "val_miou"
        assert study["best_value"] > 0

        # The score a pause or a time limit would fall back on.
        engine, sessions = _sessions()
        async with sessions() as session:
            await session.execute(
                update(Run).where(Run.id == uuid.UUID(run["id"])).values(best_metric=None)
            )
            await session.commit()
        best = await _known_best(sessions, uuid.UUID(run["id"]))
        await engine.dispose()
        assert best is not None and best["name"] == "val_miou"
        assert best["value"] == pytest.approx(run["best_metric"]["value"])


async def test_detection_trains_resumes_and_deploys(
    client: httpx.AsyncClient, tmp_path: Path
) -> None:
    entries = detection_entries()
    async with client:
        setup = await prepare(client, entries, "object_detection", 2)
        run, series = await train(client, setup, {"epochs": 14, "lr": 0.01, "batch_size": 8})

        assert run["best_metric"]["name"] == "val_map50"
        assert run["best_metric"]["value"] > 0.5, series["val/map50"]
        assert series["val/map50"][-1] > series["val/map50"][0] + 0.3
        assert series["val/loss"][-1] < series["val/loss"][0]

        deployment = await deploy(client, setup, run["id"])
        r = await predict(client, deployment, sample(entries["images/00.png"]))
        assert r.status_code == 200, r.text
        out = r.json()["output"]
        assert (len(out), len(out[0]), len(out[0][0]), len(out[0][0][0])) == (1, 7, 4, 4)

        # The inspector's surest box is the square, by name.
        encoded = base64.b64encode(entries["images/00.png"]).decode()
        r = await client.post(
            f"/api/v1/registry-versions/{deployment['version_id']}/predict-sample",
            json={"image_base64": encoded}, headers=setup["headers"],
        )
        assert r.status_code == 200, r.text
        best = r.json()["boxes"][0]
        x, y, w, h = json.loads(entries["annotations.json"])["annotations"][0]["bbox"]
        assert best["label"] == r.json()["predicted_class"] == "red"
        assert best["box"] == pytest.approx(
            [x / SIZE, y / SIZE, (x + w) / SIZE, (y + h) / SIZE], abs=0.12
        )


@pytest.mark.parametrize("kind", ["segmentation", "detection"])
def test_a_paused_trainer_carries_on_from_its_checkpoint(tmp_path: Path, kind: str) -> None:
    import subprocess
    import sys

    import torch
    from studio_ir import render_model_code

    from studio_api.mlmodels.templates import object_detection_grid, segmentation_fcn
    from studio_api.training.trainers import LAYOUT_TRAINERS

    seg = kind == "segmentation"
    ir = (segmentation_fcn if seg else object_detection_grid)([3, SIZE, SIZE], 2)
    layout = layouts.SEGMENTATION if seg else layouts.DETECTION
    archive = tmp_path / "data.zip"
    archive.write_bytes(image_zip((segmentation_entries if seg else detection_entries)(8)))
    layouts.extract_layout(archive, tmp_path / "vision")
    (tmp_path / "train.py").write_text(LAYOUT_TRAINERS[layout].script, encoding="utf-8")
    (tmp_path / "model.py").write_text(render_model_code(ir), encoding="utf-8")
    config = {
        "entrypoint": f"model.py:{ir.name}", "classes": ["a", "b"],
        "input_shape": [3, SIZE, SIZE], "output_shape": [2, SIZE, SIZE] if seg else [7, 4, 4],
        "epochs": 1, "batch_size": 8, "val_fraction": 0.25, "seed": 1,
    }

    def run(**changes: Any) -> str:
        (tmp_path / "config.json").write_text(json.dumps({**config, **changes}))
        done = subprocess.run(
            [sys.executable, "train.py"], cwd=tmp_path, capture_output=True, text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stdout

    run()
    (tmp_path / "outputs" / "last.pt").rename(tmp_path / "resume.pt")
    (tmp_path / "outputs" / "optimizer.pt").rename(tmp_path / "resume_optimizer.pt")
    assert "epoch 2/2" in run(epochs=2, start_epoch=1)
    state = torch.load(tmp_path / "outputs" / "optimizer.pt", weights_only=True)
    # One batch an epoch: a cold restart would count 1.
    assert {float(s["step"]) for s in state["optimizer"]["state"].values()} == {2.0}
    assert state["epoch"] == 2
