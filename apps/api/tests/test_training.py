"""Training pipeline E2E (FR-7.1, 7.2, 7.5; P4 exit-criteria subset).

Real PyTorch (CPU) trains a template MLP on an uploaded CSV through the
full stack: upload → ingest → model from template → run → subprocess
trainer → metrics/logs/artifacts. Small on purpose (~seconds).
"""

import io
import random
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from sqlalchemy import select

from helpers import make_project, make_user
from studio_api import sandbox_runner
from studio_api.models import Job
from studio_api.settings import get_settings
from test_datasets import create_dataset, image_zip, upload_and_complete


def separable_csv(rows: int = 80, seed: int = 7) -> bytes:
    """Two linearly separable blobs → the MLP must learn it fast."""
    rng = random.Random(seed)
    lines = ["f1,f2,label"]
    for _ in range(rows // 2):
        lines.append(f"{rng.uniform(0, 1):.4f},{rng.uniform(0, 1):.4f},a")
        lines.append(f"{rng.uniform(3, 4):.4f},{rng.uniform(3, 4):.4f},b")
    return ("\n".join(lines) + "\n").encode()


async def prepare(client: httpx.AsyncClient) -> dict[str, Any]:
    user = await make_user(client, "trainer")
    pid = await make_project(client, user)
    dataset = await create_dataset(client, user["headers"], pid, "blobs")
    r = await upload_and_complete(
        client, user["headers"], dataset["id"], "blobs.csv", separable_csv()
    )
    assert r.status_code == 200, r.text
    dataset_version_id = r.json()["id"]

    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={
            "name": "mlp",
            "task": "tabular_classification",
            "template": "tabular_mlp",
            "template_params": {"num_features": 2, "num_outputs": 2},
        },
        headers=user["headers"],
    )
    assert r.status_code == 201, r.text
    return {
        "user": user,
        "pid": pid,
        "dataset_version_id": dataset_version_id,
        "model_version_id": r.json()["id"],
    }


async def test_training_run_end_to_end(client: httpx.AsyncClient) -> None:
    async with client:
        setup = await prepare(client)
        user = setup["user"]

        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": setup["dataset_version_id"],
                "seed": 1,
                "config": {"epochs": 4, "lr": 0.05, "batch_size": 16},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        run_id = r.json()["id"]

        # Eager mode: the trainer already ran during the POST.
        r = await client.get(f"/api/v1/runs/{run_id}", headers=user["headers"])
        run = r.json()
        assert run["status"] == "succeeded", run
        assert run["best_metric"] is not None
        assert run["best_metric"]["name"] == "val_accuracy"
        assert run["best_metric"]["value"] > 0.8  # separable data
        assert run["started_at"] is not None and run["finished_at"] is not None

        # Metrics: train loss decreases across epochs (FR behavioral check).
        r = await client.get(f"/api/v1/runs/{run_id}/metrics", headers=user["headers"])
        series = {(s["split"], s["name"]): s["points"] for s in r.json()}
        train_loss = series[("train", "loss")]
        assert len(train_loss) == 4
        assert train_loss[-1][1] < train_loss[0][1]
        assert ("val", "accuracy") in series
        assert ("sys", "epoch_seconds") in series

        # Logs captured with the progress lines.
        r = await client.get(f"/api/v1/runs/{run_id}/logs", headers=user["headers"])
        logs = r.json()
        assert any("epoch 1/4" in item["line"] for item in logs["lines"])
        assert any("training complete" in item["line"] for item in logs["lines"])

        # Incremental fetch contract (reconnect backfill).
        r = await client.get(
            f"/api/v1/runs/{run_id}/metrics?after_step=3", headers=user["headers"]
        )
        partial = {(s["split"], s["name"]): s["points"] for s in r.json()}
        assert all(p[0] > 3 for pts in partial.values() for p in pts)


async def test_failed_training_captures_detail(client: httpx.AsyncClient) -> None:
    async with client:
        setup = await prepare(client)
        user = setup["user"]

        # Wrong label column → trainer exits with an error.
        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": setup["dataset_version_id"],
                "config": {"epochs": 1, "label_column": "nope"},
            },
            headers=user["headers"],
        )
        run_id = r.json()["id"]

        r = await client.get(f"/api/v1/runs/{run_id}", headers=user["headers"])
        run = r.json()
        assert run["status"] == "failed"
        assert run["failure"] is not None
        tail = " ".join(run["failure"].get("tail", []))
        assert "nope" in tail  # the user-facing reason survives


def _png(color: tuple[int, int, int], size: int = 32) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buffer, format="PNG")
    return buffer.getvalue()


async def test_image_classification_training_end_to_end(client: httpx.AsyncClient) -> None:
    """The vision counterpart to test_training_run_end_to_end: a real CNN
    trains on a real (tiny) image-folder zip through the same subprocess
    pipeline, previously wired for tabular CSV only."""
    async with client:
        user = await make_user(client, "vision")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "colors")

        entries = {f"red/r{i}.png": _png((220, 20, 20)) for i in range(8)}
        entries |= {f"blue/b{i}.png": _png((20, 20, 220)) for i in range(8)}
        archive = image_zip(entries)
        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "colors.zip", archive
        )
        assert r.status_code == 200, r.text
        dsv = r.json()["id"]
        assert r.json()["schema_info"]["classes"] == ["blue", "red"]

        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "cnn",
                "task": "image_classification",
                "template": "image_classification_cnn",
                "template_params": {"input_shape": [3, 32, 32], "num_classes": 2},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        mv = r.json()["id"]

        r = await client.post(
            f"/api/v1/projects/{pid}/runs",
            json={
                "model_version_id": mv,
                "dataset_version_id": dsv,
                "config": {"epochs": 2, "batch_size": 4, "lr": 0.01, "val_fraction": 0.25},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        run = r.json()
        assert run["status"] == "succeeded", run
        assert run["best_metric"] is not None
        assert run["best_metric"]["name"] == "val_accuracy"

        r = await client.get(f"/api/v1/runs/{run['id']}/metrics", headers=user["headers"])
        series = {(s["split"], s["name"]): s["points"] for s in r.json()}
        assert len(series[("train", "loss")]) == 2
        assert ("val", "accuracy") in series


async def test_fetch_dataset_images_rejects_path_traversal_entries() -> None:
    """Defense in depth: _fetch_dataset_images must not trust zip entry
    paths even if a version somehow reached storage without going through
    datasets/ingest.py's validate_zip_safety (the normal gate) — a crafted
    entry like 'cats/../evil.png' must not land outside dest/<class>/,
    e.g. in the workspace root next to train.py/config.json."""
    import tempfile
    import uuid as uuid_mod
    import zipfile
    from pathlib import Path
    from types import SimpleNamespace

    from studio_api.storage import service as storage
    from studio_api.training.executor import _fetch_dataset_images

    prefix = f"security-test/{uuid_mod.uuid4().hex}"
    version = SimpleNamespace(storage_prefix=prefix)

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "evil.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("cats/ok.png", b"fake-png-bytes")
            zf.writestr("cats/../evil.png", b"evil-bytes")  # parts[-2] == ".."
        await storage.upload_file("datasets", f"{prefix}/data.zip", str(zip_path))

        dest = Path(tmp) / "images"
        await _fetch_dataset_images(version, dest)  # type: ignore[arg-type]

        assert not (Path(tmp) / "evil.png").exists()
        assert (dest / "cats" / "ok.png").exists()


def _sentiment_jsonl(n_per_class: int = 20) -> bytes:
    import json
    import random as _random

    rng = _random.Random(11)
    positive_words = ["great", "wonderful", "excellent", "amazing", "delightful", "fantastic"]
    negative_words = ["terrible", "awful", "horrible", "dreadful", "poor", "disappointing"]
    lines = []
    for _ in range(n_per_class):
        words = rng.sample(positive_words, 3)
        lines.append(json.dumps({"text": f"this was a {' '.join(words)} experience",
                                  "label": "positive"}))
        words = rng.sample(negative_words, 3)
        lines.append(json.dumps({"text": f"this was a {' '.join(words)} experience",
                                  "label": "negative"}))
    return ("\n".join(lines) + "\n").encode()


async def test_text_classification_training_end_to_end(client: httpx.AsyncClient) -> None:
    """The text counterpart to the tabular/image E2E tests: a real
    self-attention transformer trains on a real JSONL sentiment dataset
    through the same subprocess pipeline."""
    async with client:
        user = await make_user(client, "nlp")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "reviews")

        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "reviews.jsonl", _sentiment_jsonl()
        )
        assert r.status_code == 200, r.text
        dsv = r.json()["id"]

        r = await client.get(f"/api/v1/datasets/{dataset['id']}", headers=user["headers"])
        assert r.json()["modality"] == "text"

        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "sentiment-transformer",
                "task": "text_classification",
                "template": "text_classification_transformer",
                "template_params": {
                    "vocab_size": 200, "seq_len": 16, "num_classes": 2,
                    "embed_dim": 16, "nhead": 2, "num_encoder_layers": 1,
                },
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        mv = r.json()["id"]

        r = await client.post(
            f"/api/v1/projects/{pid}/runs",
            json={
                "model_version_id": mv,
                "dataset_version_id": dsv,
                "config": {"epochs": 3, "batch_size": 8, "lr": 0.01, "val_fraction": 0.25},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        run = r.json()
        assert run["status"] == "succeeded", run
        assert run["best_metric"] is not None
        assert run["best_metric"]["name"] == "val_accuracy"

        r = await client.get(f"/api/v1/runs/{run['id']}/metrics", headers=user["headers"])
        series = {(s["split"], s["name"]): s["points"] for s in r.json()}
        assert len(series[("train", "loss")]) == 3
        assert ("val", "accuracy") in series


async def test_text_pause_then_resume_reuses_persisted_vocab(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    """Text is the one modality where resume needs more than the checkpoint
    — without the exact training-time vocab, re-tokenizing would silently
    scramble token ids. This proves outputs/vocab.json really round-trips
    through the same {run_id}/checkpoints/vocab.json artifact path as the
    checkpoint itself."""
    import uuid as uuid_mod

    from studio_api.models import Artifact, Run, RunMetric, RunStatus

    async with client:
        user = await make_user(client, "nlp-resume")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "reviews")
        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "reviews.jsonl", _sentiment_jsonl()
        )
        dsv = r.json()["id"]

        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "sentiment-transformer",
                "task": "text_classification",
                "template": "text_classification_transformer",
                "template_params": {
                    "vocab_size": 200, "seq_len": 16, "num_classes": 2,
                    "embed_dim": 16, "nhead": 2,
                },
            },
            headers=user["headers"],
        )
        mv = r.json()["id"]

        r = await client.post(
            f"/api/v1/projects/{pid}/runs",
            json={
                "model_version_id": mv,
                "dataset_version_id": dsv,
                "config": {"epochs": 2, "batch_size": 8, "val_fraction": 0.25},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        run_id = r.json()["id"]
        assert r.json()["status"] == "succeeded"

        vocab_artifacts = list(
            (
                await db_session.scalars(
                    select(Artifact).where(
                        Artifact.run_id == uuid_mod.UUID(run_id), Artifact.kind == "vocab"
                    )
                )
            ).all()
        )
        assert len(vocab_artifacts) == 1
        assert vocab_artifacts[0].storage_key == f"{run_id}/checkpoints/vocab.json"

        run = await db_session.get(Run, uuid_mod.UUID(run_id))
        assert run is not None
        run.config = {**run.config, "epochs": 4}
        run.status = RunStatus.paused
        db_session.add(run)
        await db_session.commit()

        r = await client.post(f"/api/v1/runs/{run_id}/resume", headers=user["headers"])
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "succeeded"

        r = await client.get(f"/api/v1/runs/{run_id}/metrics", headers=user["headers"])
        series = {(s["split"], s["name"]): s["points"] for s in r.json()}
        assert [p[0] for p in series[("train", "loss")]] == [1, 2, 3, 4]

        rows = list(
            (
                await db_session.scalars(
                    select(RunMetric).where(RunMetric.run_id == uuid_mod.UUID(run_id))
                )
            ).all()
        )
        assert any(row.step == 4 for row in rows)


async def test_pause_then_resume_continues_from_checkpoint(
    client: httpx.AsyncClient, db_session: Any, tmp_path: Path
) -> None:
    """No live subprocess interruption in eager-mode tests (the whole run
    completes synchronously inside the POST) — so this drives the real
    resume path (checkpoint reuse + start_epoch continuation) by taking a
    genuinely-completed 3-epoch run and reopening it as if paused after
    epoch 3, then asking for 3 more. Everything downstream (checkpoint
    download, resume.pt load, epoch numbering, metric continuation) is real.
    """
    import uuid as uuid_mod

    import torch

    from studio_api.models import MetricSplit, Run, RunMetric, RunStatus
    from studio_api.storage import service as storage

    async with client:
        setup = await prepare(client)
        user = setup["user"]

        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": setup["dataset_version_id"],
                "config": {"epochs": 3, "lr": 0.05, "batch_size": 16},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        run_id = r.json()["id"]
        assert r.json()["status"] == "succeeded"
        first_best = r.json()["best_metric"]

        # Reopen it as "paused after epoch 3, originally wanted 6".
        run = await db_session.get(Run, uuid_mod.UUID(run_id))
        assert run is not None
        # The paused segment's optimizer state is in storage.
        optimizer_key = f"{run_id}/checkpoints/optimizer.pt"
        assert await storage.stat_object("runs", optimizer_key) is not None

        run.config = {**run.config, "epochs": 6}
        run.status = RunStatus.paused
        db_session.add(run)
        await db_session.commit()

        r = await client.post(f"/api/v1/runs/{run_id}/resume", headers=user["headers"])
        assert r.status_code == 200, r.text
        resumed = r.json()
        assert resumed["status"] == "succeeded"

        # ...and the resumed segment loaded it: Adam's step count carries on
        # over all 6 epochs, where a cold restart would only count the last 3.
        await storage.download_to("runs", optimizer_key, str(tmp_path / "optimizer.pt"))
        state = torch.load(tmp_path / "optimizer.pt", weights_only=True)
        steps = {float(s["step"]) for s in state["optimizer"]["state"].values()}
        assert steps == {24.0}  # 64 training rows / batch 16, x 6 epochs

        r = await client.get(f"/api/v1/runs/{run_id}/metrics", headers=user["headers"])
        series = {(s["split"], s["name"]): s["points"] for s in r.json()}
        train_loss = series[("train", "loss")]
        # Old steps 1-3 preserved, new steps 4-6 appended — not restarted.
        assert [p[0] for p in train_loss] == [1, 2, 3, 4, 5, 6]

        rows = list(
            (
                await db_session.scalars(
                    select(RunMetric)
                    .where(RunMetric.run_id == uuid_mod.UUID(run_id))
                    .where(RunMetric.split == MetricSplit.train)
                    .where(RunMetric.name == "loss")
                    .order_by(RunMetric.step)
                )
            ).all()
        )
        assert [row.step for row in rows] == [1, 2, 3, 4, 5, 6]

        # best_metric only replaced by a genuine improvement (score-based).
        assert resumed["best_metric"] is not None
        assert resumed["best_metric"]["score"] >= first_best["value"]


async def test_pause_rejects_non_running_and_resume_rejects_non_paused(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        setup = await prepare(client)
        user = setup["user"]
        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": setup["dataset_version_id"],
                "config": {"epochs": 1},
            },
            headers=user["headers"],
        )
        run_id = r.json()["id"]
        assert r.json()["status"] == "succeeded"

        r = await client.post(f"/api/v1/runs/{run_id}/pause", headers=user["headers"])
        assert r.status_code == 409

        r = await client.post(f"/api/v1/runs/{run_id}/resume", headers=user["headers"])
        assert r.status_code == 409


async def test_run_validation(client: httpx.AsyncClient, db_session: Any) -> None:
    from studio_api.models import DatasetVersion, VersionStatus

    async with client:
        setup = await prepare(client)
        user = setup["user"]

        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": str(uuid.uuid4()),
            },
            headers=user["headers"],
        )
        assert r.status_code == 404

        version = await db_session.get(DatasetVersion, uuid.UUID(setup["dataset_version_id"]))
        version.status = VersionStatus.processing
        await db_session.commit()
        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": setup["dataset_version_id"],
            },
            headers=user["headers"],
        )
        assert r.status_code == 422


def docker_cannot_start(monkeypatch: pytest.MonkeyPatch, root: Path) -> list[Path]:
    """Container mode in which `docker run` fails as it does when the workspace
    is missing. Returns the workspaces it was asked to run."""
    workspaces: list[Path] = []

    def launch(workspace: Path, *args: Any, **kwargs: Any) -> sandbox_runner.Launch:
        workspaces.append(workspace)
        code = (
            "import sys\n"
            "print('docker: Error response from daemon: no such path.', file=sys.stderr)\n"
            "print(\"Run 'docker run --help' for more information\", file=sys.stderr)\n"
            "sys.exit(127)\n"
        )
        return sandbox_runner.Launch(
            argv=[sys.executable, "-c", code],
            cwd=None,
            container_name="studio-sandbox-" + "0" * 32,
        )

    monkeypatch.setattr(sandbox_runner, "resolve_launch", launch)
    monkeypatch.setattr(sandbox_runner, "remove_container", lambda launch: None)
    monkeypatch.setattr(get_settings(), "sandbox_workspace_root", str(root))
    return workspaces


async def test_a_sandbox_that_cannot_start_is_not_the_runs_fault(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db_session: Any
) -> None:
    async with client:
        setup = await prepare(client)
        user = setup["user"]
        workspaces = docker_cannot_start(monkeypatch, tmp_path)

        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={
                "model_version_id": setup["model_version_id"],
                "dataset_version_id": setup["dataset_version_id"],
                "config": {"epochs": 1},
            },
            headers=user["headers"],
        )
        run_id = r.json()["id"]

        run = (await client.get(f"/api/v1/runs/{run_id}", headers=user["headers"])).json()
        assert run["status"] == "failed", run
        assert run["failure"] == {
            "exit_code": "sandbox_unavailable",
            "tail": ["docker: Error response from daemon: no such path."],
        }
        diagnoses = await db_session.scalars(
            select(Job).where(
                Job.kind == "analysis.diagnose_run",
                Job.project_id == uuid.UUID(setup["pid"]),
            )
        )
        assert not diagnoses.all()
        assert [w.parent for w in workspaces] == [tmp_path]
