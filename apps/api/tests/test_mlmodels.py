"""Models module tests (FR-5.4, FR-5.5, FR-5.6): templates, tri-modal edits,
round-trip through the API, shape validation errors."""

import uuid
from typing import Any

import httpx
import pytest

from helpers import add_member, make_project, make_user
from test_datasets import create_dataset, image_zip, upload_and_complete

HANDWRITTEN = """
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(16, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x
"""

CUSTOM = """
import torch
from torch import nn

class Fancy(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x) + x
        return x
"""


async def test_template_model_has_ir_code_and_report(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "builder")
        pid = await make_project(client, user)

        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "classifier",
                "task": "image_classification",
                "template": "image_classification_cnn",
                "template_params": {"input_shape": [3, 64, 64], "num_classes": 5},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        version = r.json()
        assert version["version"] == 1
        assert version["ir"]["input_shape"] == [3, 64, 64]
        report = version["shape_report"]
        assert report["output_shape"] == [5]
        assert report["total_params"] > 0

        # The generated code round-trips through the files endpoint.
        r = await client.get(
            f"/api/v1/model-versions/{version['id']}/files", headers=user["headers"]
        )
        files = r.json()["files"]
        assert "class ImageClassifier(nn.Module):" in files["model.py"]


async def test_code_save_parses_to_ir(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "coder")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={"name": "m", "task": "tabular_classification"},
            headers=user["headers"],
        )
        model_id = r.json()["ml_model_id"]

        r = await client.put(
            f"/api/v1/models/{model_id}/code",
            json={"files": [{"path": "model.py", "content": HANDWRITTEN}]},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        version = r.json()
        assert version["version"] == 2
        assert version["ir"] is not None
        assert [n["type"] for n in version["ir"]["nodes"]] == ["Linear", "ReLU", "Linear"]
        assert version["shape_report"]["output_shape"] == [2]
        assert version["entrypoint"] == "model.py:Net"


async def test_custom_code_accepted_as_opaque(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "customer")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={"name": "m", "task": "custom"},
            headers=user["headers"],
        )
        model_id = r.json()["ml_model_id"]

        r = await client.put(
            f"/api/v1/models/{model_id}/code",
            json={"files": [{"path": "model.py", "content": CUSTOM}]},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        version = r.json()
        assert version["ir"] is None  # outside the IR → opaque, not an error
        assert version["shape_report"] is None


async def test_ir_save_renders_code_and_rejects_bad_shapes(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "visual")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={"name": "m", "task": "tabular_classification", "template": "tabular_mlp"},
            headers=user["headers"],
        )
        model_id = r.json()["ml_model_id"]

        good_ir = {
            "name": "Tiny",
            "input_shape": [4],
            "nodes": [
                {
                    "id": "fc1",
                    "type": "Linear",
                    "params": {"in_features": 4, "out_features": 3},
                    "inputs": [],
                }
            ],
            "output": "fc1",
        }
        r = await client.put(
            f"/api/v1/models/{model_id}/ir", json={"ir": good_ir}, headers=user["headers"]
        )
        assert r.status_code == 200, r.text
        version = r.json()
        assert version["shape_report"]["output_shape"] == [3]

        r = await client.get(
            f"/api/v1/model-versions/{version['id']}/files", headers=user["headers"]
        )
        assert "self.fc1 = nn.Linear(in_features=4, out_features=3)" in (
            r.json()["files"]["model.py"]
        )

        # Shape-inconsistent IR is rejected with the explanation (FR-5.2).
        bad_ir = dict(good_ir)
        bad_ir["nodes"] = [
            {
                "id": "fc1",
                "type": "Linear",
                "params": {"in_features": 99, "out_features": 3},
                "inputs": [],
            }
        ]
        r = await client.put(
            f"/api/v1/models/{model_id}/ir", json={"ir": bad_ir}, headers=user["headers"]
        )
        assert r.status_code == 422
        assert "in_features=99" in r.json()["error"]["message"]


async def test_cost_endpoint_estimates_flops_and_rejects_opaque_models(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        user = await make_user(client, "costly")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={"name": "m", "task": "tabular_classification", "template": "tabular_mlp"},
            headers=user["headers"],
        )
        model_id = r.json()["ml_model_id"]

        ir = {
            "name": "Tiny",
            "input_shape": [4],
            "nodes": [
                {
                    "id": "fc1",
                    "type": "Linear",
                    "params": {"in_features": 4, "out_features": 3},
                    "inputs": [],
                }
            ],
            "output": "fc1",
        }
        r = await client.put(
            f"/api/v1/models/{model_id}/ir", json={"ir": ir}, headers=user["headers"]
        )
        version_id = r.json()["id"]

        r = await client.get(
            f"/api/v1/model-versions/{version_id}/cost", headers=user["headers"]
        )
        assert r.status_code == 200, r.text
        cost = r.json()
        assert cost["flops_per_sample"] == 2 * 4 * 3 + 3  # 2*in*out + bias
        assert cost["train_flops_per_sample"] == cost["flops_per_sample"] * 3
        assert cost["batch"] == 32
        assert cost["param_bytes"] == (4 * 3 + 3) * 4  # weights + bias, float32

        r = await client.get(
            f"/api/v1/model-versions/{version_id}/cost?batch=8&optimizer=sgd",
            headers=user["headers"],
        )
        assert r.json()["batch"] == 8

        r = await client.put(
            f"/api/v1/models/{model_id}/code",
            json={"files": [{"path": "model.py", "content": CUSTOM}]},
            headers=user["headers"],
        )
        opaque_version_id = r.json()["id"]
        r = await client.get(
            f"/api/v1/model-versions/{opaque_version_id}/cost", headers=user["headers"]
        )
        assert r.status_code == 422


async def test_models_rbac(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        viewer = await make_user(client, "viewer")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, viewer, "viewer")

        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={"name": "m", "task": "tabular_classification"},
            headers=owner["headers"],
        )
        model_id = r.json()["ml_model_id"]

        # Viewer reads but cannot edit.
        r = await client.get(f"/api/v1/models/{model_id}", headers=viewer["headers"])
        assert r.status_code == 200
        r = await client.put(
            f"/api/v1/models/{model_id}/code",
            json={"files": [{"path": "model.py", "content": HANDWRITTEN}]},
            headers=viewer["headers"],
        )
        assert r.status_code == 403

        # Unsafe file path rejected.
        r = await client.put(
            f"/api/v1/models/{model_id}/code",
            json={"files": [{"path": "../evil.py", "content": "x"}]},
            headers=owner["headers"],
        )
        assert r.status_code == 422

        # Project generation requires editor, same bar as code/IR saves.
        r = await client.post(
            f"/api/v1/models/{model_id}/generate-project",
            json={"dataset_version_id": "00000000-0000-0000-0000-000000000000", "instruction": "x"},
            headers=viewer["headers"],
        )
        assert r.status_code == 403


_GOOD_PROJECT_FILES = [
    {"path": "dataset.py", "content": "def load():\n    return None\n"},
    {
        "path": "train.py",
        "content": (
            "def main() -> None:\n    pass\n\n\nif __name__ == '__main__':\n    main()\n"
        ),
    },
    {"path": "evaluate.py", "content": "def main() -> None:\n    pass\n"},
    {"path": "config.yaml", "content": "epochs: 5\nlr: 0.001\n"},
    {"path": "requirements.txt", "content": "pandas\n"},
    {"path": "Dockerfile", "content": "FROM python:3.12-slim\n"},
    {"path": "README.md", "content": "# Generated project\n"},
    {"path": "tests/test_project.py", "content": "def test_smoke() -> None:\n    assert True\n"},
]


def _fake_generate(files: list[dict[str, str]], summary: str) -> Any:
    from studio_api.agent.llm_client import LlmUsage
    from studio_api.mlmodels.codegen import GeneratedProject

    async def fake(schema: type[Any], system: str, user_content: str, **kw: Any) -> Any:
        return (
            GeneratedProject(summary=summary, files=files),
            LlmUsage(
                model="claude-opus-4-8", input_tokens=10, output_tokens=10,
                cache_read_tokens=0, cache_write_tokens=0,
            ),
        )

    return fake


async def test_generate_project_endpoint_persists_a_new_version(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The direct REST path (not the agent chat tool) for full-project
    codegen (FR-6.1/6.2) — a deployment template (Dockerfile/requirements)
    is now part of what gets generated and saved alongside model.py."""
    from studio_api.agent import llm_client

    monkeypatch.setattr(
        llm_client, "generate_structured", _fake_generate(_GOOD_PROJECT_FILES, "A project.")
    )

    async with client:
        user = await make_user(client, "rest_codegen")
        pid = await make_project(client, user)

        dataset = await create_dataset(client, user["headers"], pid, "ds")
        csv = b"f1,f2,label\n0,0,a\n1,1,b\n3,3,a\n4,4,b\n"
        up = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", csv)
        assert up.status_code == 200, up.text
        dsv_id = up.json()["id"]

        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={"name": "m", "task": "tabular_classification", "template": "tabular_mlp"},
            headers=user["headers"],
        )
        model_id = r.json()["ml_model_id"]

        r = await client.post(
            f"/api/v1/models/{model_id}/generate-project",
            json={"dataset_version_id": dsv_id, "instruction": "add a training project"},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["version"]["version"] == 2
        assert body["summary"] == "A project."
        assert set(body["files"]) == {f["path"] for f in _GOOD_PROJECT_FILES}

        files = await client.get(
            f"/api/v1/model-versions/{body['version']['id']}/files", headers=user["headers"]
        )
        saved = files.json()["files"]
        assert "model.py" in saved  # kept, not regenerated
        assert "Dockerfile" in saved
        assert "requirements.txt" in saved


async def test_generate_project_accepts_an_image_dataset(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-tabular datasets (FR-6.2) are no longer rejected — image_folder's
    real class names flow into the prompt context the same way tabular's
    real columns always have."""
    from studio_api.agent import llm_client

    captured_context: dict[str, Any] = {}

    async def fake(schema: type[Any], system: str, user_content: str, **kw: Any) -> Any:
        from studio_api.agent.llm_client import LlmUsage
        from studio_api.mlmodels.codegen import GeneratedProject

        captured_context["user_content"] = user_content
        return (
            GeneratedProject(
                summary="Image project.",
                files=[
                    {"path": "dataset.py", "content": "def load():\n    return None\n"},
                    {
                        "path": "tests/test_project.py",
                        "content": "def test_smoke() -> None:\n    assert True\n",
                    },
                ],
            ),
            LlmUsage(
                model="claude-opus-4-8", input_tokens=10, output_tokens=10,
                cache_read_tokens=0, cache_write_tokens=0,
            ),
        )

    monkeypatch.setattr(llm_client, "generate_structured", fake)

    async with client:
        user = await make_user(client, "rest_codegen_img")
        pid = await make_project(client, user)

        dataset = await create_dataset(client, user["headers"], pid, "imgds")
        archive = image_zip({"cats/one.png": b"p1", "dogs/one.jpg": b"p2"})
        up = await upload_and_complete(client, user["headers"], dataset["id"], "pets.zip", archive)
        assert up.status_code == 200, up.text
        dsv_id = up.json()["id"]

        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "cnn", "task": "image_classification",
                "template": "image_classification_cnn",
                "template_params": {"input_shape": [3, 32, 32], "num_classes": 2},
            },
            headers=user["headers"],
        )
        model_id = r.json()["ml_model_id"]

        r = await client.post(
            f"/api/v1/models/{model_id}/generate-project",
            json={"dataset_version_id": dsv_id, "instruction": "add training"},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert "image_folder" in captured_context["user_content"]
        assert "cats" in captured_context["user_content"]


async def test_generate_project_rejects_a_missing_or_unready_dataset_version(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    from studio_api.models import DatasetVersion, VersionStatus

    async with client:
        user = await make_user(client, "rest_codegen_unready")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={"name": "m", "task": "tabular_classification", "template": "tabular_mlp"},
            headers=user["headers"],
        )
        model_id = r.json()["ml_model_id"]

        dataset = await create_dataset(client, user["headers"], pid, "pending")
        version = DatasetVersion(
            dataset_id=uuid.UUID(dataset["id"]),
            version=1,
            storage_prefix="x",
            status=VersionStatus.processing,
        )
        db_session.add(version)
        await db_session.commit()

        for version_id, expected in ((uuid.uuid4(), 404), (version.id, 409)):
            r = await client.post(
                f"/api/v1/models/{model_id}/generate-project",
                json={"dataset_version_id": str(version_id), "instruction": "x"},
                headers=user["headers"],
            )
            assert r.status_code == expected, r.text
