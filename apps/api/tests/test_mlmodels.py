"""Models module tests (FR-5.4, FR-5.5, FR-5.6): templates, tri-modal edits,
round-trip through the API, shape validation errors."""

import httpx

from helpers import add_member, make_project, make_user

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
