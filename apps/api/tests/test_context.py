"""The agent's standing project context digest (FR-2.2, R5.4).
build_context_block had no dedicated test before this — exercised only
incidentally (if at all) through the full orchestrator — even though it's
injected into every single turn."""

import json
import uuid
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import make_project, make_user
from studio_api.agent.context import build_context_block
from test_datasets import create_dataset, image_zip, upload_and_complete


def _digest(block: str) -> dict[str, Any]:
    assert block.startswith("<project_context>\n")
    assert block.endswith("\n</project_context>")
    inner = block[len("<project_context>\n") : -len("\n</project_context>")]
    result: dict[str, Any] = json.loads(inner)
    return result


async def test_tabular_dataset_schema_names_real_columns(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "digest-tabular")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "sales")
        csv = b"price,quantity,label\n10.5,2,a\n20.0,3,b\n"
        r = await upload_and_complete(client, user["headers"], dataset["id"], "sales.csv", csv)
        assert r.status_code == 200, r.text

        block = await build_context_block(db_session, uuid.UUID(pid))
        digest = _digest(block)
        ds = digest["datasets"][0]
        assert ds["modality"] == "tabular"
        schema = ds["schema"]
        assert schema["kind"] == "tabular"
        names = {c["name"] for c in schema["columns"]}
        assert names == {"price", "quantity", "label"}


async def test_image_dataset_schema_names_real_classes(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "digest-image")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "pets")
        archive = image_zip({"cats/one.png": b"p1", "dogs/one.jpg": b"p2"})
        r = await upload_and_complete(client, user["headers"], dataset["id"], "pets.zip", archive)
        assert r.status_code == 200, r.text

        block = await build_context_block(db_session, uuid.UUID(pid))
        digest = _digest(block)
        schema = digest["datasets"][0]["schema"]
        assert schema["kind"] == "image_folder"
        assert set(schema["classes"]) == {"cats", "dogs"}


async def test_text_dataset_schema_names_real_fields(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        from test_training import _sentiment_jsonl

        user = await make_user(client, "digest-text")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "reviews")
        r = await upload_and_complete(
            client, user["headers"], dataset["id"], "reviews.jsonl", _sentiment_jsonl()
        )
        assert r.status_code == 200, r.text

        block = await build_context_block(db_session, uuid.UUID(pid))
        digest = _digest(block)
        schema = digest["datasets"][0]["schema"]
        assert schema["kind"] == "jsonl"
        assert "text" in schema["fields"]


async def test_model_architecture_names_real_layers(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "digest-model")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "classifier",
                "task": "image_classification",
                "template": "image_classification_cnn",
                "template_params": {"input_shape": [3, 16, 16], "num_classes": 3},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text

        block = await build_context_block(db_session, uuid.UUID(pid))
        digest = _digest(block)
        model = digest["models"][0]
        assert model["has_ir"] is True
        arch = model["architecture"]
        assert "Conv2d" in arch["layers"]
        assert arch["total_params"] > 0
        assert arch["output_shape"] == [3]


async def test_custom_code_model_has_no_architecture_summary(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """A custom-code version has no shape_report — the digest must degrade
    to None, not a KeyError, the same as the existing has_ir=None case."""
    async with client:
        user = await make_user(client, "digest-custom")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={"name": "m", "task": "custom"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        # A new model always starts from a template; only saving code the
        # parser can't read produces a version without a shape report.
        r = await client.put(
            f"/api/v1/models/{r.json()['ml_model_id']}/code",
            json={"files": [{"path": "model.py", "content": "def build():\n    return 1\n"}]},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["shape_report"] is None

        block = await build_context_block(db_session, uuid.UUID(pid))
        digest = _digest(block)
        model = digest["models"][0]
        assert model["architecture"] is None


async def test_dataset_with_no_versions_has_no_schema(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "digest-empty")
        pid = await make_project(client, user)
        await create_dataset(client, user["headers"], pid, "empty")

        block = await build_context_block(db_session, uuid.UUID(pid))
        digest = _digest(block)
        ds = digest["datasets"][0]
        assert ds["schema"] is None
