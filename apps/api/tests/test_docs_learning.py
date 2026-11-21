"""Docs generator (FR-15) + learning-mode explainers (FR-17)."""

from typing import Any

import httpx
import pytest

from helpers import make_project, make_user
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.docs.service import GeneratedDoc

USAGE = LlmUsage(
    model="claude-opus-4-8", input_tokens=100, output_tokens=200,
    cache_read_tokens=0, cache_write_tokens=0,
)


# --- Docs generator ----------------------------------------------------------


async def test_docgen_fallback_without_key(client: httpx.AsyncClient) -> None:
    """No key → deterministic template README, grounded in real state."""
    async with client:
        user = await make_user(client, "writer")
        pid = await make_project(client, user, name="Vision Project")

        r = await client.post(
            f"/api/v1/projects/{pid}/documents/generate",
            json={"kind": "readme"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        doc = r.json()
        assert doc["kind"] == "readme"
        assert doc["version"] == 1
        assert "Vision Project" in doc["content_md"]
        assert "AI key" in doc["content_md"]  # degrade-mode note


async def test_docgen_with_stubbed_llm_and_versioning(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kw: Any
    ) -> tuple[Any, LlmUsage]:
        captured["system"] = system
        captured["user_content"] = user_content
        return GeneratedDoc(title="My Model Card", content_md="# Card\n\nGrounded."), USAGE

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "writer2")
        pid = await make_project(client, user)

        r = await client.post(
            f"/api/v1/projects/{pid}/documents/generate",
            json={"kind": "model_card"},
            headers=user["headers"],
        )
        assert r.json()["title"] == "My Model Card"
        assert r.json()["version"] == 1

        # Regenerate → version bumps.
        r = await client.post(
            f"/api/v1/projects/{pid}/documents/generate",
            json={"kind": "model_card"},
            headers=user["headers"],
        )
        assert r.json()["version"] == 2

        # Listing shows the latest of each kind only.
        r = await client.get(f"/api/v1/projects/{pid}/documents", headers=user["headers"])
        cards = [d for d in r.json() if d["kind"] == "model_card"]
        assert len(cards) == 1 and cards[0]["version"] == 2

    # The model received real project state (grounding).
    assert "project_state" in captured["user_content"]


async def test_document_history_lists_every_version_newest_first(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6.6: regeneration never deleted superseded rows, but nothing exposed
    them — `/documents` (latest_documents) only ever returned the newest."""

    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kw: Any
    ) -> tuple[Any, LlmUsage]:
        return GeneratedDoc(title="Report", content_md="# Report\n\nv?"), USAGE

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "writer3")
        pid = await make_project(client, user)

        for _ in range(3):
            r = await client.post(
                f"/api/v1/projects/{pid}/documents/generate",
                json={"kind": "experiment_report"},
                headers=user["headers"],
            )
            assert r.status_code == 201, r.text

        r = await client.get(
            f"/api/v1/projects/{pid}/documents/experiment_report/history",
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        versions = [d["version"] for d in r.json()]
        assert versions == [3, 2, 1]

        # A kind nothing was generated for has an empty history, not a 404 —
        # "no versions yet" is a legitimate, not exceptional, answer.
        r = await client.get(
            f"/api/v1/projects/{pid}/documents/deploy_guide/history",
            headers=user["headers"],
        )
        assert r.status_code == 200
        assert r.json() == []


CUSTOM_MODEL = """
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)
"""


async def test_model_edit_refreshes_an_existing_architecture_diagram(
    client: httpx.AsyncClient,
) -> None:
    """R6.5: event-triggered regeneration. architecture_diagram is never
    the LLM (deterministic, free), so once a user has one, editing the
    model it's drawn from keeps it in sync automatically — no second
    /documents/generate call needed."""
    async with client:
        user = await make_user(client, "diagram-writer")
        pid = await make_project(client, user)

        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "m", "task": "tabular_classification", "template": "tabular_mlp",
                "template_params": {"num_features": 4, "num_outputs": 2},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        model_id = r.json()["ml_model_id"]

        r = await client.post(
            f"/api/v1/projects/{pid}/documents/generate",
            json={"kind": "architecture_diagram"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        assert r.json()["version"] == 1

        good_ir = {
            "name": "Tiny",
            "input_shape": [4],
            "nodes": [
                {
                    "id": "fc1", "type": "Linear",
                    "params": {"in_features": 4, "out_features": 8}, "inputs": [],
                },
                {"id": "act", "type": "ReLU", "inputs": ["fc1"]},
                {
                    "id": "fc2", "type": "Linear",
                    "params": {"in_features": 8, "out_features": 2}, "inputs": ["act"],
                },
            ],
            "output": "fc2",
        }
        r = await client.put(
            f"/api/v1/models/{model_id}/ir", json={"ir": good_ir}, headers=user["headers"]
        )
        assert r.status_code == 200, r.text

        r = await client.get(
            f"/api/v1/projects/{pid}/documents/architecture_diagram/history",
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        versions = [d["version"] for d in r.json()]
        assert versions == [2, 1]  # auto-refreshed once, newest first

        newest_id = next(d["id"] for d in r.json() if d["version"] == 2)
        r = await client.get(f"/api/v1/documents/{newest_id}", headers=user["headers"])
        assert "ReLU" in r.json()["content_md"]  # reflects the edit, not a stale copy


async def test_model_edit_does_not_create_an_architecture_diagram_from_scratch(
    client: httpx.AsyncClient,
) -> None:
    """The opposite case: if nobody ever asked for an architecture diagram,
    an unrelated model edit must not silently create one."""
    async with client:
        user = await make_user(client, "no-diagram")
        pid = await make_project(client, user)
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={"name": "m", "task": "tabular_classification", "template": "tabular_mlp"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        model_id = r.json()["ml_model_id"]

        r = await client.put(
            f"/api/v1/models/{model_id}/code",
            json={"files": [{"path": "model.py", "content": CUSTOM_MODEL}]},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text

        r = await client.get(
            f"/api/v1/projects/{pid}/documents/architecture_diagram/history",
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json() == []


async def test_document_access_scoped_to_members(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        outsider = await make_user(client, "outsider")
        pid = await make_project(client, owner)
        r = await client.post(
            f"/api/v1/projects/{pid}/documents/generate",
            json={"kind": "readme"},
            headers=owner["headers"],
        )
        doc_id = r.json()["id"]

        r = await client.get(f"/api/v1/documents/{doc_id}", headers=outsider["headers"])
        assert r.status_code == 404  # existence not leaked


async def test_pinned_section_survives_regeneration(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6.6: a pinned H2 section's text is restored after regeneration, even
    though the (stubbed) model produced different content for it — pinning
    carries forward to the new version automatically."""
    calls = 0

    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kw: Any
    ) -> tuple[Any, LlmUsage]:
        nonlocal calls
        calls += 1
        return (
            GeneratedDoc(
                title="Vision demo",
                content_md=(
                    "# Vision demo\n\n"
                    f"## Datasets\n\nGeneration {calls}: dataset info.\n\n"
                    f"## Models\n\nGeneration {calls}: model info.\n"
                ),
            ),
            USAGE,
        )

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "pinner")
        pid = await make_project(client, user)

        r = await client.post(
            f"/api/v1/projects/{pid}/documents/generate",
            json={"kind": "readme"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        doc = r.json()
        assert "Generation 1: dataset info." in doc["content_md"]
        assert doc["pinned_sections"] == []

        r = await client.post(
            f"/api/v1/documents/{doc['id']}/pin",
            json={"heading": "Datasets", "pinned": True},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["pinned_sections"] == ["Datasets"]

        r = await client.post(
            f"/api/v1/projects/{pid}/documents/generate",
            json={"kind": "readme"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        doc2 = r.json()
        assert doc2["version"] == 2
        # Pinned section kept its OLD text...
        assert "Generation 1: dataset info." in doc2["content_md"]
        assert "Generation 2: dataset info." not in doc2["content_md"]
        # ...but the unpinned section reflects the new generation.
        assert "Generation 2: model info." in doc2["content_md"]
        # Pinning carries forward to the new version automatically.
        assert doc2["pinned_sections"] == ["Datasets"]

        # Pinning a heading that doesn't exist in the doc is rejected.
        r = await client.post(
            f"/api/v1/documents/{doc2['id']}/pin",
            json={"heading": "Nonexistent", "pinned": True},
            headers=user["headers"],
        )
        assert r.status_code == 422, r.text

        # Unpinning works too.
        r = await client.post(
            f"/api/v1/documents/{doc2['id']}/pin",
            json={"heading": "Datasets", "pinned": False},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["pinned_sections"] == []


# --- Learning mode -----------------------------------------------------------


async def test_curated_explainers_for_layer_set(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "learner")
        for layer in ("Linear", "Conv2d", "ReLU", "BatchNorm2d", "Dropout", "Embedding"):
            r = await client.get(
                f"/api/v1/layer-explainers/{layer}", headers=user["headers"]
            )
            assert r.status_code == 200, layer
            body = r.json()
            assert body["source"] == "curated"
            assert body["purpose"]
            assert body["best_practices"]
            assert layer in body["docs_url"]

        # Conv2d carries LaTeX for the math view.
        r = await client.get("/api/v1/layer-explainers/Conv2d", headers=user["headers"])
        assert r.json()["operation_latex"]


async def test_unknown_layer_without_key_is_404(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "learner2")
        r = await client.get(
            "/api/v1/layer-explainers/QuantumConv", headers=user["headers"]
        )
        assert r.status_code == 404


async def test_unknown_layer_ai_fallback(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kw: Any
    ) -> tuple[Any, LlmUsage]:
        return (
            schema(
                purpose="A hypothetical layer.",
                operation="y = f(x)",
                computational_cost="unknown",
                alternatives=["Linear"],
                best_practices=["Use sparingly."],
            ),
            USAGE,
        )

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "learner3")
        r = await client.get(
            "/api/v1/layer-explainers/FancyLayer", headers=user["headers"]
        )
        assert r.status_code == 200
        assert r.json()["source"] == "ai"
        assert r.json()["purpose"] == "A hypothetical layer."


async def test_ai_explainer_is_persisted_not_regenerated(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R7.8: a second request for the same unknown layer must be served from
    the DB row the first request wrote, not call the LLM again — that's the
    whole point of persisting it (the old in-process cache already avoided a
    second call *within a process*; this proves it's no longer memory-only)."""
    calls = 0

    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kw: Any
    ) -> tuple[Any, LlmUsage]:
        nonlocal calls
        calls += 1
        return (
            schema(
                purpose="A hypothetical layer.",
                operation="y = f(x)",
                computational_cost="unknown",
                alternatives=["Linear"],
                best_practices=["Use sparingly."],
            ),
            USAGE,
        )

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        user = await make_user(client, "learner4")
        for _ in range(2):
            r = await client.get(
                "/api/v1/layer-explainers/PersistedLayer", headers=user["headers"]
            )
            assert r.status_code == 200
            assert r.json()["source"] == "ai"
            assert r.json()["purpose"] == "A hypothetical layer."
        assert calls == 1, "second request regenerated instead of reading the persisted row"
