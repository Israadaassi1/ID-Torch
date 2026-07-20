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
