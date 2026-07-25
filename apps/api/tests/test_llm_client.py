"""Unit tests for the Claude API seam (agent/llm_client).

These mock the Anthropic client, so they need no network or DB — the point is to
pin the outcome mapping of generate_structured(), especially that a safety
refusal is reported distinctly from a transient no-output.
"""

import types

import pytest
from pydantic import BaseModel

from studio_api.agent import llm_client
from studio_api.errors import ApiError


class _Out(BaseModel):
    answer: str


def _usage() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )


def _client_returning(response: object) -> types.SimpleNamespace:
    async def parse(**_: object) -> object:
        return response

    return types.SimpleNamespace(messages=types.SimpleNamespace(parse=parse))


async def test_refusal_is_reported_as_refused_not_overloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resp = types.SimpleNamespace(stop_reason="refusal", parsed_output=None, usage=_usage())
    monkeypatch.setattr(llm_client, "get_client", lambda: _client_returning(resp))
    with pytest.raises(ApiError) as exc:
        await llm_client.generate_structured(_Out, "system", "user")
    # 422 (don't retry) — not 503 ai.overloaded (retryable).
    assert exc.value.code == "ai.refused"
    assert exc.value.status == 422


async def test_empty_output_is_reported_as_overloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resp = types.SimpleNamespace(stop_reason="end_turn", parsed_output=None, usage=_usage())
    monkeypatch.setattr(llm_client, "get_client", lambda: _client_returning(resp))
    with pytest.raises(ApiError) as exc:
        await llm_client.generate_structured(_Out, "system", "user")
    assert exc.value.code == "ai.overloaded"
    assert exc.value.status == 503


async def test_success_returns_parsed_and_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resp = types.SimpleNamespace(
        stop_reason="end_turn", parsed_output=_Out(answer="hi"), usage=_usage()
    )
    monkeypatch.setattr(llm_client, "get_client", lambda: _client_returning(resp))
    out, usage = await llm_client.generate_structured(_Out, "system", "user")
    assert out.answer == "hi"
    assert usage.input_tokens == 10 and usage.model == llm_client.DEFAULT_MODEL
