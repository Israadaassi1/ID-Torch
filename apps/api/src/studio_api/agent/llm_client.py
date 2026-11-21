"""The single Claude API seam (docs/06-ai-agent-spec.md §2).

Rules encoded here so no caller can get them wrong:
- claude-opus-4-8 with adaptive thinking; never temperature/top_p/top_k,
  never budget_tokens (removed on Opus 4.8 — they 400)
- structured outputs via messages.parse with Pydantic schemas
- stable system prompts carry cache_control breakpoints; volatile
  content goes in the user turn (prompt caching is a prefix match)
- every call returns usage for ai_usage accounting (NFR-7)
"""

import asyncio
import uuid
from asyncio import AbstractEventLoop
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

from anthropic import AsyncAnthropic
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.models import AiUsage
from studio_api.settings import get_settings

DEFAULT_MODEL = "claude-opus-4-8"
# Micro-tasks (conversation titles, alert copy, classification of user
# intent) — no thinking, low max_tokens (docs/06-ai-agent-spec.md §2).
CHEAP_MODEL = "claude-haiku-4-5"

_clients: "WeakKeyDictionary[AbstractEventLoop, AsyncAnthropic]" = WeakKeyDictionary()


def is_configured() -> bool:
    return bool(get_settings().anthropic_api_key)


def get_client() -> AsyncAnthropic:
    """Per-loop client (httpx transports are loop-bound, like Redis)."""
    if not is_configured():
        raise ApiError("ai.not_configured", "No AI provider key is configured.", 503)
    loop = asyncio.get_running_loop()
    client = _clients.get(loop)
    if client is None:
        client = AsyncAnthropic(api_key=get_settings().anthropic_api_key)
        _clients[loop] = client
    return client


@dataclass
class LlmUsage:
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int


async def generate_structured[SchemaT: BaseModel](
    schema: type[SchemaT],
    system: str,
    user_content: str,
    max_tokens: int = 8192,
    model: str = DEFAULT_MODEL,
    thinking: bool = True,
) -> tuple[SchemaT, LlmUsage]:
    """One-shot schema-validated generation (reports, diagnoses, narratives).

    `thinking=False` is for the cheap-tier model (CHEAP_MODEL): micro-tasks
    don't need adaptive thinking, and the fast model isn't spec'd to accept
    the key at all (docs/06-ai-agent-spec.md §2).
    """
    client = get_client()
    extra: dict[str, Any] = {"thinking": {"type": "adaptive"}} if thinking else {}
    response = await client.messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=[
            {
                "type": "text",
                "text": system,
                # Stable prefix — cached across calls with the same prompt.
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_content}],
        output_format=schema,
        **extra,
    )
    # A safety refusal (HTTP 200, stop_reason "refusal") must not be reported as
    # a transient overload — clients should not retry it. Check before content.
    if response.stop_reason == "refusal":
        raise ApiError("ai.refused", "The model declined to complete this request.", 422)
    parsed = response.parsed_output
    if parsed is None:
        raise ApiError("ai.overloaded", "The model returned no parseable output.", 503)
    usage = LlmUsage(
        model=model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cache_read_tokens=response.usage.cache_read_input_tokens or 0,
        cache_write_tokens=response.usage.cache_creation_input_tokens or 0,
    )
    return parsed, usage


@dataclass
class AgentTurn:
    """One model response in the agent loop, content blocks verbatim."""

    content: list[dict[str, Any]]
    stop_reason: str
    usage: LlmUsage


async def stream_agent_turn(
    system: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    on_text: Callable[[str], Awaitable[None]] | None = None,
    max_tokens: int = 8192,
    model: str = DEFAULT_MODEL,
) -> AgentTurn:
    """Streaming tool-loop turn (FR-2.4). Thinking blocks are preserved in
    the returned content and must be replayed verbatim on later requests."""
    client = get_client()
    # Cache breakpoints: system prompt + last tool definition — the stable
    # prefix. Volatile context arrives inside the message list after it.
    cached_tools = [dict(t) for t in tools]
    if cached_tools:
        cached_tools[-1]["cache_control"] = {"type": "ephemeral"}
    async with client.messages.stream(
        model=model,
        max_tokens=max_tokens,
        thinking={"type": "adaptive"},
        system=[
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
        ],
        tools=cached_tools,  # type: ignore[arg-type]
        messages=messages,  # type: ignore[arg-type]
    ) as stream:
        async for event in stream:
            if (
                on_text is not None
                and event.type == "content_block_delta"
                and event.delta.type == "text_delta"
            ):
                await on_text(event.delta.text)
        final = await stream.get_final_message()

    usage = LlmUsage(
        model=model,
        input_tokens=final.usage.input_tokens,
        output_tokens=final.usage.output_tokens,
        cache_read_tokens=final.usage.cache_read_input_tokens or 0,
        cache_write_tokens=final.usage.cache_creation_input_tokens or 0,
    )
    return AgentTurn(
        content=[block.model_dump() for block in final.content],
        stop_reason=final.stop_reason or "end_turn",
        usage=usage,
    )


async def record_usage(
    session: AsyncSession,
    usage: LlmUsage,
    purpose: str,
    user_id: uuid.UUID | None = None,
    project_id: uuid.UUID | None = None,
) -> None:
    session.add(
        AiUsage(
            user_id=user_id,
            project_id=project_id,
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            purpose=purpose,
        )
    )
    await session.commit()
