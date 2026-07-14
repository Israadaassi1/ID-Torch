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
from dataclasses import dataclass
from weakref import WeakKeyDictionary

from anthropic import AsyncAnthropic
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.models import AiUsage
from studio_api.settings import get_settings

DEFAULT_MODEL = "claude-opus-4-8"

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
) -> tuple[SchemaT, LlmUsage]:
    """One-shot schema-validated generation (reports, diagnoses, narratives)."""
    client = get_client()
    response = await client.messages.parse(
        model=model,
        max_tokens=max_tokens,
        thinking={"type": "adaptive"},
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
    )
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
