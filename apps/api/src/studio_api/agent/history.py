"""Turns the stored messages of a conversation into a history the Messages API
accepts. Rows are in the order things happened, and the user can type, or the
debugger can post, between a tool call and its result.

The API's rules: every tool_use is answered in the very next user message,
those tool_result blocks come first in it, and a tool_result answers a
tool_use of the message before it."""

from collections.abc import Sequence
from typing import Any

Block = dict[str, Any]

_NO_RESULT = (
    "No result recorded: the action is waiting for the user's approval, or was "
    "interrupted. Treat it as not completed, and check the current state before repeating it."
)
_CONVERSATION_START = "[Automated note, not from the user] Start of the conversation."
_CONTINUE = (
    "[Automated note, not from the user] Results of earlier actions above may have "
    "been recorded just now. Continue."
)


def request_history(
    messages: Sequence[dict[str, Any]], summary: str | None = None
) -> list[dict[str, Any]]:
    """`messages` are {"role", "content"} dicts, oldest first; they are not
    changed. A history that already follows the rules comes back equal, so the
    prompt cache still matches. The result starts and ends with a user message."""
    # Looked up across the whole history: a result can have been stored before
    # its call. One result per call, in the order stored; extras are dropped.
    stored: dict[str, list[Block]] = {}
    for message in messages:
        for block in message["content"]:
            if block.get("type") == "tool_result":
                stored.setdefault(block["tool_use_id"], []).append(block)

    out: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        role = messages[index]["role"]
        content = _without_results(messages[index]["content"])
        index += 1
        if content:
            out.append({"role": role, "content": content})
        calls = [b["id"] for b in content if b.get("type") == "tool_use"]
        if not calls:
            continue
        answers = [stored[c].pop(0) if stored.get(c) else _missing(c) for c in calls]
        rest: list[Block] = []
        if index < len(messages) and messages[index]["role"] == "user":
            following = messages[index]["content"]
            position = {id(block): n for n, block in enumerate(following)}
            answers.sort(key=lambda block: position.get(id(block), len(following)))
            rest = _without_results(following)
            index += 1
        out.append({"role": "user", "content": [*answers, *rest]})

    if summary:
        # FR-2.8: everything before the compaction cutoff. No tool_result can be
        # in a first message, so the summary may lead it.
        block = {"type": "text", "text": f"[Summary of earlier conversation]\n{summary}"}
        if out and out[0]["role"] == "user":
            out[0]["content"] = [block, *out[0]["content"]]
        else:
            out.insert(0, _user(block))
    elif out and out[0]["role"] != "user":
        out.insert(0, _user({"type": "text", "text": _CONVERSATION_START}))
    if out and out[-1]["role"] != "user":
        # The API does not continue an assistant message.
        out.append(_user({"type": "text", "text": _CONTINUE}))
    return out


def _without_results(content: list[Block]) -> list[Block]:
    return [b for b in content if b.get("type") != "tool_result"]


def _user(block: Block) -> dict[str, Any]:
    return {"role": "user", "content": [block]}


def _missing(tool_use_id: str) -> Block:
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": _NO_RESULT,
        "is_error": True,
    }
