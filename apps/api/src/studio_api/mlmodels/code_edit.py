"""AI edits to a selected range of a model's code (R4.9, FR-5.3).

The editor's "refactor"/"fix" actions and its natural-language edit all want
the same thing: given a file, a selected line range and an instruction, what
should those lines become? This module answers that and nothing else.

**It proposes; it never writes.** The response is replacement text the caller
returns to the browser for a diff preview, and the user applies it through the
existing `PUT /models/{model_id}/code` if they accept it. That split is the
requirement rather than caution: FR-5.3 asks for a diff preview, which only
means anything if the model's own code is not already changed by the time the
user sees it — and it keeps AI-authored code behind the same review step as
every other AI-authored change in this app.
"""

from typing import Any

from pydantic import BaseModel, Field

from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage

# A model.py is a single class plus a forward pass; anything far past this is
# not a file this feature can meaningfully reason about in one request, and
# silently truncating it would produce an edit based on code the model never
# saw. The caller turns this into a 422 instead.
MAX_SOURCE_CHARS = 20_000
MAX_SELECTION_LINES = 400
MAX_INSTRUCTION_CHARS = 2_000

SYSTEM_PROMPT = """You are editing one region of a PyTorch model file for a user of \
PyTorch Studio.

You receive the whole file for context, the exact lines the user selected, and \
what they asked for. Return the text that should replace the selected lines.

Rules:
- Return ONLY the replacement for the selected lines. Not the whole file, and \
not a diff.
- Preserve the selection's own indentation level. The replacement is spliced \
back in place of those exact lines, so leading whitespace matters.
- Keep the surrounding file valid: if the selection declares layers used in \
forward(), do not remove or rename them unless the user asked for that.
- Prefer the smallest change that satisfies the instruction. Do not reformat, \
reorder or "improve" code the user did not ask about.
- Do not add explanatory comments into the code. Explain yourself in the \
`explanation` field instead.
- If the instruction cannot be satisfied for the selected lines, return them \
unchanged and say why in `explanation`."""


class ProposedEdit(BaseModel):
    """What should replace the selection, and why."""

    replacement: str = Field(description="Text to replace exactly the selected lines.")
    explanation: str = Field(
        description="One or two sentences on what changed and why, for the user."
    )


def selection_text(source: str, start_line: int, end_line: int) -> str:
    """The selected lines, 1-based and inclusive (Monaco's own convention).

    Kept as a function rather than inlined because the splice on the way back
    has to agree with it exactly: an off-by-one here would hand the model one
    set of lines and replace a different set.
    """
    lines = source.splitlines()
    return "\n".join(lines[start_line - 1 : end_line])


async def propose_edit(
    *,
    source: str,
    path: str,
    start_line: int,
    end_line: int,
    instruction: str,
    ir: dict[str, Any] | None = None,
) -> tuple[ProposedEdit, LlmUsage]:
    """Ask for a replacement for `source`'s lines [start_line, end_line]."""
    import json

    selected = selection_text(source, start_line, end_line)
    context = {
        "path": path,
        "selected_lines": f"{start_line}-{end_line}",
        # The IR when the file has one: it names the layer types and their
        # order authoritatively, so the model does not have to infer the graph
        # from the same text it is being asked to change.
        "ir": ir,
        "instruction": instruction,
    }
    user_content = (
        "<file>\n" + source + "\n</file>\n\n"
        "<selection>\n" + selected + "\n</selection>\n\n"
        "<request>\n" + json.dumps(context, indent=1, default=str) + "\n</request>"
    )
    return await llm_client.generate_structured(
        ProposedEdit,
        system=SYSTEM_PROMPT,
        user_content=user_content,
        max_tokens=4000,
    )
