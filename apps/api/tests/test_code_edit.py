"""AI code-selection edits (R4.9, FR-5.3).

Pure tests: the selection/splice arithmetic and the prompt's payload, with no
DB, no storage and no model call. The endpoint's own role gating and quota
path need Postgres and live in test_mlmodels.py's style instead.

What is worth pinning here is the line arithmetic. The selection handed to the
model and the range the caller later replaces must agree exactly; an off-by-one
would produce an edit that reads one set of lines and overwrites a different
set, which no amount of prompt quality would save.
"""

import pytest

from studio_api.mlmodels.code_edit import (
    MAX_INSTRUCTION_CHARS,
    MAX_SELECTION_LINES,
    MAX_SOURCE_CHARS,
    ProposedEdit,
    propose_edit,
    selection_text,
)

SOURCE = "\n".join(
    [
        "import torch.nn as nn",  # 1
        "",  # 2
        "",  # 3
        "class Net(nn.Module):",  # 4
        "    def __init__(self):",  # 5
        "        super().__init__()",  # 6
        "        self.conv = nn.Conv2d(3, 16, kernel_size=3)",  # 7
        "        self.head = nn.Linear(16, 2)",  # 8
        "",  # 9
        "    def forward(self, x):",  # 10
        "        x = self.conv(x)",  # 11
        "        return self.head(x.flatten(1))",  # 12
    ]
)


def test_selection_is_one_based_and_inclusive() -> None:
    """Monaco's own convention, and the one the splice assumes."""
    assert selection_text(SOURCE, 1, 1) == "import torch.nn as nn"
    assert selection_text(SOURCE, 7, 7) == "        self.conv = nn.Conv2d(3, 16, kernel_size=3)"
    assert selection_text(SOURCE, 7, 8) == (
        "        self.conv = nn.Conv2d(3, 16, kernel_size=3)\n"
        "        self.head = nn.Linear(16, 2)"
    )
    # The last line is reachable: an exclusive end would silently drop it.
    assert selection_text(SOURCE, 12, 12) == "        return self.head(x.flatten(1))"


def test_selection_preserves_indentation() -> None:
    """The replacement is spliced back in place of these exact lines, so the
    leading whitespace is part of what the model must be shown."""
    assert selection_text(SOURCE, 7, 7).startswith("        ")


def test_selection_round_trips_through_a_splice() -> None:
    """The property that actually matters: replacing the selected range with
    the selection itself must reproduce the file byte for byte."""
    lines = SOURCE.splitlines()
    for start in range(1, len(lines) + 1):
        for end in range(start, len(lines) + 1):
            selected = selection_text(SOURCE, start, end)
            spliced = lines[: start - 1] + selected.split("\n") + lines[end:]
            assert "\n".join(spliced) == SOURCE, f"{start}-{end}"


async def test_prompt_carries_the_file_the_selection_and_the_instruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model has to see all three. Sending the selection alone would make
    it guess at the surrounding class; sending only the file would leave it
    guessing which part to change."""
    from studio_api.agent import llm_client
    from studio_api.agent.llm_client import LlmUsage

    captured: dict[str, object] = {}

    async def fake_generate(
        model_cls: type, *, system: str, user_content: str, **kwargs: object
    ) -> tuple[object, LlmUsage]:
        captured["system"] = system
        captured["user_content"] = user_content
        captured["max_tokens"] = kwargs.get("max_tokens")
        return (
            ProposedEdit(replacement="        self.conv = nn.Conv2d(3, 32, kernel_size=3)",
                         explanation="Widened the conv."),
            LlmUsage(
                model="test", input_tokens=1, output_tokens=1,
                cache_read_tokens=0, cache_write_tokens=0,
            ),
        )

    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    proposal, _usage = await propose_edit(
        source=SOURCE,
        path="model.py",
        start_line=7,
        end_line=7,
        instruction="use 32 filters",
        ir={"nodes": [{"type": "Conv2d"}]},
    )

    assert proposal.replacement.endswith("kernel_size=3)")
    content = str(captured["user_content"])
    # The whole file, for context.
    assert "class Net(nn.Module):" in content
    # The selection, called out separately rather than left to be inferred.
    assert "<selection>" in content
    assert "self.conv = nn.Conv2d(3, 16, kernel_size=3)" in content
    # The instruction and the authoritative layer list.
    assert "use 32 filters" in content
    assert "Conv2d" in content
    assert "7-7" in content


def test_prompt_forbids_whole_file_and_diff_replies() -> None:
    """The caller splices the response in verbatim, so a whole-file or diff
    reply would corrupt the file rather than merely disappoint."""
    from studio_api.mlmodels.code_edit import SYSTEM_PROMPT

    lowered = SYSTEM_PROMPT.lower()
    assert "only the replacement" in lowered
    assert "not a diff" in lowered
    assert "indentation" in lowered


def test_caps_are_set_to_sane_values() -> None:
    """Guards against a future edit quietly removing a bound: an uncapped
    source would send an arbitrarily large file on every keystroke-driven
    request, and an uncapped selection defeats the point of a *selection*."""
    assert 0 < MAX_SELECTION_LINES <= 1000
    assert 0 < MAX_INSTRUCTION_CHARS <= 10_000
    assert 0 < MAX_SOURCE_CHARS <= 200_000
