"""Conversation compaction pure functions (FR-2.8). No DB, no LLM."""

from typing import Any

from studio_api.agent.compaction import render_transcript, select_cutoff_index
from studio_api.models import Message, MessageRole


class TestSelectCutoffIndex:
    def test_none_when_at_or_under_the_keep_recent_budget(self) -> None:
        roles = ["user", "assistant", "user", "assistant"]
        assert select_cutoff_index(roles, keep_recent=4) is None
        assert select_cutoff_index(roles, keep_recent=10) is None

    def test_splits_cleanly_on_a_user_boundary(self) -> None:
        # 8 strictly-alternating messages, keep the most recent 4 verbatim.
        roles = ["user", "assistant", "user", "assistant", "user", "assistant", "user", "assistant"]
        assert select_cutoff_index(roles, keep_recent=4) == 3

    def test_advances_past_an_assistant_message_to_find_a_user_boundary(self) -> None:
        # keep_recent=2 naively lands the retained window's start on an
        # "assistant" message (index 3) — the real cutoff must move forward
        # to the next "user" message (index 4), shrinking the retained
        # window to 1 message rather than emitting an invalid boundary.
        roles = ["user", "assistant", "user", "assistant", "user"]
        assert select_cutoff_index(roles, keep_recent=2) == 3

    def test_none_when_no_user_boundary_is_left_to_land_on(self) -> None:
        # Only 2 messages total; nothing sensible to fold into a summary.
        assert select_cutoff_index(["user", "assistant"], keep_recent=1) is None

    def test_none_for_an_empty_conversation(self) -> None:
        assert select_cutoff_index([], keep_recent=10) is None


def _turns(*kinds: str) -> tuple[list[str], list[list[dict[str, Any]]]]:
    """"u" typed text, "c1" the assistant calling 1, "r1" its result."""
    roles, contents = [], []
    for kind in kinds:
        if kind[0] == "c":
            roles.append("assistant")
            contents.append([{"type": "tool_use", "id": kind[1:], "name": "t", "input": {}}])
        elif kind[0] == "r":
            roles.append("user")
            contents.append([{"type": "tool_result", "tool_use_id": kind[1:], "content": ""}])
        else:
            roles.append("user" if kind == "u" else "assistant")
            contents.append([{"type": "text", "text": kind}])
    return roles, contents


class TestCutoffKeepsToolPairs:
    def test_never_cuts_between_a_call_and_its_result(self) -> None:
        roles, contents = _turns("u", "c1", "r1", "c2", "r2", "c3", "r3", "a")
        for keep in range(1, len(roles)):
            cutoff = select_cutoff_index(roles, keep, contents)
            if cutoff is None:
                continue
            kept = contents[cutoff + 1 :]
            called = {b["id"] for c in kept for b in c if b["type"] == "tool_use"}
            answered = {b["tool_use_id"] for c in kept for b in c if b["type"] == "tool_result"}
            assert answered <= called, keep

    def test_moves_back_to_the_call_inside_a_long_tool_loop(self) -> None:
        roles, contents = _turns("u", "c1", "r1", "c2", "r2", "c3", "r3")
        # The naive window starts at r2; its call comes with it.
        assert select_cutoff_index(roles, 3, contents) == 2

    def test_a_result_stored_after_a_typed_message_brings_its_call_along(self) -> None:
        roles, contents = _turns("u", "a", "u", "c1", "u", "a", "r1")
        assert select_cutoff_index(roles, 3, contents) == 2

    def test_a_call_still_waiting_for_its_result_is_not_summarized(self) -> None:
        roles, contents = _turns("u", "a", "u", "c1", "u", "a", "u", "a")
        assert select_cutoff_index(roles, 2, contents) == 5
        assert select_cutoff_index(roles, 2, contents, open_calls={"1"}) == 2

    def test_a_call_that_will_never_be_answered_does_not_block(self) -> None:
        roles, contents = _turns("u", "c1", "u", "a", "u", "a")
        assert select_cutoff_index(roles, 2, contents) == 3


class TestRenderTranscript:
    def test_joins_text_blocks_labeled_by_role(self) -> None:
        messages = [
            Message(role=MessageRole.user, content=[{"type": "text", "text": "hello"}]),
            Message(role=MessageRole.assistant, content=[{"type": "text", "text": "hi there"}]),
        ]
        assert render_transcript(messages) == "user: hello\n\nassistant: hi there"

    def test_drops_tool_use_tool_result_and_thinking_blocks(self) -> None:
        messages = [
            Message(
                role=MessageRole.assistant,
                content=[
                    {"type": "thinking", "thinking": "let me check"},
                    {"type": "tool_use", "name": "list_runs", "input": {}, "id": "t1"},
                    {"type": "text", "text": "here are the runs"},
                ],
            ),
            Message(
                role=MessageRole.user,
                content=[{"type": "tool_result", "tool_use_id": "t1", "content": "[]"}],
            ),
        ]
        # The tool-result-only message contributes no text at all.
        assert render_transcript(messages) == "assistant: here are the runs"

    def test_multiple_text_blocks_in_one_message_join_within_its_line(self) -> None:
        messages = [
            Message(
                role=MessageRole.user,
                content=[
                    {"type": "text", "text": "part one"},
                    {"type": "text", "text": "part two"},
                ],
            ),
        ]
        assert render_transcript(messages) == "user: part one\npart two"

    def test_empty_input_is_empty_output(self) -> None:
        assert render_transcript([]) == ""
