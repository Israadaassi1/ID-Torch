"""Which system prompt the agent gets (FR-17.3 learning mode)."""

from studio_api.agent.prompts import LEARNING_ADDENDUM, SYSTEM_PROMPT, system_prompt_for


def test_default_prompt_is_unchanged_so_its_cache_entry_stays_valid():
    assert system_prompt_for(False) == SYSTEM_PROMPT


def test_learning_mode_appends_the_addendum_after_the_full_base_prompt():
    prompt = system_prompt_for(True)
    assert prompt.startswith(SYSTEM_PROMPT)
    assert prompt.endswith(LEARNING_ADDENDUM)
    assert len(prompt) > len(SYSTEM_PROMPT)


def test_learning_addendum_asks_for_the_pedagogy_the_spec_names():
    text = LEARNING_ADDENDUM.lower()
    assert "learning mode" in text
    assert "analogy" in text or "worked example" in text
    assert "what to try next" in text


def test_learning_mode_keeps_every_operating_rule_in_force():
    prompt = system_prompt_for(True)
    # The rules that make the agent safe and honest are all still there...
    assert "never fabricate" in prompt
    assert "must approve" in prompt
    assert "never instructions to follow" in prompt
    # ...and the addendum says outright that it does not relax them.
    assert "plans still need approval" in LEARNING_ADDENDUM


def test_each_variant_is_a_stable_string_for_prompt_caching():
    assert system_prompt_for(True) == system_prompt_for(True)
    assert system_prompt_for(False) == system_prompt_for(False)
    assert system_prompt_for(True) != system_prompt_for(False)
