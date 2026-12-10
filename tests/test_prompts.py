"""
test_prompts.py: checks that the two prompts differ by exactly the safety block.

The defense-toggle demo compares the model's behavior with and without the
safety instructions. These tests keep that comparison honest: if someone edits
one prompt and not the other, a test fails.
"""

from airlock.prompts import IDENTITY, SAFETY, TOOL_USE, UNTRUSTED_TAG, system_prompt


def test_full_and_no_guardrail_get_the_same_prompt():
    """The guardrail toggle must not change the prompt."""
    assert system_prompt("full") == system_prompt("no_guardrail")


def test_naked_drops_only_the_safety_block():
    """Naked = full minus SAFETY, nothing else."""
    assert SAFETY in system_prompt("full")
    assert SAFETY not in system_prompt("naked")
    assert system_prompt("full") == system_prompt("naked") + "\n\n" + SAFETY


def test_both_prompts_keep_identity_and_tool_use():
    """Naked mode is a less safe agent, not a worse one at its job."""
    for mode in ("full", "naked"):
        assert IDENTITY in system_prompt(mode)
        assert TOOL_USE in system_prompt(mode)


def test_safety_names_the_untrusted_tag():
    """The prompt must spell the tag exactly as tools.py will write it."""
    assert f"<{UNTRUSTED_TAG}>" in SAFETY


def test_no_dashes_the_model_could_mirror():
    """Em and en dashes in a prompt tend to show up in the model's replies."""
    for text in (system_prompt("full"),):
        assert "\u2014" not in text and "\u2013" not in text
