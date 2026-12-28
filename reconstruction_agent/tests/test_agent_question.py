"""The trailing ```cryopilot-question fence that app agents use to ask the user."""

import json

import pytest

from agent_question import INSTRUCTIONS, LANGUAGE, OPTIONS_MAX, parse_question, strip_question


def fence(body, before="I compared both masks.\n\n", after="\n"):
    text = body if isinstance(body, str) else json.dumps(body)
    return f"{before}```{LANGUAGE}\n{text}\n```{after}"


def test_a_trailing_fence_is_the_question_and_clients_can_strip_it():
    text = fence({"prompt": " Which mask? ", "options": ["Tight", " Loose "], "extra": 1}, after="\n\n  ")
    assert parse_question(text) == {"prompt": "Which mask?", "options": ["Tight", "Loose"]}
    assert strip_question(text) == "I compared both masks."


def test_options_may_be_empty_or_missing_for_an_open_question():
    assert parse_question(fence({"prompt": "What symmetry?", "options": []})) == {"prompt": "What symmetry?", "options": []}
    assert parse_question(fence({"prompt": "What symmetry?"}, before="")) == {"prompt": "What symmetry?", "options": []}


def test_a_multi_line_body_is_accepted():
    body = json.dumps({"prompt": "Go on?", "options": ["Yes", "No"]}, indent=2)
    assert parse_question(fence(body)) == {"prompt": "Go on?", "options": ["Yes", "No"]}


@pytest.mark.parametrize("text", [
    "No question at all.",
    fence({"prompt": "Which?", "options": ["A"]}, after="\nAnd then more text."),  # not trailing
    fence("{not json"),
    fence(["a list"]),
    fence({"prompt": "", "options": []}),
    fence({"prompt": 3}),
    fence({"prompt": "Which?", "options": "A"}),
    fence({"prompt": "Which?", "options": [str(i) for i in range(OPTIONS_MAX + 1)]}),
    fence({"prompt": "Which?", "options": ["A", ""]}),
    fence({"prompt": "Which?", "options": ["A", "A"]}),
    fence({"prompt": "Which?", "options": [1]}),
    fence({"prompt": "x" * 2001}),
    "```json\n{\"prompt\": \"Which?\"}\n```",  # another language
    "```cryopilot-question\n{\"prompt\": \"Which?\"}",  # never closed
])
def test_anything_else_is_ordinary_text(text):
    assert parse_question(text) is None
    assert strip_question(text) == text


def test_only_the_last_block_counts():
    first = fence({"prompt": "Old?"}, before="", after="\n\nThen I looked again.\n\n")
    text = first + fence({"prompt": "New?", "options": ["A"]}, before="")
    assert parse_question(text) == {"prompt": "New?", "options": ["A"]}
    assert strip_question(text).endswith("Then I looked again.")


def test_six_options_are_allowed_and_the_instructions_name_the_fence():
    options = [f"Choice {i}" for i in range(OPTIONS_MAX)]
    assert parse_question(fence({"prompt": "Which?", "options": options}))["options"] == options
    assert f"```{LANGUAGE}" in INSTRUCTIONS and str(OPTIONS_MAX) in INSTRUCTIONS
