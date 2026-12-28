"""Structured questions from an app agent to the user.

In the app, the root agent may end its final answer with one fenced block:

    ```cryopilot-question
    {"prompt": "Which mask should I use?", "options": ["Tight", "Loose"]}
    ```

The drivers parse it with ``parse_question`` and send it on ``turn_end`` as
``question``. The transcript and the streamed answer keep the fence; clients
strip a valid trailing fence (``strip_question``) and show the question apart,
with the options as choices and a free-text reply always allowed.

A fence is valid only when all of these hold:
- it is the last thing in the answer (only whitespace may follow);
- it opens with a line of exactly ```` ```cryopilot-question ```` (spaces around it allowed);
- its body is one JSON object with a non-empty string ``prompt``
  (at most PROMPT_MAX characters after trimming) and an optional ``options``
  list of 0 to OPTIONS_MAX non-empty, distinct strings (each at most
  OPTION_MAX characters after trimming). Other keys are ignored.
Anything else is left as ordinary answer text and no question is sent.
"""

from __future__ import annotations

import json
import re

LANGUAGE = "cryopilot-question"
OPTIONS_MAX = 6
PROMPT_MAX = 2000
OPTION_MAX = 200

# The last fenced block: an opening line ```cryopilot-question, the body, a closing ``` and only
# whitespace after it. The body may not contain a fence line of its own.
_TRAILING_FENCE = re.compile(
    r"(?:^|\n)[ \t]*```" + re.escape(LANGUAGE) + r"[ \t]*\n(?P<body>(?:(?![ \t]*```).*\n)*?)[ \t]*```[ \t]*\s*\Z"
)

# Shown to the root agent in the app only; the CLI has no question UI.
INSTRUCTIONS = f"""
Questions to the user (app only): when your final answer to the user needs a decision or
information from them before you can continue, you may end that final answer with exactly
one fenced block in the language `{LANGUAGE}` holding one JSON object, and nothing after it:

```{LANGUAGE}
{{"prompt": "Which mask should I use for refinement?", "options": ["Tight mask from job J12", "Loose mask from job J15"]}}
```

`prompt` is the question in one or two sentences. `options` lists 0 to {OPTIONS_MAX} short,
distinct choices; the user can always type a free answer instead, so leave `options` empty for
an open question. The app shows the question with its choices and sends the reply as the next
message. Explain your reasoning above the block. Use it only in the final answer of a turn and
only when you really need the user's input, never in tool calls or in sub-agent (rlm) answers.
""".strip()


def _clean(value, limit):
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if value and len(value) <= limit else None


def parse_question(text) -> dict | None:
    """The question at the end of ``text`` as ``{"prompt", "options"}``, or None when there is no valid one."""

    match = _TRAILING_FENCE.search(str(text or ""))
    if match is None:
        return None
    try:
        data = json.loads(match.group("body"))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    prompt = _clean(data.get("prompt"), PROMPT_MAX)
    options = data.get("options", [])
    if prompt is None or not isinstance(options, list) or len(options) > OPTIONS_MAX:
        return None
    cleaned = [_clean(option, OPTION_MAX) for option in options]
    if None in cleaned or len(set(cleaned)) != len(cleaned):
        return None
    return {"prompt": prompt, "options": cleaned}


def strip_question(text) -> str:
    """``text`` without a valid trailing question fence (unchanged when there is none)."""

    text = str(text or "")
    if parse_question(text) is None:
        return text
    return text[: _TRAILING_FENCE.search(text).start()].rstrip()
