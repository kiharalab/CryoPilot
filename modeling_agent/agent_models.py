"""The model the modeling agent runs on, chosen by its name.

An OpenAI model runs through the Agents SDK's own client. A ``claude-…`` name
selects ``ClaudeModel`` and a ``gemini-…`` name ``GeminiModel``.
"""

from __future__ import annotations

from agents import set_tracing_disabled
from agents.models.interface import Model

from claude_model import ClaudeModel
from gemini_model import GeminiModel
from llm_client import API_KEY_NAMES, provider_for_model

MODELS = {"anthropic": ClaudeModel, "gemini": GeminiModel}


def agent_model(name: str) -> str | Model:
    """The model to give an Agent: the name for OpenAI, a model object for Claude and Gemini."""

    model = MODELS.get(provider_for_model(name))
    if model is None:
        return name
    # The SDK exports its traces to OpenAI; a Claude or Gemini conversation stays out of them.
    set_tracing_disabled(True)
    return model(name)


def api_key_name(name: str) -> str:
    """The environment variable that holds the API key for this model."""

    return API_KEY_NAMES[provider_for_model(name)]
