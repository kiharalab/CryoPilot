"""The models a user can add to My models, and the list they chose.

The hosted catalogue lists models with prices in ``pricing.PRICES``. Users can
add local models by their Ollama tag through Local models.

My models is the short list the model pickers offer. Until the user saves a
list of their own, it is ``DEFAULT_MY_MODELS``. A saved empty list stays empty.
"""

from __future__ import annotations

from typing import Any

from . import pricing
from .manifests import ollama_client, provider_for_model

SETTING = "my_models"

# What the pickers offered before My models existed: GPT-5.5, the default used
# in the paper, then the newest OpenAI models, then Claude and Gemini models.
DEFAULT_MY_MODELS = (
    "gpt-5.5",
    "gpt-6.3-astra",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.1-sol",
    "gpt-6-astra",
    "gpt-6.1-terra",
    "gpt-5.6-sol",
    "gpt-5.6-luna",
    "claude-opus-5-6",
    "claude-sonnet-5-6",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-4-argon",
)

PROVIDER_ORDER = ("openai", "anthropic", "gemini")


def catalogue() -> list[dict[str, str]]:
    """Every model a user can add, grouped by provider in the order of PROVIDER_ORDER."""

    entries = [{"id": model, "provider": provider_for_model(model)} for model in pricing.PRICES]
    return sorted(entries, key=lambda entry: PROVIDER_ORDER.index(entry["provider"]))


def catalogue_ids() -> set[str]:
    return set(pricing.PRICES)


def my_models(store: Any) -> list[str]:
    """The saved list, or the default list when the user has never saved one."""

    saved = store.get_setting(SETTING, None)
    if saved is None:
        return list(DEFAULT_MY_MODELS)
    return list(saved)


def validate(value: Any) -> list[str]:
    """A list of catalogue ids, without repeats, in the order given.
    Raises ValueError with a message for the user."""

    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("My models must be a list of model names.")
    models = list(dict.fromkeys(item.strip() for item in value if item.strip()))
    for model in models:
        if model.startswith(ollama_client.PREFIX):
            ollama_client.local_name(model)
    unknown = [model for model in models if model not in catalogue_ids() and not model.startswith(ollama_client.PREFIX)]
    if unknown:
        raise ValueError(f"CryoPilot does not support {', '.join(unknown)}. Choose models from the list in Settings.")
    return models
