from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reconstruction_agent"))

import agent_models
from agent_models import agent_model, api_key_name
from claude_model import ClaudeModel
from gemini_model import GeminiModel


class ChoosingTheModelTests(unittest.TestCase):
    def test_a_claude_name_selects_claude_and_its_key(self):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "made-up"}), patch.object(
            agent_models, "set_tracing_disabled"
        ) as tracing:
            model = agent_model("claude-opus-5-5")
        self.assertIsInstance(model, ClaudeModel)
        tracing.assert_called_once_with(True)
        self.assertEqual(api_key_name("claude-opus-5-5"), "ANTHROPIC_API_KEY")

    def test_a_gemini_name_selects_gemini_and_its_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "made-up"}), patch.object(
            agent_models, "set_tracing_disabled"
        ) as tracing:
            model = agent_model("gemini-4-neon")
        self.assertIsInstance(model, GeminiModel)
        self.assertEqual(model.name, "gemini-4-neon")
        tracing.assert_called_once_with(True)
        self.assertEqual(api_key_name("gemini-4-neon"), "GEMINI_API_KEY")

    def test_other_names_stay_with_openai(self):
        with patch.object(agent_models, "set_tracing_disabled") as tracing:
            self.assertEqual(agent_model("gpt-5.5"), "gpt-5.5")
        tracing.assert_not_called()
        self.assertEqual(api_key_name("gpt-5.5"), "OPENAI_API_KEY")


if __name__ == "__main__":
    unittest.main()
