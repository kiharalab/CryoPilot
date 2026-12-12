from __future__ import annotations

import os
import shlex
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import modeling_env
import tools


class ShellTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspace = self.root / "work"
        self.workspace.mkdir()
        # Keep tests independent of the host's PyMOL/ChimeraX modules.
        self.launchers = self.root / "launchers"
        self.launchers.mkdir()
        patcher = patch.object(tools, "_LAUNCHER_DIRECTORY", self.launchers)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.env = modeling_env.build_environment(root=self.root, workspace=self.workspace,
                                                  hooks=modeling_env.EnvHooks())

    def test_returns_stdout_stderr_and_exit_code(self):
        result = self.env["sh"]("printf 'hello'; printf 'warning' >&2; exit 7")

        self.assertEqual(result["returncode"], 7)
        self.assertFalse(result["timed_out"])
        self.assertEqual(result["stdout"], "hello")
        self.assertEqual(result["stderr"], "warning")
        self.assertIn("exit code 7", str(result))
        self.assertIn("warning", str(result))

    def test_runs_in_the_workspace(self):
        result = self.env["sh"]("pwd")

        self.assertEqual(Path(result["stdout"].strip()).resolve(), self.workspace)

    def test_scrubs_credentials_from_subprocess_environment(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "do-not-expose", "CRYOZETA_PASSWORD": "do-not-expose",
                                     "SSH_AUTH_SOCK": "/tmp/agent", "BASH_TOOL_VISIBLE": "visible"}):
            result = self.env["sh"]('printf "%s|%s|%s|%s" "${OPENAI_API_KEY-unset}" "${CRYOZETA_PASSWORD-unset}" '
                                    '"${SSH_AUTH_SOCK-unset}" "$BASH_TOOL_VISIBLE"')

        self.assertEqual(result["stdout"], "unset|unset|unset|visible")

    def test_runs_detached_from_terminal_in_new_session(self):
        result = self.env["sh"]('if [ -t 0 ]; then echo tty; else echo no-tty; fi; '
                                f'{shlex.quote(sys.executable)} -c "import os; print(os.getsid(0))"')

        tty, session = result["stdout"].split()
        self.assertEqual(tty, "no-tty")
        self.assertNotEqual(int(session), os.getsid(0))

    def test_timeout_kills_background_children(self):
        started = time.monotonic()
        result = self.env["sh"]("echo started; sleep 30 & sleep 30", timeout=1)

        self.assertTrue(result["timed_out"])
        self.assertIsNone(result["returncode"])
        self.assertIn("started", result["stdout"])
        self.assertLess(time.monotonic() - started, 10)

    def test_long_output_keeps_its_head_and_tail(self):
        result = self.env["sh"](f"{shlex.quote(sys.executable)} -c \"print('a' * 20000 + 'END')\"")

        self.assertLess(len(result["stdout"]), 13_000)
        self.assertTrue(result["stdout"].rstrip().endswith("END"))
        self.assertIn("characters clipped", result["stdout"])

    def test_bare_pymol_uses_noninteractive_executable(self):
        binary = self.launchers / "real pymol"
        binary.write_text('#!/bin/sh\necho "real:$*"\n')
        binary.chmod(0o755)
        with patch.dict(os.environ, {"CRYOPILOT_PYMOL_THREADS": "4"}), \
             patch.object(tools, "_LAUNCHER_DIRECTORY", None), \
             patch.object(tools, "_pymol_executable", return_value=str(binary)), \
             patch.object(tools, "_chimerax_executable", side_effect=RuntimeError("absent")):
            result = self.env["sh"]("pymol -cq 'a b'")
            launchers = tools._LAUNCHER_DIRECTORY
        self.addCleanup(shutil.rmtree, launchers)

        self.assertEqual(result["stdout"], "real:-d set max_threads, 4 -cq a b\n")
        self.assertEqual(sorted(path.name for path in launchers.iterdir()), ["pymol"])

    def test_empty_command_is_refused(self):
        with self.assertRaises(modeling_env.ToolError):
            self.env["sh"]("   ")


if __name__ == "__main__":
    unittest.main()
