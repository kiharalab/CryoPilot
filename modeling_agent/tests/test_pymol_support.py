from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import modeling_env
import tools


class PyMOLLaunchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="pymol test ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def executable(self, name: str, contents: str) -> Path:
        path = self.root / name
        path.write_text(contents)
        path.chmod(0o755)
        return path

    def test_interactive_wrapper_resolves_noninteractive_module_executable(self):
        wrapper = self.executable("wrapper", "#!/bin/bash -i\nmodule load pymol\n")
        binary = self.executable("binary", "#!/bin/bash\nexit 0\n")
        with patch.dict(os.environ, {"PYMOL_EXECUTABLE": "", "PYMOL_EXE": ""}), \
             patch.object(tools.shutil, "which", return_value=str(wrapper)), \
             patch.object(tools.process_group, "run", return_value=SimpleNamespace(
                 returncode=0, stdout=f"module banner\n{binary}\n", stderr=""
             )) as launched:
            self.assertEqual(tools._pymol_executable(), str(binary))

        self.assertEqual(launched.call_args.args[0][:2], ["/bin/bash", "-lc"])
        self.assertIn("module load pymol", launched.call_args.args[0][2])

    def test_direct_executable_skips_module_lookup(self):
        binary = self.executable("binary", "#!/bin/bash\nexit 0\n")
        with patch.dict(os.environ, {"PYMOL_EXECUTABLE": "", "PYMOL_EXE": ""}), \
             patch.object(tools.shutil, "which", return_value=str(binary)), \
             patch.object(tools.process_group, "run", side_effect=AssertionError("unexpected module lookup")):
            self.assertEqual(tools._pymol_executable(), str(binary))

    def test_configured_interactive_wrapper_is_rejected(self):
        wrapper = self.executable("wrapper", "#!/bin/bash -i\nexit 0\n")
        with patch.dict(os.environ, {"PYMOL_EXECUTABLE": str(wrapper)}):
            with self.assertRaisesRegex(RuntimeError, "interactive Bash"):
                tools._pymol_executable()

    def test_missing_module_fails_without_running_interactive_wrapper(self):
        wrapper = self.executable("wrapper", "#!/bin/bash -i\nexit 0\n")
        with patch.dict(os.environ, {"PYMOL_EXECUTABLE": "", "PYMOL_EXE": ""}), \
             patch.object(tools.shutil, "which", return_value=str(wrapper)), \
             patch.object(tools.process_group, "run", return_value=SimpleNamespace(
                 returncode=1, stdout="", stderr="module not found"
             )):
            with self.assertRaisesRegex(RuntimeError, "noninteractive PyMOL"):
                tools._pymol_executable()

    def test_render_pdb_uses_isolated_noninteractive_launcher(self):
        (self.root / "model.pdb").write_text("MODEL\nENDMDL\n")

        def fake_run(command, **kwargs):
            self.assertEqual(command[:4], ["/path/to/pymol", "-cq", "-d", "set max_threads, 2"])
            self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
            Image.new("RGBA", (5, 5), (255, 0, 0, 0)).save(self.root / "render.png")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        env = modeling_env.build_environment(root=self.root, workspace=self.root, hooks=modeling_env.EnvHooks())
        with patch.dict(os.environ, {"OPENAI_API_KEY": "not-a-real-secret", "CRYOPILOT_PYMOL_THREADS": "2"}), \
             patch.object(tools, "_pymol_executable", return_value="/path/to/pymol"), \
             patch.object(tools.process_group, "run", side_effect=fake_run):
            result = env["render_pdb"]("model.pdb", "render.png")

        self.assertEqual(result["image"], "render.png")
        self.assertEqual(len(result.images), 1)
        with Image.open(self.root / "render.png") as image:
            self.assertEqual(image.mode, "RGB")   # transparency is flattened onto white

if __name__ == "__main__":
    unittest.main()
