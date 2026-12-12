from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gemmi
import numpy as np
from PIL import Image

import modeling_env
import tools
from map_utils import write_mrc
from test_daq import make_structure


class MapToolTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.hooks = modeling_env.EnvHooks()
        self.env = modeling_env.build_environment(root=self.root, workspace=self.root, hooks=self.hooks)

    def _overlay_fixture(self):
        structure = make_structure()
        del structure[1]
        structure.make_mmcif_document().write_file(str(self.root / "model.cif"))
        z, y, x = np.indices((24, 24, 24))
        density = np.exp(-((x - 8) ** 2 + (y - 8) ** 2 + (z - 8) ** 2) / 20)
        write_mrc(self.root / "map.mrc", density.astype(np.float32), (-8, -8, -8), (1, 1, 1))

    def test_overlay_renders_three_slab_images_without_opengl(self):
        self._overlay_fixture()
        with patch.object(tools.process_group, "run", side_effect=AssertionError("no subprocess")):
            result = self.env["render_map_model"]("model.cif", "map.mrc", .2, output_dir="views", color_by_bfactor=True)

        self.assertIn("red -1.5", result["DAQ_scale"])
        self.assertEqual(len(result["images"]), 3)
        self.assertEqual(len(result.images), 3)
        self.assertEqual(result["images"][0], "views/overlay_front.png")
        for path in result.images:
            with Image.open(path) as image:
                self.assertLess(np.array(image.convert("L")).mean(), 254.9)

    def test_overlay_rejects_empty_or_unsupported_selection(self):
        self._overlay_fixture()
        for selection, message in (("chain ZZ", "Focus selection is empty"), ("name CA", "Unsupported selection")):
            with self.assertRaisesRegex(Exception, message):
                self.env["render_map_model"]("model.cif", "map.mrc", .2, output_dir="views", selection=selection)

    def test_contour_views_report_components_per_level(self):
        self._overlay_fixture()
        with patch.object(tools.process_group, "run", side_effect=AssertionError("no subprocess")):
            result = self.env["render_map_views"]("map.mrc", .3, output_dir="contour")

        self.assertEqual([round(v, 3) for v in result["levels"]], [.24, .3, .36])
        self.assertEqual([s["components"] for s in result["component_stats"]], [1, 1, 1])
        self.assertTrue((self.root / result["image"]).exists())
        self.assertEqual(len(result.images), 1)

    def test_map_info_finds_the_knee_of_a_noisy_blob(self):
        rng = np.random.default_rng(0)
        z, y, x = np.indices((48, 48, 48))
        blob = np.exp(-((x - 24) ** 2 + (y - 24) ** 2 + (z - 24) ** 2) / (2 * 6 ** 2))
        density = (blob + rng.normal(0, 0.05, blob.shape)).astype(np.float32)
        write_mrc(self.root / "noisy.mrc", density, (0, 0, 0), (1.2, 1.2, 1.2))

        result = self.env["map_info"]("noisy.mrc", plot_path="curve/area.png")

        self.assertEqual(result["grid"], [48, 48, 48])
        self.assertEqual(result["voxel_size"], [1.2, 1.2, 1.2])
        curve = result["contour_curve"]
        self.assertEqual(len(curve["levels"]), 40)
        self.assertEqual(len(curve["surface_area_A2"]), 40)
        # The noise is gone above about 3 standard deviations of the background.
        self.assertGreater(result["suggested_contour"], 0.1)
        self.assertLess(result["suggested_contour"], 0.6)
        self.assertTrue((self.root / "curve" / "area.png").exists())
        self.assertEqual(len(result.images), 1)
        self.assertIn("suggested contour", str(result))

    def test_flip_map_default_path_and_refusal_to_overwrite(self):
        self._overlay_fixture()

        result = self.env["flip_map"]("map.mrc")

        self.assertEqual(result["map_path"], "outputs/maps/map_flipz.mrc")
        self.assertTrue((self.root / "outputs" / "maps" / "map_flipz.reflection.json").exists())
        with self.assertRaises(modeling_env.ToolError):
            self.env["flip_map"]("map.mrc", "map.mrc")

    @unittest.skipUnless(os.environ.get("CRYOPILOT_TEST_QSCORE") == "1", "optional installed QScore smoke test")
    def test_installed_qscore_scores_aligned_density_and_marks_missing_atoms(self):
        structure = make_structure()
        del structure[1]
        # A third residue lies outside the map and must stay explicitly unscored.
        outside = structure[0][0][0].clone()
        outside.seqid = gemmi.SeqId(99, " ")
        outside[0].pos = gemmi.Position(100, 100, 100)
        structure[0][0].add_residue(outside)
        structure.make_mmcif_document().write_file(str(self.root / "model.cif"))
        z, y, x = np.indices((33, 33, 43)) * .5 - 8
        density = sum(np.exp(-((x - center) ** 2 + y ** 2 + z ** 2) / (2 * .6 ** 2)) for center in (0, 5))
        write_mrc(self.root / "map.mrc", density.astype(np.float32), (-8, -8, -8), (.5, .5, .5))

        result = self.env["run_qscore"]("model.cif", "map.mrc", "q")

        self.assertEqual(result["scored_atoms"], 2)
        self.assertGreater(result["mean_qscore"], .95)
        with (self.root / result["score_table"]).open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[2]["qscore"], "")

    def test_daq_tool_exposes_candidates_without_averaging(self):
        (self.root / "model.cif").write_text("fixture")
        (self.root / "map.mrc").touch()

        def fake_run(command, **kwargs):
            self.assertEqual(command[command.index("--half-window") + 1], "0")
            self.assertEqual(command[command.index("--candidate-index") + 1], "2")
            self.assertEqual(command[command.index("--stride") + 1], "1")
            self.assertEqual(command[command.index("--max-points") + 1], "0")
            self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
            image = self.root / "scores" / "plot.png"
            Image.new("RGB", (5, 5), "white").save(image)
            result = {"ok": True, "candidates": [{"candidate_index": 2, "scorePlot": str(image),
                                                  "scoreTable": str(self.root / "scores" / "daq_scores.csv"),
                                                  "summary": {"aa": {"mean": 0.4, "count": 10, "finite": 9}},
                                                  "coverage": {"scored": 9, "total": 10}}]}
            return SimpleNamespace(returncode=0, stdout="progress\n" + json.dumps(result), stderr="")

        with patch.dict(os.environ, {"OPENAI_API_KEY": "not-a-real-secret"}), \
                patch.object(tools.process_group, "run", side_effect=fake_run):
            result = self.env["run_daq"]("model.cif", "map.mrc", output_dir="scores", candidate_index=2)

        self.assertEqual(result["candidates"][0]["candidate_index"], 2)
        self.assertEqual(result["candidates"][0]["scoreTable"], "scores/daq_scores.csv")
        self.assertEqual(len(result.images), 1)
        self.assertIn("9 of 10 residues scored", str(result))

    def test_daq_failure_raises_with_the_reason(self):
        (self.root / "model.cif").write_text("fixture")
        (self.root / "map.mrc").touch()
        reply = SimpleNamespace(returncode=1, stdout=json.dumps({"ok": False, "error": "no atoms"}), stderr="")
        with patch.object(tools.process_group, "run", return_value=reply):
            with self.assertRaisesRegex(modeling_env.ToolError, "no atoms"):
                self.env["run_daq"]("model.cif", "map.mrc")


if __name__ == "__main__":
    unittest.main()
