from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gemmi
import numpy as np

import tools
import vesper_align
from map_utils import read_mrc, write_mrc, flip_map_copy
from test_daq import make_structure


ROTATION = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
FIT = {"ok": True, "version": "0.31.6", "backend": "cpu", "device": "cpu", "rotations": 4,
       "poses": [{"rotation": ROTATION, "translation": [10, -3, 4], "score": 100, "normalized_score": 2}]}


class VesperTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.model = self.root / "models.cif"
        make_structure().make_mmcif_document().write_file(str(self.model))
        write_mrc(self.root / "map.mrc", np.ones((3, 3, 3)), (10, 20, 30), (2, 2, 2))

    def simulate(self, model, output, resolution):
        selected = gemmi.read_structure(str(model))
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].num, 22)
        write_mrc(output, np.ones((3, 3, 3)), (0, 0, 0), (1, 1, 1))

    def fit(self, **kwargs):
        params = dict(resolution=3, contour=.1, candidate_index=2, grid_spacing=2,
                      angular_step=30, top_n=2, bandwidth=4, cores=2,
                      simulate=self.simulate, search=lambda config: FIT)
        params.update(kwargs)
        return vesper_align.align(self.model, self.root / "map.mrc", self.root / "fit", **params)

    def test_transform_applies_in_physical_coordinates_and_preserves_source(self):
        before = self.model.read_bytes()
        def fake_search(config):
            self.assertEqual(config["grid_spacing"], 2)
            self.assertTrue(Path(config["fit_map_path"]).is_file())
            data, origin, step = read_mrc(Path(config["map_path"]))
            self.assertEqual(data.shape, (5, 5, 5))
            self.assertEqual(origin, (10, 20, 30))
            self.assertEqual(step, (1, 1, 1))
            return FIT
        result = self.fit(search=fake_search)
        fitted = gemmi.read_structure(result["aligned_model"])
        xyz = [[a.pos.x, a.pos.y, a.pos.z] for c in fitted[0] for r in c for a in r]
        np.testing.assert_allclose(xyz, [[10, 7, 4], [10, 12, 4]])
        self.assertFalse(result["model_handedness_changed"])
        self.assertEqual(self.model.read_bytes(), before)
        self.assertTrue(Path(result["result_path"]).exists())
        self.assertEqual((result["aligner"], result["aligner_version"], result["backend"]), ("VESPER", "0.31.6", "cpu"))
        self.assertEqual(result["placements"][0]["zscore"], 2)

    def test_stale_result_not_accepted_after_empty_success(self):
        (self.root / "fit").mkdir()
        (self.root / "fit/fit_result.json").write_text('{"ok": true}')
        with self.assertRaisesRegex(RuntimeError, "no valid fitted transforms"):
            self.fit(search=lambda config: {"ok": True, "poses": []})

    def test_reflection_and_nonrigid_transform_rejected(self):
        for matrix in ([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], [[2, 0, 0], [0, 1, 0], [0, 0, 1]]):
            with self.assertRaisesRegex(ValueError, "chirality"):
                vesper_align.parse_fits(dict(FIT, poses=[dict(FIT["poses"][0], rotation=matrix)]))

    def test_invalid_candidate_and_parameters(self):
        with self.assertRaisesRegex(ValueError, "candidate_index"):
            self.fit(candidate_index=3)
        with self.assertRaisesRegex(ValueError, "positive"):
            self.fit(resolution=-1)

    def test_no_overwrite_of_source_model(self):
        self.model = self.root / "fit/aligned_model.cif"
        self.model.parent.mkdir()
        make_structure().make_mmcif_document().write_file(str(self.model))
        before = self.model.read_bytes()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.fit()
        self.assertEqual(self.model.read_bytes(), before)

    def test_fit_script_runs_vespers_method_and_reports_poses(self):
        import sys
        import vesper_fit
        calls = []
        def fake_fit(reference, target, **options):
            calls.append((reference, target, options))
            return SimpleNamespace(matrices=np.array([np.eye(3)]), translations=np.array([[1.0, 2.0, 3.0]]),
                                   scores=np.array([7.0], dtype=np.float32), preliminary=(3.0, 2.0),
                                   backend="cuda", device="RTX A400", rotations=4096)
        core = SimpleNamespace(backends=lambda: "cuda 13.5 sm_75+sm_120, vulkan, cpu",
                               devices=lambda name: ["RTX A400"] if name == "cuda" else [])
        package = SimpleNamespace(__version__="0.31.6", fit=fake_fit, _core=core)
        with patch.dict(sys.modules, {"vesper": package, "vesper._core": core}):
            found = vesper_fit.fit({"map_path": "a.mrc", "fit_map_path": "b.mrc", "contour": .1,
                                         "grid_spacing": 2, "angular_step": 30, "top_n": 5,
                                         "bandwidth": 4, "cores": 3})
            status = vesper_fit.status()
        self.assertEqual(calls[0][:2], ("a.mrc", "b.mrc"))
        self.assertEqual({key: calls[0][2][key] for key in ("method", "mode", "threshold1", "threshold2", "threads")},
                         {"method": "original", "mode": "V", "threshold1": .1, "threshold2": 0.0, "threads": 3})
        self.assertEqual(found["poses"], [{"rotation": np.eye(3).tolist(), "translation": [1.0, 2.0, 3.0],
                                           "score": 7.0, "normalized_score": 2.0}])
        self.assertEqual((found["backend"], found["version"]), ("cuda", "0.31.6"))
        self.assertEqual(status, {"ok": True, "version": "0.31.6", "backends": ["cuda", "vulkan", "cpu"],
                                  "gpus": {"cuda": ["RTX A400"], "vulkan": []}})
        self.assertEqual(vesper_align.parse_fits(found)[0]["rotation_translation_matrix"][0], [1.0, 0.0, 0.0, 1.0])
        self.assertEqual(vesper_align.describe(status), "CUDA on RTX A400")

    def test_describe_names_the_gpus_vesper_uses(self):
        describe = vesper_align.describe
        self.assertEqual(describe({"backends": ["cuda", "vulkan", "cpu"], "gpus": {"cuda": [], "vulkan": ["llvmpipe (LLVM 21) [software]"]}}),
                         "CPU (no usable GPU)")
        self.assertEqual(describe({"backends": ["cuda", "vulkan", "cpu"], "gpus": {"cuda": [], "vulkan": ["AMD Radeon", "AMD Radeon"]}}),
                         "Vulkan on AMD Radeon")
        self.assertEqual(describe({"backends": ["metal", "cpu"], "gpus": {}}), "Metal")

    def test_fit_runs_in_its_own_process_and_reports_its_failures(self):
        import subprocess
        commands = []
        def fake_run(command, **kwargs):
            commands.append(command)
            self.assertTrue(kwargs["start_new_session"])
            config = json.loads(Path(command[2]).read_text())
            self.assertEqual(config["top_n"], 2)
            return subprocess.CompletedProcess(command, 0, stdout="log line\n" + json.dumps(FIT), stderr="")
        with patch.object(vesper_align.subprocess, "run", fake_run):
            result = self.fit(search=vesper_align.run_fit)
        self.assertEqual(commands[0][:2], [sys.executable, str(vesper_align.FIT_SCRIPT)])
        self.assertEqual(result["dot_score"], 100)
        failures = [
            (subprocess.CompletedProcess([], 1, stdout=json.dumps({"ok": False, "error": "VesperError: no GPU"}), stderr=""),
             "VESPER failed: VesperError: no GPU"),
            (subprocess.CompletedProcess([], -11, stdout="", stderr="Segmentation fault"),
             r"VESPER stopped \(exit code -11\): Segmentation fault"),
        ]
        for completed, message in failures:
            with patch.object(vesper_align.subprocess, "run", lambda command, **kwargs: completed):
                with self.assertRaisesRegex(RuntimeError, message):
                    vesper_align.status()

    def test_fit_script_prints_an_error_as_json(self):
        import contextlib
        import io
        import vesper_fit
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = vesper_fit.main(["a", "b"])
        self.assertEqual(code, 1)
        self.assertIn("usage", json.loads(output.getvalue())["error"])

    @unittest.skipUnless(os.environ.get("CRYOPILOT_TEST_VESPER") == "1", "optional VESPER and ChimeraX smoke test")
    def test_installed_vesper_recovers_rotated_translated_model(self):
        structure = gemmi.Structure()
        model, chain = gemmi.Model(1), gemmi.Chain("A")
        points = np.array([[0, 0, 0], [5, 0, 0], [0, 8, 0], [1, 2, 11]], dtype=float)
        for i, point in enumerate(points):
            residue = gemmi.Residue()
            residue.name, residue.seqid = "ALA", gemmi.SeqId(i + 1, " ")
            atom = gemmi.Atom()
            atom.name, atom.element, atom.pos = "CA", gemmi.Element("C"), gemmi.Position(*point)
            residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
        structure.add_model(model)
        structure.make_mmcif_document().write_file(str(self.model))
        expected = vesper_align.parse_fits(FIT)[0]["rotation_translation_matrix"]
        target = vesper_align.transformed_structure(structure, expected)
        target.make_mmcif_document().write_file(str(self.root / "target.cif"))
        tools._simulate_model_map(self.root / "target.cif", self.root / "map.mrc", 3)
        # Keep every plausible placement inside the test volume, so the wrong
        # hand is scored in empty density instead of losing out-of-bounds atoms.
        density, origin, step = read_mrc(self.root / "map.mrc")
        write_mrc(self.root / "map.mrc", np.pad(density, 12),
                  tuple(o - 12 * s for o, s in zip(origin, step)), step)
        result = self.fit(candidate_index=1, simulate=tools._simulate_model_map,
                          grid_spacing=1, angular_step=90, top_n=3, bandwidth=2, contour=.01,
                          search=vesper_align.run_fit)
        fitted = gemmi.read_structure(result["aligned_model"])
        actual = np.array([[a.pos.x, a.pos.y, a.pos.z] for c in fitted[0] for r in c for a in r])
        target_xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for c in target[0] for r in c for a in r])
        self.assertLess(np.sqrt(np.mean(np.sum((actual - target_xyz) ** 2, axis=1))), 1.5)
        # The model is chiral, so the mirrored map must give a worse best placement.
        flip_map_copy(self.root / "map.mrc", self.root / "flipped.mrc")
        other = vesper_align.align(self.model, self.root / "flipped.mrc", self.root / "fit_flipped",
                                        resolution=3, contour=.01, candidate_index=1, grid_spacing=1,
                                        angular_step=90, top_n=3, bandwidth=2, cores=2,
                                        simulate=tools._simulate_model_map, search=vesper_align.run_fit)
        self.assertGreater(result["dot_score"], other["dot_score"])

if __name__ == "__main__":
    unittest.main()
