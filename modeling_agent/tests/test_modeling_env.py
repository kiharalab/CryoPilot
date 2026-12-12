from __future__ import annotations

import csv
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gemmi
from PIL import Image

import modeling_env
import tools
from modeling_env import EnvHooks, Result, ToolError


class RecordingHooks(EnvHooks):
    def __init__(self, secrets=None):
        super().__init__(secrets=dict(secrets or {}))
        self.started, self.finished = [], []

    def step_started(self, name, arguments):
        self.started.append((name, arguments))
        return f"step-{len(self.started)}"

    def step_finished(self, step_id, text, images=(), ok=True):
        self.finished.append((step_id, text, list(images), ok))


class Workspace(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspace = self.root / "work"
        self.workspace.mkdir()
        self.hooks = RecordingHooks()
        self.env = modeling_env.build_environment(root=self.root, workspace=self.workspace, hooks=self.hooks)


def write_table(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


class WrapperTests(Workspace):
    def test_a_failure_is_reported_and_raised(self):
        with self.assertRaises(FileNotFoundError):
            self.env["map_info"]("missing.mrc")

        self.assertEqual(self.hooks.started, [("map_info", {"map_path": "missing.mrc"})])
        step_id, text, images, ok = self.hooks.finished[0]
        self.assertEqual((step_id, images, ok), ("step-1", [], False))
        self.assertIn("missing.mrc", text)

    def test_an_unexpected_error_names_its_type(self):
        def broken(model_path):
            """Fail."""
            raise ValueError("bad value")

        step = modeling_env.wrap(broken, modeling_env.Context(self.root, self.workspace, self.hooks))
        with self.assertRaises(ValueError):
            step("m.cif")
        self.assertEqual(self.hooks.finished[0][1], "ValueError: bad value")

    def test_stop_is_reported_and_reraised(self):
        def slow():
            """Wait."""
            raise KeyboardInterrupt

        step = modeling_env.wrap(slow, modeling_env.Context(self.root, self.workspace, self.hooks))
        with self.assertRaises(KeyboardInterrupt):
            step()
        self.assertEqual(self.hooks.finished[0][1:], ("Stopped by the user.", [], False))

    def test_plain_return_values_become_results_and_long_text_is_clipped(self):
        def plain(count=3):
            """Return a large dict."""
            return {"rows": list(range(5000)), "note": "x" * 20000}

        step = modeling_env.wrap(plain, modeling_env.Context(self.root, self.workspace, self.hooks))
        result = step(count=4)

        self.assertIsInstance(result, Result)
        self.assertEqual(len(result["rows"]), 5000)
        self.assertEqual(self.hooks.started, [("plain", {"count": 4})])
        text = self.hooks.finished[0][1]
        self.assertLessEqual(len(text), modeling_env.MAX_STEP_TEXT)
        self.assertIn("more items", text)
        json.loads(text)

    def test_arguments_are_reported_as_json(self):
        def takes(path, values=None):
            """Echo."""
            return Result({"ok": True})

        step = modeling_env.wrap(takes, modeling_env.Context(self.root, self.workspace, self.hooks))
        step(Path("a.cif"), values=(1, 2.5, float("nan")))
        self.assertEqual(self.hooks.started[0][1], {"path": "a.cif", "values": [1, 2.5, "nan"]})

    def test_each_environment_resolves_paths_in_its_own_workspace(self):
        other_workspace = self.root / "other"
        other_workspace.mkdir()
        other_hooks = RecordingHooks()
        other = modeling_env.build_environment(root=self.root, workspace=other_workspace, hooks=other_hooks)
        (self.workspace / "here.txt").write_text("x")

        self.assertEqual(self.env["sh"]("ls")["stdout"].split(), ["here.txt"])
        self.assertEqual(other["sh"]("ls")["stdout"].split(), [])
        self.assertEqual(len(self.hooks.started), 1)
        self.assertEqual(len(other_hooks.started), 1)
        self.assertIsNone(modeling_env.active_context())

    def test_paths_may_not_leave_the_root(self):
        outside = self.root.parent / f"{self.root.name}-outside.txt"
        with self.assertRaisesRegex(ToolError, "inside"):
            self.env["view"](str(outside))
        with self.assertRaisesRegex(ToolError, "inside"):
            self.env["view"]("../../escape.png")

    def test_the_workspace_must_be_inside_the_root(self):
        with self.assertRaises(ValueError):
            modeling_env.build_environment(root=self.workspace, workspace=self.root, hooks=EnvHooks())

    def test_extra_names_join_the_namespace_unwrapped(self):
        def rlm(task):
            """Run a sub-agent."""
            return "report"

        env = modeling_env.build_environment(root=self.root, workspace=self.workspace, hooks=self.hooks,
                                             extra={"rlm": rlm})
        self.assertIs(env["rlm"], rlm)
        self.assertIn("rlm(task)", env["tools"]())
        self.assertIn("Run a sub-agent.", env["help"]("rlm"))
        with self.assertRaisesRegex(ToolError, "No function"):
            env["help"]("nothing")
        self.assertEqual(self.hooks.started, [])


class ResultTests(unittest.TestCase):
    def test_summary_is_the_string_form(self):
        result = Result({"a": 1}, summary="  Wrote x.cif.  ", images=[Path("v.png")])
        self.assertEqual(str(result), "Wrote x.cif.")
        self.assertEqual(repr(result), "Wrote x.cif.")
        self.assertEqual(result.images, ["v.png"])
        self.assertEqual(json.loads(json.dumps(result)), {"a": 1})

    def test_default_summary_lists_scalars_and_sizes(self):
        text = str(Result({"path": "a.cif", "rows": [1, 2, 3], "nested": {"k": 1}}))
        self.assertEqual(text, "path: a.cif\nrows: list of 3\nnested: dict of 1")


class ImageTests(Workspace):
    def test_view_attaches_the_image(self):
        Image.new("RGB", (6, 4), "red").save(self.workspace / "picture.png")

        result = self.env["view"]("picture.png", caption="red square")

        self.assertEqual((result["width"], result["height"]), (6, 4))
        self.assertEqual(self.hooks.finished[0][2], [str(self.workspace / "picture.png")])
        self.assertIn("red square", str(result))

    def test_view_refuses_other_files(self):
        (self.workspace / "notes.txt").write_text("text")
        with self.assertRaises(ToolError):
            self.env["view"]("notes.txt")
        self.assertFalse(self.hooks.finished[0][3])


class GuideTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "guide.md"
        self.path.write_text(
            "# Guide\nIntro.\n\n# Part 1\n\n## Stage 1: Inputs\nRead the map.\n\n"
            "## Stage 10: Final\nWrite final_summary.json.\n\n### Detail\nKeys here.\n\n"
            "# Part 2\n\n## Map hand\nFlip the map, never the model. Hand evidence.\n")
        self.search, self.section = modeling_env.guide_functions(self.path)

    def test_sections_hold_their_subsections(self):
        sections = {s["title"]: s for s in modeling_env.load_guide(self.path)}
        self.assertIn("### Detail", sections["Stage 10: Final"]["text"])
        self.assertNotIn("Keys here", sections["Stage 10: Final"]["own"])
        self.assertIn("Stage 1: Inputs", sections["Part 1"]["text"])
        self.assertNotIn("Map hand", sections["Part 1"]["text"])

    def test_section_lookup_by_prefix_slug_and_substring(self):
        self.assertIn("Read the map", self.section("Stage 1"))
        self.assertNotIn("Read the map", self.section("Stage 10"))
        self.assertIn("Flip the map", self.section("map-hand"))
        self.assertIn("Flip the map", self.section("## hand"))
        with self.assertRaisesRegex(ToolError, "Sections: Guide; Part 1"):
            self.section("Refinement")

    def test_search_ranks_titles_first(self):
        hits = self.search("hand")
        self.assertEqual(hits[0]["section"], "Map hand")
        self.assertEqual(self.search("final_summary.json")[0]["section"], "Stage 10: Final")
        self.assertEqual(self.search("nothing-like-this"), [])

    def test_the_real_guide_has_ten_stages(self):
        titles = [s["title"] for s in modeling_env.load_guide() if s["level"] == 2]
        stages = [t for t in titles if t.startswith("Stage ")]
        self.assertEqual([t.split(":")[0] for t in stages], [f"Stage {n}" for n in range(1, 11)])


class FindRegionsTests(Workspace):
    def setUp(self):
        super().setUp()
        header = ["chain", "residue_number", "insertion_code", "residue_name", "fraction_above_contour", "aa", "note"]
        rows = [
            ["A", -2, "", "MET", 0.1, -1.0, "tag"],
            ["A", -1, "", "GLY", 0.2, "", "tag"],
            ["A", 1, "", "ALA", 0.9, 0.5, ""],
            ["A", 52, "", "SER", 0.3, -0.8, ""],
            ["A", 52, "A", "THR", 0.2, -0.9, ""],
            ["A", 53, "", "LEU", 0.95, 0.4, ""],
            ["B", 1, "", "ALA", 0.1, -0.2, ""],
            ["B", 2, "", "ALA", 0.1, -0.3, ""],
        ]
        write_table(self.workspace / "support.csv", header, rows)
        self.find = lambda where, **kw: self.env["find_regions"]("support.csv", where, **kw)

    def test_runs_respect_chains_insertion_codes_and_negative_numbers(self):
        found = self.find("fraction_above_contour < 0.5")
        self.assertEqual(found["regions"], ["A:-2--1", "A:52-52A", "B:1-2"])
        self.assertEqual(found["matched_residues"], 6)
        self.assertEqual(found["columns_used"], ["fraction_above_contour"])

    def test_empty_cells_never_match_even_under_not(self):
        self.assertEqual(self.find("aa < 0")["regions"], ["A:-2", "A:52-52A", "B:1-2"])
        self.assertEqual(self.find("not (aa < 0)")["regions"], ["A:1", "A:53"])

    def test_text_comparisons_and_boolean_logic(self):
        self.assertEqual(self.find("note == 'tag' or (chain == 'B' and aa < -0.25)")["regions"], ["A:-2--1", "B:2"])
        self.assertEqual(self.find("fraction_above_contour < 0.5", min_length=2)["regions"],
                         ["A:-2--1", "A:52-52A", "B:1-2"])
        self.assertEqual(self.find("fraction_above_contour < 0.5", min_length=3)["regions"], [])

    def test_max_gap_joins_runs_within_a_chain_only(self):
        found = self.find("aa < 0", max_gap=1)
        self.assertEqual(found["regions"], ["A:-2", "A:52-52A", "B:1-2"])  # a run ends at its last match
        found = self.find("aa < -0.5", max_gap=3)
        self.assertEqual(found["regions"], ["A:-2-52A"])

    def test_the_parser_refuses_anything_but_comparisons(self):
        for where in ("__import__('os')", "open('x')", "aa.real < 0", "aa[0] < 0", "[aa][0] < 0",
                      "lambda: 1", "aa + 1 < 0", "unknown < 1", "aa <", "aa if aa else aa"):
            with self.subTest(where=where), self.assertRaises(ToolError):
                self.find(where)

    def test_tables_without_residue_columns_or_with_several_candidates_are_refused(self):
        write_table(self.workspace / "bad.csv", ["x"], [[1]])
        with self.assertRaisesRegex(ToolError, "chain and residue_number"):
            self.env["find_regions"]("bad.csv", "x < 2")
        write_table(self.workspace / "many.csv", ["candidate_index", "chain", "residue_number", "aa"],
                    [[1, "A", 1, -1], [2, "A", 1, -1]])
        with self.assertRaisesRegex(ToolError, "2 candidates"):
            self.env["find_regions"]("many.csv", "aa < 0")


def write_model(path: Path) -> None:
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    for chain_name, residues in (("A", [(-3, " "), (-2, " "), (-1, " "), (1, " "), (52, " "), (52, "A"),
                                        (52, "B"), (53, " ")]), ("B", [(1, " "), (2, " ")])):
        chain = gemmi.Chain(chain_name)
        for index, (number, icode) in enumerate(residues):
            residue = gemmi.Residue()
            residue.name = "ALA"
            residue.seqid = gemmi.SeqId(number, icode)
            residue.entity_type = gemmi.EntityType.Polymer
            atom = gemmi.Atom()
            atom.name, atom.element = "CA", gemmi.Element("C")
            atom.pos = gemmi.Position(3.8 * index, 0, 0)
            residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    if path.suffix == ".pdb":
        structure.write_pdb(str(path))
    else:
        structure.make_mmcif_document().write_file(str(path))


def residue_ids(path: Path) -> dict[str, list[str]]:
    structure = gemmi.read_structure(str(path))
    return {chain.name: [f"{r.seqid.num}{r.seqid.icode.strip()}" for r in chain] for chain in structure[0]}


class TrimRegionsTests(Workspace):
    def check_format(self, suffix):
        write_model(self.workspace / f"model{suffix}")

        result = self.env["trim_regions"](f"model{suffix}", f"trimmed{suffix}",
                                          ["A:-3--2", "A:52A", "B:1-2"], reason="no density")

        self.assertEqual(residue_ids(self.workspace / f"trimmed{suffix}"),
                         {"A": ["-1", "1", "52", "52B", "53"]})
        self.assertEqual(result["removed"], [{"region": "A:-3--2", "residues": 2},
                                             {"region": "A:52A", "residues": 1},
                                             {"region": "B:1-2", "residues": 2}])
        self.assertEqual((result["removed_residues"], result["total_residues"]), (5, 10))
        self.assertEqual(result["fraction_removed"], 0.5)
        self.assertEqual(result["output_path"], f"trimmed{suffix}")
        record = json.loads((self.workspace / "trimmed.trim.json").read_text())
        self.assertEqual(record["reason"], "no density")
        self.assertEqual((result["polymer_residues"], result["polymer_removed"]), (10, 5))
        self.assertIn("Removed 5 of 10 polymer residues (50.0%)", str(result))

    def test_pdb(self):
        self.check_format(".pdb")

    def test_mmcif(self):
        self.check_format(".cif")

    def test_a_bound_without_insertion_code_is_the_residue_without_one(self):
        write_model(self.workspace / "model.cif")
        self.env["trim_regions"]("model.cif", "out.cif", ["A:1-52"])
        self.assertEqual(residue_ids(self.workspace / "out.cif")["A"], ["-3", "-2", "-1", "52A", "52B", "53"])
        self.env["trim_regions"]("model.cif", "out2.cif", ["A:52-52B"])
        self.assertEqual(residue_ids(self.workspace / "out2.cif")["A"], ["-3", "-2", "-1", "1", "53"])
        self.env["trim_regions"]("model.cif", "out3.cif", ["A:52A-53"])
        self.assertEqual(residue_ids(self.workspace / "out3.cif")["A"], ["-3", "-2", "-1", "1", "52"])

    def test_refusals(self):
        write_model(self.workspace / "model.cif")
        for regions, message in ((["A:900"], "matches no residue"), (["Z:1"], "no chain 'Z'"),
                                 (["A1-5"], "must look like"), (["A:9-3"], "ends before"),
                                 ("A:1", "non-empty list"), ([], "non-empty list")):
            with self.subTest(regions=regions), self.assertRaisesRegex(ToolError, message):
                self.env["trim_regions"]("model.cif", "out.cif", regions)
        with self.assertRaisesRegex(ToolError, "new file"):
            self.env["trim_regions"]("model.cif", "model.cif", ["A:1"])
        self.assertFalse((self.workspace / "out.cif").exists())


class SecretsTests(Workspace):
    def test_the_server_password_comes_from_hooks_secrets(self):
        hooks = RecordingHooks(secrets={"CRYOZETA_PASSWORD": "from-hooks"})
        env = modeling_env.build_environment(root=self.root, workspace=self.workspace, hooks=hooks)
        (self.workspace / "map.mrc").write_bytes(b"map")
        seen = {}

        class Server:
            def sign_in(self, secrets):
                seen["password"] = secrets.get("CRYOZETA_PASSWORD")

            def submit_job(self, **kwargs):
                return {"job_id": "job-1", "job_url": "https://example.invalid/job-1", "message": "queued"}

        with patch.dict(os.environ, {"CRYOZETA_MODE": "", "CRYOZETA_PASSWORD": "from-environment"}), \
                patch.object(tools.CryoZetaClient, "from_environment", return_value=Server()):
            result = env["submit_cryozeta"]("map.mrc", contour_level=0.1, resolution=3.0)

        self.assertEqual(seen["password"], "from-hooks")
        self.assertEqual(result["submissions_used"], "1 of 3")
        self.assertEqual(hooks.get_state("cryozeta_submissions"), 1)
        self.assertEqual(hooks.get_state("cryozeta_jobs")[0]["job_id"], "job-1")

    def test_no_secret_means_no_password(self):
        hooks = RecordingHooks()
        env = modeling_env.build_environment(root=self.root, workspace=self.workspace, hooks=hooks)
        (self.workspace / "map.mrc").write_bytes(b"map")
        with patch.dict(os.environ, {"CRYOZETA_MODE": "", "CRYOZETA_USERNAME": "researcher",
                                     "CRYOZETA_PASSWORD": "from-environment"}), \
                patch.object(tools.CryoZetaClient, "login", side_effect=AssertionError("no login")):
            with self.assertRaisesRegex(Exception, "username and password"):
                env["submit_cryozeta"]("map.mrc", contour_level=0.1)
        self.assertIsNone(hooks.get_state("cryozeta_submissions"))

    def test_the_remote_client_gets_the_agent_socket_from_secrets(self):
        hooks = RecordingHooks(secrets={"SSH_AUTH_SOCK": "/tmp/agent.sock"})
        modeling_env.build_environment(root=self.root, workspace=self.workspace, hooks=hooks)
        context = modeling_env.Context(self.root, self.workspace, hooks)
        with modeling_env.use_context(context), \
                patch.dict(os.environ, {"CRYOZETA_MODE": "", "CRYOZETA_REMOTE_HOST": "gpu-box",
                                        "OPENAI_API_KEY": "do-not-pass"}):
            client = tools._authenticated_cryozeta_client("remote-20261201-120000-abcdef")
        self.assertEqual(client.ssh_env["SSH_AUTH_SOCK"], "/tmp/agent.sock")
        self.assertNotIn("OPENAI_API_KEY", client.ssh_env)



def write_map(path: Path, size: int = 40, origin: float = -8.0) -> None:
    import numpy as np

    from map_utils import write_mrc

    z, y, x = np.indices((size, size, size)) + origin
    density = np.exp(-((x - 12) ** 2 + y ** 2 + z ** 2) / 60.0)
    write_mrc(path, density.astype(np.float32), (origin, origin, origin), (1.0, 1.0, 1.0))


class MapInfoAxisTests(Workspace):
    def test_grid_box_and_origin_follow_x_y_z_when_the_file_axis_order_differs(self):
        import mrcfile
        import numpy as np

        size_x, size_y, size_z = 40, 30, 20
        physical = np.random.default_rng(0).normal(size=(size_z, size_y, size_x)).astype(np.float32)
        # Columns along Z, rows along X, sections along Y.
        with mrcfile.new(self.workspace / "perm.mrc") as handle:
            handle.set_data(np.transpose(physical, (1, 2, 0)).copy())
            handle.header.mapc, handle.header.mapr, handle.header.maps = 3, 1, 2
            handle.header.mx, handle.header.my, handle.header.mz = size_x, size_y, size_z
            handle.header.cella = (size_x * 1.0, size_y * 1.5, size_z * 2.0)
            handle.header.nxstart, handle.header.nystart, handle.header.nzstart = 5, 7, 11

        info = self.env["map_info"]("perm.mrc")

        self.assertEqual(info["grid"], [40, 30, 20])
        self.assertEqual(info["voxel_size"], [1.0, 1.5, 2.0])
        self.assertEqual(info["box_size_A"], [40.0, 45.0, 40.0])
        self.assertEqual(info["origin"], [7.0, 16.5, 10.0])
        self.assertIn("grid 40x30x20", str(info))


class CompactJsonTests(unittest.TestCase):
    def daq_result(self):
        base = "outputs/daq/local-20261201-153000-ab12cd_CryoZeta_model_all__emd_12345_flipz"

        def candidate(index):
            folder = f"{base}/candidate_{index:03d}"
            summary = {metric: {"count": 812, "finite": 790, "min": -1.234567, "max": 2.345678, "mean": 0.3456789}
                       for metric in ("aa", "ca", "ss", "total")}
            return {"candidate_index": index, "model_number": index, "summary": summary,
                    "coverage": {"scored": 790, "total": 812},
                    "scoredPdbs": {m: f"{folder}/{m}.pdb" for m in ("aa", "ca", "ss", "total")},
                    "scoredCifs": {m: f"{folder}/{m}.cif" for m in ("aa", "ca", "ss", "total")},
                    "scoreTable": f"{folder}/daq_scores.csv", "scorePlot": f"{folder}/daq_scores.png"}

        return {"ok": True, "gridPath": f"{base}/daq_grid.npy", "candidates": [candidate(i) for i in range(1, 6)],
                "notes": ["Summaries are raw, candidate-specific log-ratios." * 3] * 4,
                "model_path": "outputs/cryozeta/local-20261201-153000-ab12cd_CryoZeta_model_all.cif",
                "map_path": "hand/emd_12345_flipz.mrc", "output_dir": base, "padding": "x" * 3000}

    def test_a_large_result_keeps_every_candidate_and_whole_paths(self):
        result = self.daq_result()
        self.assertGreater(len(json.dumps(result)), modeling_env.MAX_STEP_TEXT)

        text = modeling_env.compact_json(result)

        self.assertLessEqual(len(text), modeling_env.MAX_STEP_TEXT)
        record = json.loads(text)
        self.assertEqual([c["scoreTable"] for c in record["candidates"]],
                         [c["scoreTable"] for c in result["candidates"]])
        self.assertEqual(record["candidates"][4]["summary"], result["candidates"][4]["summary"])
        self.assertEqual(record["model_path"], result["model_path"])
        self.assertIn("scoredPdbs", record["omitted"])
        self.assertIn("full result", record["full_result"])

    def test_a_tight_limit_still_gives_valid_json_with_the_top_level_paths(self):
        result = self.daq_result()
        text = modeling_env.compact_json(result, limit=1500)
        record = json.loads(text)
        self.assertLessEqual(len(text), 1500)
        self.assertEqual(record["model_path"], result["model_path"])
        self.assertIn("full_result", record)

    def test_long_text_is_clipped_and_named(self):
        text = modeling_env.compact_json({"stdout": "y" * 20000, "returncode": 0})
        record = json.loads(text)
        self.assertLess(len(record["stdout"]), 2100)
        self.assertEqual(record["returncode"], 0)
        self.assertIn("stdout (text)", record["omitted"])


class WarningTests(Workspace):
    def test_library_warnings_go_into_the_result_not_stderr(self):
        import contextlib
        import io

        write_map(self.workspace / "good.mrc", size=24)
        raw = bytearray((self.workspace / "good.mrc").read_bytes())
        raw[208:212] = b"XXXX"   # no MAP id string in the header
        (self.workspace / "bad.mrc").write_bytes(bytes(raw))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            info = self.env["map_info"]("bad.mrc")
        self.assertEqual(err.getvalue(), "")
        self.assertTrue(any("Map ID string" in message for message in info["warnings"]))
        self.assertIn("Warnings:", str(info))
        self.assertIn("warnings", json.loads(self.hooks.finished[-1][1]))

    def test_deprecation_warnings_are_dropped(self):
        import warnings

        def noisy():
            """Warn."""
            warnings.warn("old API", DeprecationWarning)
            return Result({"ok": True})

        step = modeling_env.wrap(noisy, modeling_env.Context(self.root, self.workspace, self.hooks))
        self.assertNotIn("warnings", step())


class DefaultOutputTests(Workspace):
    """A default output location is never reused, so earlier results stay valid."""

    def setUp(self):
        super().setUp()
        for name in ("c1", "c2"):
            (self.workspace / "candidates" / name).mkdir(parents=True)
            write_model(self.workspace / "candidates" / name / "aligned_model.cif")
        write_map(self.workspace / "map.mrc")
        self.models = ["candidates/c1/aligned_model.cif", "candidates/c2/aligned_model.cif"]

    def assert_distinct(self, paths, *, folders=True):
        self.assertEqual(len(set(paths)), len(paths), paths)
        if folders:
            self.assertIn("c1", paths[0])
            self.assertIn("c2", paths[1])

    def test_run_daq(self):
        def fake(command, **kwargs):
            folder = Path(command[command.index("--output-dir") + 1])
            (folder / "daq_scores.csv").write_text("x")
            return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True, "candidates": []}), stderr="")

        with patch.object(tools.process_group, "run", side_effect=fake):
            paths = [self.env["run_daq"](model, "map.mrc", contour=0.1)["output_dir"]
                     for model in self.models + self.models[:1]]
        self.assert_distinct(paths)

    def test_run_qscore(self):
        def fake(config):
            Path(config["output_path"]).write_text("x")
            return {"mean_qscore": 0.5, "scored_atoms": 1}

        with patch.object(tools, "_run_chimerax_support", side_effect=fake):
            paths = [self.env["run_qscore"](model, "map.mrc")["score_table"] for model in self.models + self.models[:1]]
        self.assert_distinct(paths)

    def test_validate_model_phenix(self):
        seen = []

        def fake(model, density, resolution, destination):
            seen.append(_shown(destination, self.workspace))
            (destination / "validation.json").write_text("{}")
            return {}

        with patch.object(tools.refinement, "validate_phenix", side_effect=fake):
            for model in self.models + self.models[:1]:
                self.env["validate_model_phenix"](model, "map.mrc", 3.0)
        self.assert_distinct(seen)

    def test_residue_support(self):
        paths = [self.env["residue_support"](model, "map.mrc", 0.1)["table"] for model in self.models + self.models[:1]]
        self.assert_distinct(paths)
        self.assertTrue(all(path.endswith(".csv") for path in paths))

    def test_render_map_model_and_render_map_views(self):
        overlays = [self.env["render_map_model"](model, "map.mrc", 0.1)["images"][0]
                    for model in self.models + self.models[:1]]
        self.assert_distinct(overlays)
        views = [self.env["render_map_views"]("map.mrc", 0.1)["image"] for _ in range(2)]
        self.assert_distinct(views, folders=False)

    def test_flip_map(self):
        paths = [self.env["flip_map"]("map.mrc")["map_path"] for _ in range(2)]
        self.assertEqual(paths, ["outputs/maps/map_flipz.mrc", "outputs/maps/map_flipz_2.mrc"])

    def test_align_model_to_map(self):
        def fake(model, density, destination, **kwargs):
            (destination / "aligned_model.cif").write_text("x")
            return {"placements": [{"dot_score": 1.0, "zscore": 2.0}], "candidate_index": 1,
                    "aligned_model": str(destination / "aligned_model.cif")}

        with patch.object(tools.vesper_align, "align", side_effect=fake):
            paths = [self.env["align_model_to_map"](model, "map.mrc", 3.0, 0.1)["aligned_model"]
                     for model in self.models + self.models[:1]]
        self.assert_distinct(paths)

    def test_compare_map_hands_and_compare_daq_stages(self):
        for folder in ("daq_a/candidate_001", "daq_b/candidate_001"):
            (self.workspace / folder).mkdir(parents=True)
            (self.workspace / folder / "daq_scores.csv").write_text("x")
        tables = ["daq_a/candidate_001/daq_scores.csv", "daq_b/candidate_001/daq_scores.csv"]

        def hands(original, flipped, output, window):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("{}")
            return {"metric": "aa_19_residue_mean", "original_mean": 0.1, "flipped_mean": 0.2,
                    "delta_flipped_minus_original": 0.1, "coverage": {"matched": 9, "total": 10},
                    "report_path": str(output)}

        def stages(before, after, output, window):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("{}")
            return {"metric": "aa_19_residue_mean", "before_mean": 0.1, "after_mean": 0.2, "raw_before_mean": 0.1,
                    "raw_after_mean": 0.2, "delta_after_minus_before": 0.1, "coverage": {"matched": 9},
                    "report_path": str(output)}

        with patch.object(tools, "compare_scores", side_effect=hands), \
                patch.object(tools, "compare_stage_scores", side_effect=stages):
            reports = [self.env["compare_map_hands"](*tables)["report_path"] for _ in range(2)]
            reports += [self.env["compare_daq_stages"](*tables)["report_path"] for _ in range(2)]
        self.assertEqual(len(set(reports)), 4)
        self.assertIn("daq_a_candidate_001__vs__daq_b_candidate_001", reports[0])

    def test_render_pdb(self):
        def fake(command, **kwargs):
            script = Path(command[-1]).read_text()
            target = re.search(r'^png (.+?), width=', script, re.MULTILINE).group(1)
            Image.new("RGB", (5, 5), "white").save(target)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with patch.object(tools, "_pymol_executable", return_value="pymol"), \
                patch.object(tools.process_group, "run", side_effect=fake):
            paths = [self.env["render_pdb"](model)["image"] for model in self.models + self.models[:1]]
        self.assert_distinct(paths)

    def test_download_cryozeta_result_and_its_read_warning(self):
        class Client:
            def __init__(self, text):
                self.text = text

            def download_result(self, job_id, destination):
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(self.text)
                return {"job_id": job_id, "local_path": str(destination)}

        good = (self.workspace / self.models[0]).read_text()
        with patch.object(tools, "_authenticated_cryozeta_client", return_value=Client(good)):
            paths = [self.env["download_cryozeta_result"]("job-1")["local_path"] for _ in range(2)]
        self.assert_distinct(paths, folders=False)
        with patch.object(tools, "_authenticated_cryozeta_client", return_value=Client("not a structure")):
            broken = self.env["download_cryozeta_result"]("job-2")
        self.assertIn("gemmi cannot read", broken["warning"])
        self.assertIn("Warning:", str(broken))

    def test_search_and_download_pdb_homologs(self):
        def search(fasta, destination, **kwargs):
            (destination / "report.json").write_text("{}")
            return {"unique_sequences": 1, "record_count": 1, "report_path": str(destination / "report.json"),
                    "queries": []}

        def download(entity, destination):
            (destination / "model.cif").write_text("x")
            return {"entity_id": entity, "label_asym_id": "A", "resolved_residues": 1,
                    "model_path": str(destination / "model.cif")}

        (self.workspace / "protein.fasta").write_text(">a\nAAAA\n")
        with patch.object(tools, "search_homologs", side_effect=search), \
                patch.object(tools, "download_homolog", side_effect=download):
            reports = [self.env["search_pdb_homologs"]("protein.fasta")["report_path"] for _ in range(2)]
            models = [self.env["download_pdb_homolog"]("1ABC_1")["model_path"] for _ in range(2)]
        self.assert_distinct(reports, folders=False)
        self.assert_distinct(models, folders=False)


def _shown(path: Path, workspace: Path) -> str:
    return str(Path(path).relative_to(workspace))


class OverwriteTests(Workspace):
    def setUp(self):
        super().setUp()
        write_model(self.workspace / "model.cif")
        write_map(self.workspace / "map.mrc")

    def test_residue_support_refuses_to_write_over_an_input_or_a_non_csv(self):
        before = (self.workspace / "model.cif").read_bytes()
        (self.workspace / "scores.csv").write_text("chain,residue_number\n")
        for target, message in (("model.cif", ".csv"), ("map.mrc", ".csv"), ("scores.csv", "is an input"),
                                ("out.txt", ".csv")):
            with self.subTest(target=target), self.assertRaisesRegex(ToolError, message):
                self.env["residue_support"]("model.cif", "map.mrc", 0.1, output_path=target,
                                            daq_scores_path="scores.csv")
        self.assertEqual((self.workspace / "model.cif").read_bytes(), before)

    def test_case_insensitive_names_are_the_same_file(self):
        probe = self.workspace / "Probe.txt"
        probe.write_text("x")
        if not (self.workspace / "probe.txt").exists():
            self.skipTest("the file system is case-sensitive")
        before = (self.workspace / "model.cif").read_bytes()
        for call in (lambda: self.env["trim_regions"]("model.cif", "MODEL.cif", ["A:1"]),
                     lambda: self.env["edit_model"]("model.cif", "Model.cif", []),
                     lambda: self.env["flip_map"]("map.mrc", "MAP.mrc"),
                     lambda: self.env["residue_support"]("model.cif", "map.mrc", 0.1, output_path="MAP.csv",
                                                         daq_scores_path="")):
            with self.subTest(call=call):
                try:
                    call()
                except ToolError:
                    pass
        self.assertEqual((self.workspace / "model.cif").read_bytes(), before)
        with self.assertRaises(ToolError):
            self.env["trim_regions"]("model.cif", "MODEL.cif", ["A:1"])
        with self.assertRaises(ToolError):
            self.env["flip_map"]("map.mrc", "MAP.mrc")


class FindThenTrimTests(Workspace):
    def test_regions_remove_exactly_the_matching_residues_at_insertion_code_edges(self):
        write_model(self.workspace / "model.cif")   # A: -3 -2 -1 1 52 52A 52B 53; B: 1 2
        rows = [["A", -3, "", 0.1], ["A", -2, "", 0.1], ["A", -1, "", 0.9], ["A", 1, "", 0.1],
                ["A", 52, "", 0.1], ["A", 52, "A", 0.9], ["A", 52, "B", 0.1], ["A", 53, "", 0.9],
                ["B", 1, "", 0.1], ["B", 2, "", 0.9]]
        write_table(self.workspace / "support.csv", ["chain", "residue_number", "insertion_code",
                                                     "fraction_above_contour"], rows)

        found = self.env["find_regions"]("support.csv", "fraction_above_contour < 0.5")
        self.assertEqual(found["regions"], ["A:-3--2", "A:1-52", "A:52B", "B:1"])
        self.env["trim_regions"]("model.cif", "trimmed.cif", found["regions"])

        self.assertEqual(residue_ids(self.workspace / "trimmed.cif"), {"A": ["-1", "52A", "53"], "B": ["2"]})

    def test_out_of_order_insertion_codes_split_the_region(self):
        rows = [["A", 10, "", 0.1], ["A", 10, "B", 0.1], ["A", 10, "A", 0.9], ["A", 11, "", 0.1]]
        write_table(self.workspace / "support.csv", ["chain", "residue_number", "insertion_code",
                                                     "fraction_above_contour"], rows)
        found = self.env["find_regions"]("support.csv", "fraction_above_contour < 0.5")
        # 10A sits between 10 and 10B by key, so 10 and 10B become separate regions.
        self.assertEqual(found["regions"], ["A:10", "A:10B", "A:11"])

    def test_numeric_chain_names_stay_text(self):
        rows = [["1", 1, "", 0.1], ["1", 2, "", 0.1], ["10", 1, "", 0.1], ["A", 1, "", 0.9]]
        write_table(self.workspace / "support.csv", ["chain", "residue_number", "insertion_code",
                                                     "fraction_above_contour"], rows)
        found = self.env["find_regions"]("support.csv", "fraction_above_contour < 0.5")
        self.assertEqual(found["regions"], ["1:1-2", "10:1"])
        self.assertEqual(self.env["find_regions"]("support.csv", "chain == '1'")["regions"], ["1:1-2"])
        with self.assertRaisesRegex(ToolError, "Cannot compare"):
            self.env["find_regions"]("support.csv", "chain == 1")

    def test_a_deeply_nested_condition_is_refused(self):
        write_table(self.workspace / "support.csv", ["chain", "residue_number", "aa"], [["A", 1, 0.1]])
        with self.assertRaises(ToolError):
            self.env["find_regions"]("support.csv", "not " * 3000 + "aa < 0")

    def test_regions_work_as_render_map_model_selections(self):
        write_model(self.workspace / "model.cif")
        write_map(self.workspace / "map.mrc")
        result = self.env["render_map_model"]("model.cif", "map.mrc", 0.1, selection=["A:52-52B", "B:1"])
        self.assertEqual(result["selection"], "A:52-52B, B:1")
        import map_views

        atoms = map_views.read_atoms(self.workspace / "model.cif")
        mask = map_views.parse_selection("A:52-52A", atoms)
        self.assertEqual(int(mask.sum()), 2)
        with self.assertRaisesRegex(ToolError, "must look like"):
            self.env["render_map_model"]("model.cif", "map.mrc", 0.1, selection="A:x")


class CredentialNameTests(unittest.TestCase):
    def test_auth_counts_only_as_a_whole_word(self):
        import process_group

        removed = ("SSH_AUTH_SOCK", "X_AUTH_TOKEN", "PROXY_AUTHORIZATION", "AUTH", "OPENAI_API_KEY",
                   "CRYOZETA_PASSWORD", "session_cookie")
        kept = ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "XAUTHORITY", "CRYOZETA_USERNAME", "PATH")
        environment = process_group.clean_environment({name: "x" for name in removed + kept})
        self.assertEqual(sorted(environment), sorted(kept))

if __name__ == "__main__":
    unittest.main()
