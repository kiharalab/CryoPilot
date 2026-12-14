"""Acceptance tests for the modeling environment, and for the environment and
the harness working together.

The environment tests use recording hooks and cheap functions only (no
ChimeraX, Phenix, PyMOL, or network). The seam tests run the real harness with
a fake model client over the real environment.
"""

from __future__ import annotations

import csv
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

MODELING_ROOT = Path(__file__).resolve().parents[1]
RECONSTRUCTION_ROOT = MODELING_ROOT.parent / "reconstruction_agent"
for entry in (str(MODELING_ROOT), str(RECONSTRUCTION_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import gemmi  # noqa: E402
import mrcfile  # noqa: E402
import numpy as np  # noqa: E402

import modeling_env  # noqa: E402
import prompts  # noqa: E402
import tools  # noqa: E402

MODELING_FUNCTIONS = [
    "sh", "view",
    "map_info", "flip_map", "render_map_views",
    "submit_cryozeta", "check_cryozeta_job", "wait_for_cryozeta", "download_cryozeta_result",
    "align_model_to_map", "search_pdb_homologs", "download_pdb_homolog", "compare_map_hands",
    "run_daq", "run_qscore", "residue_support", "validate_model_phenix", "compare_daq_stages",
    "edit_model", "trim_regions", "find_regions", "refine_phenix", "refine_rosetta",
    "render_map_model", "render_pdb",
    "show_in_viewer", "show_daq", "show_sequence", "show_alignment", "panel_state", "daq_panel_scores",
    "viewer_snapshot",
]
DISCOVERY_FUNCTIONS = ["tools", "help", "guide_search", "guide_section"]
REMOVED_TOOLS = ["read_file", "write_file", "bash", "grep", "view_image"]
GUIDE = MODELING_ROOT / "guides" / "modeling-guide.md"
QSCORE = re.compile(r"q[\s_-]?scores?", re.IGNORECASE)
HAND = re.compile(r"\bhand(s|ed|edness)?\b|\bmirror", re.IGNORECASE)


class RecordingHooks:
    def __init__(self, secrets=None, state=None):
        self.started = []
        self.finished = []
        self.state = dict(state or {})
        self.secrets = dict(secrets or {})

    def step_started(self, name, arguments):
        json.dumps(arguments)  # must be JSON-safe
        self.started.append((name, arguments))
        return f"step-{len(self.started)}"

    def step_finished(self, step_id, text, images=(), ok=True):
        self.finished.append({"step": step_id, "text": text, "images": list(images), "ok": ok})

    def get_state(self, key, default=None):
        return self.state.get(key, default)

    def set_state(self, key, value):
        json.dumps(value)
        self.state[key] = value


def write_map(path, shape=(6, 8, 10), voxel=1.5):
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 100.0
    with mrcfile.new(path, overwrite=True) as handle:
        handle.set_data(data)
        handle.voxel_size = voxel
    return data


def write_model(path):
    structure = gemmi.Structure()
    structure.cell = gemmi.UnitCell(100, 100, 100, 90, 90, 90)
    structure.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    for chain_name, count in (("A", 10), ("B", 5)):
        chain = gemmi.Chain(chain_name)
        for number in range(1, count + 1):
            residue = gemmi.Residue()
            residue.name = "ALA"
            residue.seqid = gemmi.SeqId(number, " ")
            atom = gemmi.Atom()
            atom.name = "CA"
            atom.element = gemmi.Element("C")
            atom.pos = gemmi.Position(3.8 * number, 5.0 if chain_name == "A" else 15.0, 5.0)
            atom.occ = 1.0
            atom.b_iso = 20.0
            residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    structure.write_pdb(str(path))


def residues_of(path):
    structure = gemmi.read_structure(str(path))
    return {chain.name: [residue.seqid.num for residue in chain] for chain in structure[0]}


def write_support_table(path):
    rows = []
    for number in range(1, 11):
        rows.append({
            "chain": "A", "residue_number": number, "insertion_code": "", "residue_name": "ALA", "atoms": 5,
            "fraction_above_contour": 0.2 if number in (3, 4, 5, 9) else 0.9,
            "mean_density_over_contour": 0.5 if number in (3, 4, 5, 9) else 1.8,
            "daq_aa": "" if number == 4 else (-1.2 if number in (3, 5) else 0.6),
            "ca_gap_to_previous_A": 3.8, "chain_break_before": False,
            "daq_aa_mean_19": -0.8 if number in (3, 4, 5) else 0.4,
        })
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class EnvironmentCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspace = self.root / "workspaces" / "demo"
        self.workspace.mkdir(parents=True)
        self.hooks = RecordingHooks()
        self.env = modeling_env.build_environment(root=self.root, workspace=self.workspace, hooks=self.hooks)
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)

    def last_result(self):
        return json.loads(self.hooks.finished[-1]["text"])


class NamespaceTests(EnvironmentCase):
    def test_namespace_holds_every_function_and_no_old_tool(self):
        for name in MODELING_FUNCTIONS + DISCOVERY_FUNCTIONS:
            self.assertTrue(callable(self.env.get(name)), name)
        for name in REMOVED_TOOLS:
            self.assertNotIn(name, self.env)
            self.assertFalse(hasattr(tools, name), name)
        self.assertEqual([name for name in self.env if name.startswith("_")], [])

    def test_extra_functions_are_added_and_documented(self):
        def rlm(task):
            """Run a sub-agent on one bounded task and return its report."""
            return "report"

        env = modeling_env.build_environment(root=self.root, workspace=self.workspace, hooks=self.hooks, extra={"rlm": rlm})

        self.assertIs(env["rlm"], rlm)
        self.assertIn("rlm", str(env["tools"]()))
        self.assertIn("sub-agent", str(env["help"]("rlm")))

    def test_tools_and_help_describe_the_functions(self):
        listing = str(self.env["tools"]())
        for name in MODELING_FUNCTIONS:
            self.assertIn(name, listing)
        text = str(self.env["help"]("trim_regions"))
        self.assertIn("regions", text)
        self.assertIn("output_path", text)
        with self.assertRaises(Exception):
            self.env["help"]("no_such_function")

    def test_functions_keep_their_signatures(self):
        self.assertEqual(list(inspect.signature(self.env["trim_regions"]).parameters),
                         ["model_path", "output_path", "regions", "reason"])
        self.assertEqual(list(inspect.signature(self.env["edit_model"]).parameters),
                         ["model_path", "output_path", "operations"])
        self.assertNotIn("metric", inspect.signature(self.env["compare_map_hands"]).parameters)
        self.assertFalse(inspect.iscoroutinefunction(self.env["wait_for_cryozeta"]))
        self.assertFalse(inspect.iscoroutinefunction(tools.wait_for_cryozeta))

    def test_build_environment_leaves_the_process_alone(self):
        before = (os.getcwd(), dict(os.environ))

        modeling_env.build_environment(root=self.root, workspace=self.workspace, hooks=RecordingHooks())

        self.assertEqual((os.getcwd(), dict(os.environ)), before)


class StepTests(EnvironmentCase):
    def test_a_function_reports_its_step_and_returns_a_result(self):
        data = write_map(self.workspace / "map.mrc")

        result = self.env["map_info"]("map.mrc")

        self.assertIsInstance(result, modeling_env.Result)
        self.assertIsInstance(result, dict)
        self.assertEqual(self.hooks.started, [("map_info", {"map_path": "map.mrc"})])
        (finished,) = self.hooks.finished
        self.assertIs(finished["ok"], True)
        self.assertEqual(finished["step"], "step-1")
        self.assertLess(len(finished["text"]), 8000)
        self.assertEqual(json.loads(finished["text"]), json.loads(json.dumps(result)))
        self.assertLess(len(str(result)), 2000)
        self.assertLess(str(result).count("\n"), 30)
        self.assertEqual(list(result.images), [])
        # The numbers are those of the map.
        text = json.dumps(result)
        self.assertIn("1.5", text)
        flat = json.dumps(result).replace(" ", "")
        self.assertTrue("[10,8,6]" in flat or "[6,8,10]" in flat, flat[:400])
        self.assertAlmostEqual(float(result["statistics"]["max"]), float(data.max()), places=3)

    def test_relative_paths_resolve_against_the_workspace_whatever_the_cwd(self):
        write_map(self.workspace / "map.mrc")
        os.chdir(self.root)

        result = self.env["map_info"]("map.mrc")

        self.assertTrue(result)

    def test_paths_outside_the_root_are_refused(self):
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: subprocess.run(["rm", "-rf", str(outside)]))
        write_map(outside / "map.mrc")

        with self.assertRaises(Exception):
            self.env["map_info"](str(outside / "map.mrc"))

        self.assertIs(self.hooks.finished[-1]["ok"], False)

    def test_a_failure_raises_and_closes_the_step(self):
        with self.assertRaises(Exception):
            self.env["map_info"]("missing.mrc")

        self.assertEqual(len(self.hooks.started), 1)
        (finished,) = self.hooks.finished
        self.assertIs(finished["ok"], False)
        self.assertTrue(finished["text"])

    def test_flip_map_writes_a_new_mirrored_map(self):
        data = write_map(self.workspace / "map.mrc")
        original = (self.workspace / "map.mrc").read_bytes()

        result = self.env["flip_map"]("map.mrc", "out/flipped.mrc")

        self.assertEqual((self.workspace / "map.mrc").read_bytes(), original)
        with mrcfile.open(self.workspace / "out" / "flipped.mrc") as handle:
            flipped = np.array(handle.data)
        self.assertEqual(flipped.shape, data.shape)
        self.assertFalse(np.allclose(flipped, data))
        self.assertTrue(any(np.allclose(np.flip(data, axis=axis), flipped) for axis in range(3)))
        self.assertIn("flipped.mrc", json.dumps(result))

    def test_view_attaches_the_image(self):
        from PIL import Image

        Image.new("RGB", (8, 8), (0, 0, 200)).save(self.workspace / "picture.png")

        result = self.env["view"]("picture.png")

        (finished,) = self.hooks.finished
        self.assertEqual([Path(p).resolve() for p in finished["images"]], [(self.workspace / "picture.png").resolve()])
        self.assertEqual(len(result.images), 1)


class ShellTests(EnvironmentCase):
    def test_sh_runs_in_the_workspace_without_credentials(self):
        with patch.dict(os.environ, {"DEMO_API_KEY": "zzz-credential", "DEMO_PLAIN": "visible-value"}):
            result = self.env["sh"]("printf hi; printf ' warn' >&2; pwd; env")

        self.assertEqual(result["returncode"], 0)
        self.assertIn("hi", result["stdout"])
        self.assertIn("warn", result["stderr"])
        self.assertIn(str(self.workspace), result["stdout"])
        self.assertIn("visible-value", result["stdout"])
        self.assertNotIn("zzz-credential", result["stdout"])
        self.assertEqual(self.hooks.started[0][0], "sh")

    def test_sh_reports_a_failing_command_without_raising(self):
        result = self.env["sh"]("exit 7")

        self.assertEqual(result["returncode"], 7)

    def test_stop_kills_the_whole_process_group(self):
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        marker = f"61.{os.getpid()}"
        timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGINT))
        timer.start()
        self.addCleanup(timer.cancel)
        started = time.monotonic()

        with self.assertRaises(KeyboardInterrupt):
            self.env["sh"](f"bash -c 'sleep {marker}'; sleep {marker}")

        self.assertLess(time.monotonic() - started, 15)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            alive = subprocess.run(["pgrep", "-f", f"sleep {marker}"], capture_output=True, text=True).stdout.split()
            if not alive:
                break
            time.sleep(0.2)
        self.assertEqual(alive, [])
        self.assertIs(self.hooks.finished[-1]["ok"], False)


class TrimTests(EnvironmentCase):
    def setUp(self):
        super().setUp()
        write_model(self.workspace / "model.pdb")

    def test_trim_regions_removes_exactly_the_given_residues(self):
        original = (self.workspace / "model.pdb").read_bytes()

        result = self.env["trim_regions"]("model.pdb", "out/trimmed.pdb", ["A:1-3", "B:5"], reason="no density")

        self.assertEqual((self.workspace / "model.pdb").read_bytes(), original)
        self.assertEqual(residues_of(self.workspace / "out" / "trimmed.pdb"), {"A": [4, 5, 6, 7, 8, 9, 10], "B": [1, 2, 3, 4]})
        self.assertEqual(result["removed_residues"], 4)
        self.assertEqual(result["total_residues"], 15)
        self.assertAlmostEqual(result["fraction_removed"], 4 / 15, places=3)
        self.assertEqual(result["reason"], "no density")
        self.assertEqual([entry["region"] for entry in result["removed"]], ["A:1-3", "B:5"])
        self.assertEqual([entry["residues"] for entry in result["removed"]], [3, 1])
        self.assertIn("trimmed.pdb", result["output_path"])

    def test_trim_regions_refuses_a_region_that_matches_nothing(self):
        for regions in (["C:1-3"], ["A:40-50"], ["A:x-y"], []):
            with self.assertRaises(Exception, msg=str(regions)):
                self.env["trim_regions"]("model.pdb", "out/trimmed.pdb", regions)
        self.assertFalse((self.workspace / "out" / "trimmed.pdb").exists())

    def test_trim_regions_never_overwrites_the_input(self):
        original = (self.workspace / "model.pdb").read_bytes()

        with self.assertRaises(Exception):
            self.env["trim_regions"]("model.pdb", "model.pdb", ["A:1-3"])

        self.assertEqual((self.workspace / "model.pdb").read_bytes(), original)

    def test_find_regions_lists_candidates_and_writes_nothing(self):
        write_support_table(self.workspace / "support.csv")
        before = sorted(p.name for p in self.workspace.rglob("*"))

        low_density = self.env["find_regions"]("support.csv", "fraction_above_contour < 0.5", min_length=2)
        any_length = self.env["find_regions"]("support.csv", "fraction_above_contour < 0.5")
        both = self.env["find_regions"]("support.csv", "daq_aa_mean_19 < -0.5 and fraction_above_contour < 0.6")
        raw_daq = self.env["find_regions"]("support.csv", "daq_aa < 0")
        bridged = self.env["find_regions"]("support.csv", "daq_aa < 0", max_gap=1)

        self.assertEqual(sorted(p.name for p in self.workspace.rglob("*")), before)
        self.assertEqual(low_density["regions"], ["A:3-5"])
        self.assertEqual(any_length["regions"], ["A:3-5", "A:9"])
        self.assertEqual(both["regions"], ["A:3-5"])
        self.assertEqual(raw_daq["regions"], ["A:3", "A:5"])  # an empty cell never matches
        self.assertEqual(bridged["regions"], ["A:3-5"])

    def test_find_regions_feeds_trim_regions(self):
        write_support_table(self.workspace / "support.csv")

        found = self.env["find_regions"]("support.csv", "fraction_above_contour < 0.5")
        self.env["trim_regions"]("model.pdb", "out/trimmed.pdb", found["regions"], reason="outside density")

        self.assertEqual(residues_of(self.workspace / "out" / "trimmed.pdb")["A"], [1, 2, 6, 7, 8, 10])

    def test_find_regions_does_not_run_code(self):
        write_support_table(self.workspace / "support.csv")
        target = self.workspace / "owned.txt"
        for expression in (
            f"__import__('os').system('touch {target}')",
            f"open('{target}', 'w')",
            "().__class__.__bases__",
            "no_such_column < 1",
        ):
            with self.assertRaises(Exception, msg=expression):
                self.env["find_regions"]("support.csv", expression)
        self.assertFalse(target.exists())


class CryoZetaLimitTests(EnvironmentCase):
    def test_the_job_limit_reads_the_session_state(self):
        write_map(self.workspace / "map.mrc")
        (self.workspace / "protein.fasta").write_text(">A\nMKT\n")
        self.hooks.state["cryozeta_submissions"] = 3

        with patch.dict(os.environ, {"MODELING_MAX_CRYOZETA_JOBS": "3"}), \
                patch.object(tools, "_authenticated_cryozeta_client", side_effect=AssertionError("must not connect"), create=True):
            with self.assertRaisesRegex(Exception, "(?i)limit"):
                self.env["submit_cryozeta"]("map.mrc", protein_fasta_path="protein.fasta", contour_level=0.1, resolution=3.0)

        self.assertEqual(self.hooks.state["cryozeta_submissions"], 3)
        self.assertFalse(hasattr(tools, "_CRYOZETA_SUBMISSIONS"))


class TextTests(unittest.TestCase):
    """The prompt, the guide, and the docstrings."""

    def paragraphs(self):
        texts = {"prompt": prompts.SYSTEM_PROMPT, "overlay": prompts.CHILD_OVERLAY, "guide": GUIDE.read_text()}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            env = modeling_env.build_environment(root=root, workspace=root, hooks=RecordingHooks())
        for name in MODELING_FUNCTIONS:
            texts[f"docstring of {name}"] = inspect.getdoc(env[name]) or ""
            self.assertGreater(len(texts[f"docstring of {name}"]), 20, name)
        for label, text in texts.items():
            for paragraph in re.split(r"\n\s*\n", text):
                yield label, paragraph

    def test_prompt_keeps_the_approved_text_and_lists_the_functions(self):
        prompt = prompts.SYSTEM_PROMPT
        for phrase in (
            "You are CryoPilot's modeling agent",
            "# Working with the user",
            "# Your environment",
            "# Sub-agents",
            "# Rules",
            "# When you finish a model",
            "Never mirror an atomic model",
            "`rlm(task)`",
        ):
            self.assertIn(phrase, prompt)
        listing = modeling_env.functions_prompt()
        self.assertIn(listing, prompt)
        for name in MODELING_FUNCTIONS:
            self.assertEqual(len(re.findall(rf"^\W*`?{name}\(", listing, re.MULTILINE)), 1, name)
        self.assertNotIn("{FUNCTIONS", prompt)
        self.assertLess(len(prompt), 12000)
        self.assertTrue(prompts.CHILD_OVERLAY.strip())

    def test_qscore_is_never_offered_as_hand_evidence(self):
        offenders = [(label, paragraph.strip()[:200]) for label, paragraph in self.paragraphs()
                     if QSCORE.search(paragraph) and HAND.search(paragraph)]

        self.assertEqual(offenders, [])

    def test_run_qscore_writes_no_reference_record(self):
        source = inspect.getsource(tools.run_qscore)

        self.assertNotIn("reference", source.lower())
        self.assertNotIn("homolog", source.lower())
        self.assertNotIn("qscore", inspect.getsource(tools.compare_map_hands).lower())

    def test_no_function_has_a_fixed_trim_rule(self):
        self.assertFalse(hasattr(tools, "trim_unsupported_regions"))
        parameters = set(inspect.signature(tools.trim_regions).parameters)
        self.assertEqual(parameters & {"threshold", "cutoff", "window", "daq_scores_path", "min_score"}, set())

    def test_guide_has_the_ten_pipeline_stages(self):
        text = GUIDE.read_text()
        stages = re.findall(r"^## Stage (\d+): (.+)$", text, re.MULTILINE)

        self.assertEqual([int(number) for number, _ in stages], list(range(1, 11)))
        self.assertNotIn("trim_unsupported_regions", text)

    def test_guide_is_searchable_from_the_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            env = modeling_env.build_environment(root=root, workspace=root, hooks=RecordingHooks())
            hits = env["guide_search"]("contour")
            self.assertTrue(hits)
            for hit in hits:
                self.assertTrue(hit["section"])
                self.assertTrue(hit["excerpt"])
            section = env["guide_section"](hits[0]["section"])
            self.assertIn("contour", str(section).lower())
            for term in ("hand", "CryoZeta", "trim_regions", "refine", "final_summary.json", "VESPER"):
                self.assertTrue(env["guide_search"](term), term)
            trim_stage = str(env["guide_section"]("Stage 8"))
            self.assertIn("trim_regions", trim_stage)
            self.assertIn("find_regions", trim_stage)
            hand_stage = str(env["guide_section"]("Stage 4"))
            self.assertIn("VESPER", hand_stage)
            self.assertIsNone(QSCORE.search(hand_stage))
            with self.assertRaises(Exception):
                env["guide_section"]("no such section")


class ImportTests(unittest.TestCase):
    def test_environment_import_does_not_load_reconstruction_or_sdk_modules(self):
        code = (
            "import sys\n"
            f"sys.path[:0] = [{str(MODELING_ROOT)!r}, {str(RECONSTRUCTION_ROOT)!r}]\n"
            "import modeling_env, tools, prompts\n"
            "bad = sorted(name for name in ('harness', 'cryosparc_repl', 'cryosparc', 'relion_repl', 'agents') if name in sys.modules)\n"
            "print(bad)\n"
        )

        output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)

        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertEqual(output.stdout.strip(), "[]")


class SeamTests(unittest.TestCase):
    """The real harness over the real environment, with a fake model client."""

    def setUp(self):
        from session_store import SessionStore

        import modeling_harness
        import test_rlm_acceptance as fakes

        self.MH, self.fakes = modeling_harness, fakes
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspace = self.root / "workspaces" / "demo"
        self.workspace.mkdir(parents=True)
        write_map(self.workspace / "map.mrc")
        self.store = SessionStore(self.root / "sessions.sqlite3")
        self.addCleanup(self.store.close)
        self.session_id = modeling_harness.new_session(
            self.store, model="gpt-test", provider="openai", reasoning_effort=None, root=self.root, workspace=self.workspace)
        self.events = []
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)

    def harness(self, *responses):
        client = self.fakes.FakeClient(*responses)
        harness = self.MH.ModelingHarness(
            client=client, model="gpt-test", store=self.store, session_id=self.session_id, root=self.root,
            workspace=self.workspace, emit=lambda event, **payload: self.events.append({"event": event, **payload}))
        self.addCleanup(harness.close)
        return harness, client

    def test_a_modeling_function_runs_from_agent_code_and_a_child_sees_its_result(self):
        fakes = self.fakes
        harness, client = self.harness(
            fakes.run_code("r1", "info = map_info('map.mrc')\nprint(info)\nreport = rlm('Report the voxel size in info.')"),
            fakes.run_code("k1", "child_saw = dict(info)\nlisting = str(tools())"),
            fakes.final("Voxel size 1.5."),
            fakes.final("The voxel size is 1.5."),
        )

        result = harness.run_turn("What is the voxel size?")

        self.assertEqual((result.outcome, result.text), ("completed", "The voxel size is 1.5."))
        self.assertIsInstance(harness.namespace["info"], modeling_env.Result)
        self.assertEqual(harness.namespace["child_saw"], dict(harness.namespace["info"]))
        self.assertIn("rlm", harness.namespace["listing"])
        self.assertIn("memory_search", harness.namespace["listing"])
        calls = [e for e in self.events if e["event"] == "tool_call"]
        self.assertEqual([c["name"] for c in calls], ["run_code", "map_info", "rlm", "run_code"])
        self.assertEqual(calls[1]["parent"], calls[0]["call_id"])
        self.assertEqual(calls[1]["arguments"], {"map_path": "map.mrc"})
        self.assertEqual(calls[3]["parent"], calls[2]["call_id"])
        output = next(e for e in self.events if e["event"] == "tool_output" and e["name"] == "map_info")
        self.assertEqual(json.loads(output["text"]), json.loads(json.dumps(harness.namespace["info"])))
        root_request, child_request = fakes.blob(client.responses.calls[0]), fakes.blob(client.responses.calls[1])
        self.assertIn("You are CryoPilot's modeling agent", root_request)
        self.assertIn(str(self.workspace), root_request)
        overlay = json.dumps(prompts.CHILD_OVERLAY.strip()[:60])[1:-1]
        self.assertIn(overlay, child_request)
        self.assertNotIn(overlay, root_request)
        # The printed summary of the result reached the root agent's next request.
        self.assertIn("1.5", fakes.blob(client.responses.calls[3]["input"]))

    def test_view_shows_an_image_to_the_model(self):
        from PIL import Image

        fakes = self.fakes
        Image.new("RGB", (8, 8), (200, 0, 0)).save(self.workspace / "picture.png")
        harness, client = self.harness(fakes.run_code("r1", "view('picture.png')"), fakes.final("Red."))

        harness.run_turn("Look at the picture.")

        self.assertEqual(fakes.blob(client.responses.calls[1]["input"]).count('"input_image"'), 1)
        output = next(e for e in self.events if e["event"] == "tool_output" and e["name"] == "view")
        self.assertEqual(len(output["images"]), 1)

    def test_plain_python_and_sh_work_in_the_workspace(self):
        fakes = self.fakes
        harness, _ = self.harness(
            fakes.run_code("r1", "Path('note.txt').write_text('hello')\nout = sh('cat note.txt')\ntext = out['stdout']"),
            fakes.final("ok"),
        )

        harness.run_turn("Write and read a note.")

        self.assertEqual(harness.namespace["text"].strip(), "hello")
        self.assertEqual((self.workspace / "note.txt").read_text(), "hello")


if __name__ == "__main__":
    unittest.main()
