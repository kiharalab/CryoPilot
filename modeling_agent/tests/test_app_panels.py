"""The panel functions: what they send to the app, and what they refuse."""
from __future__ import annotations

import base64
import sys
import tempfile
import threading
import unittest
from pathlib import Path

MODELING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODELING_ROOT))
sys.path.insert(0, str(MODELING_ROOT.parent / "app" / "server" / "drivers"))

import modeling_env  # noqa: E402
from modeling_env import EnvHooks, ToolError  # noqa: E402

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


class AppHooks(EnvHooks):
    """Hooks of a session in the app: records each request and answers it."""

    def __init__(self, answers=None):
        super().__init__()
        self.requests = []
        self.answers = answers or {}
        self.workspace = None

    def app_request(self, kind, payload, timeout=30.0):
        self.requests.append((kind, payload, timeout))
        answer = self.answers.get(kind, {})
        if isinstance(answer, Exception):
            raise answer
        if kind == "snapshot":
            target = self.workspace / "outputs" / "viewer" / "snapshot.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(PNG)
            return {"image_path": "outputs/viewer/snapshot.png", "layers": 2}
        return answer


class PanelFunctionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name).resolve()
        self.workspace = self.root / "workspaces" / "fab"
        (self.workspace / "outputs").mkdir(parents=True)
        (self.root / "workspaces" / "other").mkdir(parents=True)
        (self.root / "workspaces" / "other" / "secret.cif").write_text("data_x\n")
        for name in ("model.cif", "map.mrc", "scores.csv", "fab.fasta", "fab.a3m"):
            (self.workspace / name).write_text("x\n")
        self.hooks = AppHooks({
            "show_viewer": {"shown": [{"kind": "structure", "path": "model.cif"}, {"kind": "volume", "path": "map.mrc", "level": 0.02}],
                            "browser_open": True},
            "show_daq": {"scores_path": "scores.csv", "summary": {"scored": 10, "residues": 12, "mean_19_residue_aa": 0.4,
                                                                  "weakest_regions": [{"region": "H:95-99", "lowest_mean": -0.3}]},
                         "browser_open": False},
            "show_sequence": {"path": "fab.fasta", "records": [{"name": "heavy", "length": 120, "chains": "H"}], "browser_open": True},
            "show_alignment": {"path": "fab.a3m", "sequences": 30, "columns": 120, "median_identity_to_query": 0.5, "browser_open": True},
            "read": {"tab": "viewer", "browser_open": True, "viewer": {"layers": [{"kind": "model", "path": "model.cif", "visible": True}],
                                                                       "focused_residue": {"chain": "H", "resnum": 97, "resname": "TYR"},
                                                                       "selection": {"count": 0}}},
            "daq_scores": {"rows": [{"chain": "H", "resnum": 97}], "matched": 1, "returned": 1, "scores_path": "scores.csv"},
        })
        self.hooks.workspace = self.workspace
        self.env = modeling_env.build_environment(root=self.root, workspace=self.workspace, hooks=self.hooks)

    def tearDown(self):
        self.folder.cleanup()

    def test_show_in_viewer_sends_workspace_paths(self):
        result = self.env["show_in_viewer"](str(self.workspace / "model.cif"), "map.mrc", contour=0.02, focus="H:95-102")
        kind, payload, _ = self.hooks.requests[-1]
        self.assertEqual(kind, "show_viewer")
        self.assertEqual(payload["model_path"], "model.cif")
        self.assertEqual(payload["map_path"], "map.mrc")
        self.assertEqual(payload["focus"], "H:95-102")
        self.assertTrue(payload["replace"])
        self.assertIn("map.mrc at 0.02", str(result))

    def test_show_in_viewer_takes_the_level_in_sigma(self):
        self.hooks.answers["show_viewer"] = {"shown": [{"kind": "volume", "path": "map.mrc", "sigma": 3.5}], "browser_open": True}
        result = self.env["show_in_viewer"]("model.cif", "map.mrc", sigma=3.5)
        _, payload, _ = self.hooks.requests[-1]
        self.assertEqual(payload["sigma"], 3.5)
        self.assertEqual(payload["contour"], 0.0)
        self.assertIn("map.mrc at 3.5 sigma", str(result))
        with self.assertRaises(ToolError):
            self.env["show_in_viewer"]("model.cif", "map.mrc", contour=0.3, sigma=3.5)
        self.assertEqual(len(self.hooks.requests), 1)

    def test_paths_outside_the_workspace_are_refused(self):
        for path in ("../other/secret.cif", str(self.root / "workspaces" / "other" / "secret.cif"), "/etc/hosts"):
            with self.assertRaises(ToolError, msg=path):
                self.env["show_in_viewer"](path)
        self.assertEqual(self.hooks.requests, [])

    def test_a_missing_file_is_refused_before_the_app_is_asked(self):
        with self.assertRaises(FileNotFoundError):
            self.env["show_alignment"]("missing.a3m")
        self.assertEqual(self.hooks.requests, [])

    def test_show_daq_reports_the_weakest_regions_and_a_closed_browser(self):
        result = self.env["show_daq"]("scores.csv", model_path="model.cif", map_path="map.mrc", focus="H:97")
        kind, payload, _ = self.hooks.requests[-1]
        self.assertEqual((kind, payload["scores_path"], payload["model_path"]), ("show_daq", "scores.csv", "model.cif"))
        self.assertIn("H:95-99", str(result))
        self.assertIn("No browser has this session open", str(result))

    def test_show_daq_needs_a_table_or_a_model(self):
        with self.assertRaises(ToolError):
            self.env["show_daq"]()

    def test_sequences_and_alignments(self):
        self.env["show_sequence"]("fab.fasta", chains={"heavy": "H"})
        self.assertEqual(self.hooks.requests[-1][1], {"path": "fab.fasta", "chains": {"heavy": "H"}})
        result = self.env["show_alignment"]("fab.a3m")
        self.assertIn("30 sequences x 120 columns", str(result))
        with self.assertRaises(ToolError):
            self.env["show_sequence"]("fab.fasta", chains=["H"])

    def test_panel_state_and_scores(self):
        state = self.env["panel_state"]()
        self.assertIn("User focused H:97 TYR", str(state))
        self.assertEqual(state["viewer"]["focused_residue"]["resnum"], 97)
        rows = self.env["daq_panel_scores"]("H", "95-99")
        self.assertEqual(self.hooks.requests[-1][1], {"chain": "H", "residues": "95-99", "limit": 200})
        self.assertEqual(rows["rows"][0]["resnum"], 97)

    def test_snapshot_returns_the_picture_to_the_agent(self):
        result = self.env["viewer_snapshot"]()
        self.assertEqual(result["image_path"], "outputs/viewer/snapshot.png")
        self.assertEqual(result.images, [str(self.workspace / "outputs" / "viewer" / "snapshot.png")])
        self.assertGreater(self.hooks.requests[-1][2], 30)
        with self.assertRaises(ToolError):
            self.env["viewer_snapshot"]("../other/x.png")

    def test_app_refusals_reach_the_agent(self):
        self.hooks.answers["show_viewer"] = ToolError("The viewer is busy")
        with self.assertRaisesRegex(ToolError, "busy"):
            self.env["show_in_viewer"]("model.cif")

    def test_outside_the_app_the_functions_say_so(self):
        env = modeling_env.build_environment(root=self.root, workspace=self.workspace, hooks=EnvHooks())
        with self.assertRaisesRegex(ToolError, "CryoPilot app"):
            env["show_in_viewer"]("model.cif")
        with self.assertRaisesRegex(ToolError, "CryoPilot app"):
            env["panel_state"]()


class AppRequestsTests(unittest.TestCase):
    """The driver side: a request waits for the reply with its id."""

    def setUp(self):
        import protocol

        self.protocol = protocol
        self.sent = []

        class Emitter:
            def emit(inner, event, **payload):
                self.sent.append((event, payload))

        self.requests = protocol.AppRequests(Emitter())

    def answer_soon(self, **reply):
        def run():
            while not self.sent:
                threading.Event().wait(0.01)
            self.requests.deliver({"id": self.sent[-1][1]["id"], **reply})

        threading.Thread(target=run, daemon=True).start()

    def test_the_reply_with_the_same_id_is_returned(self):
        self.answer_soon(ok=True, result={"tab": "daq"})
        self.assertEqual(self.requests.request("read", {}, timeout=5), {"tab": "daq"})
        self.assertEqual(self.sent[0][0], "app_request")
        self.assertEqual(self.sent[0][1]["kind"], "read")

    def test_an_error_reply_raises(self):
        self.answer_soon(ok=False, error="No such file: x.cif")
        with self.assertRaisesRegex(self.protocol.AppRequestError, "x.cif"):
            self.requests.request("show_viewer", {}, timeout=5)

    def test_no_reply_times_out_and_a_late_reply_is_dropped(self):
        with self.assertRaises(TimeoutError):
            self.requests.request("read", {}, timeout=0.1)
        self.requests.deliver({"id": self.sent[-1][1]["id"], "ok": True})  # nobody waits; no error


if __name__ == "__main__":
    unittest.main()
