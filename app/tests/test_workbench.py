"""The workbench panels: state the server keeps per session, what the modeling
agent shows and reads through app requests, and the sequence and alignment files.

Run from the repository root:
    .venv/bin/python -m pytest app/tests/test_workbench.py -q
"""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.server import auth, sequences, workbench
from app.server import files as file_roots
from app.server.main import app
from app.server.state import bus, store

from test_files_daq_terminal import CSV_HEADER, daq_csv, daq_pdb, write_daq_run

HEADERS = {"Authorization": f"Bearer {auth.TOKEN}"}
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 32


@pytest.fixture
def client():
    return TestClient(app, headers=HEADERS)


@pytest.fixture
def project():
    project = store.create_project(title=f"Workbench {time.time_ns()}")
    file_roots.ensure_project_dirs(project["slug"])
    return project


@pytest.fixture
def session(project):
    return store.create_session(project_id=project["id"], kind="modeling", title="Panels", config={"model": "claude-sonnet-5-5"})


@pytest.fixture
def workspace(project):
    path = file_roots.modeling_workspace(project["slug"])
    (path / "data").mkdir(parents=True, exist_ok=True)
    return path


def ask(session, kind, **payload):
    return workbench.handle_agent_request(session, kind, payload)


class Listener:
    """A browser with the session open: collects what the server publishes."""

    def __init__(self, session_id):
        self.session_id = session_id
        self.queue = bus.subscribe(session_id)

    def events(self, kind):
        found = []
        while not self.queue.empty():
            event = self.queue.get_nowait()
            if event.get("type") == kind:
                found.append(event)
        return found

    def close(self):
        bus.unsubscribe(self.session_id, self.queue)


# ------------------------------------------------------------ browser state
def test_state_starts_empty_and_takes_a_browsers_panels(client, session):
    assert client.get(f"/api/sessions/{session['id']}/workbench").json() == {"revision": 0}
    listener = Listener(session["id"])
    try:
        panels = {
            "viewer": {
                "layers": [
                    {"key": "file:modeling:m.cif", "kind": "structure", "url": f"/api/projects/{session['project_id']}/files/raw?root=modeling&path=m.cif", "label": "m.cif"},
                    {"key": "drop", "kind": "structure", "url": "blob:http://x/1", "label": "dropped.pdb"},
                    {"key": "bad", "kind": "structure", "url": "http://evil.example/x.cif"},
                ],
                "focus": {"key": "file:modeling:m.cif", "chain": "A", "resnum": 45, "resname": "LYS"},
                "selection": {"count": 1, "residues": [{"chain": "A", "resnum": 45}]},
            },
            "sequence": {"root": "modeling", "path": "a.fasta", "cursor": {"record": 0, "index": 4}},
            "tab": "sequence",
        }
        reply = client.put(f"/api/sessions/{session['id']}/workbench", json={"client_id": "tab-1", "panels": panels})
        assert reply.status_code == 200
        state = reply.json()
        assert state["revision"] == 1
        assert [layer["key"] for layer in state["viewer"]["layers"]] == ["file:modeling:m.cif"]
        assert state["viewer"]["focus"]["resnum"] == 45
        assert state["sequence"]["cursor"] == {"record": 0, "index": 4}
        assert state["tab"] == "sequence"
        published = listener.events("workbench")
        assert len(published) == 1 and published[0]["origin"] == "tab-1"

        # The same panels again change nothing: no new revision, nothing published.
        again = client.put(f"/api/sessions/{session['id']}/workbench", json={"client_id": "tab-1", "panels": panels}).json()
        assert again["revision"] == 1
        assert listener.events("workbench") == []
        # A panel a browser leaves out keeps its stored value.
        partial = client.put(f"/api/sessions/{session['id']}/workbench", json={"client_id": "tab-2", "panels": {"tab": "viewer"}}).json()
        assert partial["revision"] == 2 and partial["sequence"]["path"] == "a.fasta"
        assert client.get(f"/api/sessions/{session['id']}/workbench").json()["revision"] == 2
    finally:
        listener.close()


def test_old_browser_cannot_undo_newer_panel_changes(client, session):
    url = f"/api/sessions/{session['id']}/workbench"
    client.put(url, json={"revision": 0, "panels": {"tab": "viewer"}})
    late = client.put(url, json={"revision": 0, "panels": {"tab": "sequence"}}).json()
    assert late["conflict"] and late["tab"] == "viewer" and late["revision"] == 1


def test_foreign_layers_rejected_and_old_saves_filtered(client, session):
    url = f"/api/sessions/{session['id']}/workbench"
    layer = {"key": "m", "kind": "structure", "url": "/api/projects/other/files/raw?root=modeling&path=model.cif"}
    panels = {"viewer": {"layers": [layer], "focus": {"key": "m", "resnum": 47}}}
    assert client.put(url, json={"panels": panels}).status_code == 400
    store.update_workbench(session["id"], lambda _: panels)
    assert client.get(url).json()["viewer"] == {"layers": []}
    viewer = workbench.agent_view(session)["viewer"]
    assert not viewer["layers"] and not viewer["focused_residue"]


def test_similar_attachment_names_preserve_distinct_bytes(project, workspace):
    import os
    from concurrent.futures import ThreadPoolExecutor
    from app.server import attachments

    root = file_roots.root_path(project["slug"], "files")
    inputs = []
    for name in ("one", "two"):
        path = root / name / "result.txt"
        path.parent.mkdir()
        path.write_text(name)
        os.utime(path, (1000, 1000))
        inputs.append({"type": "file", "root": "files", "path": f"{name}/result.txt"})
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda item: attachments.materialize(project, [item])[0], inputs * 2))
    assert results[:2] == results[2:] and results[0] != results[1]
    assert [(workspace / line.split(": ")[1]).read_text() for line in results[:2]] == ["one", "two"]
    assert attachments.materialize(project, inputs) == results[:2]


def test_a_bad_update_is_refused(client, session):
    assert client.put(f"/api/sessions/{session['id']}/workbench", json=["x"]).status_code == 400
    assert client.get("/api/sessions/nope/workbench").status_code == 404


# ------------------------------------------------------------ agent: viewer
def test_show_in_viewer_stores_layers_and_reveals_the_tab(session, workspace, project):
    (workspace / "data" / "model.pdb").write_text(daq_pdb())
    (workspace / "data" / "map.mrc").write_bytes(b"\0" * 64)
    listener = Listener(session["id"])
    try:
        result = ask(session, "show_viewer", model_path="data/model.pdb", map_path="data/map.mrc", contour=0.3, focus="A:2-4")
        assert result["browser_open"] is True
        assert [entry["path"] for entry in result["shown"]] == ["data/model.pdb", "data/map.mrc"]
        _, state = store.get_workbench(session["id"])
        model, density = state["viewer"]["layers"]
        assert model["key"] == "file:modeling:data/model.pdb" and model["source"] == "agent"
        assert model["url"] == f"/api/projects/{project['id']}/files/raw?root=modeling&path=data%2Fmodel.pdb"
        assert density["level"] == 0.3 and density["url"].endswith("&preview=1")
        assert state["viewer"]["focus_request"]["chain"] == "A"
        assert (state["viewer"]["focus_request"]["start"], state["viewer"]["focus_request"]["end"]) == (2, 4)
        assert state["tab"] == "viewer" and state["reveal"] == 1
        assert listener.events("workbench")[-1]["origin"] == "agent"

        # replace=False adds to what is shown.
        (workspace / "data" / "other.cif").write_text("data_x\n")
        ask(session, "show_viewer", model_path="data/other.cif", replace=False)
        _, state = store.get_workbench(session["id"])
        assert len(state["viewer"]["layers"]) == 3
        ask(session, "show_viewer", model_path="data/other.cif")
        _, state = store.get_workbench(session["id"])
        assert [layer["key"] for layer in state["viewer"]["layers"]] == ["file:modeling:data/other.cif"]
    finally:
        listener.close()


def test_show_in_viewer_stays_in_the_workspace(session, workspace, tmp_path):
    outside = tmp_path / "secret.pdb"
    outside.write_text(daq_pdb())
    # An absolute path outside is read as a path inside the workspace, where it does not exist.
    with pytest.raises(workbench.WorkbenchError, match="No such file"):
        ask(session, "show_viewer", model_path=str(outside))
    with pytest.raises(workbench.WorkbenchError, match="outside"):
        ask(session, "show_viewer", model_path="../../secret.pdb")
    with pytest.raises(workbench.WorkbenchError, match="No such file"):
        ask(session, "show_viewer", model_path="data/missing.pdb")
    (workspace / "data" / "notes.txt").write_text("x")
    with pytest.raises(workbench.WorkbenchError, match="not a model"):
        ask(session, "show_viewer", model_path="data/notes.txt")
    with pytest.raises(workbench.WorkbenchError, match="model_path"):
        ask(session, "show_viewer")


def test_focus_text_is_parsed():
    assert workbench.parse_focus("A") == {"chain": "A", "start": None, "end": None}
    assert workbench.parse_focus("B:45") == {"chain": "B", "start": 45, "end": 45}
    assert workbench.parse_focus("H:40-60") == {"chain": "H", "start": 40, "end": 60}
    assert workbench.parse_focus("") is None
    with pytest.raises(workbench.WorkbenchError):
        workbench.parse_focus("A:forty")


# --------------------------------------------------------------- agent: DAQ
def test_show_daq_finds_the_run_for_a_model(session, workspace):
    write_daq_run(workspace)
    result = ask(session, "show_daq", model_path="data/model.pdb", focus="A:2")
    assert result["scores_path"] == "outputs/check/daq/candidate_001/daq_scores.csv"
    assert result["coloured_model"] is True
    assert result["summary"]["scored"] == 8
    assert result["summary"]["weakest_regions"]
    _, state = store.get_workbench(session["id"])
    assert state["tab"] == "daq"
    assert state["daq"] == {"path": result["scores_path"], "metric": "aa_mean", "shown": True, "model": "data/model.pdb"}
    keys = [layer["key"] for layer in state["viewer"]["layers"]]
    assert keys == [workbench.DAQ_MODEL_KEY, workbench.DAQ_MAP_KEY]
    assert state["viewer"]["focus_request"]["key"] == workbench.DAQ_MODEL_KEY


def test_show_daq_takes_a_table_with_any_name_and_lists_it(client, session, workspace, project):
    # A table the agent wrote itself, named after the map it scored against.
    (workspace / "data" / "model.pdb").write_text(daq_pdb())
    (workspace / "data" / "map.mrc").write_bytes(b"\0" * 64)
    (workspace / "outputs").mkdir(exist_ok=True)
    (workspace / "outputs" / "J30_scores.csv").write_text(CSV_HEADER + daq_csv())
    assert client.get(f"/api/projects/{project['id']}/daq").json()["results"] == []

    ask(session, "show_viewer", model_path="data/model.pdb", map_path="data/map.mrc")
    result = ask(session, "show_daq", scores_path="outputs/J30_scores.csv", model_path="data/model.pdb", map_path="data/map.mrc")
    # The coloured copies take the place of the plain ones.
    _, state = store.get_workbench(session["id"])
    assert [layer["key"] for layer in state["viewer"]["layers"]] == [workbench.DAQ_MODEL_KEY, workbench.DAQ_MAP_KEY]
    assert result["coloured_model"] is True and result["map_path"] == "data/map.mrc"
    # The DAQ tab now lists the table, tied to the model and map the agent named.
    listed = client.get(f"/api/projects/{project['id']}/daq").json()["results"]
    assert [entry["path"] for entry in listed] == ["outputs/J30_scores.csv"]
    assert listed[0]["model_relative"] == "data/model.pdb" and listed[0]["structure_available"] is True
    structure = client.get(f"/api/projects/{project['id']}/daq/structure", params={"path": "outputs/J30_scores.csv", "metric": "aa_mean"})
    assert structure.status_code == 200

    scores = ask(session, "daq_scores", chain="A", residues="1-4")
    assert scores["scores_path"] == "outputs/J30_scores.csv"
    assert [row["resnum"] for row in scores["rows"]] == [1, 2, 3, 4, 4]


def test_show_daq_says_what_is_missing(session, workspace):
    (workspace / "data" / "model.pdb").write_text(daq_pdb())
    with pytest.raises(workbench.WorkbenchError, match="Run run_daq"):
        ask(session, "show_daq", model_path="data/model.pdb")
    with pytest.raises(workbench.WorkbenchError, match="scores_path"):
        ask(session, "show_daq")
    with pytest.raises(workbench.WorkbenchError, match="show_daq first"):
        ask(session, "daq_scores")


# ------------------------------------------------------ agent: reading back
def test_panel_state_reads_paths_not_urls(client, session, workspace):
    write_daq_run(workspace)
    (workspace / "data" / "query.fasta").write_text(">heavy chain\nEVQLVESGGGLVQPGGSLRLSCAAS\n")
    ask(session, "show_viewer", model_path="data/model.pdb", map_path="data/map.mrc", contour=0.5)
    ask(session, "show_sequence", path="data/query.fasta", chains={"heavy chain": "H"})
    # A browser reports the residue the user clicked and the level it shows.
    _, state = store.get_workbench(session["id"])
    layers = [dict(layer, status="ready") for layer in state["viewer"]["layers"]]
    layers[1]["sigma"] = 1.8
    client.put(f"/api/sessions/{session['id']}/workbench", json={"client_id": "tab", "panels": {
        "viewer": {"layers": layers, "focus": {"chain": "A", "resnum": 2, "resname": "LYS"}, "selection": {"count": 0, "residues": []}},
    }})
    view = ask(session, "read")
    model, density = view["viewer"]["layers"]
    assert model == {"kind": "model", "label": "model.pdb", "path": "data/model.pdb", "visible": True, "status": "ready", "color": "chain"}
    assert density["path"] == "data/map.mrc" and density["sigma"] == 1.8
    assert view["viewer"]["focused_residue"]["resnum"] == 2
    assert view["sequence"] == {"root": "modeling", "path": "data/query.fasta", "cursor": None, "chains": {"heavy chain": "H"}}
    assert view["tab"] == "sequence" and view["browser_open"] is False


def test_a_level_round_trip_between_the_user_and_the_agent(client, session, workspace):
    write_daq_run(workspace)
    ask(session, "show_viewer", model_path="data/model.pdb", map_path="data/map.mrc")

    def report(sigma):
        _, state = store.get_workbench(session["id"])
        layers = [dict(layer, status="ready") for layer in state["viewer"]["layers"]]
        layers[1].pop("level", None)
        layers[1]["sigma"] = sigma
        client.put(f"/api/sessions/{session['id']}/workbench", json={"client_id": "tab", "panels": {
            "viewer": {"layers": layers, "focus": None, "selection": {"count": 0, "residues": []}}}})

    # The user raises the level by hand; the agent reads that level.
    report(3.0)
    assert ask(session, "read")["viewer"]["layers"][1]["sigma"] == 3.0
    # The agent asks for 3.5 sigma; the stored map has that level, not the user's 3.0.
    shown = ask(session, "show_viewer", model_path="data/model.pdb", map_path="data/map.mrc", sigma=3.5)
    assert shown["shown"][1] == {"kind": "volume", "path": "data/map.mrc", "sigma": 3.5}
    _, state = store.get_workbench(session["id"])
    density = state["viewer"]["layers"][1]
    assert density["sigma"] == 3.5 and "level" not in density
    # The browser shows it and reports the same level back.
    report(3.5)
    assert ask(session, "read")["viewer"]["layers"][1]["sigma"] == 3.5
    with pytest.raises(workbench.WorkbenchError, match="not both"):
        ask(session, "show_viewer", map_path="data/map.mrc", contour=0.3, sigma=3.5)
    with pytest.raises(workbench.WorkbenchError, match="needs a map"):
        ask(session, "show_viewer", model_path="data/model.pdb", sigma=3.5)


# --------------------------------------------------------- sequences, MSAs
def test_fasta_records_and_chain_ids(tmp_path):
    path = tmp_path / "a.fasta"
    path.write_text(">1ABC_1|Chains A, B[auth C]|Protein\nMKV\nLLE\n>chain_D\nGGS\n>plain name\nAAA*\n")
    data = sequences.read_sequences(path)
    assert [record["sequence"] for record in data["records"]] == ["MKVLLE", "GGS", "AAA"]
    assert data["records"][0]["chains"] == ["A", "C"]
    assert data["records"][1]["chains"] == ["D"]
    assert data["records"][2]["chains"] == []
    empty = tmp_path / "empty.fasta"
    empty.write_text("no header\n")
    with pytest.raises(sequences.SequenceError):
        sequences.read_sequences(empty)


def test_a3m_insertions_are_dropped(tmp_path):
    path = tmp_path / "q.a3m"
    path.write_text("#A3M\n>query\nMKVLLE\n>hit1/12-17\nMKaaVL-E\n>hit2\nMR.VLLE\n")
    data = sequences.read_alignment(path)
    assert data["columns"] == 6
    assert [row["sequence"] for row in data["rows"]] == ["MKVLLE", "MKVL-E", "MRVLLE"]
    assert data["rows"][1]["start"] == 12
    assert data["rows"][1]["identity"] == 1.0
    assert data["rows"][2]["identity"] == round(5 / 6, 3)
    summary = sequences.summarize_alignment(data)
    assert summary["sequences"] == 3 and summary["query"] == {"name": "query", "length": 6}


def test_stockholm_and_clustal(tmp_path):
    sto = tmp_path / "f.sto"
    sto.write_text("# STOCKHOLM 1.0\n#=GF ID test\nseqA/1-6 MKV.LE\nseqB     MKVA-E\n#=GC SS_cons ......\nseqA/1-6 GG\nseqB     GG\n//\n")
    data = sequences.read_alignment(sto)
    assert [row["name"] for row in data["rows"]] == ["seqA/1-6", "seqB"]
    assert [row["sequence"] for row in data["rows"]] == ["MKV-LEGG", "MKVA-EGG"]
    aln = tmp_path / "f.aln"
    aln.write_text("CLUSTAL W\n\nseq1  MKV-LE\nseq2  MKVALE\n      *** **\n")
    assert [row["sequence"] for row in sequences.read_alignment(aln)["rows"]] == ["MKV-LE", "MKVALE"]


def test_sequence_endpoint_reads_any_project_root(client, project, workspace):
    (workspace / "data" / "q.a3m").write_text(">q\nMKV\n>h\nMKI\n")
    reply = client.get(f"/api/projects/{project['id']}/sequences", params={"root": "modeling", "path": "data/q.a3m"})
    assert reply.status_code == 200
    body = reply.json()
    assert body["kind"] == "alignment" and body["columns"] == 3 and len(body["rows"]) == 2
    assert client.get(f"/api/projects/{project['id']}/sequences", params={"root": "modeling", "path": "../../etc/passwd"}).status_code in (400, 404)
    (workspace / "data" / "bad.fasta").write_text("nothing\n")
    assert client.get(f"/api/projects/{project['id']}/sequences", params={"root": "modeling", "path": "data/bad.fasta"}).status_code == 422


def test_show_alignment_summarizes_for_the_agent(session, workspace):
    (workspace / "data" / "q.a3m").write_text(">q\nMKVLLE\n>h1\nMKVLIE\n>h2\nMRVLLE\n")
    result = ask(session, "show_alignment", path="data/q.a3m")
    assert result["sequences"] == 3 and result["columns"] == 6
    _, state = store.get_workbench(session["id"])
    assert state["msa"] == {"root": "modeling", "path": "data/q.a3m", "cursor": None} and state["tab"] == "msa"
    (workspace / "data" / "notes.md").write_text("x")
    with pytest.raises(workbench.WorkbenchError, match="not a"):
        ask(session, "show_alignment", path="data/notes.md")


# ---------------------------------------------------------------- snapshots
def test_a_snapshot_needs_an_open_browser(session, workspace):
    (workspace / "data" / "model.pdb").write_text(daq_pdb())
    with pytest.raises(workbench.WorkbenchError, match="No browser"):
        ask(session, "snapshot")


def test_a_snapshot_comes_back_from_the_browser(client, session, workspace):
    (workspace / "data" / "model.pdb").write_text(daq_pdb())
    ask(session, "show_viewer", model_path="data/model.pdb")
    listener = Listener(session["id"])
    try:
        result = {}

        def take():
            result.update(ask(session, "snapshot", output_path="outputs/view.png"))

        worker = threading.Thread(target=take)
        worker.start()
        request = None
        for _ in range(100):
            found = listener.events("snapshot_request")
            if found:
                request = found[0]
                break
            time.sleep(0.02)
        assert request is not None
        image = "data:image/png;base64," + base64.b64encode(PNG).decode()
        reply = client.post(f"/api/sessions/{session['id']}/workbench/snapshots/{request['id']}", json={"image": image})
        assert reply.json() == {"taken": True}
        worker.join(5)
        assert result["image_path"] == "outputs/view.png"
        assert (workspace / "outputs" / "view.png").read_bytes() == PNG
        # A late or unknown answer is not taken.
        assert client.post(f"/api/sessions/{session['id']}/workbench/snapshots/{request['id']}", json={"image": image}).json() == {"taken": False}
    finally:
        listener.close()


def test_a_snapshot_must_be_a_png(session):
    slot = {"event": threading.Event(), "data": None, "session_id": session["id"]}
    workbench._snapshots["r1"] = slot
    try:
        with pytest.raises(workbench.WorkbenchError):
            workbench.deliver_snapshot(session["id"], "r1", "data:image/jpeg;base64,AAAA")
        assert workbench.deliver_snapshot("other", "r1", None, error="x") is False
        assert workbench.deliver_snapshot(session["id"], "r1", None, error="WebGL lost") is True
        assert slot["error"] == "WebGL lost"
    finally:
        workbench._snapshots.pop("r1", None)


# ------------------------------------------------------- the driver's reply
def test_an_app_request_gets_a_reply_on_the_drivers_stdin(monkeypatch, session, workspace):
    sent = []

    class Process:
        def send(self, message):
            sent.append(message)

    monkeypatch.setattr(workbench, "processes", {session["id"]: Process()})
    (workspace / "data" / "q.fasta").write_text(">q\nMKVLLEGGS\n")
    workbench.answer_agent_request(session["id"], {"id": "a1", "kind": "show_sequence", "payload": {"path": "data/q.fasta"}})
    workbench.answer_agent_request(session["id"], {"id": "a2", "kind": "show_sequence", "payload": {"path": "data/none.fasta"}})
    workbench.answer_agent_request(session["id"], {"id": "a3", "kind": "nonsense", "payload": {}})
    assert sent[0]["id"] == "a1" and sent[0]["ok"] is True and sent[0]["result"]["records"][0]["length"] == 9
    assert sent[1] == {"op": "app_reply", "id": "a2", "ok": False, "error": "No such file: data/none.fasta"}
    assert sent[2]["ok"] is False and "Unknown panel request" in sent[2]["error"]
    json.dumps(sent)  # every reply is plain JSON


def test_the_state_goes_with_the_session(session):
    store.update_workbench(session["id"], lambda state: {**state, "tab": "msa"})
    assert store.get_workbench(session["id"])[0] == 1
    store.delete_session(session["id"]) if hasattr(store, "delete_session") else pytest.skip("no session delete")
    assert store.get_workbench(session["id"]) == (0, {})


def test_a_driver_app_request_is_answered_and_leaves_no_transcript_row(monkeypatch, session, workspace):
    from app.server import state

    replies = []
    answered = threading.Event()

    class Process:
        def send(self, message):
            replies.append(message)
            answered.set()

    monkeypatch.setattr(workbench, "processes", {session["id"]: Process()})
    (workspace / "data" / "q.fasta").write_text(">q\nMKVLLEGGS\n")
    before = store.list_modeling_events(session["id"])
    state.on_driver_event(session["id"], {"event": "app_request", "id": "r9", "kind": "show_sequence", "payload": {"path": "data/q.fasta"}})
    assert answered.wait(5)
    assert replies[0]["id"] == "r9" and replies[0]["ok"] is True
    assert store.list_modeling_events(session["id"]) == before


def test_paths_a_browser_stores_stay_in_the_workspace(client, project, session, workspace, tmp_path):
    secret = workspace.parent / "secret.csv"
    secret.write_text(CSV_HEADER + daq_csv())
    for path in ("../secret.csv", "/etc/hosts", f"{workspace}/../secret.csv", "a/../../secret.csv"):
        state = client.put(f"/api/sessions/{session['id']}/workbench",
                           json={"client_id": "tab", "panels": {"daq": {"path": path, "model": "/etc/hosts", "shown": True}}}).json()
        assert state.get("daq") is None, path
    # Model and map links come only from the agent, whatever a browser sends.
    write_daq_run(workspace)
    table = "outputs/check/daq/candidate_001/daq_scores.csv"
    state = client.put(f"/api/sessions/{session['id']}/workbench",
                       json={"client_id": "tab", "panels": {"daq": {"path": table, "model": "/etc/hosts", "map": "../x.mrc"}}}).json()
    assert state["daq"] == {"path": table, "metric": "aa_mean", "shown": False}
    assert ask(session, "read")["daq"]["scores_path"] == table
    listed = client.get(f"/api/projects/{project['id']}/daq").json()["results"]
    assert all(not entry["path"].startswith("..") for entry in listed)
