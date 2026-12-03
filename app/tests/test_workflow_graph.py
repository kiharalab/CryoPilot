"""Tests for the workflow graph: build_graph, the transcript reader, and the route.

Most tests call the pure ``build_graph`` with small dicts. The route tests
build a project folder from the trimmed job documents in ``fixtures/cryosparc``,
a RELION folder, and a session database, and check that the route reads them
without writing anything.

Run from the repository root:
    .venv/bin/python -m pytest app/tests/test_workflow_graph.py -q
"""

from __future__ import annotations

import json
import os
import random
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.server import auth, cryosparc_jobs, relion_bridge, state, workflow_graph as wg
from app.server.main import app
from app.server.state import store

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cryosparc"
HEADERS = {"Authorization": f"Bearer {auth.TOKEN}"}
BASE = datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc)


def at(minutes: float) -> str:
    return (BASE + timedelta(minutes=minutes)).isoformat()


def job(uid, job_type="homo_abinit", status="completed", parents=(), inputs=(), minute=None, **extra):
    """A parse_job-shaped job created at minute ``minute`` (default: its number)."""

    number = int(uid[1:])
    return {
        "uid": uid,
        "type": job_type,
        "type_title": cryosparc_jobs.job_type_title(job_type),
        "title": extra.pop("title", ""),
        "status": status,
        "created_at": at(number if minute is None else minute),
        "started_at": None,
        "completed_at": None,
        "queue_message": None,
        "parents": list(parents),
        "inputs": [{"name": name, "type": "", "job_uid": source, "output": name} for name, source in inputs],
        "is_final_result": False,
        "resolution_A": None,
        "volumes": [],
        **extra,
    }


def call(item_id, code, *, tool="run_code", output="", ok=True, minute=None, done=True, images=(), note="", finished=None):
    """A tool call as read_tool_calls returns it, made at minute ``minute`` (default: item_id).

    It ends half a minute later, or at minute ``finished``.
    """

    minute = item_id if minute is None else minute
    finished = minute + 0.5 if finished is None else finished
    return {
        "item_id": item_id,
        "tool": tool,
        "code": code,
        "condition": "",
        "created_at": at(minute),
        "ok": ok if done else None,
        "output": output if done else None,
        "completed_at": at(finished) if done else None,
        "images": [{"item_id": item, "index": 1} for item in images],
        "note": note,
    }


def turn(minute, *calls):
    """The calls of one turn: ``(item_id, code, output, finished)``. They share the turn's time and run one after another."""

    return [call(item_id, code, output=output, minute=minute, finished=finished) for item_id, code, output, finished in calls]


def view(item_id, image_item, minute=None):
    return call(item_id, "", tool="view_image", output="Image added.", minute=minute, images=[image_item])


def record(job_id, inputs=None, *, session="h1", returned=(), status="completed", created=0.0, error=None, params=None, map_sources=None):
    epoch = (BASE + timedelta(minutes=created)).timestamp()
    entry_record = {
        "id": job_id,
        "type": job_id.split("/")[0],
        "title": f"Title of {job_id}",
        "session_id": session,
        "created_at": epoch,
        "started_at": epoch,
        "inputs": inputs or {},
        "params": params or {},
        "lineage": {},
        "gpus": [0],
        "returned": [{"job_uid": uid, "kind": "external", "outputs": ["volume"]} for uid in returned],
    }
    if error:
        entry_record["error"] = error
    return {
        "id": job_id,
        "record": entry_record,
        "state": {"status": status, "exit_code": 0, "elapsed_s": 60.0},
        "resolution_A": None,
        "map_sources": map_sources or {},
    }


PLOT = """import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Histogram of defocus values
values = np.load('defocus.npy')
plt.hist(values, bins=50)
plt.savefig('plots/defocus.png')
"""


def numpy_script(lines=12, comment="Compare the two half maps"):
    body = [f"# {comment}", "import numpy as np", "a = np.zeros(4)"]
    while len(body) - 1 < lines:
        body.append(f"a = a + {len(body)}")
    return "\n".join(body) + "\n"


def nodes_by_id(graph):
    return {node["id"]: node for node in graph["nodes"]}


def edge_set(graph, kind=None):
    return {(edge["source"], edge["target"], edge["kind"], edge["label"]) for edge in graph["edges"] if kind in (None, edge["kind"])}


def check_invariants(graph):
    ids = [node["id"] for node in graph["nodes"]]
    assert len(ids) == len(set(ids))
    edge_ids = [edge["id"] for edge in graph["edges"]]
    assert len(edge_ids) == len(set(edge_ids))
    known = set(ids)
    for edge in graph["edges"]:
        assert edge["source"] in known and edge["target"] in known, edge
        assert edge["kind"] in ("data", "reference", "after")
    for node in graph["nodes"]:
        assert node["stage"] in wg.STAGES
        assert node["status"] in ("building", "queued", "running", "completed", "failed", "killed", "unknown")


# ------------------------------------------------------------ CryoSPARC
def test_parents_give_labelled_data_edges_one_per_pair():
    jobs = [
        job("J1", "import_movies"),
        job("J2", "patch_motion_correction_multi", parents=["J1"], inputs=[("movies", "J1")]),
        job("J3", "blob_picker_gpu", parents=["J2"]),
        job("J4", "extract_micrographs_multi", parents=["J2", "J3"], inputs=[("micrographs", "J2"), ("particles", "J3"), ("micrographs", "J3")]),
    ]
    graph = wg.build_graph(jobs, [], [])
    check_invariants(graph)
    assert edge_set(graph) == {
        ("cs:J1", "cs:J2", "data", "movies"),
        ("cs:J2", "cs:J3", "data", None),
        ("cs:J2", "cs:J4", "data", "micrographs"),
        ("cs:J3", "cs:J4", "data", "particles, micrographs"),
    }
    nodes = nodes_by_id(graph)
    assert nodes["cs:J2"]["type_title"] == "Patch Motion Correction"
    assert nodes["cs:J2"]["stage"] == "motion_ctf" and nodes["cs:J4"]["stage"] == "particles"
    assert nodes["cs:J1"]["details"] == {"queue_message": None}


def test_a_parent_outside_the_workspace_is_a_stub():
    graph = wg.build_graph([job("J5", "nonuniform_refine_new", parents=["J90", "J4"])], [], [])
    check_invariants(graph)
    nodes = nodes_by_id(graph)
    for uid in ("J90", "J4"):
        stub = nodes[f"cs:{uid}"]
        assert stub["outside"] is True and stub["label"] == uid and stub["system"] == "cryosparc"
        assert stub["status"] == "unknown"
    assert nodes["cs:J5"]["outside"] is False
    assert ("cs:J90", "cs:J5", "data", None) in edge_set(graph)


def test_cryosparc_status_mapping():
    expected = {
        "building": "building",
        "queued": "queued",
        "launched": "queued",
        "started": "running",
        "running": "running",
        "waiting": "running",
        "completed": "completed",
        "failed": "failed",
        "killed": "killed",
        "something new": "unknown",
    }
    jobs = [job(f"J{index + 1}", status=status) for index, status in enumerate(expected)]
    nodes = nodes_by_id(wg.build_graph(jobs, [], []))
    for index, status in enumerate(expected.values()):
        assert nodes[f"cs:J{index + 1}"]["status"] == status


def test_every_job_type_has_a_stage():
    for job_type in cryosparc_jobs.JOB_TYPE_TITLES:
        assert job_type in wg.CRYOSPARC_STAGES, job_type
    assert wg.CRYOSPARC_STAGES[cryosparc_jobs.EXTERNAL_JOB_TYPE] == "external"
    assert wg.EXTERNAL_JOB_TYPE == cryosparc_jobs.EXTERNAL_JOB_TYPE
    source = (REPO_ROOT / "reconstruction_agent" / "relion_repl.py").read_text()
    made = set(re.findall(r'_new_job\(\s*"([A-Za-z0-9]+)"', source)) | set(re.findall(r'job_type="([A-Za-z0-9]+)"', source))
    assert made and made <= set(wg.RELION_TYPES), made - set(wg.RELION_TYPES)
    assert set(wg.CRYOSPARC_STAGES.values()) | {stage for stage, _title in wg.RELION_TYPES.values()} <= set(wg.STAGES)
    assert wg.build_graph([job("J1", "a_type_nobody_knows")], [], [])["nodes"][0]["stage"] == "utility"


def test_parse_job_input_connections():
    doc = {
        "uid": "J8",
        "spec": {
            "type": "nonuniform_refine_new",
            "inputs": {
                "particles": {"type": "particle", "title": "Particles", "connections": [{"job_uid": "J6", "output": "particles_selected", "results": []}]},
                "volume": {"type": "volume", "connections": [{"job_uid": "J7", "output": "volume_class_0"}]},
                "mask": {"type": "mask", "connections": []},
            },
        },
        "parents": ["J6", "J7"],
    }
    assert cryosparc_jobs.parse_job(doc)["inputs"] == [
        {"name": "particles", "type": "particle", "job_uid": "J6", "output": "particles_selected"},
        {"name": "volume", "type": "volume", "job_uid": "J7", "output": "volume_class_0"},
    ]
    v4 = {"uid": "J3", "job_type": "homo_abinit", "input_slot_groups": [{"name": "particles", "type": "particle", "connections": [{"job_uid": "J2", "group_name": "particles"}]}]}
    assert cryosparc_jobs.parse_job(v4)["inputs"] == [{"name": "particles", "type": "particle", "job_uid": "J2", "output": "particles"}]
    trimmed = json.loads((FIXTURES / "J29.json").read_text())
    assert cryosparc_jobs.parse_job(trimmed)["inputs"] == []


# ---------------------------------------------------------------- RELION
def test_relion_chain_from_cryosparc_and_back():
    jobs = [
        job("J17", "nonuniform_refine_new"),
        job("J19", cryosparc_jobs.EXTERNAL_JOB_TYPE, minute=80, title="RELION refined map"),
    ]
    records = [
        record("Export/job001", {"cryosparc_job": "J17", "cryosparc_output": "particles"}, created=30),
        record(
            "Refine3D/job002",
            {"particles": "Export/job001/particles.star", "reference": "Maps/J17_volume_map.mrc", "mask": None},
            created=40,
            returned=["J19"],
            map_sources={"Maps/J17_volume_map.mrc": "J17"},
        ),
        # Only the link target says where a Maps file came from: this one is not a link into a job folder.
        record("PostProcess/job003", {"refine": "Refine3D/job002", "mask": "Maps/J17_volume_mask_refine.mrc"}, created=50),
        record("MultiBody/job004", {"refine": "Refine3D/job002", "body_masks": ["Maps/body1.mrc", "MaskCreate/job009/mask.mrc"]}, created=60),
    ]
    graph = wg.build_graph(jobs, records, [])
    check_invariants(graph)
    assert edge_set(graph) == {
        ("cs:J17", "relion:Export/job001", "data", "export"),
        ("cs:J17", "relion:Refine3D/job002", "data", "export"),
        ("relion:Export/job001", "relion:Refine3D/job002", "data", "particles"),
        ("relion:Refine3D/job002", "relion:PostProcess/job003", "data", "refine"),
        ("relion:Refine3D/job002", "relion:MultiBody/job004", "data", "refine"),
        ("relion:MaskCreate/job009", "relion:MultiBody/job004", "data", "body_masks"),
        ("relion:Refine3D/job002", "cs:J19", "data", "return"),
    }
    nodes = nodes_by_id(graph)
    refine = nodes["relion:Refine3D/job002"]
    assert refine["system"] == "relion" and refine["label"] == "Refine3D/job002"
    assert refine["type"] == "Refine3D" and refine["type_title"] == "3D refinement" and refine["stage"] == "refine"
    assert refine["details"]["returned"] == ["J19"] and refine["details"]["gpus"] == [0]
    assert refine["created_at"] == at(40) and refine["completed_at"] == at(41)
    assert nodes["relion:MaskCreate/job009"]["outside"] is True
    assert nodes["cs:J19"]["origin"] == "relion"
    assert nodes["cs:J17"]["origin"] is None


def test_relion_status_mapping_and_error():
    records = [
        record(f"Refine3D/job00{index + 1}", status=status, error="threshold too high" if status == "failed" else None)
        for index, status in enumerate(("building", "running", "completed", "failed", "killed", "odd"))
    ]
    nodes = nodes_by_id(wg.build_graph([], records, []))
    statuses = [nodes[f"relion:Refine3D/job00{index + 1}"]["status"] for index in range(6)]
    assert statuses == ["building", "running", "completed", "failed", "killed", "unknown"]
    assert nodes["relion:Refine3D/job004"]["details"]["error"] == "threshold too high"
    assert nodes["relion:Refine3D/job002"]["completed_at"] is None


def test_relion_entries_keep_this_sessions_records():
    rows = [
        ("Refine3D/job001", {"id": "Refine3D/job001", "session_id": "h1"}, {"status": "completed", "resolution_A": 3.3}),
        ("Refine3D/job002", {"id": "Refine3D/job002", "session_id": "other"}, {"status": "completed"}),
        ("Refine3D/job003", {"id": "Refine3D/job003"}, {"status": "running"}),
        ("Refine3D/job004", None, None),
    ]
    entries, unreadable = wg.relion_entries(rows, "h1")
    assert [entry["id"] for entry in entries] == ["Refine3D/job001", "Refine3D/job003"]
    assert entries[0]["resolution_A"] == 3.3 and unreadable == 1


# ------------------------------------------------------------ code steps
def test_code_step_classification():
    look = "print(csw.status(csw.find_job('J5')))\nprint(csw.job_log_tail('J5'))"
    job_call = "j = csw.nonuniform_refine('J4', 'J5', title='NU')\ncsw.queue_and_wait(j)\nplt.savefig('x.png')"
    rln_call = "r = rln.refine3d('Export/job001', reference='Maps/J5_map.mrc')\nopen('notes.txt', 'w').write('x')"
    short = numpy_script(lines=11)
    long = numpy_script(lines=12)
    plain_long = "\n".join(f"x{i} = {i}" for i in range(20))
    assert wg.classify_call(call(1, look)) == "look"
    assert wg.classify_call(call(1, job_call)) == "job"
    assert wg.classify_call(call(1, rln_call)) == "job"
    assert wg.classify_call(call(1, "csw.cs.create_job('P1', 'W1', 'homo_abinit')")) == "job"
    assert wg.classify_call(call(1, PLOT)) == "code"
    assert wg.classify_call(call(1, long)) == "code"
    assert wg.classify_call(call(1, short)) == "look"
    assert wg.classify_call(call(1, plain_long)) == "look"
    # Writes in a comment or a string do not count; csw helpers that save PNGs are looks.
    assert wg.classify_call(call(1, "# plt.savefig('old.png')\nprint('use csw.queue(job) later')")) == "look"
    assert wg.classify_call(call(1, "csw.export_png_assets('J5', out_dir='plots')")) == "look"
    assert wg.classify_call(view(1, 2)) == "view"
    assert wg.classify_call(call(1, "", tool="web_search")) == "other"

    jobs = [job("J4"), job("J5")]
    calls = [call(10, look), call(11, job_call, output="J6 created"), call(12, PLOT), call(13, long)]
    graph = wg.build_graph(jobs, [], calls)
    check_invariants(graph)
    code_nodes = [node for node in graph["nodes"] if node["system"] == "code"]
    assert [node["id"] for node in code_nodes] == ["code:12"]
    step = code_nodes[0]["details"]["steps"]
    assert [entry["item_id"] for entry in step] == [12, 13]
    assert step[0]["writes"] == ["plots/defocus.png"] and step[0]["lines"] == 7
    assert step[0]["summary"] == "Histogram of defocus values"


def test_writes_and_summaries():
    code = """out = 'maps/diff.mrc'
with mrcfile.new(out, overwrite=True) as mrc:
    mrc.set_data(diff)
df.to_csv(f'{folder}/table.csv')
np.save(Path(work) / 'mask.npy', mask)
(Path(work) / 'notes.txt').write_text('done')
with open('summary.json', 'w') as handle:
    json.dump(result, handle)
"""
    analysis = wg.analyse_code(code)
    assert analysis["writes_file"] is True
    assert analysis["writes"] == ["maps/diff.mrc", "{folder}/table.csv", "mask.npy", "notes.txt", "summary.json"]
    assert wg.summarize(analysis) == "Writes diff.mrc, table.csv, mask.npy and 2 more"
    # Reading a file, or saving something that is not an image, is not a write.
    assert wg.analyse_code("with open('a.txt') as handle:\n    text = handle.read()\nmodel.save(path)\n")["writes_file"] is False
    docstring = wg.analyse_code('"""Fourier shell correlation of the two halves."""\nimport numpy as np\n# a later comment\n')
    assert wg.summarize(docstring) == "Fourier shell correlation of the two halves."
    long_comment = wg.summarize(wg.analyse_code("# " + "word " * 40 + "\nx = 1\n"))
    assert len(long_comment) == wg.SUMMARY_LIMIT and long_comment.endswith("...")
    calls_only = wg.summarize(wg.analyse_code("import numpy as np\nnp.histogram(a)\nplt.plot(b)\nos.listdir('.')\nnp.save('x.npy', a)\n"))
    assert calls_only == "Writes x.npy"
    assert wg.summarize(wg.analyse_code("np.histogram(a)\nplt.plot(b)\n")) == "Calls np.histogram and plt.plot"


def test_consecutive_steps_merge_until_a_job_call_or_new_links():
    jobs = [job("J5"), job("J9", minute=30)]
    calls = [
        call(10, PLOT),
        call(11, "print(csw.job_log_tail('J4'))"),  # a look does not split, and names no job of this graph
        call(12, PLOT.replace("defocus", "astigmatism")),
        call(13, "csw.queue_and_wait(csw.find_job('J9'))", output="J9 completed", minute=29),
        call(14, PLOT),
        call(15, PLOT + "# J5 again\n"),
        call(16, PLOT + "# J5 once more\n"),
    ]
    graph = wg.build_graph(jobs, [], calls)
    check_invariants(graph)
    code = {node["id"]: node for node in graph["nodes"] if node["system"] == "code"}
    assert {node_id: [step["item_id"] for step in node["details"]["steps"]] for node_id, node in code.items()} == {
        "code:10": [10, 12],
        "code:14": [14],
        "code:15": [15, 16],
    }
    assert code["code:10"]["title"] == "Histogram of defocus values"
    assert code["code:10"]["details"]["steps"][1]["summary"] == "Histogram of astigmatism values"


def test_reference_and_after_edges():
    jobs = [job("J5"), job("J7", minute=21), job("J8", minute=40)]
    calls = [
        call(10, PLOT.replace("# Histogram", "# J5 particles: histogram")),
        call(20, "j7 = csw.homogeneous_refine('J5', 'J3')\ncsw.queue_and_wait(j7)", output="Created J7\ncompleted"),
        call(30, PLOT),  # names no job: placed after J7, the last job touched
        call(35, "ref = 'J8'\nprint(ref)"),  # a look that binds a variable to a job
        call(41, PLOT + "print(ref)\n"),  # names J8 through the variable
        call(42, PLOT + "print(j7)\n"),  # names J7 through the job the call made
        call(43, PLOT + "for ref in range(3):\n    print(ref)\n"),  # reassigns the name: no reference
    ]
    graph = wg.build_graph(jobs, [], calls)
    check_invariants(graph)
    assert edge_set(graph, "reference") == {
        ("cs:J5", "code:10", "reference", None),
        ("cs:J8", "code:41", "reference", None),
        ("cs:J7", "code:42", "reference", None),
    }
    assert edge_set(graph, "after") == {("cs:J7", "code:30", "after", None), ("cs:J7", "code:43", "after", None)}


def test_only_real_uses_of_a_bound_name_are_references():
    jobs = [job("J8", minute=5)]
    calls = [
        call(10, "uid = 'J8'\nprint(uid)"),
        call(11, PLOT + "show(uid=3)\n"),  # a keyword argument name, not the variable
        call(12, PLOT + "def plot(uid):\n    return uid\n"),  # a parameter
        call(13, PLOT + "print(uid)\n"),  # a real use
        call(14, "uid, other = 1, 2\nprint(uid)"),  # rebinds the name
        call(15, PLOT + "print(uid)\n"),  # no longer J8
    ]
    graph = wg.build_graph(jobs, [], calls)
    assert edge_set(graph, "reference") == {("cs:J8", "code:13", "reference", None)}


def test_code_that_does_not_parse_is_still_classified():
    assert wg.classify_call(call(1, "j = csw.queue(j\nprint(")) == "job"
    broken = wg.analyse_code("# Partial plot\nplt.savefig('half.png'\nx = (")
    assert broken["writes"] == ["half.png"] and wg.summarize(broken) == "Partial plot"


def test_relion_ids_in_code_are_references():
    records = [record("Refine3D/job002", created=5), record("Class3D/job003", created=6)]
    calls = [call(10, PLOT + "m = mrcfile.read('relion/Refine3D/job002/run_class001.mrc')\n# Class3D/job999 is not a job\n")]
    graph = wg.build_graph([], records, calls)
    check_invariants(graph)
    assert edge_set(graph, "reference") == {("relion:Refine3D/job002", "code:10", "reference", None)}


def test_external_job_made_by_code_gets_a_created_edge():
    code = """# Dose-corrected exposures as an External job
import numpy as np
doses = np.array(values)
uid = csw.cs.save_external_result(project_uid='P1', workspace_uid='W1', dataset=ds, type='exposure',
    name='movies', slots=['mscope_params'], passthrough=('J1', 'imported_movies'), title='External')
print(uid)
"""
    jobs = [job("J1", "import_movies"), job("J10", cryosparc_jobs.EXTERNAL_JOB_TYPE, parents=["J1"], minute=20), job("J11", cryosparc_jobs.EXTERNAL_JOB_TYPE, minute=90)]
    calls = [call(20, code, output="J10\nnot J11, which came much later")]
    graph = wg.build_graph(jobs, [], calls)
    check_invariants(graph)
    assert edge_set(graph, "reference") == {
        ("cs:J1", "code:20", "reference", None),
        ("code:20", "cs:J10", "reference", "created"),
    }
    nodes = nodes_by_id(graph)
    assert nodes["cs:J10"]["origin"] == "agent"
    assert nodes["cs:J11"]["origin"] is None
    # An External job that RELION returned stays RELION's.
    returned = wg.build_graph(jobs, [record("Refine3D/job001", returned=["J10"])], calls)
    assert nodes_by_id(returned)["cs:J10"]["origin"] == "relion"


def test_code_status_images_and_limits():
    calls = [
        call(10, PLOT, ok=False, output="Traceback: boom"),
        view(11, 12),
        call(13, "print('a look')"),
        view(14, 15),  # follows a look: not a picture of the step
        call(20, PLOT + "# second, about J1\n", done=False),
        *[view(21 + index, 100 + index) for index in range(14)],
        call(40, "x = 1\n" + "# filler\n" * 7000 + "plt.savefig('a.png')\n", output="y" * 5000),
    ]
    graph = wg.build_graph([job("J1")], [], calls)
    check_invariants(graph)
    code = {node["id"]: node for node in graph["nodes"] if node["system"] == "code"}
    assert code["code:10"]["status"] == "failed" and code["code:10"]["details"]["steps"][0]["ok"] is False
    assert code["code:10"]["details"]["images"] == [{"item_id": 12, "index": 1}]
    running = code["code:20"]
    assert running["status"] == "running" and running["completed_at"] is None
    assert running["details"]["steps"][0]["ok"] is None and running["details"]["steps"][0]["output"] == ""
    images = running["details"]["images"]
    assert len(images) == wg.MAX_IMAGES and images[-1] == {"item_id": 113, "index": 1}
    big = code["code:40"]["details"]["steps"][0]
    assert len(big["code"]) == 6_000 and big["code_truncated"] is True
    assert len(big["output"]) == 2_000
    assert code["code:40"]["status"] == "completed" and code["code:40"]["completed_at"] == at(40.5)
    assert set(big) == {"item_id", "tool", "summary", "lines", "writes", "ok", "created_at", "code", "code_truncated", "output", "note"}
    assert big["note"] == ""
    # A step whose call has no output yet but an earlier step failed is still running.
    merged = wg.build_graph([], [], [call(50, PLOT, ok=False), call(51, PLOT, done=False)])
    assert merged["nodes"][0]["status"] == "running"


def test_title_comes_from_the_note():
    note = "I'm going to check the extracted particles from J25, the best class, to see whether the boxes clip them. Then I plot."
    calls = [
        call(10, PLOT, note=note),
        call(20, PLOT + "# J1\n", note="Short look at J1"),
        call(30, PLOT + "# J2\n"),
    ]
    graph = wg.build_graph([job("J1"), job("J2"), job("J25")], [], calls)
    nodes = nodes_by_id(graph)
    title = nodes["code:10"]["title"]
    assert title == "I'm going to check the extracted particles from J25, the best class, to see whether..."
    assert len(title) <= wg.SUMMARY_LIMIT
    assert nodes["code:10"]["details"]["steps"][0]["note"] == note
    assert nodes["code:20"]["title"] == "Short look at J1"
    assert nodes["code:30"]["title"] == "Histogram of defocus values"
    # A job named only in the note is not linked.
    assert not any(edge["source"] == "cs:J25" for edge in graph["edges"])


def test_a_job_call_that_makes_an_external_job_is_a_code_step():
    jobs = [job("J63", minute=1), job("J90", minute=100.2), job("J102", cryosparc_jobs.EXTERNAL_JOB_TYPE, minute=100), job("J101", minute=2)]
    calls = [
        call(50, PLOT + "# about J101\n"),
        call(51, PLOT + "# about J101 again\n"),
        call(
            100,
            "jA = save_subset(list(A), 'CLEAN-A')\nprint(csw.kill('J63'))\nj = csw.create_job('homo_abinit')",
            output="J102 46919\n{'uid': 'J63', 'killed': True}\n{'uid': 'J90'}",
        ),
        call(110, PLOT + "# once more\n"),
        call(120, PLOT),
    ]
    graph = wg.build_graph(jobs, [], calls)
    check_invariants(graph)
    nodes = nodes_by_id(graph)
    assert nodes["cs:J102"]["origin"] == "agent"
    step = nodes["code:100"]
    assert step["system"] == "code" and [entry["item_id"] for entry in step["details"]["steps"]] == [100]
    assert ("code:100", "cs:J102", "reference", "created") in edge_set(graph)
    assert ("cs:J63", "code:100", "reference", None) in edge_set(graph)
    # The other job the call made is not linked to the step.
    assert not any({edge["source"], edge["target"]} == {"cs:J90", "code:100"} for edge in graph["edges"])
    # It splits the merge of the steps around it, and it is still a job call: J90, the newest job it made, is the last job touched.
    assert [entry["item_id"] for entry in nodes["code:50"]["details"]["steps"]] == [50, 51]
    assert [entry["item_id"] for entry in nodes["code:110"]["details"]["steps"]] == [110, 120]
    assert ("cs:J90", "code:110", "after", None) in edge_set(graph)
    # A look that makes an External job through a helper is a code step too.
    look = wg.build_graph(jobs, [], [call(100, "jA = save_subset(list(A), 'x')", output="J102")])
    assert nodes_by_id(look)["cs:J102"]["origin"] == "agent"


def test_a_job_is_made_by_one_call_only():
    external = cryosparc_jobs.EXTERNAL_JOB_TYPE
    jobs = [job("J1", "import_movies"), job("J130", external, minute=30.1)]
    calls = [
        call(30, "uid = save_subset(list(A), 'clean')\nprint(uid)", output="J130", finished=30.2),
        # Twenty seconds later, a look prints the same job: it did not make it.
        call(31, "print(csw.find('clean'))", output="J130 is ready", minute=30.2 + 20 / 60),
    ]
    graph = wg.build_graph(jobs, [], calls)
    check_invariants(graph)
    assert [edge for edge in edge_set(graph) if edge[3] == "created"] == [("code:30", "cs:J130", "reference", "created")]
    assert "code:31" not in nodes_by_id(graph)


def test_calls_of_one_turn_run_one_after_another():
    external = cryosparc_jobs.EXTERNAL_JOB_TYPE
    jobs = [job("J5"), job("J41", minute=20.5), job("J42", external, minute=30.5), job("J43", external, minute=20.2)]
    calls = turn(
        20,
        (21, "r = csw.abinit('J5')\ncsw.queue_and_wait(r)", "Created J41\ncompleted", 30),
        (22, "uid = save_subset(list(A), 'x')\nprint(uid)", "J42", 31),
        # J43 was made before this call started, though the turn began before it.
        (23, PLOT + "print(r)\n", "J42 is ready; J43 was there before", 32),
    )
    graph = wg.build_graph(jobs, [], calls)
    check_invariants(graph)
    edges = edge_set(graph)
    assert ("code:22", "cs:J42", "reference", "created") in edges
    # The second sibling keeps the binding the first one made.
    assert ("cs:J41", "code:23", "reference", None) in edges
    assert not any("cs:J43" in (edge[0], edge[1]) for edge in edges)
    assert nodes_by_id(graph)["cs:J43"]["origin"] is None
    # One call alone is unchanged.
    alone = wg.build_graph(jobs, [], [call(21, "uid = save_subset(list(A), 'x')", output="J43", minute=20)])
    assert ("code:21", "cs:J43", "reference", "created") in edge_set(alone)


def test_a_step_without_a_result_in_a_stopped_session_is_unknown():
    calls = [call(10, PLOT, done=False)]
    running = wg.build_graph([], [], calls)["nodes"][0]
    stopped = wg.build_graph([], [], calls, session_running=False)["nodes"][0]
    assert running["status"] == "running" and stopped["status"] == "unknown"
    assert stopped["completed_at"] is None and stopped["details"]["steps"][0]["ok"] is None
    # A finished step does not depend on the session.
    assert wg.build_graph([], [], [call(10, PLOT)], session_running=False)["nodes"][0]["status"] == "completed"


def test_odd_relion_values_do_not_break_the_graph(monkeypatch):
    odd = [record("Refine3D/job001", created=1), record("Refine3D/job002", created=2), record("Refine3D/job003", created=3)]
    odd[0]["record"]["gpus"] = 1
    odd[1]["record"]["created_at"] = 1e20
    odd[1]["record"]["started_at"] = float("nan")
    odd[2]["record"]["started_at"] = 1e12
    odd[2]["record"]["returned"] = "J4"
    graph = wg.build_graph([], odd, [])
    check_invariants(graph)
    nodes = nodes_by_id(graph)
    assert nodes["relion:Refine3D/job001"]["details"]["gpus"] == []
    assert nodes["relion:Refine3D/job002"]["created_at"] is None and nodes["relion:Refine3D/job002"]["started_at"] is None
    assert nodes["relion:Refine3D/job003"]["details"]["returned"] == []
    # A record that still cannot be drawn is counted as unreadable.
    rows = [(entry["id"], entry["record"], entry["state"]) for entry in odd]
    assert wg.relion_entries(rows, "h1")[1] == 0
    real = wg._relion_node
    monkeypatch.setattr(wg, "_relion_node", lambda entry: 1 / 0 if entry["id"] == "Refine3D/job002" else real(entry))
    entries, unreadable = wg.relion_entries(rows, "h1")
    assert unreadable == 1 and [entry["id"] for entry in entries] == ["Refine3D/job001", "Refine3D/job003"]


def test_the_code_analysis_is_remembered_safely():
    code = PLOT + "x = csw.find('J5')\nprint(x)\n"
    wg._analyses.clear()
    first = wg.analyse_code(code)
    assert first == wg._analyse(code)
    first["writes"].append("other.png")
    first["names"]["extra"] = 0
    first["assigned"].add("extra")
    second = wg.analyse_code(code)
    assert second == wg._analyse(code) and "other.png" not in second["writes"]
    for index in range(wg.MAX_CACHED_ANALYSES + 5):
        wg.analyse_code(f"print({index})")
    assert len(wg._analyses) == wg.MAX_CACHED_ANALYSES


def test_the_fallback_ignores_text_in_strings():
    assert wg.classify_call(call(1, "print('csw.queue(x) is next')\nx = (")) != "job"
    assert wg.classify_call(call(1, "j = csw.queue(j\nprint(")) == "job"


def test_every_job_type_of_a_real_project_has_an_explicit_stage():
    seen = (
        "blob_picker_gpu class_2D_new class_3D curate_exposures_v2 denoise_train exposure_groups exposure_sets "
        "extract_micrographs_multi gshr_abinit hetero_refine homo_abinit homo_reconstruct homo_refine_new import_movies "
        "import_volumes inspect_picks_v2 junk_detector_v1 new_local_refine nonuniform_refine_new orientation_diagnostics "
        "particle_sets particle_subtract patch_ctf_estimation_multi patch_motion_correction_multi "
        "reference_motion_correction remove_duplicate_particles select_2D snowflake template_picker_gpu topaz_train var_3D"
    ).split()
    assert len(seen) == 31
    missing = [job_type for job_type in seen if job_type not in wg.CRYOSPARC_STAGES]
    assert missing == []
    assert wg.CRYOSPARC_STAGES["gshr_abinit"] == "initial_model"
    assert wg.CRYOSPARC_STAGES["denoise_train"] == wg.CRYOSPARC_STAGES["junk_detector_v1"] == "motion_ctf"
    assert wg.CRYOSPARC_STAGES["exposure_sets"] == "utility"


def sample_inputs():
    jobs = [
        job("J1", "import_movies"),
        job("J2", "patch_motion_correction_multi", parents=["J1"], inputs=[("movies", "J1")]),
        job("J3", "class_2D_new", parents=["J2", "J70"], status="running"),
        job("J4", cryosparc_jobs.EXTERNAL_JOB_TYPE, parents=["J3"], minute=60),
        job("J5", cryosparc_jobs.EXTERNAL_JOB_TYPE, parents=["J3"], minute=95),
    ]
    records = [
        record("Export/job001", {"cryosparc_job": "J3"}, created=40),
        record("Refine3D/job002", {"particles": "Export/job001/particles.star"}, created=50, returned=["J4"]),
    ]
    calls = [
        call(5, PLOT),
        view(6, 7),
        call(8, "csw.queue_and_wait(csw.find_job('J3'))", output="J3 running"),
        call(9, numpy_script(comment="Look at J2 motion")),
        call(94, "import numpy as np\nuid = csw.cs.save_external_result(dataset=d)\nprint(uid)\n", output="J5"),
    ]
    return jobs, records, calls


def test_graph_is_deterministic_and_ordered():
    jobs, records, calls = sample_inputs()
    first = wg.build_graph(jobs, records, calls)
    check_invariants(first)
    again = wg.build_graph(jobs, records, calls)
    shuffled_jobs, shuffled_records = list(jobs), list(records)
    random.Random(4).shuffle(shuffled_jobs)
    random.Random(5).shuffle(shuffled_records)
    shuffled = wg.build_graph(shuffled_jobs, shuffled_records, calls)
    assert json.dumps(first, sort_keys=True) == json.dumps(again, sort_keys=True) == json.dumps(shuffled, sort_keys=True)
    order = [node["id"] for node in first["nodes"]]
    assert order[0] == "cs:J70"  # a stub has no time and comes first
    created = [node["created_at"] for node in first["nodes"] if node["created_at"]]
    assert created == sorted(created)
    assert all(edge["id"] == f"{edge['kind']}:{edge['source']}->{edge['target']}" for edge in first["edges"])
    nodes = nodes_by_id(first)
    assert nodes["cs:J4"]["origin"] == "relion" and nodes["cs:J5"]["origin"] == "agent"
    assert nodes["cs:J3"]["status"] == "running"
    # Inputs are not changed.
    assert json.dumps(sample_inputs(), sort_keys=True) == json.dumps((jobs, records, calls), sort_keys=True)


# ------------------------------------------------------------ transcript
SCHEMA = """
CREATE TABLE sessions (id TEXT PRIMARY KEY, status TEXT, provider TEXT, model TEXT, reasoning_json TEXT,
    recursion_config_json TEXT, cryosparc_url TEXT, cryosparc_email TEXT, project_uid TEXT, workspace_uid TEXT,
    manifest_json TEXT, last_error TEXT, created_at TEXT, updated_at TEXT);
CREATE TABLE conversation_items (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, sequence INTEGER NOT NULL,
    origin TEXT NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (session_id, sequence));
CREATE TABLE recursive_calls (id INTEGER PRIMARY KEY, session_id TEXT);
"""


class Transcript:
    """A session database written the way the harness writes it."""

    def __init__(self, path: Path, session_id: str):
        self.path = path
        self.session_id = session_id
        self.sequence = 0
        with sqlite3.connect(path) as connection:
            if not connection.execute("SELECT name FROM sqlite_master WHERE name = 'conversation_items'").fetchone():
                connection.executescript(SCHEMA)
            connection.execute("INSERT INTO sessions (id, status) VALUES (?, 'running')", (session_id,))

    def add(self, origin: str, payload: dict, minute: float = 0) -> int:
        self.sequence += 1
        with sqlite3.connect(self.path) as connection:
            cursor = connection.execute(
                "INSERT INTO conversation_items (session_id, sequence, origin, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (self.session_id, self.sequence, origin, json.dumps(payload), at(minute)),
            )
            return cursor.lastrowid

    def code_call(self, call_id: str, code: str, minute: float = 0, tool: str = "run_code") -> int:
        return self.add("model", {"type": "function_call", "name": tool, "call_id": call_id, "arguments": json.dumps({"code": code})}, minute)

    def result(self, call_id: str, minute: float = 0, ok: bool = True, stdout: str = "") -> int:
        output = {"ok": ok, "stdout": stdout, "stderr": "", **({} if ok else {"error": "NameError: x"})}
        return self.add("tool", {"type": "function_call_output", "call_id": call_id, "output": json.dumps(output)}, minute)

    def view(self, call_id: str, minute: float = 0) -> int:
        self.add("model", {"type": "function_call", "name": "view_image", "call_id": call_id, "arguments": json.dumps({"image_path": "/tmp/a.png"})}, minute)
        self.add("tool", {"type": "function_call_output", "call_id": call_id, "output": json.dumps({"ok": True})}, minute)
        return self.add(
            "tool",
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Image loaded"},
                    {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "auto"},
                ],
            },
            minute,
        )


@pytest.fixture
def transcript(tmp_path):
    wg._transcripts.clear()
    yield Transcript(tmp_path / "sessions.sqlite3", "h1")
    wg._transcripts.clear()


def test_read_tool_calls_reads_only_new_rows(transcript):
    transcript.add("model", {"role": "user", "content": "Reconstruct this."})
    first = transcript.code_call("c1", PLOT, minute=1)
    transcript.result("c1", minute=2, stdout="saved")
    transcript.add("model", {"type": "reasoning", "summary": []})
    second = transcript.code_call("c2", "print(1)", minute=3)
    calls = wg.read_tool_calls(transcript.path, "h1")
    assert [(entry["item_id"], entry["tool"], entry["ok"], entry["output"]) for entry in calls] == [
        (first, "run_code", True, "saved"),
        (second, "run_code", None, None),
    ]
    assert calls[0]["created_at"] == at(1) and calls[0]["completed_at"] == at(2)
    key = (str(transcript.path.resolve()), "h1")
    last_id = wg._transcripts[key].last_id
    assert last_id == second

    transcript.result("c2", minute=4, ok=False)
    image = transcript.view("c3", minute=5)
    calls = wg.read_tool_calls(transcript.path, "h1")
    assert wg._transcripts[key].last_id == image
    assert calls[1]["ok"] is False and "NameError" in calls[1]["output"]
    assert calls[2]["tool"] == "view_image" and calls[2]["images"] == [{"item_id": image, "index": 1}]
    # The image reference is what the transcript image route serves.
    mime, data = state.trace_reader.__class__(transcript.path).item_image("h1", image, 1)
    assert mime == "image/png" and data.startswith(b"\x89PNG")
    # The returned lists are copies: changing them does not change the cache.
    calls[2]["images"].append({"item_id": 0, "index": 0})
    assert wg.read_tool_calls(transcript.path, "h1")[2]["images"] == [{"item_id": image, "index": 1}]


def test_notes_from_reasoning_summaries_and_assistant_messages(transcript, monkeypatch):
    opened = []
    connect = wg._connect
    monkeypatch.setattr(wg, "_connect", lambda path: opened.append(connect(path)) or opened[-1])
    # Claude and Gemini: the reasoning summary. The encrypted field is never read.
    transcript.add("model", {"type": "reasoning", "summary": [{"type": "summary_text", "text": "I'm going to plot\n  the  defocus."}], "encrypted_content": "SECRET"})
    first = transcript.code_call("c1", PLOT)
    second = transcript.code_call("c2", PLOT)
    transcript.result("c1")
    transcript.result("c2")
    # OpenAI: an empty summary, and a commentary message before the call.
    transcript.add("model", {"type": "reasoning", "summary": [], "content": [], "encrypted_content": "SECRET"})
    transcript.add("model", {"type": "message", "role": "assistant", "phase": "commentary", "content": [{"type": "output_text", "text": "Now the " + "long " * 200, "annotations": []}]})
    third = transcript.code_call("c3", PLOT)
    transcript.result("c3")
    fourth = transcript.code_call("c4", PLOT)  # a turn with no text
    calls = {entry["item_id"]: entry for entry in wg.read_tool_calls(transcript.path, "h1")}
    assert calls[first]["note"] == calls[second]["note"] == "I'm going to plot the defocus."
    assert calls[third]["note"].startswith("Now the long") and len(calls[third]["note"]) == wg.NOTE_LIMIT
    assert calls[fourth]["note"] == ""
    assert "SECRET" not in json.dumps(calls)
    # The connection is closed after each read.
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")


def test_pictures_of_a_turn_with_several_calls(transcript):
    # The harness writes a turn's calls first, then each result with the pictures it added.
    transcript.add("model", {"type": "function_call", "name": "view_image", "call_id": "v1", "arguments": "{}"})
    transcript.code_call("c1", "print(1)")
    transcript.add("tool", {"type": "function_call_output", "call_id": "v1", "output": json.dumps({"ok": True})})
    picture = transcript.add("tool", {"role": "user", "content": [{"type": "input_text", "text": "x"}, {"type": "input_image", "image_url": "data:image/png;base64,AA=="}]})
    transcript.result("c1")
    calls = wg.read_tool_calls(transcript.path, "h1")
    assert calls[0]["tool"] == "view_image" and calls[0]["images"] == [{"item_id": picture, "index": 1}]
    assert calls[1]["images"] == [] and calls[1]["ok"] is True


def test_a_malformed_row_is_skipped(transcript):
    first = transcript.code_call("c1", PLOT, minute=1)
    with sqlite3.connect(transcript.path) as connection:
        transcript.sequence += 1
        connection.execute(
            "INSERT INTO conversation_items (session_id, sequence, origin, payload_json, created_at) VALUES (?, ?, 'tool', ?, ?)",
            ("h1", transcript.sequence, "{not json", at(2)),
        )
    transcript.add("tool", {"role": "user", "content": {"type": "input_image"}})
    transcript.add("model", {"type": "message", "role": "assistant", "content": {"text": "odd"}})
    transcript.result("c1", minute=3, stdout="saved")
    second = transcript.code_call("c2", "print(1)", minute=4)
    calls = wg.read_tool_calls(transcript.path, "h1")
    assert [(entry["item_id"], entry["ok"]) for entry in calls] == [(first, True), (second, None)]


def test_concurrent_polls_match_a_fresh_read(tmp_path):
    import threading

    wg._transcripts.clear()
    sessions = {name: Transcript(tmp_path / "shared.sqlite3", name) for name in ("A", "B")}
    stop = threading.Event()
    errors = []

    def poll(name):
        while not stop.is_set():
            try:
                wg.read_tool_calls(tmp_path / "shared.sqlite3", name)
            except Exception as exc:
                errors.append(repr(exc))

    readers = [threading.Thread(target=poll, args=(name,)) for name in ("A", "A", "B", "B")]
    for reader in readers:
        reader.start()
    try:
        for index in range(60):
            for transcript in sessions.values():
                transcript.code_call(f"c{index}", f"print({index})")
                transcript.result(f"c{index}", stdout=f"J{index}")
    finally:
        stop.set()
        for reader in readers:
            reader.join()
    cached = {name: wg.read_tool_calls(tmp_path / "shared.sqlite3", name) for name in sessions}
    wg._transcripts.clear()
    fresh = {name: wg.read_tool_calls(tmp_path / "shared.sqlite3", name) for name in sessions}
    assert errors == [] and cached == fresh
    assert [len(calls) for calls in fresh.values()] == [60, 60]
    wg._transcripts.clear()


def test_the_module_loads_without_the_server_state():
    import subprocess
    import sys

    script = "import sys; import app.server.workflow_graph; print('app.server.state' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_read_tool_calls_bounds_the_cache(transcript, tmp_path):
    for index in range(wg.MAX_CACHED_TRANSCRIPTS + 3):
        wg.read_tool_calls(transcript.path, f"other-{index}")
    assert len(wg._transcripts) == wg.MAX_CACHED_TRANSCRIPTS
    with pytest.raises(FileNotFoundError):
        wg.read_tool_calls(tmp_path / "missing.sqlite3", "h1")


# ------------------------------------------------------------------ route
def write_record(root: Path, job_id: str, record_fields: dict, exit_code: str | None = "0", files: dict | None = None) -> Path:
    path = root / job_id
    path.mkdir(parents=True)
    (path / "job.json").write_text(json.dumps({"id": job_id, "type": job_id.split("/")[0], **record_fields}))
    if exit_code is not None:
        (path / "exit_code").write_text(exit_code + "\n")
    for name, text in (files or {}).items():
        (path / name).write_text(text)
    return path


def snapshot(*roots: Path) -> dict[str, tuple[int, int]]:
    found = {}
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            for name in dirnames + filenames:
                path = Path(dirpath) / name
                stat = path.stat()
                found[str(path)] = (stat.st_mtime_ns, stat.st_size)
    return found


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A reconstruction session bound to a P61 folder built from the fixtures, signed out, with a transcript."""

    for cache in (cryosparc_jobs._dir_cache, cryosparc_jobs._parsed_jobs, wg._transcripts):
        cache.clear()
    monkeypatch.setattr(cryosparc_jobs, "cryosparc_credentials", lambda required=True: None)
    harness_id = uuid.uuid4().hex
    project_dir = tmp_path / "cryosparc" / "CS-env"
    for fixture in FIXTURES.glob("J*.json"):
        (project_dir / fixture.stem).mkdir(parents=True)
        (project_dir / fixture.stem / "job.json").write_text(fixture.read_text())
    info = json.loads((FIXTURES / "project.json").read_text())
    info.update({"project_dir": str(project_dir), "description": f"cryopilot-session:{harness_id}"})
    (project_dir / "project.json").write_text(json.dumps(info))

    relion = project_dir / "relion"
    write_record(relion, "Export/job001", {"session_id": harness_id, "created_at": BASE.timestamp(), "inputs": {"cryosparc_job": "J29", "cryosparc_output": "particles"}})
    write_record(
        relion,
        "Refine3D/job002",
        {"session_id": harness_id, "created_at": BASE.timestamp() + 60, "started_at": BASE.timestamp() + 60, "inputs": {"particles": "Export/job001/particles.star"}, "returned": [{"job_uid": "J34", "kind": "external"}]},
        files={"run_model.star": "\ndata_model_general\n\n_rlnReferenceDimensionality 3\n_rlnCurrentResolution   3.456789\n"},
    )
    write_record(relion, "Class3D/job003", {"session_id": "another-session", "inputs": {}})

    db_path = tmp_path / "harness.sqlite3"
    transcript = Transcript(db_path, harness_id)
    transcript.code_call("c1", PLOT + "# about J29\n", minute=1)
    transcript.result("c1", minute=2, stdout="saved")
    image = transcript.view("c2", minute=3)
    monkeypatch.setattr(state.trace_reader, "path", db_path)

    project = store.create_project(title=f"Env {uuid.uuid4().hex[:6]}", parent_directory=str(project_dir.parent))
    session = store.create_session(
        project_id=project["id"],
        kind="reconstruction",
        title="Workflow",
        harness_session_id=harness_id,
        config={
            "project_uid": "P61",
            "workspace_uid": "W1",
            "agent": {"cryosparc_url": "http://localhost:61000"},
            "manifest": {"project": {"title": "Revitrified HIV-1 Env", "parent_directory": str(project_dir.parent)}},
            "relion": {"enabled": True, "setup": "", "workdir": "", "gpus": []},
        },
        status="stopped",
    )
    yield SimpleNamespace(project=project, session=session, project_dir=project_dir, relion=relion, db_path=db_path, image=image, client=TestClient(app))
    wg._transcripts.clear()


def get_workflow(env, session_id=None):
    return env.client.get(f"/api/sessions/{session_id or env.session['id']}/workflow", headers=HEADERS)


def test_route_returns_all_three_sources_and_writes_nothing(env):
    before = snapshot(env.project_dir)
    db_before = (env.db_path.stat().st_mtime_ns, env.db_path.stat().st_size)
    response = get_workflow(env)
    assert response.status_code == 200, response.text
    data = response.json()
    assert snapshot(env.project_dir) == before
    assert (env.db_path.stat().st_mtime_ns, env.db_path.stat().st_size) == db_before

    assert data["project_uid"] == "P61" and data["workspace_uid"] == "W1"
    assert data["cryosparc_url"] == "http://localhost:61000" and "reason" not in data
    assert data["sources"] == {
        "cryosparc": {"ok": True, "from": "filesystem", "warning": None},
        "relion": {"ok": True, "root": str(env.relion), "warning": None},
        "code": {"ok": True, "warning": None},
    }
    check_invariants(data)
    nodes = nodes_by_id(data)
    listed = {f"cs:{fixture.stem}" for fixture in FIXTURES.glob("J*.json")}
    assert listed <= set(nodes)
    assert {node_id for node_id, node in nodes.items() if node["outside"]} == {"cs:J6", "cs:J8", "cs:J10", "cs:J12", "cs:J25", "cs:J28"}
    assert nodes["cs:J29"]["type_title"] == "Non-uniform Refinement" and nodes["cs:J29"]["maps"] > 0
    assert ("cs:J29", "cs:J31", "data", None) in edge_set(data)
    # The other session's RELION record is left out.
    assert "relion:Class3D/job003" not in nodes
    refine = nodes["relion:Refine3D/job002"]
    assert refine["status"] == "completed" and refine["resolution_A"] == 3.46
    assert ("cs:J29", "relion:Export/job001", "data", "export") in edge_set(data)
    assert ("relion:Refine3D/job002", "cs:J34", "data", "return") in edge_set(data)
    code = nodes[next(node_id for node_id in nodes if node_id.startswith("code:"))]
    assert ("cs:J29", code["id"], "reference", None) in edge_set(data)
    assert code["details"]["images"] == [{"item_id": env.image, "index": 1}]
    image = env.client.get(f"/api/sessions/{env.session['id']}/items/{env.image}/image/1", headers=HEADERS)
    assert image.status_code == 200 and image.content.startswith(b"\x89PNG")


def test_route_degrades_when_relion_or_the_transcript_cannot_be_read(env, monkeypatch, tmp_path):
    (env.relion / "Refine3D" / "job004").mkdir()
    (env.relion / "Refine3D" / "job004" / "job.json").write_text("{not json")
    data = get_workflow(env).json()
    assert data["sources"]["relion"]["ok"] is True
    assert data["sources"]["relion"]["warning"] == "1 RELION job record could not be read and is not shown."
    assert "relion:Refine3D/job002" in nodes_by_id(data)

    if os.geteuid() == 0:
        pytest.skip("running as root, so a locked folder is still readable")
    locked = env.relion / "Export"
    locked.chmod(0)
    monkeypatch.setattr(state.trace_reader, "path", tmp_path / "missing.sqlite3")
    try:
        response = get_workflow(env)
    finally:
        locked.chmod(0o755)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["sources"]["relion"]["ok"] is False and data["sources"]["relion"]["warning"]
    assert data["sources"]["code"]["ok"] is False and "transcript" in data["sources"]["code"]["warning"]
    systems = {node["system"] for node in data["nodes"]}
    assert systems == {"cryosparc"}
    check_invariants(data)


def test_route_without_a_relion_folder_or_a_readable_project(env, monkeypatch):
    import shutil

    shutil.rmtree(env.relion)
    data = get_workflow(env).json()
    assert data["sources"]["relion"] == {"ok": True, "root": None, "warning": None}

    def unreadable(session):
        raise cryosparc_jobs.CryoSPARCError(400, "Sign in to CryoSPARC in Settings to see the jobs of P61.", setup="cryosparc")

    monkeypatch.setattr(cryosparc_jobs, "list_jobs", unreadable)
    monkeypatch.setattr(cryosparc_jobs, "project_dir_for_session", lambda session: None)
    response = get_workflow(env)
    assert response.status_code == 200
    data = response.json()
    assert data["sources"]["cryosparc"] == {"ok": False, "from": None, "warning": "Sign in to CryoSPARC in Settings to see the jobs of P61."}
    assert data["sources"]["relion"]["ok"] is False
    # The code steps are still there.
    assert [node["system"] for node in data["nodes"]] == ["code"]
    assert data["edges"] == []


def test_route_for_unbound_and_modeling_sessions(env):
    unbound = store.create_session(project_id=env.project["id"], kind="reconstruction", title="Starting", config={"manifest": {}}, status="starting")
    data = get_workflow(env, unbound["id"]).json()
    assert data["project_uid"] is None and data["nodes"] == [] and data["edges"] == [] and data["reason"]
    assert set(data["sources"]) == {"cryosparc", "relion", "code"}
    modeling = store.create_session(project_id=env.project["id"], kind="modeling", title="Model", config={}, status="stopped")
    response = get_workflow(env, modeling["id"])
    assert response.status_code == 400
    assert response.json() == env.client.get(f"/api/sessions/{modeling['id']}/cryosparc/jobs", headers=HEADERS).json()
    assert get_workflow(env, "nope").status_code == 404


def test_bridge_lists_records_read_only(tmp_path):
    root = tmp_path / "relion"
    assert relion_bridge.list_records(root) == []
    write_record(root, "PostProcess/job001", {"created_at": 1.0}, files={"postprocess.star": "data_general\n_rlnFinalResolution 2.91\n"})
    write_record(root, "Refine3D/job002", {"created_at": 2.0}, exit_code=None)
    before = snapshot(root)
    rows = relion_bridge.list_records(root)
    assert snapshot(root) == before
    assert [(job_id, state["status"], state["resolution_A"]) for job_id, _record, state in rows] == [
        ("PostProcess/job001", "completed", 2.91),
        ("Refine3D/job002", "building", None),
    ]
    assert relion_bridge.relion_root("/data/CS-x") == Path("/data/CS-x/relion")
    assert relion_bridge.relion_root("/data/CS-x", "/scratch/relion") == Path("/scratch/relion/CS-x")


def test_bridge_resolves_maps_links_only(tmp_path):
    project_dir = tmp_path / "CS-x"
    root = project_dir / "relion"
    (project_dir / "J17").mkdir(parents=True)
    (project_dir / "J17" / "map.mrc").write_text("map")
    (root / "Maps").mkdir(parents=True)
    os.symlink(str(project_dir / "J17" / "map.mrc"), root / "Maps" / "J17_volume_map.mrc")
    os.symlink("../../J17/map.mrc", root / "Maps" / "relative.mrc")
    (root / "Maps" / "J18_mask.mrc").write_text("not a link")
    (tmp_path / "elsewhere" / "J19").mkdir(parents=True)
    (tmp_path / "elsewhere" / "J19" / "map.mrc").write_text("map")
    os.symlink(str(tmp_path / "elsewhere" / "J19" / "map.mrc"), root / "Maps" / "outside.mrc")
    inputs = {
        "reference": "Maps/J17_volume_map.mrc",
        "mask": "Maps/J18_mask.mrc",
        "body_masks": ["Maps/relative.mrc", "Maps/outside.mrc", "Maps/missing.mrc"],
    }
    write_record(root, "Refine3D/job001", {"created_at": 1.0, "inputs": inputs})
    before = snapshot(project_dir)
    [(_job_id, _record, state)] = relion_bridge.list_records(root, project_dir)
    assert snapshot(project_dir) == before
    assert state["map_sources"] == {"Maps/J17_volume_map.mrc": "J17", "Maps/relative.mrc": "J17"}
    # Without a project folder, the folder that holds the RELION folder is used.
    assert relion_bridge.list_records(root)[0][2]["map_sources"] == state["map_sources"]


def test_route_with_odd_records_a_stopped_session_and_a_failing_source(env, monkeypatch):
    harness_id = env.session["harness_session_id"]
    write_record(env.relion, "Refine3D/job004", {"session_id": harness_id, "created_at": 1e20, "started_at": float("nan"), "gpus": 1})
    write_record(env.relion, "Refine3D/job005", {"session_id": harness_id, "params": {"tau": float("inf")}})
    with sqlite3.connect(env.db_path) as connection:
        sequence = connection.execute("SELECT MAX(sequence) FROM conversation_items").fetchone()[0] + 1
        connection.execute(
            "INSERT INTO conversation_items (session_id, sequence, origin, payload_json, created_at) VALUES (?, ?, 'model', ?, ?)",
            (env.session["harness_session_id"], sequence, json.dumps({"type": "function_call", "name": "run_code", "call_id": "c9", "arguments": json.dumps({"code": PLOT})}), at(9)),
        )
    response = get_workflow(env)
    assert response.status_code == 200, response.text
    data = response.json()
    nodes = nodes_by_id(data)
    assert "relion:Refine3D/job004" in nodes and nodes["relion:Refine3D/job004"]["created_at"] is None
    assert "relion:Refine3D/job005" not in nodes
    assert data["sources"]["relion"]["warning"] == "1 RELION job record could not be read and is not shown."
    unfinished = [node for node in nodes.values() if node["system"] == "code" and node["details"]["steps"][-1]["ok"] is None]
    assert [node["status"] for node in unfinished] == ["unknown"]

    real = wg.build_graph

    def fails_with_relion(jobs, records, calls, **options):
        if records:
            raise ValueError("odd record")
        return real(jobs, records, calls, **options)

    monkeypatch.setattr(wg, "build_graph", fails_with_relion)
    response = get_workflow(env)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["sources"]["relion"]["ok"] is False and data["sources"]["relion"]["warning"]
    assert data["sources"]["cryosparc"]["ok"] is True and data["sources"]["code"]["ok"] is True
    assert {node["system"] for node in data["nodes"]} == {"cryosparc", "code"}
    check_invariants(data)

    def fails_with_code(jobs, records, calls, **options):
        if calls:
            raise ValueError("odd call")
        return real(jobs, records, calls, **options)

    monkeypatch.setattr(wg, "build_graph", fails_with_code)
    data = get_workflow(env).json()
    assert data["sources"]["code"]["ok"] is False
    assert data["sources"]["relion"]["ok"] is True and data["sources"]["cryosparc"]["ok"] is True
    assert {node["system"] for node in data["nodes"]} == {"cryosparc", "relion"}


def test_route_links_a_maps_file_to_the_job_it_points_into(env):
    maps = env.relion / "Maps"
    maps.mkdir()
    target = next((env.project_dir / "J29").iterdir())
    os.symlink(str(target), maps / "J29_map.mrc")
    (maps / "J31_map.mrc").write_text("a copy, not a link")
    inputs = {"reference": "Maps/J29_map.mrc", "mask": "Maps/J31_map.mrc"}
    write_record(env.relion, "Refine3D/job006", {"session_id": env.session["harness_session_id"], "inputs": inputs})
    edges = edge_set(get_workflow(env).json())
    assert ("cs:J29", "relion:Refine3D/job006", "data", "export") in edges
    assert not any(edge[1] == "relion:Refine3D/job006" and edge[0] == "cs:J31" for edge in edges)
