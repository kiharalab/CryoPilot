"""Tests for the ``rln`` workflow object. RELION and CryoSPARC are stand-ins:
a started job writes the files RELION would write, and the External job
refuses what a real one refuses (declaring outputs after it has started)."""

import contextlib
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cryosparc.dataset import Dataset

import relion_repl
import relion_runner as runner
import relion_star as rstar
from relion_repl import RelionError, RelionWorkflow

AGENT_DIR = Path(__file__).resolve().parents[1]
BOX = 16
PIXEL = 2.0
COUNT = 8
ALIGNMENT_FIELDS = [
    ("alignments3D/pose", "<f4", (3,)),
    ("alignments3D/shift", "<f4", (2,)),
    ("alignments3D/psize_A", "<f4"),
    ("alignments3D/split", "<u4"),
    ("alignments3D/class", "<u4"),
    ("alignments3D/class_posterior", "<f4"),
    ("alignments3D/alpha", "<f4"),
    ("alignments3D/error", "<f4"),
]


def particle_data():
    rng = np.random.default_rng(1)
    axes = rng.normal(size=(COUNT, 3))
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    half = COUNT // 2
    return {
        "uid": np.arange(5000, 5000 + COUNT, dtype=np.uint64),
        "blob/path": np.array(["J9/extract/a_particles.mrc"] * half + ["J9/extract/b_particles.mrc"] * half),
        "blob/idx": np.array(list(range(half)) * 2, dtype=np.uint32),
        "blob/shape": np.tile(np.array([BOX, BOX], dtype=np.uint32), (COUNT, 1)),
        "blob/psize_A": np.full(COUNT, PIXEL, dtype=np.float32),
        "blob/sign": np.full(COUNT, -1.0, dtype=np.float32),
        "ctf/df1_A": np.linspace(9000, 16000, COUNT).astype(np.float32),
        "ctf/df2_A": np.linspace(9100, 16100, COUNT).astype(np.float32),
        "ctf/df_angle_rad": np.full(COUNT, 0.3, dtype=np.float32),
        "ctf/accel_kv": np.full(COUNT, 300.0, dtype=np.float32),
        "ctf/cs_mm": np.full(COUNT, 2.7, dtype=np.float32),
        "ctf/amp_contrast": np.full(COUNT, 0.1, dtype=np.float32),
        "alignments3D/pose": (axes * rng.uniform(0.2, 3.0, (COUNT, 1))).astype(np.float32),
        "alignments3D/shift": rng.uniform(-2, 2, (COUNT, 2)).astype(np.float32),
        "alignments3D/psize_A": np.full(COUNT, PIXEL, dtype=np.float32),
        "alignments3D/split": (np.arange(COUNT) % 2).astype(np.uint32),
        "alignments3D/alpha": np.full(COUNT, 1.16, dtype=np.float32),
        "alignments3D/error": np.full(COUNT, 900.0, dtype=np.float32),
        "location/micrograph_uid": np.array([71] * half + [72] * half, dtype=np.uint64),
        "location/micrograph_path": np.array(["J3/motioncorrected/mic_a.mrc"] * half + ["J3/motioncorrected/mic_b.mrc"] * half),
        "location/center_x_frac": np.linspace(0.2, 0.8, COUNT).astype(np.float32),
        "location/center_y_frac": np.linspace(0.3, 0.7, COUNT).astype(np.float32),
        "location/micrograph_shape": np.tile(np.array([400, 600], dtype=np.uint32), (COUNT, 1)),
    }


def exposure_data(movie_format="TIFF"):
    return {
        "uid": np.array([71, 72, 73], dtype=np.uint64),
        "movie_blob/path": np.array(["J1/imported/mov_a.tif", "J1/imported/mov_b.tif", "J1/imported/mov_c.tif"]),
        "movie_blob/shape": np.tile(np.array([40, 400, 600], dtype=np.uint32), (3, 1)),
        "movie_blob/psize_A": np.full(3, 1.0, dtype=np.float32),
        "movie_blob/format": np.array([movie_format] * 3),
        "mscope_params/total_dose_e_per_A2": np.full(3, 50.0, dtype=np.float32),
        "mscope_params/accel_kv": np.full(3, 300.0, dtype=np.float32),
        "mscope_params/cs_mm": np.full(3, 2.7, dtype=np.float32),
        "mscope_params/exp_group_id": np.ones(3, dtype=np.uint32),
        "gain_ref_blob/path": np.array(["J1/imported/gain.mrc"] * 3),
        "gain_ref_blob/flip_x": np.zeros(3, dtype=np.uint32),
        "gain_ref_blob/flip_y": np.ones(3, dtype=np.uint32),
        "gain_ref_blob/rotate_num": np.ones(3, dtype=np.uint32),
        "micrograph_blob/path": np.array(["J3/motioncorrected/mic_a.mrc", "J3/motioncorrected/mic_b.mrc", "J3/motioncorrected/mic_c.mrc"]),
    }


def blob_map(seed=0, size=BOX):
    """A map without symmetry: three blobs of different size off the centre."""

    z, y, x = np.mgrid[:size, :size, :size].astype(np.float32)
    data = np.zeros((size, size, size), dtype=np.float32)
    for (cx, cy, cz), width, height in (((5, 6, 9), 1.6, 1.0), ((10, 9, 6), 2.2, 0.7), ((9, 4, 11), 1.2, 0.9)):
        data += height * np.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * width**2))
    return data + np.random.default_rng(seed).normal(0, 0.001, data.shape).astype(np.float32)


class FakeCryoSPARCJob:
    def __init__(self, uid, outputs, status="completed"):
        self.uid = uid
        self.project_uid = "P1"
        self.model = SimpleNamespace(uid=uid, status=status)
        self.outputs = outputs

    def load_output(self, name, slots="all"):
        return self.outputs[name]


class FakeExternalJob:
    """An External job that takes inputs and outputs only while building, and data only while running."""

    def __init__(self, uid, fail_on_save=False):
        self.uid = uid
        self.status = "building"
        self.inputs = {}
        self.outputs = {}
        self.saved = {}
        self.uploads = {}
        self.logs = []
        self.fail_on_save = fail_on_save

    def connect(self, target_input, source_job_uid, source_output, *, slots=()):
        assert self.status == "building", "connect after the job started"
        if not slots:
            raise ValueError("Must must provide slots=[...] argument with at least one slot")
        self.inputs[target_input] = (source_job_uid, source_output, list(slots))

    def add_output(self, type, name=None, slots=(), passthrough=None, title=None):
        assert self.status == "building", "add_output after the job started"
        assert passthrough is None or passthrough in self.inputs
        self.outputs[name] = {"type": type, "slots": list(slots), "passthrough": passthrough, "title": title}
        return name

    def alloc_output(self, name, alloc=0):
        fields = []
        for slot in self.outputs[name]["slots"]:
            if slot == "alignments3D":
                fields += ALIGNMENT_FIELDS
            elif isinstance(slot, dict) and slot["dtype"] == "blob":
                fields += [(f"{slot['name']}/path", "O"), (f"{slot['name']}/shape", "<u4", (3,)), (f"{slot['name']}/psize_A", "<f4")]
        if isinstance(alloc, int):
            return Dataset.allocate(alloc, fields)
        return Dataset({"uid": np.asarray(alloc)}).add_fields(fields)

    @contextlib.contextmanager
    def run(self):
        self.status = "running"
        try:
            yield self
        except Exception:
            self.status = "failed"
            raise
        else:
            self.status = "completed"

    def upload(self, target_path, source, *, overwrite=False):
        assert self.status == "running"
        self.uploads[str(target_path)] = str(source)

    def save_output(self, name, dataset):
        assert self.status == "running" and name in self.outputs
        if self.fail_on_save:
            raise RuntimeError("CryoSPARC refused the output")
        self.saved[name] = dataset

    def log(self, text):
        self.logs.append(text)


class FakeWorkflow:
    def __init__(self, project_dir, jobs):
        self.project = SimpleNamespace(model=SimpleNamespace(uid="P1"), dir=lambda: project_dir)
        self.workspace = SimpleNamespace(model=SimpleNamespace(uid="W2"))
        self.jobs = jobs
        self.active = []
        self.external = []
        self.imports = []
        self.fail_external = False
        self.cs = SimpleNamespace(create_external_job=self._create_external_job)

    def _create_external_job(self, project_uid, workspace_uid, title="", desc=""):
        assert (project_uid, workspace_uid) == ("P1", "W2")
        job = FakeExternalJob(f"J{100 + len(self.external)}", fail_on_save=self.fail_external)
        job.title = title
        self.external.append(job)
        return job

    def find_job(self, uid):
        return self.jobs[uid]

    def out(self, job, output):
        return (job, output)

    def list_jobs(self, limit=20):
        return [{"uid": uid, "status": status} for uid, status in self.active]

    def import_particle_stack(self, **arguments):
        self.imports.append(("particles", arguments))
        return SimpleNamespace(uid=f"J{200 + len(self.imports)}")

    def import_volume(self, **arguments):
        self.imports.append(("volume", arguments))
        return SimpleNamespace(uid=f"J{200 + len(self.imports)}")


def argument(command, flag):
    return command[command.index(flag) + 1]


def write_model(path, classes, resolution=3.5, fsc=True):
    lines = [
        "data_model_general",
        "",
        f"_rlnCurrentResolution {resolution}",
        f"_rlnNrClasses {len(classes)}",
        "",
        "data_model_classes",
        "",
        "loop_",
        "_rlnReferenceImage #1",
        "_rlnClassDistribution #2",
        "_rlnEstimatedResolution #3",
    ]
    lines += [f"{name} {fraction} {resolution}" for name, fraction in classes]
    if fsc:
        lines += ["", "data_model_class_1", "", "loop_", "_rlnAngstromResolution #1", "_rlnGoldStandardFsc #2"]
        lines += ["999.0 1.0", "16.0 0.99", "8.0 0.9", "5.33 0.5", "4.0 0.1", "3.2 0.01"]
    path.write_text("\n".join(lines) + "\n")


def fake_relion(root, path, commands, setup="", debris=()):
    """Write what the RELION program of each command would write, then finish the job."""

    stdout = "done\n"
    for command in commands:
        names = [part for part in command if part.startswith("relion_")]
        program = names[0].removesuffix("_mpi") if names else command[0]
        if program == "relion_reconstruct":
            relion_repl.write_map(root / argument(command, "--o"), blob_map(), PIXEL)
        elif program == "relion_refine" and "--multibody_masks" in command:
            prefix = root / argument(command, "--o")
            for body in (1, 2):
                relion_repl.write_map(Path(f"{prefix}_body{body:03d}.mrc"), blob_map(body), PIXEL)
                for half in (1, 2):
                    relion_repl.write_map(Path(f"{prefix}_half{half}_body{body:03d}_unfil.mrc"), blob_map(body + half), PIXEL)
            write_model(Path(f"{prefix}_model.star"), [("run_body001.mrc", 1.0)], fsc=False)
            if "_it" not in Path(argument(command, "--continue")).name:
                raise RuntimeError("ERROR: One has to use split random halves with multi-body refinement!")
            consensus = (root / argument(command, "--continue")).with_name("run_data.star")
            Path(f"{prefix}_data.star").write_text(consensus.read_text())
        elif program == "relion_flex_analyse":
            prefix = root / argument(command, "--o")
            names = rstar.read_star(root / argument(command, "--data"))["particles"].strings("rlnImageName").tolist()
            # Two groups of particles along component 1, one group along component 2.
            rows = [f"{name} {(-20.0 if index % 2 else 20.0) + index * 0.01:15.4f} {index * 0.5:15.4f} " for index, name in enumerate(names)]
            Path(f"{prefix}_projections_along_eigenvectors_all_particles.txt").write_text("\n".join(rows) + "\n")
            relion_repl.write_map(Path(f"{prefix}_component001_bin001.mrc"), blob_map(), PIXEL)
            stdout = "  + Component 1 explains 31.5% of variance.\n  + Component 2 explains 12.25% of variance.\n"
        elif program == "relion_postprocess" and "--locres" in command:
            prefix = root / argument(command, "--o")
            local = np.full((BOX, BOX, BOX), 4.0, dtype=np.float32)
            local[: BOX // 2] = 8.0
            relion_repl.write_map(Path(f"{prefix}_locres.mrc"), local, PIXEL)
            relion_repl.write_map(Path(f"{prefix}_locres_filtered.mrc"), blob_map(), PIXEL)
        elif program == "relion_particle_symmetry_expand":
            star = rstar.read_star(root / argument(command, "--i"))
            copies = np.repeat(np.arange(len(star["particles"])), 2)
            table = star["particles"].select(copies)
            table["rlnAngleRot"] = table.floats("rlnAngleRot") + np.tile([0.0, 180.0], len(star["particles"]))
            rstar.write_star(root / argument(command, "--o"), {"optics": star["optics"], "particles": table})
        elif program == "relion_refine":
            prefix = root / argument(command, "--o")
            star = rstar.read_star(root / argument(command, "--i"))
            table = star["particles"]
            count = len(table)
            if "--auto_refine" in command:
                # RELION writes the particles in its own order, with new poses.
                order = np.arange(count)[::-1]
                table = table.select(order)
                table["rlnAngleRot"] = (table.floats("rlnAngleRot") + 5.0) if "rlnAngleRot" in table else np.full(count, 5.0)
                table["rlnOriginXAngst"] = np.full(count, 3.0)
                table["rlnOriginYAngst"] = np.full(count, -1.0)
                table["rlnMaxValueProbDistribution"] = np.linspace(0.05, 0.9, count)
                table["rlnNrOfSignificantSamples"] = np.full(count, 3)
                rstar.write_star(Path(f"{prefix}_data.star"), {"optics": star["optics"], "particles": table})
                relion_repl.write_map(Path(f"{prefix}_class001.mrc"), blob_map(), PIXEL)
                for half in (1, 2):
                    relion_repl.write_map(Path(f"{prefix}_half{half}_class001_unfil.mrc"), blob_map(half), PIXEL)
                write_model(Path(f"{prefix}_model.star"), [(f"{argument(command, '--o')}_class001.mrc", 1.0)])
                Path(f"{prefix}_optimiser.star").write_text("data_optimiser_general\n\n_rlnOutputRootName x\n")
                # The last iteration before the final one, which keeps the half-sets apart.
                Path(f"{prefix}_it011_optimiser.star").write_text("data_optimiser_general\n\n_rlnDoSplitRandomHalves 1\n")
            else:
                classes = int(argument(command, "--K"))
                table["rlnClassNumber"] = np.arange(count) % classes + 1
                rstar.write_star(Path(f"{prefix}_it025_data.star"), {"optics": star["optics"], "particles": table})
                names_ = []
                for number in range(1, classes + 1):
                    name = f"{argument(command, '--o')}_it025_class{number:03d}.mrc"
                    relion_repl.write_map(root / name, blob_map(number), PIXEL)
                    names_.append((name, round(1.0 / classes, 4)))
                write_model(Path(f"{prefix}_it025_model.star"), names_, fsc=False)
                Path(f"{prefix}_it025_optimiser.star").write_text(
                    "data_optimiser_general\n\n_rlnOutputRootName x\n_rlnChangesOptimalClasses 0.0125\n"
                )
        elif program == "relion_postprocess":
            prefix = root / argument(command, "--o")
            relion_repl.write_map(Path(f"{prefix}.mrc"), blob_map(), PIXEL)
            relion_repl.write_map(Path(f"{prefix}_masked.mrc"), blob_map(), PIXEL)
            Path(f"{prefix}.star").write_text(
                "data_general\n\n_rlnFinalResolution 3.21\n_rlnBfactorUsedForSharpening -85.5\n_rlnRandomiseFrom 9.87\n\n"
                "data_fsc\n\nloop_\n_rlnAngstromResolution #1\n_rlnFourierShellCorrelationCorrected #2\n"
                "_rlnCorrectedFourierShellCorrelationPhaseRandomizedMaskedMaps #3\n"
                "999.0 1.0 1.0\n8.0 0.95 0.9\n4.0 0.5 0.01\n3.21 0.15 0.02\n3.0 0.05 0.0\n"
            )
        elif program == "relion_mask_create":
            relion_repl.write_map(root / argument(command, "--o"), np.ones((BOX, BOX, BOX), dtype=np.float32), PIXEL)
        elif program == "relion_ctf_refine":
            star = rstar.read_star(root / argument(command, "--i"))
            star["particles"]["rlnDefocusU"] = star["particles"].floats("rlnDefocusU") + 100.0
            rstar.write_star(root / argument(command, "--o") / "particles_ctf_refine.star", star)
        elif program == "relion_motion_refine":
            star = rstar.read_star(root / argument(command, "--i"))
            names_ = [f"{index + 1:06d}@{argument(command, '--o')}Movies/imported/mov_shiny.mrcs" for index in range(len(star["particles"]))]
            star["particles"]["rlnImageName"] = np.array(names_, dtype=object)
            rstar.write_star(root / argument(command, "--o") / "shiny.star", star)
        elif program == "relion_run_motioncorr":
            (root / argument(command, "--o") / "corrected_micrographs.star").write_text("data_micrographs\n")
    (path / runner.JOB_STDOUT).write_text(stdout)
    (path / runner.JOB_STDERR).write_text("")
    (path / runner.JOB_EXIT_CODE).write_text("0\n")
    return {"pid": None, "pid_start": None, "started_at": time.time()}


@pytest.fixture
def world(tmp_path, monkeypatch):
    project_dir = tmp_path / "CS-project"
    for name in ("J9/extract/a_particles.mrc", "J9/extract/b_particles.mrc", "J1/imported/mov_a.tif", "J1/imported/mov_b.tif", "J1/imported/mov_c.tif", "J1/imported/gain.mrc"):
        (project_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (project_dir / name).write_bytes(b"\0" * 2048)
    (project_dir / "J20").mkdir()
    relion_repl.write_map(project_dir / "J20/map.mrc", blob_map(), PIXEL)
    relion_repl.write_map(project_dir / "J20/mask.mrc", np.ones((BOX, BOX, BOX), dtype=np.float32), PIXEL)
    jobs = {
        "J9": FakeCryoSPARCJob("J9", {"particles": particle_data()}),
        "J20": FakeCryoSPARCJob("J20", {"volume": {"map/path": np.array(["J20/map.mrc"]), "mask_refine/path": np.array(["J20/mask.mrc"])}}),
        "J3": FakeCryoSPARCJob("J3", {"micrographs": exposure_data()}),
    }
    csw = FakeWorkflow(project_dir, jobs)
    started = []

    def start_job(root, path, commands, setup="", debris=()):
        started.append([list(command) for command in commands])
        return fake_relion(Path(root), Path(path), commands, setup)

    monkeypatch.setattr(runner, "start_job", start_job)
    monkeypatch.setattr(
        runner,
        "list_gpus",
        lambda timeout=30: [
            {"index": 0, "name": "A", "memory_total_mb": 48000, "memory_free_mb": 1000},
            {"index": 1, "name": "A", "memory_total_mb": 48000, "memory_free_mb": 47000},
            {"index": 2, "name": "A", "memory_total_mb": 48000, "memory_free_mb": 46000},
        ],
    )
    rln = relion_repl.connect_relion(csw, {}, session_id="session-a")
    rln._installation = {
        "ok": True,
        "error": "",
        "version": "5.0.1",
        "blush": True,
        "mpi": True,
        "programs": {name: f"/opt/relion/bin/{name}" for name in runner.REQUIRED_PROGRAMS + runner.OPTIONAL_PROGRAMS},
        "missing": [],
        "gpus": runner.list_gpus(),
    }
    return SimpleNamespace(rln=rln, csw=csw, started=started, project_dir=project_dir, tmp_path=tmp_path)


def exported(world, **options):
    return world.rln.export_particles("J9", normalize=False, **options)


def test_the_relion_folder_is_inside_the_project_or_the_work_folder(tmp_path):
    project = tmp_path / "CS-project"
    assert relion_repl.relion_root(project, {"workdir": ""}) == project / "relion"
    assert relion_repl.relion_root(project, {"workdir": "/scratch/relion"}) == Path("/scratch/relion/CS-project")


def test_export_in_place_links_the_stacks_and_keeps_the_particle_ids(world):
    summary = exported(world)
    assert summary["id"] == "Export/job001" and summary["status"] == "completed"
    assert summary["particles"] == COUNT and summary["box"] == BOX and summary["has_poses"]
    root = world.rln.root
    assert root == world.project_dir / "relion"
    link = root / "Export/job001/links/J9/extract/a_particles.mrcs"
    assert link.is_symlink() and os.path.realpath(link) == os.path.realpath(world.project_dir / "J9/extract/a_particles.mrc")
    star = rstar.read_star(root / summary["star"])
    assert star["particles"].strings("rlnImageName")[0] == "000001@Export/job001/links/J9/extract/a_particles.mrcs"
    assert np.load(root / "Export/job001/uids.npy").tolist() == particle_data()["uid"].tolist()
    assert world.started == []  # nothing to run
    assert "micrographs" not in world.rln.result(summary)


def test_export_with_normalisation_copies_only_the_exported_particles(world):
    summary = world.rln.export_particles(world.csw.out("J9", "particles"), threads=3)
    (command,) = world.started[0]
    assert command[:9] == ["xargs", "-P", "3", "-L", "1", "-a", "Export/job001/stacks.args", "bash", "-c"]
    # Each part: collect the listed images into one stack, normalise it, remove the stack in between.
    assert command[9] == (
        'relion_stack_create --i "$0" --o "$1" --ignore_optics > /dev/null '
        '&& relion_preprocess --operate_on "$1.mrcs" --operate_out "$2" --float16 --norm --bg_radius 6 > /dev/null '
        '&& rm "$1.mrcs" "$1.star"'
    )
    lines = (world.rln.root / "Export/job001/stacks.args").read_text().splitlines()
    assert lines == ["Export/job001/parts/part_0001_in.star Export/job001/parts/part_0001 Export/job001/stacks/part_0001.mrcs"]
    listed = (world.rln.root / "Export/job001/parts/part_0001_in.star").read_text().split()
    assert listed[:4] == ["data_", "loop_", "_rlnImageName", "#1"] and len(listed) == 4 + COUNT
    assert listed[4] == "000001@Export/job001/links/J9/extract/a_particles.mrcs"
    star = rstar.read_star(world.rln.root / summary["star"])
    assert star["particles"].strings("rlnImageName").tolist() == [
        f"{index + 1:06d}@Export/job001/stacks/part_0001.mrcs" for index in range(COUNT)
    ]
    assert world.rln.result(summary)["copy_bytes"] == COUNT * BOX * BOX * 2
    # The linked version stays beside it, and results still match the export by image name.
    assert (world.rln.root / "Export/job001/linked.star").is_file()


def test_a_large_export_is_copied_in_parts(world, monkeypatch):
    data = world.csw.jobs["J9"].outputs["particles"]
    repeats = 40
    world.csw.jobs["J9"].outputs["particles"] = {
        name: np.concatenate([values] * repeats) if name != "uid" else np.arange(1, COUNT * repeats + 1, dtype=np.uint64)
        for name, values in data.items()
    }
    monkeypatch.setattr(relion_repl, "EXPORT_PART_BYTES", 100 * BOX * BOX * 4)
    summary = world.rln.export_particles("J9")
    lines = (world.rln.root / "Export/job001/stacks.args").read_text().splitlines()
    assert len(lines) == -(-COUNT * repeats // 100)
    names = rstar.read_star(world.rln.root / summary["star"])["particles"].strings("rlnImageName").tolist()
    assert names[99] == "000100@Export/job001/stacks/part_0001.mrcs" and names[100] == "000001@Export/job001/stacks/part_0002.mrcs"
    assert len(set(names)) == COUNT * repeats


def test_export_inverts_stacks_that_cryosparc_marks_as_dark_on_light(world):
    world.csw.jobs["J9"].outputs["particles"]["blob/sign"] = np.full(COUNT, 1.0, dtype=np.float32)
    world.rln.export_particles("J9", normalize=False)
    (command,) = world.started[0]
    assert "--float16 --invert_contrast" in command[9] and "--norm" not in command[9]


def test_export_says_when_the_project_files_cannot_be_read(world):
    (world.project_dir / "J9/extract/b_particles.mrc").unlink()
    with pytest.raises(RelionError, match="Cannot read"):
        exported(world)
    assert world.rln.jobs()[0]["status"] == "failed"


def test_blush_refinement_command(world):
    export = exported(world)
    job = world.rln.refine3d(
        export, world.csw.out("J20", "volume"), particle_diameter_A=20, blush=True, gpus=2, symmetry="D2",
        mask=world.rln.export_volume("J20", slot="mask_refine"),
    )
    assert job["id"] == "Refine3D/job002" and job["status"] == "completed" and job["gpus"] == [1, 2]
    (command,) = world.started[-1]
    assert command[:4] == ["mpirun", "-n", "3", "relion_refine_mpi"]
    for flag in ("--auto_refine", "--split_random_halves", "--blush", "--firstiter_cc", "--ctf", "--solvent_correct_fsc", "--dont_check_norm"):
        assert flag in command
    assert argument(command, "--o") == "Refine3D/job002/run"
    assert argument(command, "--i") == "Export/job001/particles.star"
    assert argument(command, "--ref") == "Maps/J20_volume_map.mrc"
    assert argument(command, "--solvent_mask") == "Maps/J20_volume_mask_refine.mrc"
    assert argument(command, "--sym") == "D2" and argument(command, "--particle_diameter") == "20"
    assert argument(command, "--gpu") == "1:2"
    # The particles have CryoSPARC poses: local searches from them.
    assert argument(command, "--healpix_order") == "4" and argument(command, "--ini_high") == "10"
    result = world.rln.result(job)
    assert result["resolution_A"] == 3.5 and result["fsc_0143_A"] == 5.33 and result["particles"] == COUNT


def test_blush_jobs_remove_the_files_that_blush_does_not_read_again(world):
    export = world.rln.export_particles("J9")["id"]
    blush = world.rln.refine3d(export, "J20", particle_diameter_A=20, blush=True, wait=False)
    plain = world.rln.refine3d(export, "J20", particle_diameter_A=20, wait=False)
    assert runner.read_record(world.rln.root / blush["id"])["debris"] == list(relion_repl.BLUSH_DEBRIS)
    assert runner.read_record(world.rln.root / plain["id"])["debris"] == []
    folder = world.rln.root / blush["id"]
    left = folder / "run_it002_half1_class001_external_reconstruct_weight.mrc"
    kept = folder / "run_it002_half1_class001_external_reconstruct.mrc"
    left.write_bytes(b"0" * 10)
    kept.write_bytes(b"0" * 10)
    world.rln.kill(blush["id"])
    assert not left.exists() and kept.exists()


def test_symmetry_expansion_keeps_local_searches_and_returns_as_an_import(world):
    export = exported(world)
    refine = world.rln.refine3d(export, "J20", particle_diameter_A=20, symmetry="C2")
    assert world.rln.result(refine)["pose_certainty"]["median_significant_poses"] == 3.0
    expanded = world.rln.symmetry_expand(refine, "C2")
    (command,) = world.started[-1]
    assert command == ["relion_particle_symmetry_expand", "--i", "Refine3D/job002/run_data.star", "--o", f"{expanded['id']}/particles.star", "--sym", "C2"]
    assert world.rln.result(expanded)["particles"] == 2 * len(particle_data()["uid"])
    with pytest.raises(RelionError, match='symmetry="C1"'):
        world.rln.class3d(expanded, "J20", particle_diameter_A=20, symmetry="C2")
    with pytest.raises(RelionError, match="symmetry-expanded"):
        world.rln.refine3d(expanded, "J20", particle_diameter_A=20, local=False)
    with pytest.raises(RelionError, match="symmetry-expanded"):
        world.rln.class3d(expanded, "J20", particle_diameter_A=20, align=True)
    with pytest.raises(RelionError, match="already expanded"):
        world.rln.symmetry_expand(expanded, "C2")
    classes = world.rln.class3d(expanded, "J20", particle_diameter_A=20, tau=20, max_resolution_A=10, wait=True)
    (command,) = world.started[-1]
    assert "--skip_align" in command and argument(command, "--strict_highres_exp") == "10" and argument(command, "--tau2_fudge") == "20"
    assert world.rln.result(classes)["changed_class_last_iteration"] == 0.0125
    # One image is there more than once, so CryoSPARC reads these particles from the STAR file.
    kept = world.rln.select_classes(classes, [1])
    assert world.rln.to_cryosparc(kept)["kind"] == "import_particle_stack"


def test_blush_needs_a_gpu_of_the_job(world):
    export = exported(world)
    for start in (world.rln.refine3d, world.rln.class3d):
        with pytest.raises(RelionError, match="Blush runs its network on a GPU"):
            start(export, "J20", particle_diameter_A=20, blush=True, gpus=0)
    # Classification without alignment runs on CPUs, but Blush still gets the GPU of the job.
    world.rln.class3d(export, "J20", particle_diameter_A=20, blush=True)
    (command,) = world.started[-1]
    assert "--skip_align" in command and "--blush" in command and argument(command, "--gpu") == "1"


def test_a_global_refinement_and_its_limits(world):
    export = exported(world)
    world.rln.refine3d(export, "J20", particle_diameter_A=20, local=False, gpus=1)
    (command,) = world.started[-1]
    assert argument(command, "--healpix_order") == "2" and argument(command, "--ini_high") == "40"
    assert argument(command, "--gpu") == "1:1" and "--blush" not in command and "--solvent_mask" not in command
    with pytest.raises(RelionError, match="mpi=3"):
        world.rln.refine3d(export, "J20", particle_diameter_A=20, mpi=1)
    with pytest.raises(RelionError, match="larger than the particle box"):
        world.rln.refine3d(export, "J20", particle_diameter_A=500)
    world.rln._installation["blush"] = False
    with pytest.raises(RelionError, match="Blush needs RELION 5"):
        world.rln.refine3d(export, "J20", particle_diameter_A=20, blush=True)


def test_gpu_jobs_wait_for_cryosparc_jobs_and_for_free_memory(world):
    export = exported(world)
    world.csw.active = [("J31", "running"), ("J30", "completed")]
    with pytest.raises(RelionError, match="J31"):
        world.rln.refine3d(export, "J20", particle_diameter_A=20)
    job = world.rln.refine3d(export, "J20", particle_diameter_A=20, ignore_cryosparc_jobs=True)
    assert job["gpus"] == [1]
    world.csw.active = []
    with pytest.raises(RelionError, match="GPU 0: 1000 MB free"):
        world.rln.refine3d(export, "J20", particle_diameter_A=20, gpus=3)
    world.rln.settings["gpus"] = [0, 2]
    assert world.rln.refine3d(export, "J20", particle_diameter_A=20)["gpus"] == [2]


def test_focused_classification_without_alignment_runs_on_cpus(world):
    export = exported(world)
    mask = world.rln.sphere_mask("J20", center_A=(10, 12, 18), radius_A=8)
    world.csw.active = [("J31", "running")]  # no GPU is needed, so this does not matter
    job = world.rln.class3d(export, "J20", particle_diameter_A=20, classes=2, mask=mask, tau=8)
    (command,) = world.started[-1]
    assert command[0] == "relion_refine" and "--skip_align" in command and "--gpu" not in command
    assert argument(command, "--K") == "2" and argument(command, "--tau2_fudge") == "8"
    assert argument(command, "--solvent_mask") == mask and argument(command, "--iter") == "25"
    assert "--auto_refine" not in command and "--healpix_order" not in command
    result = world.rln.result(job)
    assert [row["particles"] for row in result["class_table"]] == [4, 4] and result["iteration"] == 25
    assert result["maps"] == ["Class3D/job002/run_it025_class001.mrc", "Class3D/job002/run_it025_class002.mrc"]

    selected = world.rln.select_classes(job, [2])
    assert selected["particles"] == 4 and selected["id"] == "Select/job003"
    star = rstar.read_star(world.rln.root / "Select/job003/particles.star")
    assert set(star["particles"].ints("rlnClassNumber").tolist()) == {2}
    with pytest.raises(RelionError, match="No particle is in classes"):
        world.rln.select_classes(job, [7])


def test_classification_with_alignment_uses_a_gpu(world):
    export = exported(world)
    world.rln.class3d(export, "J20", particle_diameter_A=20, classes=3, align=True, local_sigma_deg=5)
    (command,) = world.started[-1]
    assert "--skip_align" not in command and argument(command, "--sigma_ang") == "5" and argument(command, "--gpu") == "1"


def test_a_mask_must_match_the_particle_box(world):
    export = exported(world)
    (world.rln.root / "Maps").mkdir(exist_ok=True)
    relion_repl.write_map(world.rln.root / "Maps/big.mrc", np.ones((32, 32, 32), dtype=np.float32), 1.0)
    with pytest.raises(RelionError, match="has box 32"):
        world.rln.class3d(export, "J20", particle_diameter_A=20, mask="Maps/big.mrc")


def test_refined_poses_return_on_the_original_cryosparc_particles(world):
    export = exported(world)
    refine = world.rln.refine3d(export, "J20", particle_diameter_A=20, mask=world.rln.export_volume("J20", slot="mask_refine"))
    returned = world.rln.to_cryosparc(refine)
    (external,) = world.csw.external
    assert returned == {"job_uid": "J100", "kind": "external", "outputs": ["volume", "particles"]}
    assert external.status == "completed"
    assert external.inputs == {"particles": ("J9", "particles", ["blob"])}
    assert external.outputs["volume"]["type"] == "volume"
    assert external.outputs["volume"]["slots"] == [
        {"name": "map", "dtype": "blob"},
        {"name": "map_half_A", "dtype": "blob"},
        {"name": "map_half_B", "dtype": "blob"},
        {"name": "mask_refine", "dtype": "blob"},
    ]
    assert external.outputs["particles"] == {
        "type": "particle", "slots": ["alignments3D"], "passthrough": "particles", "title": "Particles with RELION poses",
    }
    volume = external.saved["volume"]
    assert volume["map/path"][0] == "J100/relion_volume_map.mrc"
    assert volume["map/shape"][0].tolist() == [BOX, BOX, BOX] and volume["map/psize_A"][0] == pytest.approx(PIXEL)
    assert external.uploads["relion_volume_map_half_A.mrc"] == str(world.rln.root / "Refine3D/job002/run_half1_class001_unfil.mrc")
    assert external.uploads["relion_volume_mask_refine.mrc"] == str(world.rln.root / "Maps/J20_volume_mask_refine.mrc")

    # RELION wrote the particles in reverse order: each row still goes to its own CryoSPARC particle.
    source = particle_data()
    particles = external.saved["particles"]
    assert particles["uid"].tolist() == source["uid"][::-1].tolist()
    star = rstar.read_star(world.rln.root / "Refine3D/job002/run_data.star")
    expected = rstar.star_alignments(star, pixel_size_A=PIXEL)
    assert np.allclose(particles["alignments3D/pose"], expected["pose"])
    assert not np.allclose(particles["alignments3D/pose"], source["alignments3D/pose"][::-1])
    assert np.allclose(particles["alignments3D/shift"], [[1.5, -0.5]] * COUNT)  # 3 A and -1 A at 2 A per pixel
    assert particles["alignments3D/split"].tolist() == source["alignments3D/split"][::-1].tolist()
    # CryoSPARC's per-particle scale stays; a zero would switch the particle off.
    assert np.allclose(particles["alignments3D/alpha"], 1.16)
    assert np.allclose(particles["alignments3D/class_posterior"], 1.0)
    assert "resolution_A: 3.5" in external.logs[0]
    assert world.rln.status(refine)["cryosparc_jobs"] == ["J100"]
    assert world.csw.imports == []


def test_classes_return_as_one_particle_output_each(world):
    export = exported(world)
    job = world.rln.class3d(export, "J20", particle_diameter_A=20, classes=2)
    returned = world.rln.to_cryosparc(job)
    (external,) = world.csw.external
    assert returned["outputs"] == ["volume_class_1", "volume_class_2", "particles_class_1", "particles_class_2"]
    uids = particle_data()["uid"]
    assert external.saved["particles_class_1"]["uid"].tolist() == uids[0::2].tolist()
    assert external.saved["particles_class_2"]["uid"].tolist() == uids[1::2].tolist()
    assert external.saved["volume_class_2"]["map/path"][0] == "J100/relion_volume_class_2_map.mrc"
    # The classification kept CryoSPARC's poses.
    assert np.allclose(
        rstar.rodrigues_to_matrix(external.saved["particles_class_1"]["alignments3D/pose"]),
        rstar.rodrigues_to_matrix(particle_data()["alignments3D/pose"][0::2]),
        atol=1e-4,
    )

    selected = world.rln.select_classes(job, [1])
    world.rln.to_cryosparc(selected)
    assert world.csw.external[1].saved["particles"]["uid"].tolist() == uids[0::2].tolist()
    assert list(world.csw.external[1].outputs) == ["particles"]


def test_postprocess_reports_and_takes_the_phase_randomisation_resolution(world):
    export = exported(world)
    mask = world.rln.export_volume("J20", slot="mask_refine")
    refine = world.rln.refine3d(export, "J20", particle_diameter_A=20)
    post = world.rln.postprocess(refine, mask=mask)
    assert world.rln.result(post)["randomized_from_A"] == 9.87 and "--randomize_at_A" not in world.started[-1][0]
    assert world.rln.result(post)["phase_randomized_fsc"] == 0.02 and "warnings" not in world.rln.result(post)
    # A mask that adds FSC at the resolution, and an automatic B-factor of a low-resolution map, give warnings.
    star = world.rln.root / post["id"] / "postprocess.star"
    good = star.read_text()
    star.write_text(good.replace("_rlnFinalResolution 3.21", "_rlnFinalResolution 8.0").replace("8.0 0.95 0.9", "8.0 0.95 0.43"))
    mask_warning, bfactor_warning = world.rln.result(post)["warnings"]
    assert "wider soft edge" in mask_warning and "bfactor=0" in bfactor_warning
    star.write_text(good)
    world.rln.postprocess(refine, mask=mask, randomize_at_A=15)
    assert argument(world.started[-1][0], "--randomize_at_A") == "15"


def test_particles_with_relion_ctf_values_return_through_an_import(world):
    export = exported(world)
    mask = world.rln.export_volume("J20", slot="mask_refine")
    refine = world.rln.refine3d(export, "J20", particle_diameter_A=20)
    post = world.rln.postprocess(refine, mask=mask)
    assert world.rln.result(post)["resolution_A"] == 3.21 and world.rln.result(post)["bfactor"] == -85.5
    ctf = world.rln.ctf_refine(refine, post, beamtilt=True, trefoil=True)
    (command,) = world.started[-1]
    assert command[:4] == ["mpirun", "-n", "4", "relion_ctf_refine_mpi"]
    assert argument(command, "--fit_mode") == "fpmff" and argument(command, "--odd_aberr_max_n") == "3"
    assert argument(command, "--f") == "PostProcess/job003/postprocess.star"
    with pytest.raises(RelionError, match="alone first"):
        world.rln.ctf_refine(refine, post, anisotropic_magnification=True, beamtilt=True)

    returned = world.rln.to_cryosparc(ctf)
    assert returned["kind"] == "import_particle_stack" and not returned["queued"]
    kind, arguments = world.csw.imports[0]
    assert kind == "particles"
    assert arguments["particle_meta_path"] == str(world.rln.root / "CtfRefine/job004/particles_ctf_refine.star")
    assert arguments["particle_data_path"] == str(world.rln.root)
    assert world.csw.external == []

    # A refinement after it has RELION's CTF values too: the map is an External job, the particles an import.
    again = world.rln.refine3d(ctf, refine, particle_diameter_A=20)
    (command,) = world.started[-1]
    assert "--firstiter_cc" not in command  # the reference is RELION's own map
    assert argument(command, "--ref") == "Refine3D/job002/run_class001.mrc"
    returned = world.rln.to_cryosparc(again)
    kinds = [item["kind"] for item in returned["jobs"]]
    assert kinds == ["import_particle_stack", "external"]
    assert world.csw.imports[1][1]["particle_meta_path"] == str(world.rln.root / "Refine3D/job005/run_data.star")
    assert list(world.csw.external[0].outputs) == ["volume"] and world.csw.external[0].inputs == {}


def test_maps_arrive_as_imports_when_cryosparc_rejects_the_external_job(world):
    export = exported(world)
    refine = world.rln.refine3d(export, "J20", particle_diameter_A=20)
    world.csw.fail_external = True
    returned = world.rln.to_cryosparc(refine)
    assert world.csw.external[0].status == "failed"
    kinds = [item["kind"] for item in returned["jobs"]]
    assert kinds == ["import_volumes", "import_particle_stack"]
    assert "External job J100 did not take the result: CryoSPARC refused the output" in returned["jobs"][0]["note"]
    assert world.csw.imports[0][1]["volume_blob_path"] == str(world.rln.root / "Refine3D/job002/run_class001.mrc")

    world.csw.fail_external = False
    mask = world.rln.mask_create(refine, threshold=0.02)
    returned = world.rln.to_cryosparc(mask, import_volumes=True)
    assert returned["kind"] == "import_volumes" and world.csw.imports[-1][1]["volume_type"] == "mask"
    returned = world.rln.to_cryosparc(mask)
    assert world.csw.external[-1].outputs["mask"]["type"] == "mask"
    assert world.csw.external[-1].saved["mask"]["mask/path"][0].endswith("/relion_mask_mask.mrc")


def write_micrographs(motion_dir):
    for name in ("mov_a", "mov_b"):
        (motion_dir / "Movies/imported").mkdir(parents=True, exist_ok=True)
        relion_repl.write_map(motion_dir / f"Movies/imported/{name}.mrc", np.zeros((400, 600), dtype=np.float32), 1.0)


def test_polishing_keeps_inside_the_free_memory(world, monkeypatch):
    export = exported(world)
    refine = world.rln.refine3d(export, "J20", particle_diameter_A=20)
    post = world.rln.postprocess(refine, mask=world.rln.export_volume("J20", slot="mask_refine"))
    motion = world.rln.motion_correct("J3", particles=export)
    motion_dir = world.rln.root / "MotionCorr/job004"
    write_micrographs(motion_dir)
    record = runner.read_record(motion_dir)
    record["motion"]["orientation"] = {"transform": "identity", "correlation": {}, "same_shape": True}
    runner.write_record(motion_dir, record)
    seen = {}

    def estimate(frames, movie_shape, box, particles):
        seen.update(frames=frames, movie_shape=tuple(movie_shape), box=box, particles=particles)
        return 10.0

    monkeypatch.setattr(relion_repl, "polish_memory_gb", estimate)
    monkeypatch.setattr(runner, "available_memory_gb", lambda: 35.0)
    job = world.rln.polish(refine, post, motion, mpi=4)
    # 60% of 35 GB holds two processes of 10 GB.
    assert world.started[-1][0][:4] == ["mpirun", "-n", "2", "relion_motion_refine_mpi"]
    assert "2 MPI processes, not 4" in job["note"]
    assert seen == {"frames": 40, "movie_shape": (400, 600), "box": BOX, "particles": COUNT // 2}

    monkeypatch.setattr(runner, "available_memory_gb", lambda: 12.0)
    with pytest.raises(RelionError, match="about 10 GB of memory for one process"):
        world.rln.polish(refine, post, motion)
    world.rln.polish(refine, post, motion, mpi=3, ignore_memory=True)
    assert world.started[-1][0][2] == "3"
    # Without a reading of the free memory (not Linux) the job runs as asked.
    monkeypatch.setattr(runner, "available_memory_gb", lambda: None)
    assert "note" not in world.rln.polish(refine, post, motion, mpi=3)


def test_the_memory_estimate_of_polishing_grows_with_box_frames_and_particles():
    small = relion_repl.polish_memory_gb(40, (4000, 4000), 256, 50)
    assert relion_repl.polish_memory_gb(40, (4000, 4000), 512, 50) > 2 * small
    assert relion_repl.polish_memory_gb(80, (4000, 4000), 256, 50) == pytest.approx(2 * small)
    # 118 particles in a 512 box over 76 K2 frames took 56 GB in RELION 5.1; the estimate stays above that.
    assert 56 < relion_repl.polish_memory_gb(76, (3710, 3838), 512, 118) < 75


def test_polishing_needs_relions_motion_correction_and_matching_micrographs(world):
    export = exported(world)
    mask = world.rln.export_volume("J20", slot="mask_refine")
    refine = world.rln.refine3d(export, "J20", particle_diameter_A=20)
    post = world.rln.postprocess(refine, mask=mask)
    motion = world.rln.motion_correct("J3", particles=export, mpi=2, threads=4)
    (command,) = world.started[-1]
    assert command[:4] == ["mpirun", "-n", "2", "relion_run_motioncorr_mpi"]
    assert argument(command, "--dose_per_frame") == "1.25" and "--use_own" in command and "--dose_weighting" in command
    assert "--eer_grouping" not in command
    # CryoSPARC has a flip in Y plus one quarter turn. RELION reads TIFF movies upside down, so its gain needs no flip.
    assert argument(command, "--gain_rot") == "1" and argument(command, "--gain_flip") == "0"
    assert int(argument(command, "--grouping_for_ps")) == 3
    movies = rstar.read_star(world.rln.root / "MotionCorr/job004/movies.star")
    # Only the two movies that hold these particles.
    assert movies["movies"].strings("rlnMicrographMovieName").tolist() == ["Movies/imported/mov_a.tif", "Movies/imported/mov_b.tif"]
    assert float(movies["optics"].value("rlnMicrographOriginalPixelSize")) == 1.0
    assert world.rln.result(motion)["micrographs_written"] == 0

    record = runner.read_record(world.rln.root / "MotionCorr/job004")
    assert record["motion"]["expected_frame"] == "flip_y"
    record["motion"]["orientation"] = {"transform": "flip_x", "correlation": {}, "same_shape": True}
    runner.write_record(world.rln.root / "MotionCorr/job004", record)
    with pytest.raises(RelionError, match="do not line up"):
        world.rln.polish(refine, post, motion)

    record["motion"]["orientation"] = {"transform": "identity", "correlation": {}, "same_shape": True}
    runner.write_record(world.rln.root / "MotionCorr/job004", record)
    write_micrographs(world.rln.root / "MotionCorr/job004")
    polish = world.rln.polish(refine, post, motion, mpi=2)
    (command,) = world.started[-1]
    assert command[3] == "relion_motion_refine_mpi" and "--combine_frames" in command
    assert argument(command, "--corr_mic") == "MotionCorr/job004/corrected_micrographs.star"
    assert argument(command, "--s_vel") == "0.2" and argument(command, "--s_div") == "5000" and argument(command, "--s_acc") == "2"
    star = rstar.read_star(world.rln.root / "Polish/job005/particles_in.star")
    assert set(star["particles"].strings("rlnMicrographName").tolist()) == {
        "MotionCorr/job004/Movies/imported/mov_a.mrc",
        "MotionCorr/job004/Movies/imported/mov_b.mrc",
    }

    # Polished particles are new images: they return through an import, and so does a refinement of them.
    assert world.rln.to_cryosparc(polish)["kind"] == "import_particle_stack"
    assert world.csw.imports[0][1]["particle_meta_path"] == str(world.rln.root / "Polish/job005/shiny.star")
    again = world.rln.refine3d(polish, refine, particle_diameter_A=20)
    returned = world.rln.to_cryosparc(again)
    assert [item["kind"] for item in returned["jobs"]] == ["import_particle_stack", "external"]


def test_polishing_of_movies_that_relion_reads_upside_down(world):
    export = exported(world)
    mask = world.rln.export_volume("J20", slot="mask_refine")
    refine = world.rln.refine3d(export, "J20", particle_diameter_A=20)
    post = world.rln.postprocess(refine, mask=mask)
    motion = world.rln.motion_correct("J3", particles=export)
    motion_dir = world.rln.root / "MotionCorr/job004"
    write_micrographs(motion_dir)
    record = runner.read_record(motion_dir)
    record["motion"]["orientation"] = {"transform": "flip_y", "correlation": {}, "same_shape": True}
    runner.write_record(motion_dir, record)

    polish = world.rln.polish(refine, post, motion)
    command, flip_back = world.started[-1]
    polish_dir = world.rln.root / "Polish/job005"
    # RELION polishes in its own frame against the mirrored reference.
    assert argument(command, "--m1") == "Polish/job005/reference/m1.mrc"
    assert argument(command, "--m2") == "Polish/job005/reference/m2.mrc"
    assert argument(command, "--mask") == "Polish/job005/reference/mask.mrc"
    half, _ = relion_repl.read_map(world.rln.root / "Refine3D/job002/run_half1_class001_unfil.mrc")
    mirrored, _ = relion_repl.read_map(polish_dir / "reference/m1.mrc")
    assert np.allclose(mirrored, relion_repl.mirror_map_y(half))
    # Then the polished stacks are flipped back to CryoSPARC's frame.
    assert flip_back[0] == "bash" and "relion_image_handler" in flip_back[2] and "--flipY" in flip_back[2]
    assert flip_back[-1] == "Polish/job005"

    before = rstar.read_star(world.rln.root / "Refine3D/job002/run_data.star")["particles"]
    sent = rstar.read_star(polish_dir / "particles_in.star")["particles"]
    assert np.allclose(sent.floats("rlnCoordinateY"), 399 - before.floats("rlnCoordinateY"))
    assert np.allclose(sent.floats("rlnCoordinateX"), before.floats("rlnCoordinateX"))
    assert np.allclose(sent.floats("rlnAngleRot"), -before.floats("rlnAngleRot"))
    assert np.allclose(sent.floats("rlnAngleTilt"), before.floats("rlnAngleTilt"))
    assert np.allclose(sent.floats("rlnAnglePsi"), -before.floats("rlnAnglePsi"))
    assert np.allclose(sent.floats("rlnOriginYAngst"), -before.floats("rlnOriginYAngst"))
    assert np.allclose(sent.floats("rlnDefocusAngle"), -before.floats("rlnDefocusAngle"))

    # The result is in CryoSPARC's frame again: same poses, one pixel of shift from the flip of the box.
    result = world.rln.result(polish)
    assert result["particles_star"] == "Polish/job005/shiny_cryosparc.star"
    back = rstar.read_star(polish_dir / "shiny_cryosparc.star")["particles"]
    assert np.allclose(back.floats("rlnAngleRot"), before.floats("rlnAngleRot"))
    assert np.allclose(back.floats("rlnAnglePsi"), before.floats("rlnAnglePsi"))
    assert np.allclose(back.floats("rlnCoordinateY"), before.floats("rlnCoordinateY"))
    assert np.allclose(back.floats("rlnOriginYAngst"), before.floats("rlnOriginYAngst") + PIXEL, atol=1e-4)
    assert np.allclose(back.floats("rlnOriginXAngst"), before.floats("rlnOriginXAngst"))
    assert all(name.endswith("_shiny_cs.mrcs") for name in back.strings("rlnImageName").tolist())
    assert set(back.strings("rlnMicrographName").tolist()) == set(before.strings("rlnMicrographName").tolist())
    assert world.rln.to_cryosparc(polish)["kind"] == "import_particle_stack"
    assert world.csw.imports[0][1]["particle_meta_path"] == str(polish_dir / "shiny_cryosparc.star")


def test_mirror_in_y_keeps_the_origin_voxel_and_undoes_itself():
    data = blob_map()
    mirrored = relion_repl.mirror_map_y(data)
    centre = BOX // 2
    assert np.array_equal(mirrored[:, centre, :], data[:, centre, :])
    assert np.array_equal(mirrored[:, centre + 2, :], data[:, centre - 2, :])
    assert np.array_equal(relion_repl.mirror_map_y(mirrored), data)


def test_mirror_in_y_changes_the_aberrations_that_are_odd_in_y():
    optics = rstar.Table(
        {
            "rlnOpticsGroup": np.array([1]),
            "rlnImagePixelSize": np.array([1.0]),
            "rlnBeamTiltX": np.array([0.2]),
            "rlnBeamTiltY": np.array([-0.1]),
            # Odd terms in RELION's order: (n, m) = (1, -1), (1, 1), (3, -3), (3, -1), (3, 1), (3, 3).
            "rlnOddZernike": np.array(["[1,2,3,4,5,6]"], dtype=object),
            # Even terms: (0, 0), (2, -2), (2, 0), (2, 2), (4, -4), (4, -2), (4, 0), (4, 2), (4, 4).
            "rlnEvenZernike": np.array(["[1,2,3,4,5,6,7,8,9]"], dtype=object),
            "rlnMagMat00": np.array([1.01]),
            "rlnMagMat01": np.array([0.002]),
            "rlnMagMat10": np.array([-0.003]),
            "rlnMagMat11": np.array([0.99]),
        }
    )
    particles = rstar.Table(
        {
            "rlnCoordinateY": np.array([10.0]),
            "rlnAngleRot": np.array([30.0]),
            "rlnAngleTilt": np.array([50.0]),
            "rlnAnglePsi": np.array([-70.0]),
            "rlnDefocusAngle": np.array([25.0]),
            "rlnOriginYAngst": np.array([2.0]),
            "rlnOpticsGroup": np.array([1]),
        }
    )
    star = {"optics": optics, "particles": particles}
    relion_repl.mirror_particles_y(star, 400)
    assert optics.strings("rlnOddZernike")[0] == "[-1,2,-3,-4,5,6]"
    assert optics.strings("rlnEvenZernike")[0] == "[1,-2,3,4,-5,-6,7,8,9]"
    assert optics.floats("rlnBeamTiltX")[0] == 0.2 and optics.floats("rlnBeamTiltY")[0] == 0.1
    assert optics.floats("rlnMagMat01")[0] == -0.002 and optics.floats("rlnMagMat10")[0] == 0.003
    assert optics.floats("rlnMagMat00")[0] == 1.01 and optics.floats("rlnMagMat11")[0] == 0.99
    assert particles.floats("rlnCoordinateY")[0] == 389.0 and particles.floats("rlnOriginYAngst")[0] == -2.0
    # Back again (after the images were flipped in place): everything returns, with one pixel of Y shift.
    relion_repl.mirror_particles_y(star, 400, back=True)
    assert optics.strings("rlnOddZernike")[0] == "[1,2,3,4,5,6]" and optics.strings("rlnEvenZernike")[0] == "[1,2,3,4,5,6,7,8,9]"
    assert optics.floats("rlnMagMat01")[0] == 0.002 and optics.floats("rlnBeamTiltY")[0] == -0.1
    assert particles.floats("rlnAngleRot")[0] == 30.0 and particles.floats("rlnAnglePsi")[0] == -70.0
    assert particles.floats("rlnCoordinateY")[0] == 10.0 and particles.floats("rlnOriginYAngst")[0] == 3.0


def test_a_job_that_the_system_stopped_says_so(world):
    export = exported(world)
    job = world.rln.reconstruct(export)
    path = world.rln.root / job["id"]
    (path / runner.JOB_EXIT_CODE).write_text("137\n")
    assert "ran out of memory" in world.rln.status(job)["stopped_by_system"]
    # A job that the agent stopped does not get the line.
    (path / runner.JOB_KILLED).write_text("")
    assert "stopped_by_system" not in world.rln.status(job)


def test_a_relion_build_for_another_gpu_model_gets_a_hint(world):
    export = exported(world)
    job = world.rln.reconstruct(export)
    path = world.rln.root / job["id"]
    (path / runner.JOB_EXIT_CODE).write_text("1\n")
    (path / runner.JOB_STDOUT).write_text("KERNEL_ERROR: no kernel image is available for execution on the device in utilities_impl.h\n")
    assert "does not have GPU code for the GPU model" in world.rln.status(job)["hint"]


def test_the_gain_keeps_cryosparcs_flip_for_movies_that_both_programs_read_alike(world):
    world.csw.jobs["J3"].outputs["micrographs"] = exposure_data("MRC")
    world.rln.motion_correct("J3")
    (command,) = world.started[-1]
    assert argument(command, "--gain_rot") == "1" and argument(command, "--gain_flip") == "1"
    assert runner.read_record(world.rln.root / "MotionCorr/job001")["motion"]["expected_frame"] == "identity"


def test_motion_correction_refuses_movies_with_different_settings(world):
    data = world.csw.jobs["J3"].outputs["micrographs"]
    data["mscope_params/total_dose_e_per_A2"] = np.array([50.0, 60.0, 50.0], dtype=np.float32)
    with pytest.raises(RelionError, match="differ in total dose"):
        world.rln.motion_correct("J3")
    with pytest.raises(RelionError, match="no movie_blob/path"):
        world.rln.motion_correct("J9", output="particles")


def test_multibody_refinement_continues_a_refinement(world):
    export = exported(world)
    refine = world.rln.refine3d(export, "J20", particle_diameter_A=20)
    first = world.rln.sphere_mask(refine, center_A=(10, 12, 18), radius_A=8, name="body1")
    second = world.rln.sphere_mask(refine, center_A=(20, 18, 12), radius_A=7, name="body2")
    job = world.rln.multibody(refine, [first, second], sigma_angles_deg=[10, 15], gpus=2)
    (command,) = world.started[-1]
    assert command[:4] == ["mpirun", "-n", "3", "relion_refine_mpi"]
    assert argument(command, "--continue") == "Refine3D/job002/run_it011_optimiser.star"
    assert argument(command, "--multibody_masks") == "MultiBody/job003/bodies.star"
    assert "--reconstruct_subtracted_bodies" in command and "--solvent_correct_fsc" in command and argument(command, "--gpu") == "1:2"
    bodies = rstar.read_star(world.rln.root / "MultiBody/job003/bodies.star")
    table = next(iter(bodies.values()))
    assert table.strings("rlnBodyMaskName").tolist() == ["Maps/body1.mrc", "Maps/body2.mrc"]
    assert table.ints("rlnBodyRotateRelativeTo").tolist() == [2, 1]
    assert table.floats("rlnBodySigmaAngles").tolist() == [10.0, 15.0]
    # RELION 5 reads the offset prior in Angstrom and does not use the old pixel label.
    assert "rlnBodySigmaOffset" not in table and table.floats("rlnBodySigmaOffsetAngst").tolist() == pytest.approx([2 * PIXEL] * 2)
    assert argument(command, "--offset_step") == "1.5"
    returned = world.rln.to_cryosparc(job)
    assert returned["outputs"] == ["volume_body_1", "volume_body_2"]
    assert sorted(world.csw.external[0].outputs["volume_body_1"]["slots"], key=lambda slot: slot["name"])[1]["name"] == "map_half_A"
    with pytest.raises(RelionError, match="at least two"):
        world.rln.multibody(refine, [first])

    # Each body is post-processed with its own mask.
    with pytest.raises(RelionError, match="give body=1 to 2"):
        world.rln.postprocess(job)
    post = world.rln.postprocess(job, body=2)
    (command,) = world.started[-1]
    assert argument(command, "--i") == "MultiBody/job003/run_half1_body002_unfil.mrc" and argument(command, "--mask") == "Maps/body2.mrc"

    # The motions: the share of each component, its histogram, and a selection along it.
    flex = world.rln.flex_analyse(job, components=2)
    assert "--write_pca_projections" in world.started[-1][0]
    first_component, second_component = world.rln.result(flex)["components"]
    assert first_component["variance_percent"] == 31.5 and second_component["variance_percent"] == 12.25
    assert world.rln.result(flex)["variance_percent_all"] == [31.5, 12.25]
    assert first_component["bimodality"] > 0.9 and second_component["bimodality"] < 0.6
    assert sum(first_component["histogram"]["counts"]) == len(particle_data()["uid"])
    side = world.rln.select_by_motion(flex, 1, minimum=0)
    assert side["particles"] == (len(particle_data()["uid"]) + 1) // 2
    assert world.rln.to_cryosparc(side)["outputs"] == ["particles"]
    assert world.rln.select_by_motion(flex, 1, minimum=-0.30000000000000004)["title"].endswith(", -0.3 to highest")
    with pytest.raises(RelionError, match="No particle is in that range"):
        world.rln.select_by_motion(flex, 1, minimum=500)

    local = world.rln.local_resolution(job, post, mpi=1, wait=True)
    (command,) = world.started[-1]
    assert command[0] == "relion_postprocess" and "--locres" in command and argument(command, "--adhoc_bfac") == "-85.5"
    assert argument(command, "--i") == "MultiBody/job003/run_half1_body002_unfil.mrc"
    assert set(world.rln.result(local)["local_resolution_A"]) == {"best_10_percent", "median", "worst_10_percent"}
    with pytest.raises(RelionError, match="continues a completed rln.refine3d"):
        world.rln.multibody(export, [first, second])


def test_signal_subtraction_and_the_generic_job(world):
    export = exported(world)
    refine = world.rln.refine3d(export, "J20", particle_diameter_A=20)
    mask = world.rln.sphere_mask(refine, radius_A=8)
    world.rln.particle_subtract(refine, mask, new_box=12, mpi=1)
    (command,) = world.started[-1]
    assert command[0] == "relion_particle_subtract" and "--recenter_on_mask" in command
    assert argument(command, "--i") == "Refine3D/job002/run_optimiser.star" and argument(command, "--new_box") == "12"

    job = world.rln.run("relion_star_handler", ["--i", "Export/job001/particles.star", "--o", "{job}/out.star", "--gpu", "{gpu}"], gpus=1)
    (command,) = world.started[-1]
    assert command == ["relion_star_handler", "--i", "Export/job001/particles.star", "--o", f"{job['id']}/out.star", "--gpu", "1"]
    with pytest.raises(RelionError, match="RELION program"):
        world.rln.run("rm", ["-rf", "x"])
    with pytest.raises(RelionError, match="RELION program"):
        world.rln.run("relion_refine; rm -rf x", [])


def test_only_the_session_that_started_a_job_stops_it(world, monkeypatch):
    export = exported(world)
    other = RelionWorkflow(world.csw, world.rln.root, world.project_dir, world.rln.settings, session_id="session-b")
    other._installation = world.rln._installation
    assert [job["id"] for job in other.jobs()] == [export["id"]]
    with pytest.raises(PermissionError, match="session-a"):
        other.kill(export)
    killed = []
    monkeypatch.setattr(runner, "kill_job", lambda path, record=None, wait_s=10: killed.append(path) or True)
    world.rln.kill(export)
    assert killed == [world.rln.root / "Export/job001"]
    assert world.rln.done(export) and world.rln.wait(export)["status"] == "completed"
    with pytest.raises(RelionError, match="does not exist"):
        world.rln.status("Refine3D/job099")


def test_compare_maps_reports_sign_and_hand(world):
    world.rln._ensure_root()
    root = world.rln.root
    (root / "Maps").mkdir()
    data = blob_map()
    relion_repl.write_map(root / "Maps/a.mrc", data, PIXEL)
    relion_repl.write_map(root / "Maps/negative.mrc", -data, PIXEL)
    relion_repl.write_map(root / "Maps/mirror.mrc", data[:, :, ::-1], PIXEL)
    same = world.rln.compare_maps("Maps/a.mrc", world.csw.out("J20", "volume"))
    assert same["correlation"] > 0.99 and same["same_sign"] and same["same_hand"]
    negative = world.rln.compare_maps("Maps/a.mrc", "Maps/negative.mrc")
    assert negative["correlation"] < -0.99 and not negative["same_sign"] and negative["same_hand"]
    mirror = world.rln.compare_maps("Maps/a.mrc", "Maps/mirror.mrc")
    assert not mirror["same_hand"]
    stats = world.rln.map_stats("Maps/a.mrc")
    assert stats["box"] == BOX and stats["max"] > stats["percentile_99"] > stats["percentile_50"]
    assert Path(world.rln.render_map("Maps/a.mrc")).is_file()


def test_a_mask_can_follow_the_density_of_one_region(world):
    sphere = world.rln.sphere_mask("J20", center_A=(5 * PIXEL, 6 * PIXEL, 9 * PIXEL), radius_A=3 * PIXEL, soft_edge_A=PIXEL, name="region")
    job = world.rln.mask_create("J20", threshold=0.1, within=sphere)
    (command,) = world.started[-1]
    assert argument(command, "--i") == f"{job['id']}/region.mrc"
    region = relion_repl.read_map(world.rln.root / job["id"] / "region.mrc")[0]
    whole = relion_repl.read_map(world.rln.root / world.rln.export_volume("J20"))[0]
    # The blob at (5, 6, 9) stays and the blob at (10, 9, 6) goes.
    assert region[9, 6, 5] == pytest.approx(whole[9, 6, 5], rel=1e-3) and abs(region[6, 9, 10]) < 0.01 * whole[6, 9, 10]


def test_sphere_mask_and_fsc_helpers(world):
    path = world.rln.sphere_mask("J20", radius_A=10, soft_edge_A=4, name="focus")
    assert path == "Maps/focus.mrc"
    header = relion_repl.map_header(world.rln.root / path)
    assert header == {"box": BOX, "shape": [BOX, BOX, BOX], "pixel_size_A": PIXEL}
    mask, _ = relion_repl.read_map(world.rln.root / path)
    assert mask[BOX // 2, BOX // 2, BOX // 2] == 1.0 and mask[0, 0, 0] == 0.0 and 0 < mask[BOX // 2, BOX // 2, BOX // 2 + 6] < 1
    # The default soft edge is 12 A also when the pixels are small.
    relion_repl.write_map(world.rln.root / "Maps/fine.mrc", blob_map(1), 0.5)
    fine, _ = relion_repl.read_map(world.rln.root / world.rln.sphere_mask("Maps/fine.mrc", radius_A=2, name="fine_sphere"))
    assert 0 < fine[BOX - 1, BOX - 1, BOX - 1] < 1  # 12 pixels from the centre: outside a 6-pixel edge
    curve = relion_repl.fourier_shell_correlation(blob_map(1), blob_map(1))
    assert len(curve) == BOX // 2 + 1 and np.allclose(curve[1:], 1.0)
    assert relion_repl.resolution_at(np.array([1, 1, 1, 0.9, 0.4, 0.1]), 0.5, 16, 2.0) == pytest.approx(32 / 3, abs=0.01)


def test_eer_frame_count_reads_the_tiff_directories(tmp_path):
    # A classic TIFF with three empty image directories, chained by their next-offset fields.
    data = b"II" + struct.pack("<H", 42) + struct.pack("<I", 8)
    for index in range(3):
        following = 8 + (index + 1) * 6 if index < 2 else 0
        data += struct.pack("<H", 0) + struct.pack("<I", following)
    path = tmp_path / "movie.eer"
    path.write_bytes(data)
    assert relion_repl.eer_frame_count(path) == 3
    path.write_bytes(b"not a tiff file at all")
    with pytest.raises(RelionError, match="not an EER"):
        relion_repl.eer_frame_count(path)


def test_eer_movies_get_their_grouping_from_the_raw_frame_count(world, monkeypatch):
    data = exposure_data("EER")
    data["movie_blob/shape"] = np.tile(np.array([40, 8192, 8192], dtype=np.uint32), (3, 1))
    world.csw.jobs["J3"].outputs["micrographs"] = data
    monkeypatch.setattr(relion_repl, "eer_frame_count", lambda path: 1240)
    world.rln.motion_correct("J3", gain_rot=0, gain_flip=0)
    (command,) = world.started[-1]
    assert argument(command, "--eer_grouping") == "31" and argument(command, "--eer_upsampling") == "2"
    assert argument(command, "--gain_rot") == "0" and argument(command, "--gain_flip") == "0"
    assert len(rstar.read_star(world.rln.root / "MotionCorr/job001/movies.star")["movies"]) == 3


def _harness_reports(flag):
    env = {key: value for key, value in os.environ.items() if not key.startswith("CRYOPILOT_RELION")}
    if flag is not None:
        env[runner.ENV_FLAG] = flag
    code = "import harness; print('rln.refine3d' in harness.INSTRUCTIONS, 'csw.queue_and_wait' in harness.INSTRUCTIONS)"
    output = subprocess.run([sys.executable, "-c", code], cwd=AGENT_DIR, env=env, capture_output=True, text=True, check=True).stdout
    return output.strip().splitlines()[-1]


def test_the_agent_hears_about_relion_only_when_it_is_turned_on():
    assert _harness_reports(None) == "False True"
    assert _harness_reports("0") == "False True"
    assert _harness_reports("1") == "True True"


def test_settings_reach_the_workflow_from_the_environment(world):
    rln = relion_repl.connect_relion(world.csw, {"CRYOPILOT_RELION_DIR": str(world.tmp_path / "scratch"), "CRYOPILOT_RELION_GPUS": "2"}, session_id="s")
    assert rln.root == world.tmp_path / "scratch" / "CS-project" and rln.settings["gpus"] == [2]
    assert "rln.to_cryosparc" in relion_repl.RELION_HELP
