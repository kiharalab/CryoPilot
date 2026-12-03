"""RELION beside CryoSPARC for the reconstruction agent: the ``rln`` REPL object.

CryoSPARC stays the record of a session. ``rln`` takes particles and maps out
of the CryoSPARC project, runs RELION jobs on them in a ``relion`` folder, and
brings the results back as CryoSPARC jobs, so the job list, the map viewer,
and the run report keep working:

    CryoSPARC job output -> rln.export_particles -> RELION jobs -> rln.to_cryosparc

A RELION job runs detached (see ``relion_runner``); ``rln.status`` reads its
state from its folder, so jobs survive a stop and a resume of the agent.
"""

from __future__ import annotations

import math
import os
import re
import shlex
import shutil
import struct
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import relion_runner as runner
import relion_star as rstar
from relion_runner import RelionError

EXPORT_STAR = "particles.star"
EXPORT_UIDS = "uids.npy"
# The size of one part of the RELION copy of exported particles, before normalisation.
EXPORT_PART_BYTES = 5e8
# Blush gets each half-map from RELION as three files of the padded transform
# (about 96 x box^3 bytes for each iteration) and does not read them again.
FLEX_PROJECTIONS = "analyse_projections_along_eigenvectors_all_particles.txt"
BLUSH_DEBRIS = (
    "*_external_reconstruct_data_real.mrc",
    "*_external_reconstruct_data_imag.mrc",
    "*_external_reconstruct_weight.mrc",
)
# The share of the free memory that polishing may plan to use.
POLISH_MEMORY_SHARE = 0.6
MAPS_DIR = "Maps"
MOVIES_DIR = "Movies"
LONG_JOB_POLL_SECONDS = 15
# CryoSPARC job statuses that hold or will take a GPU.
CRYOSPARC_ACTIVE = {"queued", "launched", "started", "running"}
# The particle STAR file each job type produces, relative to its folder.
PARTICLE_OUTPUTS = {
    "Export": EXPORT_STAR,
    "Select": "particles.star",
    "Expand": "particles.star",
    "Refine3D": "run_data.star",
    "MultiBody": "run_data.star",
    "CtfRefine": "particles_ctf_refine.star",
    "Polish": "shiny.star",
    "Subtract": "particles_subtracted.star",
}
# Job types whose particle images are new files that RELION wrote.
NEW_IMAGE_TYPES = {"Polish", "Subtract"}
MAP_OUTPUTS = {
    "Refine3D": "run_class001.mrc",
    "PostProcess": "postprocess.mrc",
    "MaskCreate": "mask.mrc",
    "Reconstruct": "reconstruct.mrc",
}


def _job_id(job: Any) -> str:
    if isinstance(job, Mapping) and "id" in job:
        return str(job["id"])
    if isinstance(job, str):
        return job.strip().strip("/")
    raise RelionError(f"Not a RELION job: {job!r}. Pass a job id such as 'Refine3D/job004' or a job summary.")


def _positive(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise RelionError(f"{name} must be a number, got {value!r}.") from None
    if not number > 0:
        raise RelionError(f"{name} must be more than 0, got {value!r}.")
    return number


def _number(value: Any) -> str:
    return f"{float(value):g}"


def map_header(path: str | Path) -> dict[str, Any]:
    """Box size and pixel size of an MRC map, from its header."""

    import mrcfile

    try:
        with mrcfile.open(str(path), header_only=True, permissive=True) as handle:
            header = handle.header
            return {
                "box": int(header.nx),
                "shape": [int(header.nz), int(header.ny), int(header.nx)],
                "pixel_size_A": round(float(handle.voxel_size.x), 5),
            }
    except (OSError, ValueError) as exc:
        raise RelionError(f"Could not read the map {path}: {exc}") from exc


def read_map(path: str | Path) -> tuple[np.ndarray, float]:
    import mrcfile

    try:
        with mrcfile.open(str(path), permissive=True) as handle:
            return np.array(handle.data, dtype=np.float32), float(handle.voxel_size.x)
    except (OSError, ValueError) as exc:
        raise RelionError(f"Could not read the map {path}: {exc}") from exc


def write_map(path: str | Path, data: np.ndarray, pixel_size_A: float) -> None:
    import mrcfile

    with mrcfile.new(str(path), overwrite=True) as handle:
        handle.set_data(np.asarray(data, dtype=np.float32))
        handle.voxel_size = float(pixel_size_A)


def fourier_shell_correlation(first: np.ndarray, second: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """FSC of two cubic maps of the same size, per Fourier shell from 0 to Nyquist."""

    if first.shape != second.shape or len(set(first.shape)) != 1:
        raise RelionError(f"The maps must be cubes of the same size; got {first.shape} and {second.shape}.")
    size = first.shape[0]
    if mask is not None:
        first, second = first * mask, second * mask
    transform_a = np.fft.rfftn(first.astype(np.float64))
    transform_b = np.fft.rfftn(second.astype(np.float64))
    full = np.fft.fftfreq(size) * size
    half = np.fft.rfftfreq(size) * size
    radius = np.rint(np.sqrt(full[:, None, None] ** 2 + full[None, :, None] ** 2 + half[None, None, :] ** 2)).astype(int)
    shells = radius.ravel()
    cross = np.bincount(shells, (transform_a * np.conj(transform_b)).real.ravel())
    power_a = np.bincount(shells, (np.abs(transform_a) ** 2).ravel())
    power_b = np.bincount(shells, (np.abs(transform_b) ** 2).ravel())
    curve = cross / np.maximum(np.sqrt(power_a * power_b), 1e-30)
    return curve[: size // 2 + 1]


def soft_sphere(size: int, radius: float, edge: float, center: Sequence[float] | None = None) -> np.ndarray:
    """A spherical mask: 1 inside ``radius``, a cosine edge of ``edge`` voxels, then 0."""

    center = [size / 2.0] * 3 if center is None else list(center)
    z, y, x = np.ogrid[:size, :size, :size]
    distance = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
    if edge <= 0:
        return (distance <= radius).astype(np.float32)
    ramp = np.clip((radius + edge - distance) / edge, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * ramp)).astype(np.float32)


def resolution_at(curve: np.ndarray, threshold: float, box: int, pixel_size_A: float) -> float | None:
    """The resolution in Angstroms where an FSC curve first falls below ``threshold``."""

    for shell in range(1, len(curve)):
        if curve[shell] < threshold:
            if shell == 1:
                return None
            return round(box * pixel_size_A / (shell - 1), 2)
    return round(2 * pixel_size_A, 2)


def mirror_map_y(data: np.ndarray) -> np.ndarray:
    """A map mirrored in Y through its origin voxel (index size // 2), which stays in place."""

    return np.roll(data[:, ::-1, :], 1, axis=1)


def mirror_particles_y(star: Mapping[str, Any], micrograph_height: int, back: bool = False) -> None:
    """Describe particles on micrographs that are flipped in Y (rows in reverse order).

    A flipped image is the projection of the mirrored map: rot and psi change
    sign, as do the Y shift, the astigmatism angle, and the aberration terms
    that are odd in Y (Y beam tilt, sine Zernike terms, the off-diagonal
    magnification terms); the Y position counts from the other edge. ``back`` converts polished
    particles to the unflipped frame after their images were flipped in
    place (``relion_image_handler --flipY``), which moves the box centre by
    one pixel.
    """

    table = star["particles"]
    table["rlnCoordinateY"] = (micrograph_height - 1) - table.floats("rlnCoordinateY")
    for column in ("rlnAngleRot", "rlnAnglePsi", "rlnDefocusAngle"):
        table[column] = -table.floats(column)
    shift = -table.floats("rlnOriginYAngst")
    table["rlnOriginYAngst"] = shift + rstar.particle_pixel_sizes(star) if back else shift
    optics = star["optics"]
    # The aberrations mirror with the image: every term that is odd in Y changes sign.
    for column in ("rlnBeamTiltY", "rlnMagMat01", "rlnMagMat10"):
        if column in optics:
            optics[column] = -optics.floats(column)
    for column, odd in (("rlnOddZernike", True), ("rlnEvenZernike", False)):
        if column in optics:
            optics[column] = np.array([_mirror_zernike(text, odd) for text in optics.strings(column).tolist()], dtype=object)


def _mirror_zernike(text: str, odd: bool) -> str:
    """RELION Zernike coefficients (``[a,b,...]``) of an image flipped in Y: the sine terms change sign."""

    try:
        values = [float(value) for value in text.strip().strip("[]").split(",") if value.strip()]
    except ValueError:
        raise RelionError(f"Could not read the aberration coefficients {text!r}.") from None
    for index in range(len(values)):
        # The order of RELION's Zernike::oddIndexToMN and evenIndexToMN; m < 0 is a sine term.
        if odd:
            k = int((math.sqrt(1 + 4 * index) - 1) / 2)
            m = 2 * (index - (k * k + k)) - (2 * k + 1)
        else:
            k = math.isqrt(index)
            m = 2 * (index - k * k - k)
        if m < 0:
            values[index] = -values[index]
    return "[" + ",".join(f"{value:.10g}" for value in values) + "]"


def polish_memory_gb(frames: int, movie_shape: Sequence[int], box: int, particles: int) -> float:
    """Rough memory of one ``relion_motion_refine`` process, in GB.

    The process holds one movie and, for each particle of the micrograph and
    each frame, the Fourier transform of the particle and its
    cross-correlation image, in double precision. The factor allows for
    working copies: RELION 5.1 took 56 GB (4 threads) for 118 particles in a
    512-pixel box over 76 K2 frames, and this gives 63 GB.
    """

    movie = frames * movie_shape[0] * movie_shape[1] * 4
    transforms = particles * frames * box * (box // 2 + 1) * 16
    correlations = particles * frames * box * box * 8
    return 1.5 * (movie + transforms + correlations) / 1e9


def eer_frame_count(path: str | Path) -> int:
    """The number of raw frames in an EER movie (a TIFF file with one directory per frame)."""

    count = 0
    with open(path, "rb") as handle:
        head = handle.read(16)
        order = "<" if head[:2] == b"II" else ">"
        magic = struct.unpack(order + "H", head[2:4])[0]
        if magic == 43:
            offset = struct.unpack(order + "Q", head[8:16])[0]
            while offset:
                handle.seek(offset)
                entries = struct.unpack(order + "Q", handle.read(8))[0]
                handle.seek(offset + 8 + entries * 20)
                offset = struct.unpack(order + "Q", handle.read(8))[0]
                count += 1
        elif magic == 42:
            offset = struct.unpack(order + "I", head[4:8])[0]
            while offset:
                handle.seek(offset)
                entries = struct.unpack(order + "H", handle.read(2))[0]
                handle.seek(offset + 2 + entries * 12)
                offset = struct.unpack(order + "I", handle.read(4))[0]
                count += 1
        else:
            raise RelionError(f"{path} is not an EER (TIFF) file.")
    return count


class RelionWorkflow:
    """REPL-friendly RELION jobs for one CryoSPARC project."""

    def __init__(self, csw, root, project_dir, settings=None, session_id=None):
        self.csw = csw
        self.root = Path(root)
        self.project_dir = Path(project_dir)
        self.settings = dict(settings or runner.settings_from_env({}))
        self.session_id = session_id
        self._installation: dict[str, Any] | None = None

    def __repr__(self):
        return f"RelionWorkflow(root={str(self.root)!r})"

    # ------------------------------------------------------------ installation
    def info(self, refresh=False):
        """The RELION installation, the GPUs, and where this project's RELION work is."""

        if self._installation is None or refresh:
            self._installation = runner.check_installation(self.settings.get("setup", ""))
        found = self._installation
        return {
            "ok": found["ok"],
            "error": found["error"],
            "version": found["version"],
            "blush": found["blush"],
            "mpi": found["mpi"],
            "missing_optional": [name for name in runner.OPTIONAL_PROGRAMS if not found["programs"].get(name)],
            "gpus": found["gpus"],
            "allowed_gpus": self.settings.get("gpus") or "all",
            "relion_dir": str(self.root),
            "cryosparc_project_dir": str(self.project_dir),
            "setup": self.settings.get("setup", ""),
        }

    def _require(self, *programs, mpi=False, blush=False):
        info = self.info()
        if not info["ok"]:
            raise RelionError(f"RELION is not usable: {info['error']}")
        found = self._installation["programs"]
        missing = [name for name in programs if not found.get(name)]
        if missing:
            raise RelionError(f"This RELION installation has no {', '.join(missing)}.")
        if mpi and not info["mpi"]:
            raise RelionError("This job needs MPI, and mpirun or relion_refine_mpi was not found. Pass mpi=1 where allowed.")
        if blush and not info["blush"]:
            raise RelionError("Blush needs RELION 5 with its Python environment (relion_python_blush was not found).")

    # ------------------------------------------------------------------ paths
    def _rel(self, path):
        path = Path(path)
        if not path.is_absolute():
            return str(path)
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)

    def _abs(self, path):
        path = Path(path)
        return path if path.is_absolute() else self.root / path

    def _ensure_root(self):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RelionError(
                f"Cannot write the RELION folder {self.root}: {exc}. Set a RELION work folder in Settings "
                f"(or {runner.ENV_DIR}) that this account can write."
            ) from exc

    # ------------------------------------------------------------- job basics
    def _record(self, job):
        job_id = _job_id(job)
        path = runner.job_dir(self.root, job_id)
        return job_id, path, runner.read_record(path)

    def _summary(self, job_id, path, record, log_lines=0):
        state = runner.job_state(path, record)
        summary = {
            "id": job_id,
            "type": record.get("type"),
            "title": record.get("title", ""),
            "status": state["status"],
            "elapsed_s": state["elapsed_s"],
            "dir": str(path),
        }
        if state["exit_code"] not in (None, 0):
            summary["exit_code"] = state["exit_code"]
        if record.get("gpus"):
            summary["gpus"] = record["gpus"]
        if record.get("error"):
            summary["error"] = record["error"]
        if record.get("note"):
            summary["note"] = record["note"]
        if state["status"] == "failed" and state["exit_code"] == 137:
            summary["stopped_by_system"] = "Exit code 137: the system stopped the job, usually because the computer ran out of memory."
        if state["status"] == "failed" and "no kernel image is available" in runner.tail(path / runner.JOB_STDOUT, 60):
            summary["hint"] = (
                "This RELION build does not have GPU code for the GPU model of this computer. Load a build for "
                "this GPU in the RELION setup command (Settings), or run the job without a GPU."
            )
        if record.get("returned"):
            summary["cryosparc_jobs"] = [item.get("job_uid") for item in record["returned"]]
        progress = self._progress(path, record)
        if progress:
            summary.update(progress)
        if log_lines or state["status"] in ("failed", "killed"):
            summary["log_tail"] = self._log_tail(path, log_lines or 30)
        return summary

    def _log_tail(self, path, lines):
        text = runner.tail(path / runner.JOB_STDOUT, lines)
        errors = runner.tail(path / runner.JOB_STDERR, lines)
        if errors.strip():
            text = f"{text}\n--- run.err ---\n{errors}"
        return text

    def _progress(self, path, record):
        if record.get("type") not in ("Refine3D", "Class3D", "MultiBody"):
            return {}
        iterations = sorted(path.glob("run_it*_model.star"))
        if not iterations:
            return {}
        latest = iterations[-1]
        progress: dict[str, Any] = {"iteration": int(latest.name[6:9])}
        try:
            general = rstar.read_star(latest).get("model_general")
            resolution = float(general.value("rlnCurrentResolution")) if general is not None else None
            if resolution and np.isfinite(resolution):
                progress["current_resolution_A"] = round(resolution, 2)
        except (rstar.StarError, TypeError, ValueError):
            pass
        return progress

    def jobs(self, limit=30):
        """RELION jobs of this project, newest last, with their state."""

        found = runner.list_job_dirs(self.root)[-int(limit) :]
        return [self._summary(job_id, path, runner.read_record(path)) for job_id, path in found]

    def status(self, job, log_lines=0):
        """State of one job. A refinement also reports its iteration and current resolution."""

        job_id, path, record = self._record(job)
        return self._summary(job_id, path, record, log_lines=log_lines)

    def done(self, job):
        """True when the job has ended: completed, failed, or killed. Use it as a run_and_wait condition."""

        return self.status(job)["status"] in runner.TERMINAL_STATUSES

    def wait(self, job, timeout=None, poll_seconds=LONG_JOB_POLL_SECONDS, error_on_failed=True):
        """Wait until the job ends and return its state. Raises when it failed, with the log tail."""

        job_id = _job_id(job)
        deadline = time.time() + timeout if timeout else None
        while True:
            summary = self.status(job_id)
            if summary["status"] in runner.TERMINAL_STATUSES:
                break
            if deadline and time.time() > deadline:
                raise RelionError(f"{job_id} is still {summary['status']} after {timeout} seconds.")
            time.sleep(poll_seconds)
        if summary["status"] != "completed" and error_on_failed:
            raise RelionError(f"{job_id} {summary['status']}.\n{summary.get('log_tail', '')}")
        return summary

    def log_tail(self, job, lines=60):
        """The last lines of the job's output and error files."""

        _job_id_, path, _record = self._record(job)
        return self._log_tail(path, lines)

    def kill(self, job):
        """Stop a running job of this session with every program it started."""

        job_id, path, record = self._record(job)
        owner = record.get("session_id")
        if owner and self.session_id and owner != self.session_id:
            raise PermissionError(f"Cannot stop {job_id}: session {owner} started it, not this session.")
        runner.kill_job(path, record)
        runner.remove_debris(path, record.get("debris") or ())
        return self.status(job_id)

    def _new_job(self, job_type, title, *, inputs=None, params=None, lineage=None):
        self._ensure_root()
        job_id, path = runner.new_job_dir(self.root, job_type)
        record = {
            "id": job_id,
            "type": job_type,
            "title": title or job_type,
            "session_id": self.session_id,
            "created_at": time.time(),
            "inputs": inputs or {},
            "params": params or {},
            "lineage": lineage or {},
        }
        runner.write_record(path, record)
        return job_id, path, record

    def _fail(self, path, record, exc):
        record["error"] = str(exc)
        runner.write_record(path, record)
        (path / runner.JOB_EXIT_CODE).write_text("1\n")
        (path / runner.JOB_STDERR).write_text(f"{exc}\n")

    def _finish_now(self, job_id, path, record):
        """Mark a job that needed no program as completed."""

        record["started_at"] = record["created_at"]
        runner.write_record(path, record)
        (path / runner.JOB_STDOUT).touch()
        (path / runner.JOB_STDERR).touch()
        (path / runner.JOB_EXIT_CODE).write_text("0\n")
        return self._summary(job_id, path, record)

    def _launch(self, job_id, path, record, commands, *, gpus=(), wait=False, debris=()):
        record["commands"] = [[str(part) for part in command] for command in commands]
        record["gpus"] = list(gpus)
        record["debris"] = list(debris)
        record.update(runner.start_job(self.root, path, commands, self.settings.get("setup", ""), debris))
        runner.write_record(path, record)
        if wait:
            return self.wait(job_id, poll_seconds=2)
        return self._summary(job_id, path, record)

    # ------------------------------------------------------------------- GPUs
    def _cryosparc_active(self):
        try:
            jobs = self.csw.list_jobs(limit=200)
        except Exception:
            return []
        return [str(job.get("uid")) for job in jobs if str(job.get("status")) in CRYOSPARC_ACTIVE]

    def _gpus(self, count, min_free_mb, ignore_cryosparc_jobs=False):
        if not count:
            return []
        active = [] if ignore_cryosparc_jobs else self._cryosparc_active()
        if active:
            raise RelionError(
                f"CryoSPARC jobs {', '.join(active)} of this workspace are queued or running. CryoSPARC's "
                "scheduler does not see RELION, so both could take the same GPU. Wait for them, or pass "
                "ignore_cryosparc_jobs=True when those jobs use no GPU."
            )
        busy: list[int] = []
        for _job_id_, path in runner.list_job_dirs(self.root):
            record = runner.read_record(path)
            if record.get("gpus") and runner.job_state(path, record)["status"] == "running":
                busy.extend(record["gpus"])
        return runner.choose_gpus(
            int(count), allowed=self.settings.get("gpus") or (), busy=busy, min_free_mb=int(min_free_mb)
        )

    @staticmethod
    def _blush_needs_gpu(blush, gpus):
        if blush and not gpus:
            # Without a GPU of the job, Blush takes the first GPU of the machine, whoever uses it.
            raise RelionError("Blush runs its network on a GPU. Pass gpus=1 or more.")

    def _mpi(self, program, mpi):
        mpi = int(mpi)
        if mpi <= 1:
            return [program]
        return [self.settings.get("mpirun") or runner.DEFAULT_MPIRUN, "-n", str(mpi), f"{program}_mpi"]

    @staticmethod
    def _gpu_argument(gpus, mpi):
        if not gpus:
            return []
        if int(mpi) <= 1:
            return ["--gpu", ",".join(str(gpu) for gpu in gpus)]
        # One entry per MPI worker (the first rank only coordinates).
        workers = int(mpi) - 1
        return ["--gpu", ":".join(str(gpus[index % len(gpus)]) for index in range(workers))]

    # --------------------------------------------------------- CryoSPARC side
    def _cs_source(self, source, output):
        """A CryoSPARC (job controller, output name) from a job, a UID, or ``csw.out(...)``."""

        if isinstance(source, (tuple, list)) and len(source) == 2:
            source, output = source
        job = source if hasattr(source, "load_output") else self.csw.find_job(str(source))
        return job, output

    def _project_file(self, relative):
        path = Path(str(relative))
        full = path if path.is_absolute() else self.project_dir / path
        if full.is_symlink() and not full.exists():
            raise RelionError(f"{full} is a link to {os.readlink(full)}, which is not there any more.")
        if not os.access(full, os.R_OK):
            raise RelionError(
                f"Cannot read {full}. RELION reads the CryoSPARC project files directly, so CryoPilot must run "
                "on a computer and account that can read the project folder."
            )
        return full

    def _link(self, link, target):
        link = self._abs(link)
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            if link.is_symlink() and os.readlink(link) == str(target):
                return
            link.unlink()
        os.symlink(str(target), link)

    # ---------------------------------------------------------- data: export
    def export_particles(
        self,
        particles,
        output="particles",
        *,
        normalize=True,
        invert_contrast=None,
        bg_radius_px=None,
        threads=8,
        title=None,
        wait=True,
    ):
        """Bring the particles of a CryoSPARC job output into RELION.

        Writes ``Export/job###/particles.star`` with the poses, shifts, CTF
        values, half-sets, and micrograph positions of the particles. With
        ``normalize`` (the default) RELION also writes its own copy of these
        particles, normalised as RELION expects (2 bytes for each pixel).
        ``normalize=False`` reads the CryoSPARC stacks in place and makes no
        copy.
        """

        self._require("relion_preprocess", "relion_stack_create")
        job, output = self._cs_source(particles, output)
        job_uid = str(getattr(job, "uid", None) or job.model.uid)
        data = job.load_output(output)
        job_id, path, record = self._new_job(
            "Export",
            title or f"Particles of {job_uid} {output}",
            inputs={"cryosparc_job": job_uid, "cryosparc_output": output},
            params={"normalize": bool(normalize), "threads": int(threads)},
        )
        try:
            star, info = rstar.cryosparc_particles_to_star(data, link_prefix=f"{job_id}/links")
            invert = bool(info["sign"] > 0) if invert_contrast is None else bool(invert_contrast)
            copy_stacks = bool(normalize) or invert
            for link, source in info["links"].items():
                self._link(link, self._project_file(source))
            box = info["box"]
            radius = int(bg_radius_px) if bg_radius_px else int(0.375 * box)
            if not 0 < radius < box // 2:
                raise RelionError(f"bg_radius_px must be between 1 and {box // 2 - 1} for a box of {box} pixels.")
            commands: list[list[str]] = []
            copy_bytes = 0
            if copy_stacks:
                # The copy holds the exported particles only (CryoSPARC's stacks hold all particles of a
                # micrograph), in parts that RELION collects and normalises one process each.
                names = star["particles"].strings("rlnImageName")
                part_size = max(100, int(EXPORT_PART_BYTES // (box * box * 4)))
                workers = max(1, int(threads))
                copy_bytes = info["count"] * box * box * 2
                needed = copy_bytes + workers * part_size * box * box * 4
                free = shutil.disk_usage(self.root).free
                if free < needed:
                    raise RelionError(
                        f"The RELION copy of the particles needs {needed / 1e9:.1f} GB and {self.root} has "
                        f"{free / 1e9:.1f} GB free. Export fewer particles, or pass normalize=False to read the "
                        "CryoSPARC stacks in place."
                    )
                rstar.write_star(path / "linked.star", star)
                (path / "parts").mkdir()
                (path / "stacks").mkdir()
                lines = []
                copied = np.empty(len(names), dtype=object)
                for number, first in enumerate(range(0, len(names), part_size), 1):
                    part = names[first : first + part_size].tolist()
                    root_name = f"{job_id}/parts/part_{number:04d}"
                    target = f"{job_id}/stacks/part_{number:04d}.mrcs"
                    self._abs(f"{root_name}_in.star").write_text(
                        "\ndata_\n\nloop_\n_rlnImageName #1\n" + "\n".join(part) + "\n"
                    )
                    lines.append(shlex.join([f"{root_name}_in.star", root_name, target]))
                    copied[first : first + len(part)] = [f"{index + 1:06d}@{target}" for index in range(len(part))]
                (path / "stacks.args").write_text("\n".join(lines) + "\n")
                star["particles"]["rlnImageName"] = copied
                operations = ["--float16"]
                if normalize:
                    operations += ["--norm", "--bg_radius", str(radius)]
                if invert:
                    operations.append("--invert_contrast")
                script = (
                    'relion_stack_create --i "$0" --o "$1" --ignore_optics > /dev/null '
                    f'&& relion_preprocess --operate_on "$1.mrcs" --operate_out "$2" {shlex.join(operations)} > /dev/null '
                    '&& rm "$1.mrcs" "$1.star"'
                )
                commands.append(
                    ["xargs", "-P", str(workers), "-L", "1", "-a", f"{job_id}/stacks.args", "bash", "-c", script]
                )
            rstar.write_star(path / EXPORT_STAR, star)
            np.save(path / EXPORT_UIDS, info["uids"])
            names = set(rstar.field_names(data))
            micrographs: dict[str, str] = {}
            if {"location/micrograph_uid", "location/micrograph_path"} <= names:
                for uid, micrograph in zip(
                    np.asarray(data["location/micrograph_uid"]).tolist(),
                    star["particles"].strings("rlnMicrographName").tolist(),
                ):
                    micrographs.setdefault(str(uid), micrograph)
            record["lineage"] = {"export": job_id, "images": "cryosparc"}
            record["export"] = {
                "project_uid": str(getattr(job, "project_uid", "") or ""),
                "job_uid": job_uid,
                "output": output,
                "count": info["count"],
                "box": box,
                "pixel_size_A": round(info["pixel_size_A"], 5),
                "has_poses": info["has_poses"],
                "normalized": bool(normalize),
                "inverted": invert,
                "copy_bytes": copy_bytes,
                "micrographs": micrographs,
                "notes": info["notes"],
            }
        except Exception as exc:
            self._fail(path, record, exc)
            raise
        if commands:
            summary = self._launch(job_id, path, record, commands, wait=wait)
        else:
            summary = self._finish_now(job_id, path, record)
        summary.update(
            {
                "particles": record["export"]["count"],
                "box": box,
                "pixel_size_A": record["export"]["pixel_size_A"],
                "has_poses": info["has_poses"],
                "star": f"{job_id}/{EXPORT_STAR}",
                "notes": info["notes"],
            }
        )
        return summary

    def export_volume(self, volume, output="volume", slot="map", name=None):
        """Link a CryoSPARC map or mask into the RELION folder and return its path there.

        ``slot`` is the result inside the output: ``map``, ``map_sharp``,
        ``map_half_A``, ``map_half_B``, ``mask_refine``, ``mask_fsc``, or
        ``mask`` for a mask output.
        """

        job, output = self._cs_source(volume, output)
        job_uid = str(getattr(job, "uid", None) or job.model.uid)
        data = job.load_output(output)
        field = f"{slot}/path"
        names = rstar.field_names(data)
        if field not in names:
            slots = sorted(name_[:-5] for name_ in names if name_.endswith("/path"))
            raise RelionError(f"Output {output} of {job_uid} has no {slot}. It has: {', '.join(slots) or 'no files'}.")
        value = data[field][0]
        relative = value.decode() if isinstance(value, bytes) else str(value)
        source = self._project_file(relative)
        self._ensure_root()
        link = f"{MAPS_DIR}/{name or f'{job_uid}_{output}_{slot}'}.mrc"
        self._link(link, source)
        return link

    # --------------------------------------------------------- input lookup
    def _completed(self, job, purpose):
        job_id, path, record = self._record(job)
        state = runner.job_state(path, record)["status"]
        if state != "completed":
            raise RelionError(f"{job_id} is {state}; {purpose} needs a completed job.")
        return job_id, path, record

    def _final_iteration(self, path, suffix):
        files = sorted(path.glob(f"run_it*_{suffix}"))
        if not files:
            raise RelionError(f"{path} has no run_it###_{suffix} file.")
        return files[-1]

    def _particles(self, source):
        """The STAR file, the export it descends from, and its image properties."""

        if isinstance(source, str) and source.endswith(".star"):
            star = self._abs(source)
            if not star.is_file():
                raise RelionError(f"{source} is not a file in the RELION folder.")
            return {"star": self._rel(star), "job": None, "lineage": {}, "export": None}
        job_id, path, record = self._completed(source, "the particle input")
        job_type = record.get("type")
        if job_type == "Class3D":
            star = self._final_iteration(path, "data.star")
        elif job_type == "Polish":
            star = self._polished_star(path, record)
        elif job_type in PARTICLE_OUTPUTS:
            star = path / PARTICLE_OUTPUTS[job_type]
        elif record.get("outputs", {}).get("particles"):
            star = self._abs(record["outputs"]["particles"])
        else:
            raise RelionError(f"{job_id} ({job_type}) has no particle output.")
        if not star.is_file():
            raise RelionError(f"{job_id} did not write {star.name}.")
        lineage = record.get("lineage") or {}
        export = None
        if lineage.get("export"):
            export = runner.read_record(runner.job_dir(self.root, lineage["export"])).get("export")
        return {"star": self._rel(star), "job": job_id, "lineage": lineage, "export": export}

    def _image_properties(self, particles):
        """Box and pixel size of a particle set, from its export or its optics table."""

        export = particles.get("export")
        if export and particles["lineage"].get("images") == "cryosparc":
            return int(export["box"]), float(export["pixel_size_A"])
        optics = rstar.read_star(self._abs(particles["star"]))["optics"]
        return int(optics.ints("rlnImageSize")[0]), float(optics.floats("rlnImagePixelSize")[0])

    def _map(self, source, slot="map"):
        """A map path relative to the RELION folder, from a path, a RELION job, or a CryoSPARC output."""

        if isinstance(source, (tuple, list)) or hasattr(source, "load_output"):
            return self.export_volume(source, slot=slot)
        if isinstance(source, str) and source.lower().endswith((".mrc", ".map")):
            if not self._abs(source).is_file():
                raise RelionError(f"{source} is not a file. Give a path in the RELION folder or an absolute path.")
            return self._rel(self._abs(source))
        if isinstance(source, str) and not runner.JOB_ID.fullmatch(source.strip().strip("/")):
            return self.export_volume(source, slot=slot)
        job_id, path, record = self._completed(source, "the map input")
        name = MAP_OUTPUTS.get(record.get("type"))
        if not name:
            raise RelionError(
                f"{job_id} ({record.get('type')}) has several maps. Pass one path from rln.result('{job_id}')['maps']."
            )
        return self._rel(path / name)

    def _matched_map(self, source, box, pixel_size_A, slot="map"):
        """A reference with the box and pixel size of the particles, resampled when needed."""

        path = self._map(source, slot=slot)
        header = map_header(self._abs(path))
        if header["box"] == box and abs(header["pixel_size_A"] - pixel_size_A) < 1e-3 * pixel_size_A:
            return path
        self._require("relion_image_handler")
        stem = Path(path).stem
        target = f"{MAPS_DIR}/{stem}_box{box}_{pixel_size_A:.4f}A.mrc"
        if not self._abs(target).is_file():
            self._ensure_root()
            self._abs(target).parent.mkdir(parents=True, exist_ok=True)
            command = shlex.join(
                [
                    "relion_image_handler",
                    "--i",
                    path,
                    "--o",
                    target,
                    "--angpix",
                    _number(header["pixel_size_A"]),
                    "--rescale_angpix",
                    _number(pixel_size_A),
                    "--new_box",
                    str(box),
                ]
            )
            completed = runner._run_script(f"{self.settings.get('setup') or ':'}\n{command}", timeout=1800, cwd=self.root)
            if completed.returncode != 0 or not self._abs(target).is_file():
                raise RelionError(f"Could not resample {path} to the particle box: {completed.stderr.strip()[-600:]}")
        return target

    def _matched_mask(self, source, box, pixel_size_A):
        path = self._map(source, slot="mask")
        header = map_header(self._abs(path))
        if header["box"] != box or abs(header["pixel_size_A"] - pixel_size_A) > 1e-3 * pixel_size_A:
            raise RelionError(
                f"The mask {path} has box {header['box']} at {header['pixel_size_A']} A; the particles have box {box} "
                f"at {pixel_size_A} A. Make the mask on a map of the particle box (rln.mask_create or "
                "rln.sphere_mask), or resample it in CryoSPARC with Volume Tools."
            )
        return path

    def _diameter(self, particle_diameter_A, box, pixel_size_A):
        diameter = _positive("particle_diameter_A", particle_diameter_A)
        if diameter > box * pixel_size_A:
            raise RelionError(
                f"particle_diameter_A={diameter:g} is larger than the particle box ({box * pixel_size_A:.0f} A)."
            )
        return diameter

    # ------------------------------------------------------------- RELION jobs
    def reconstruct(self, particles, *, symmetry="C1", max_resolution_A=None, half=None, title=None, wait=True):
        """Reconstruct a map from the particles with their current poses (no refinement).

        Run it once after ``export_particles`` and compare the map with the
        CryoSPARC map (``rln.compare_maps``): this checks the conversion on
        this dataset before a long job depends on it.
        """

        self._require("relion_reconstruct")
        source = self._particles(particles)
        job_id, path, record = self._new_job(
            "Reconstruct",
            title or f"Reconstruct {source['job'] or source['star']}",
            inputs={"particles": source["star"]},
            params={"symmetry": symmetry, "max_resolution_A": max_resolution_A, "half": half},
            lineage=source["lineage"],
        )
        command = [
            "relion_reconstruct",
            "--i",
            source["star"],
            "--o",
            f"{job_id}/reconstruct.mrc",
            "--ctf",
            "--sym",
            str(symmetry),
        ]
        if max_resolution_A:
            command += ["--maxres", _number(max_resolution_A)]
        if half in (1, 2):
            command += ["--subset", str(half)]
        return self._launch(job_id, path, record, [command], wait=wait)

    def _refine_common(self, source, reference, mask, symmetry, particle_diameter_A, firstiter_cc, extra_args):
        box, pixel_size = self._image_properties(source)
        diameter = self._diameter(particle_diameter_A, box, pixel_size)
        reference_path = self._matched_map(reference, box, pixel_size)
        arguments = [
            "--i",
            source["star"],
            "--ref",
            reference_path,
            "--ctf",
            "--particle_diameter",
            _number(diameter),
            "--flatten_solvent",
            "--zero_mask",
            "--sym",
            str(symmetry),
            "--norm",
            "--scale",
            "--pad",
            "2",
            "--pool",
            "3",
            "--dont_combine_weights_via_disc",
        ]
        if firstiter_cc:
            arguments.append("--firstiter_cc")
        mask_path = None
        if mask is not None:
            mask_path = self._matched_mask(mask, box, pixel_size)
            arguments += ["--solvent_mask", mask_path]
        export = source.get("export")
        if export and source["lineage"].get("images") == "cryosparc" and not export.get("normalized"):
            arguments.append("--dont_check_norm")
        arguments += [str(argument) for argument in extra_args]
        return arguments, reference_path, mask_path

    def _reference_is_relion(self, reference):
        if isinstance(reference, str) and runner.JOB_ID.fullmatch(reference.strip().strip("/")):
            return True
        if isinstance(reference, Mapping) and "id" in reference:
            return True
        if isinstance(reference, str) and reference.lower().endswith((".mrc", ".map")):
            parts = Path(self._rel(self._abs(reference))).parts
            return bool(parts) and parts[0] in ("Refine3D", "Class3D", "MultiBody", "Reconstruct")
        return False

    def refine3d(
        self,
        particles,
        reference,
        *,
        particle_diameter_A,
        mask=None,
        symmetry="C1",
        local=None,
        initial_lowpass_A=None,
        blush=False,
        gpus=1,
        mpi=3,
        threads=6,
        min_free_gpu_mb=8000,
        ignore_cryosparc_jobs=False,
        extra_args=(),
        title=None,
        wait=False,
    ):
        """3D auto-refinement with gold-standard half-sets, optionally with Blush regularisation.

        ``local=True`` starts from the exported poses with local angular
        searches (the default when the particles have poses);
        ``local=False`` searches all orientations from the reference.
        ``blush=True`` uses RELION 5's Blush prior, which helps small
        particles and preferred orientation.
        """

        self._require("relion_refine", mpi=True, blush=blush)
        if int(mpi) < 3:
            raise RelionError("Auto-refinement keeps two half-sets apart and needs mpi=3 or more (an odd number).")
        source = self._particles(particles)
        export = source.get("export") or {}
        if local is None:
            local = bool(export.get("has_poses")) or source["job"] is not None and not source["star"].endswith(EXPORT_STAR)
        self._expanded_rules(source, symmetry, local=bool(local))
        lowpass = _positive("initial_lowpass_A", initial_lowpass_A) if initial_lowpass_A else (10.0 if local else 40.0)
        arguments, reference_path, mask_path = self._refine_common(
            source, reference, mask, symmetry, particle_diameter_A, not self._reference_is_relion(reference), extra_args
        )
        chosen = self._gpus(gpus, min_free_gpu_mb, ignore_cryosparc_jobs)
        self._blush_needs_gpu(blush, chosen)
        job_id, path, record = self._new_job(
            "Refine3D",
            title or ("Blush refinement" if blush else "3D auto-refinement"),
            inputs={"particles": source["star"], "reference": reference_path, "mask": mask_path},
            params={
                "symmetry": symmetry,
                "particle_diameter_A": particle_diameter_A,
                "local": bool(local),
                "initial_lowpass_A": lowpass,
                "blush": bool(blush),
                "mpi": int(mpi),
                "threads": int(threads),
            },
            lineage=source["lineage"],
        )
        sampling = (
            ["--healpix_order", "4", "--auto_local_healpix_order", "4", "--offset_range", "3", "--offset_step", "1"]
            if local
            else ["--healpix_order", "2", "--auto_local_healpix_order", "4", "--offset_range", "5", "--offset_step", "2"]
        )
        command = [
            *self._mpi("relion_refine", mpi),
            "--o",
            f"{job_id}/run",
            "--auto_refine",
            "--split_random_halves",
            *arguments,
            "--ini_high",
            _number(lowpass),
            "--oversampling",
            "1",
            *sampling,
            "--low_resol_join_halves",
            "40",
            "--j",
            str(int(threads)),
            *self._gpu_argument(chosen, mpi),
        ]
        if mask_path:
            command.append("--solvent_correct_fsc")
        if blush:
            command.append("--blush")
        return self._launch(
            job_id, path, record, [command], gpus=chosen, wait=wait, debris=BLUSH_DEBRIS if blush else ()
        )

    def class3d(
        self,
        particles,
        reference,
        *,
        particle_diameter_A,
        classes=4,
        mask=None,
        align=False,
        tau=4.0,
        iterations=25,
        symmetry="C1",
        initial_lowpass_A=None,
        local_sigma_deg=None,
        max_resolution_A=None,
        blush=False,
        gpus=None,
        mpi=1,
        threads=8,
        min_free_gpu_mb=8000,
        ignore_cryosparc_jobs=False,
        extra_args=(),
        title=None,
        wait=False,
    ):
        """3D classification. The default keeps the poses fixed (no alignment).

        Without alignment and with a ``mask`` on the region of interest this
        is focused classification: it separates particles that differ inside
        the mask (a bound factor, a domain position) and runs on CPUs.
        ``align=True`` also searches orientations and uses GPUs;
        ``local_sigma_deg`` then limits the search around the current poses.
        ``tau`` is RELION's regularisation parameter T.
        ``max_resolution_A`` keeps finer detail out of the comparison of
        images with classes, which limits overfitting on hard data.
        """

        self._require("relion_refine", mpi=int(mpi) > 1, blush=blush)
        if int(classes) < 1:
            raise RelionError("classes must be 1 or more.")
        source = self._particles(particles)
        self._expanded_rules(source, symmetry, local=not align or bool(local_sigma_deg))
        lowpass = _positive("initial_lowpass_A", initial_lowpass_A) if initial_lowpass_A else (40.0 if align else 15.0)
        arguments, reference_path, mask_path = self._refine_common(
            source, reference, mask, symmetry, particle_diameter_A, not self._reference_is_relion(reference), extra_args
        )
        if gpus is None:
            gpus = 1 if (align or blush) else 0
        chosen = self._gpus(gpus, min_free_gpu_mb, ignore_cryosparc_jobs) if (align or blush) else []
        self._blush_needs_gpu(blush, chosen)
        job_id, path, record = self._new_job(
            "Class3D",
            title or ("3D classification" if align else "3D classification without alignment"),
            inputs={"particles": source["star"], "reference": reference_path, "mask": mask_path},
            params={
                "classes": int(classes),
                "align": bool(align),
                "tau": float(tau),
                "iterations": int(iterations),
                "max_resolution_A": max_resolution_A,
                "symmetry": symmetry,
                "particle_diameter_A": particle_diameter_A,
                "initial_lowpass_A": lowpass,
                "blush": bool(blush),
            },
            lineage=source["lineage"],
        )
        if not align:
            sampling = ["--skip_align"]
        elif local_sigma_deg:
            sampling = [
                "--oversampling",
                "1",
                "--healpix_order",
                "3",
                "--sigma_ang",
                _number(local_sigma_deg),
                "--offset_range",
                "3",
                "--offset_step",
                "1",
            ]
        else:
            sampling = ["--oversampling", "1", "--healpix_order", "2", "--offset_range", "5", "--offset_step", "2"]
        command = [
            *self._mpi("relion_refine", mpi),
            "--o",
            f"{job_id}/run",
            *arguments,
            "--ini_high",
            _number(lowpass),
            "--iter",
            str(int(iterations)),
            "--tau2_fudge",
            _number(tau),
            "--K",
            str(int(classes)),
            *sampling,
            "--j",
            str(int(threads)),
            *self._gpu_argument(chosen, mpi),
        ]
        if max_resolution_A:
            command += ["--strict_highres_exp", _number(_positive("max_resolution_A", max_resolution_A))]
        if blush:
            command.append("--blush")
        return self._launch(
            job_id, path, record, [command], gpus=chosen, wait=wait, debris=BLUSH_DEBRIS if blush else ()
        )

    @staticmethod
    def _expanded_rules(source, symmetry, *, local):
        """Symmetry-expanded particles hold each image once for each symmetry copy."""

        expanded = (source.get("lineage") or {}).get("expanded")
        if not expanded:
            return
        if str(symmetry).upper() != "C1":
            raise RelionError(f"These particles are expanded with {expanded} symmetry. Use symmetry=\"C1\" with them.")
        if not local:
            raise RelionError(
                "These particles are symmetry-expanded. A search of all orientations can put the copies of one image "
                "in the same orientation. Keep the poses fixed, or use local searches (local=True, or local_sigma_deg)."
            )

    def symmetry_expand(self, particles, symmetry, title=None, wait=True):
        """Give each particle one row for each symmetry copy of its pose.

        For a symmetric complex with a feature that differs between the
        subunits: after the expansion every subunit is in the position of the
        first one, so a focus mask on one subunit covers them all. The poses
        must come from a refinement with this symmetry. The copies of an image
        stay in one half-set.
        """

        self._require("relion_particle_symmetry_expand")
        if str(symmetry).upper() == "C1":
            raise RelionError("C1 has no symmetry copies to expand.")
        source = self._particles(particles)
        if source["lineage"].get("expanded"):
            raise RelionError(f"These particles are already expanded with {source['lineage']['expanded']} symmetry.")
        table = rstar.read_star(self._abs(source["star"]))["particles"]
        for label in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnRandomSubset"):
            if label not in table:
                raise RelionError(f"The particles have no {label}. Expand the particles of a rln.refine3d job.")
        job_id, path, record = self._new_job(
            "Expand",
            title or f"Symmetry expansion ({symmetry})",
            inputs={"particles": source["star"]},
            params={"symmetry": symmetry},
            lineage={**source["lineage"], "expanded": str(symmetry)},
        )
        command = ["relion_particle_symmetry_expand", "--i", source["star"], "--o", f"{job_id}/particles.star", "--sym", symmetry]
        return self._launch(job_id, path, record, [command], wait=wait)

    def select_classes(self, class3d_job, classes, title=None):
        """Keep the particles of the given classes (numbered from 1) of a 3D classification."""

        job_id, path, record = self._completed(class3d_job, "class selection")
        if record.get("type") != "Class3D":
            raise RelionError(f"{job_id} is not a 3D classification.")
        wanted = sorted({int(number) for number in classes})
        star = rstar.read_star(self._final_iteration(path, "data.star"))
        numbers = star["particles"].ints("rlnClassNumber")
        keep = np.isin(numbers, wanted)
        if not keep.any():
            raise RelionError(f"No particle is in classes {wanted}. The job has classes 1 to {int(numbers.max())}.")
        new_id, new_path, new_record = self._new_job(
            "Select",
            title or f"Classes {', '.join(str(number) for number in wanted)} of {job_id}",
            inputs={"class3d": job_id},
            params={"classes": wanted},
            lineage=record.get("lineage") or {},
        )
        rstar.write_star(new_path / "particles.star", {"optics": star["optics"], "particles": star["particles"].select(keep)})
        summary = self._finish_now(new_id, new_path, new_record)
        summary["particles"] = int(keep.sum())
        return summary

    def mask_create(
        self,
        volume,
        *,
        threshold,
        lowpass_A=15.0,
        extend_px=3,
        soft_edge_px=6,
        within=None,
        threads=8,
        title=None,
        wait=True,
    ):
        """A soft mask from a map: threshold it, grow it, and add a soft edge.

        Pick ``threshold`` from ``rln.map_stats(volume)``: it is a density
        value of this map after the low-pass filter. ``within`` is another
        mask (a sphere, for example): the new mask then follows the density
        inside it only, for a focus mask or a body mask.
        """

        self._require("relion_mask_create")
        path_in = self._map(volume)
        header = map_header(self._abs(path_in))
        region = self._matched_mask(within, header["box"], header["pixel_size_A"]) if within is not None else None
        job_id, path, record = self._new_job(
            "MaskCreate",
            title or f"Mask of {path_in}",
            inputs={"volume": path_in, "within": region},
            params={"threshold": threshold, "lowpass_A": lowpass_A, "extend_px": extend_px, "soft_edge_px": soft_edge_px},
        )
        if region:
            density, pixel_size = read_map(self._abs(path_in))
            write_map(path / "region.mrc", density * read_map(self._abs(region))[0], pixel_size)
            path_in = f"{job_id}/region.mrc"
        command = [
            "relion_mask_create",
            "--i",
            path_in,
            "--o",
            f"{job_id}/mask.mrc",
            "--ini_threshold",
            _number(threshold),
            "--extend_inimask",
            str(int(extend_px)),
            "--width_soft_edge",
            str(int(soft_edge_px)),
            "--angpix",
            _number(header["pixel_size_A"]),
            "--j",
            str(int(threads)),
        ]
        if lowpass_A:
            command += ["--lowpass", _number(lowpass_A)]
        return self._launch(job_id, path, record, [command], wait=wait)

    def sphere_mask(self, like, *, center_A=None, radius_A, soft_edge_A=None, name=None):
        """A soft spherical mask with the box and pixel size of the map ``like``.

        ``center_A`` is (x, y, z) in Angstroms from the corner of the box, as
        ChimeraX and the map viewer show positions; the default is the box
        centre. Use it as a focus mask for classification or as a body mask.
        The default soft edge is 12 A, or 6 pixels when that is wider.
        """

        header = map_header(self._abs(self._map(like)))
        box, pixel_size = header["box"], header["pixel_size_A"]
        center = None if center_A is None else [float(value) / pixel_size for value in center_A]
        edge = (float(soft_edge_A) if soft_edge_A is not None else max(12.0, 6 * pixel_size)) / pixel_size
        mask = soft_sphere(box, _positive("radius_A", radius_A) / pixel_size, edge, center)
        self._ensure_root()
        target = f"{MAPS_DIR}/{name or f'sphere_{int(time.time())}'}.mrc"
        self._abs(target).parent.mkdir(parents=True, exist_ok=True)
        write_map(self._abs(target), mask, pixel_size)
        return target

    def postprocess(
        self, refine_job, *, mask=None, body=None, bfactor=None, lowpass_A=None, randomize_at_A=None, title=None, wait=True
    ):
        """Masked FSC, resolution, and a sharpened map from the half-maps of a 3D refinement.

        For a multi-body refinement give ``body`` (from 1); the mask is then
        that body's mask unless ``mask`` gives another.

        RELION corrects the masked FSC with a phase-randomised copy, and takes
        the resolution where randomisation starts from the unmasked FSC of
        this refinement. To compare two refinements, give both the same
        ``randomize_at_A``.
        """

        self._require("relion_postprocess")
        job_id, path, record = self._completed(refine_job, "post-processing")
        if record.get("type") == "MultiBody":
            masks = record.get("inputs", {}).get("body_masks") or []
            if body is None or not 1 <= int(body) <= len(masks):
                raise RelionError(f"{job_id} is a multi-body refinement: give body=1 to {len(masks)}.")
            half = path / f"run_half1_body{int(body):03d}_unfil.mrc"
            mask = masks[int(body) - 1] if mask is None else mask
        else:
            half = path / "run_half1_class001_unfil.mrc"
        if mask is None:
            raise RelionError("Post-processing needs a mask.")
        if not half.is_file():
            raise RelionError(f"{job_id} has no half-maps. Post-process a completed Refine3D or MultiBody job.")
        header = map_header(half)
        mask_path = self._matched_mask(mask, header["box"], header["pixel_size_A"])
        new_id, new_path, new_record = self._new_job(
            "PostProcess",
            title or (f"Post-process body {int(body)} of {job_id}" if body else f"Post-process {job_id}"),
            inputs={"refine": job_id, "mask": mask_path},
            params={"bfactor": bfactor, "lowpass_A": lowpass_A, "randomize_at_A": randomize_at_A, "body": body},
            lineage=record.get("lineage") or {},
        )
        command = [
            "relion_postprocess",
            "--i",
            self._rel(half),
            "--o",
            f"{new_id}/postprocess",
            "--mask",
            mask_path,
            "--angpix",
            _number(header["pixel_size_A"]),
        ]
        command += ["--adhoc_bfac", _number(bfactor)] if bfactor is not None else ["--auto_bfac", "--autob_lowres", "10"]
        if lowpass_A:
            command += ["--low_pass", _number(lowpass_A)]
        if randomize_at_A:
            command += ["--randomize_at_A", _number(randomize_at_A)]
        return self._launch(new_id, new_path, new_record, [command], wait=wait)

    def ctf_refine(
        self,
        refine_job,
        postprocess_job,
        *,
        particles=None,
        defocus="particle",
        astigmatism="micrograph",
        beamtilt=False,
        trefoil=False,
        fourth_order=False,
        anisotropic_magnification=False,
        mpi=4,
        threads=6,
        title=None,
        wait=False,
    ):
        """Refine CTF values against a refined map.

        ``defocus`` and ``astigmatism`` are ``"particle"``, ``"micrograph"``,
        or None. ``beamtilt``, ``trefoil``, and ``fourth_order`` fit optical
        aberrations per optics group. ``anisotropic_magnification`` must run
        alone, before the other fits, as RELION recommends.
        """

        self._require("relion_ctf_refine", mpi=int(mpi) > 1)
        refine_id, refine_path, refine_record = self._completed(refine_job, "CTF refinement")
        post_id, post_path, _ = self._completed(postprocess_job, "CTF refinement")
        source = self._particles(particles if particles is not None else refine_id)
        modes = {None: "f", "micrograph": "m", "particle": "p"}
        if defocus not in modes or astigmatism not in modes:
            raise RelionError("defocus and astigmatism must be 'particle', 'micrograph', or None.")
        fits: list[str] = []
        if anisotropic_magnification:
            if beamtilt or trefoil or fourth_order:
                raise RelionError("Fit anisotropic magnification alone first, then run the other fits on its output.")
            fits += ["--fit_aniso", "--kmin_mag", "30"]
        else:
            if defocus or astigmatism:
                fits += ["--fit_defocus", "--kmin_defocus", "30", "--fit_mode", f"f{modes[defocus]}{modes[astigmatism]}ff"]
            if beamtilt or trefoil:
                fits += ["--fit_beamtilt", "--kmin_tilt", "30"]
                if trefoil:
                    fits += ["--odd_aberr_max_n", "3"]
            if fourth_order:
                fits += ["--fit_aberr", "--even_aberr_max_n", "4"]
        if not fits:
            raise RelionError("Nothing to fit: turn on at least one of the CTF fits.")
        job_id, path, record = self._new_job(
            "CtfRefine",
            title or "CTF refinement",
            inputs={"refine": refine_id, "postprocess": post_id, "particles": source["star"]},
            params={
                "defocus": defocus,
                "astigmatism": astigmatism,
                "beamtilt": bool(beamtilt),
                "trefoil": bool(trefoil),
                "fourth_order": bool(fourth_order),
                "anisotropic_magnification": bool(anisotropic_magnification),
            },
            lineage={**(source["lineage"] or refine_record.get("lineage") or {}), "ctf": "relion"},
        )
        command = [
            *self._mpi("relion_ctf_refine", mpi),
            "--i",
            source["star"],
            "--f",
            self._rel(post_path / "postprocess.star"),
            "--o",
            f"{job_id}/",
            *fits,
            "--j",
            str(int(threads)),
        ]
        return self._launch(job_id, path, record, [command], wait=wait)

    def motion_correct(
        self,
        exposures,
        output="micrographs",
        *,
        particles=None,
        patches=(5, 5),
        bin_factor=1,
        gain_rot=None,
        gain_flip=None,
        mpi=4,
        threads=6,
        title=None,
        wait=False,
    ):
        """Motion-correct the movies with RELION, which Bayesian polishing needs.

        ``exposures`` is a CryoSPARC output that holds the movies, for example
        the ``micrographs`` output of Patch Motion Correction. ``particles``
        (an export or a job that descends from one) limits the work to the
        movies that hold those particles. Pixel size, dose, gain reference,
        and EER settings come from CryoSPARC. RELION runs this on CPUs.
        """

        self._require("relion_run_motioncorr", mpi=int(mpi) > 1)
        job, output = self._cs_source(exposures, output)
        job_uid = str(getattr(job, "uid", None) or job.model.uid)
        data = job.load_output(output)
        names = set(rstar.field_names(data))
        for required in ("movie_blob/path", "movie_blob/shape", "movie_blob/psize_A", "mscope_params/total_dose_e_per_A2"):
            if required not in names:
                raise RelionError(
                    f"Output {output} of {job_uid} has no {required}. Connect an output that holds the movies, "
                    "such as the micrographs output of Patch Motion Correction."
                )
        uids = np.asarray(data["uid"]).tolist()
        keep = np.ones(len(uids), dtype=bool)
        wanted: dict[str, str] = {}
        if particles is not None:
            export = self._particles(particles).get("export") or {}
            wanted = export.get("micrographs") or {}
            if not wanted:
                raise RelionError("These particles have no micrograph positions, so their movies cannot be found.")
            keep = np.array([str(uid) in wanted for uid in uids], dtype=bool)
            if not keep.any():
                raise RelionError(f"None of the exposures of {job_uid} {output} holds these particles.")

        movie_paths = rstar._text(data["movie_blob/path"])
        shapes = np.asarray(data["movie_blob/shape"], dtype=np.int64).reshape(len(uids), 3)
        psize = np.asarray(data["movie_blob/psize_A"], dtype=np.float64)
        dose = np.asarray(data["mscope_params/total_dose_e_per_A2"], dtype=np.float64)
        formats = rstar._text(data["movie_blob/format"]) if "movie_blob/format" in names else np.array([""] * len(uids))
        groups = (
            np.asarray(data["mscope_params/exp_group_id"], dtype=np.int64)
            if "mscope_params/exp_group_id" in names
            else np.ones(len(uids), dtype=np.int64)
        )
        rows = np.flatnonzero(keep)
        first = int(rows[0])
        frames = int(shapes[first, 0])
        for label, values in (("frame count", shapes[rows, 0]), ("pixel size", psize[rows]), ("total dose", dose[rows])):
            if np.ptp(values.astype(np.float64)) > 1e-3 * max(1.0, float(np.abs(values).max())):
                raise RelionError(
                    f"The movies differ in {label}. Run rln.motion_correct once per group of movies with the same "
                    "settings (connect one import or exposure group at a time)."
                )

        job_id, path, record = self._new_job(
            "MotionCorr",
            title or f"Motion correction of {int(keep.sum())} movies",
            inputs={"cryosparc_job": job_uid, "cryosparc_output": output},
            params={"patches": list(patches), "bin_factor": bin_factor, "mpi": int(mpi), "threads": int(threads)},
        )
        try:
            micrographs = []
            movie_names = []
            for row in rows.tolist():
                source = self._project_file(movie_paths[row])
                link = f"{MOVIES_DIR}/{Path(movie_paths[row]).parent.name}/{Path(movie_paths[row]).name}"
                self._link(link, source)
                movie_names.append(link)
                entry = {"uid": str(uids[row]), "movie": link, "relion": f"{job_id}/{Path(link).with_suffix('.mrc')}"}
                if "micrograph_blob/path" in names:
                    entry["cryosparc"] = rstar._text(data["micrograph_blob/path"])[row]
                elif str(uids[row]) in wanted:
                    entry["cryosparc"] = wanted[str(uids[row])]
                micrographs.append(entry)

            def first_value(field, default):
                return data[field][first] if field in names else default

            group_ids = sorted(set(groups[rows].tolist()))
            optics = rstar.Table(
                {
                    "rlnOpticsGroupName": np.array([f"opticsGroup{index + 1}" for index in range(len(group_ids))], dtype=object),
                    "rlnOpticsGroup": np.arange(1, len(group_ids) + 1),
                    "rlnMicrographOriginalPixelSize": np.full(len(group_ids), float(psize[first])),
                    "rlnVoltage": np.full(len(group_ids), float(first_value("mscope_params/accel_kv", 300.0))),
                    "rlnSphericalAberration": np.full(len(group_ids), float(first_value("mscope_params/cs_mm", 2.7))),
                    "rlnAmplitudeContrast": np.full(len(group_ids), 0.1),
                }
            )
            movies = rstar.Table(
                {
                    "rlnMicrographMovieName": np.array(movie_names, dtype=object),
                    "rlnOpticsGroup": np.array([group_ids.index(group) + 1 for group in groups[rows].tolist()]),
                }
            )
            rstar.write_star(path / "movies.star", {"optics": optics, "movies": movies})

            command = [
                *self._mpi("relion_run_motioncorr", mpi),
                "--i",
                f"{job_id}/movies.star",
                "--o",
                f"{job_id}/",
                "--first_frame_sum",
                "1",
                "--last_frame_sum",
                "-1",
                "--use_own",
                "--j",
                str(int(threads)),
                "--float16",
                "--bin_factor",
                _number(bin_factor),
                "--bfactor",
                "150",
                "--dose_per_frame",
                _number(float(dose[first]) / frames),
                "--preexposure",
                "0",
                "--patch_x",
                str(int(patches[0])),
                "--patch_y",
                str(int(patches[1])),
                "--dose_weighting",
                # RELION writes float16 micrographs only together with power spectra (summed over about 4 e/A2).
                "--grouping_for_ps",
                str(max(1, int(round(4.0 * frames / float(dose[first]))))),
            ]
            # RELION reads TIFF movies with the rows in reverse order against CryoSPARC.
            expected_frame = "flip_y" if str(formats[first]).upper().startswith("TIF") else "identity"
            eer = None
            if str(formats[first]).upper().startswith("EER"):
                raw_frames = eer_frame_count(self._project_file(movie_paths[first]))
                upsampling = 2 if int(shapes[first, 1]) > 6000 else 1
                eer = {"raw_frames": raw_frames, "fractions": frames, "grouping": max(1, raw_frames // frames), "upsampling": upsampling}
                command += ["--eer_grouping", str(eer["grouping"]), "--eer_upsampling", str(upsampling)]
            gain = None
            gain_path = rstar._text(data["gain_ref_blob/path"])[first] if "gain_ref_blob/path" in names else ""
            if gain_path:
                gain_link = f"{MOVIES_DIR}/gain/{Path(gain_path).parent.parent.name}_{Path(gain_path).name}"
                self._link(gain_link, self._project_file(gain_path))
                flip_x = int(first_value("gain_ref_blob/flip_x", 0))
                flip_y = int(first_value("gain_ref_blob/flip_y", 0))
                rotation = int(first_value("gain_ref_blob/rotate_num", 0)) % 4
                if expected_frame == "flip_y":
                    # CryoSPARC's flips are for the movie as CryoSPARC reads it; RELION reads it upside down.
                    flip_y = 1 - flip_y
                if flip_x and flip_y:
                    # Both flips together are a half turn.
                    rotation, flip = (rotation + 2) % 4, 0
                else:
                    flip = 1 if flip_y else 2 if flip_x else 0
                rotation = int(gain_rot) if gain_rot is not None else rotation
                flip = int(gain_flip) if gain_flip is not None else flip
                gain = {"path": gain_link, "rot": rotation, "flip": flip}
                command += ["--gainref", gain_link, "--gain_rot", str(rotation), "--gain_flip", str(flip)]
            defect = rstar._text(data["mscope_params/defect_path"])[first] if "mscope_params/defect_path" in names else ""
            if defect:
                command += ["--defect_file", str(self._project_file(defect))]
            record["motion"] = {
                "micrographs": micrographs,
                "pixel_size_A": float(psize[first]) * float(bin_factor),
                "bin_factor": float(bin_factor),
                "frames": frames,
                "dose_per_frame": float(dose[first]) / frames,
                "eer": eer,
                "gain": gain,
                "expected_frame": expected_frame,
            }
        except Exception as exc:
            self._fail(path, record, exc)
            raise
        return self._launch(job_id, path, record, [command], wait=wait)

    def check_micrograph_orientation(self, motion_job, samples=2):
        """Compare RELION's micrographs with CryoSPARC's and find how they are oriented.

        Polishing takes particle positions from CryoSPARC, so it must know
        how RELION's micrographs lie against CryoSPARC's. Returns
        ``transform``: ``identity`` when they agree, or the flip or rotation
        that RELION's micrograph has relative to CryoSPARC's. ``rln.polish``
        runs for ``identity`` and ``flip_y`` (TIFF movies).
        """

        job_id, path, record = self._completed(motion_job, "the orientation check")
        motion = record.get("motion") or {}
        usable = [
            entry
            for entry in motion.get("micrographs", [])
            if entry.get("cryosparc") and self._abs(entry["relion"]).is_file()
        ]
        if not usable:
            raise RelionError(
                f"{job_id} has no micrograph that both programs wrote. Pass an exposures output that holds "
                "CryoSPARC's motion-corrected micrographs."
            )

        def small(image, size=256):
            image = np.asarray(image, dtype=np.float32)
            step_y, step_x = image.shape[0] // size, image.shape[1] // size
            image = image[: step_y * size, : step_x * size].reshape(size, step_y, size, step_x).mean(axis=(1, 3))
            # Remove the slow background, which differs between the programs.
            spectrum = np.fft.fft2(image - image.mean())
            frequency = np.hypot(*np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij"))
            image = np.fft.ifft2(spectrum * (frequency > 0.02)).real
            return (image - image.mean()) / max(float(image.std()), 1e-12)

        transforms = {
            "identity": lambda image: image,
            "flip_y": lambda image: image[::-1, :],
            "flip_x": lambda image: image[:, ::-1],
            "rotate_180": lambda image: image[::-1, ::-1],
        }
        scores = {name: [] for name in transforms}
        shapes_equal = True
        for entry in usable[: int(samples)]:
            relion_image, _ = read_map(self._abs(entry["relion"]))
            cryosparc_image, _ = read_map(self._project_file(entry["cryosparc"]))
            relion_image, cryosparc_image = np.squeeze(relion_image), np.squeeze(cryosparc_image)
            shapes_equal = shapes_equal and relion_image.shape == cryosparc_image.shape
            reference = small(cryosparc_image)
            candidate = small(relion_image)
            for name, transform in transforms.items():
                moved = transform(candidate)
                # The two programs align frames to different origins: allow a shift.
                correlation = np.fft.ifft2(np.fft.fft2(reference) * np.conj(np.fft.fft2(moved))).real / reference.size
                scores[name].append(float(correlation.max()))
        means = {name: round(float(np.mean(values)), 3) for name, values in scores.items()}
        best = max(means, key=means.get)
        ordered = sorted(means.values(), reverse=True)
        confident = ordered[0] > 0.1 and ordered[0] > 2 * max(ordered[1], 0.0)
        result = {"transform": best if confident else "unknown", "correlation": means, "same_shape": shapes_equal}
        expected = motion.get("expected_frame")
        if motion.get("gain") and expected and result["transform"] not in (expected, "unknown"):
            result["gain_note"] = (
                f"The gain reference was oriented for micrographs with transform {expected}. Run rln.motion_correct "
                "again with gain_rot and gain_flip set for this transform before you polish."
            )
        record.setdefault("motion", {})["orientation"] = result
        runner.write_record(path, record)
        return result

    def polish(
        self,
        refine_job,
        postprocess_job,
        motion_job,
        *,
        particles=None,
        s_vel=0.2,
        s_div=5000,
        s_acc=2,
        mpi=4,
        threads=6,
        ignore_memory=False,
        extra_args=(),
        title=None,
        wait=False,
    ):
        """Bayesian polishing: per-particle motion and dose weighting from the movies.

        Needs a RELION refinement of the particles (``refine_job``), its
        post-processing (``postprocess_job``), and RELION's motion correction
        of the movies (``motion_job``). Writes new "shiny" particle stacks;
        ``rln.to_cryosparc`` imports them into CryoSPARC. Runs on CPUs.

        Polishing needs much memory (large boxes, many frames, many particles
        on a micrograph). The job starts fewer MPI processes than ``mpi``
        when the free memory does not hold them, and says so in ``note``.
        """

        self._require("relion_motion_refine", mpi=int(mpi) > 1)
        refine_id, _refine_path, refine_record = self._completed(refine_job, "polishing")
        post_id, post_path, _ = self._completed(postprocess_job, "polishing")
        motion_id, motion_path, motion_record = self._completed(motion_job, "polishing")
        motion = motion_record.get("motion") or {}
        orientation = motion.get("orientation") or self.check_micrograph_orientation(motion_id)
        frame = orientation["transform"]
        if not orientation.get("same_shape", True):
            raise RelionError(
                f"RELION's micrographs of {motion_id} do not have the size of CryoSPARC's. Polishing places the "
                "CryoSPARC particle positions on RELION's micrographs: run rln.motion_correct with the bin_factor "
                "that gives CryoSPARC's micrograph size (1 unless CryoSPARC cropped the movies in Fourier space)."
            )
        if frame not in ("identity", "flip_y"):
            raise RelionError(
                f"RELION's micrographs do not line up with CryoSPARC's ({orientation}). Polishing places the "
                "CryoSPARC particle positions on RELION's micrographs, so it cannot run on this dataset as it is."
            )
        source = self._particles(particles if particles is not None else refine_id)
        if source["lineage"].get("images") != "cryosparc" or not source.get("export"):
            raise RelionError("Polishing needs particles that descend from rln.export_particles, with their micrograph positions.")
        star = rstar.read_star(self._abs(source["star"]))
        table = star["particles"]
        for column in ("rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY"):
            if column not in table:
                raise RelionError("The particles have no micrograph positions; export particles that were extracted in CryoSPARC.")
        by_uid = {entry["uid"]: entry["relion"] for entry in motion.get("micrographs", [])}
        relion_of = {
            name: by_uid[uid] for uid, name in (source["export"].get("micrographs") or {}).items() if uid in by_uid
        }
        micrograph_names = table.strings("rlnMicrographName")
        known = np.array([name in relion_of for name in micrograph_names.tolist()], dtype=bool)
        if not known.all():
            raise RelionError(
                f"{int((~known).sum())} of {len(known)} particles are on micrographs that {motion_id} did not process. "
                "Run rln.motion_correct with particles= set to these particles."
            )
        # Each process holds all particles of one micrograph for all frames: keep the job inside the free memory.
        micrograph_shape = map_header(self._abs(next(iter(relion_of.values()))))["shape"]
        bin_factor = float(motion.get("bin_factor") or 1)
        memory = {
            "per_process_gb": round(
                polish_memory_gb(
                    int(motion.get("frames") or 1),
                    (micrograph_shape[1] * bin_factor, micrograph_shape[2] * bin_factor),
                    int(star["optics"].ints("rlnImageSize").max()),
                    int(np.unique(micrograph_names, return_counts=True)[1].max()),
                ),
                1,
            ),
            "free_gb": runner.available_memory_gb(),
        }
        note = ""
        if memory["free_gb"] is not None:
            memory["free_gb"] = round(memory["free_gb"], 1)
            fit = int(POLISH_MEMORY_SHARE * memory["free_gb"] // memory["per_process_gb"])
            if fit < 1 and not ignore_memory:
                raise RelionError(
                    f"Polishing needs about {memory['per_process_gb']:g} GB of memory for one process (the particles of "
                    f"one micrograph in all frames), and {memory['free_gb']:g} GB is free. Run it when more memory is "
                    "free, or pass ignore_memory=True if you know that it fits."
                )
            if 1 <= fit < int(mpi) and not ignore_memory:
                note = (
                    f"Runs with {fit} MPI processes, not {int(mpi)}: one process needs about "
                    f"{memory['per_process_gb']:g} GB and {memory['free_gb']:g} GB is free."
                )
                mpi = fit
        job_id, path, record = self._new_job(
            "Polish",
            title or "Bayesian polishing",
            inputs={"refine": refine_id, "postprocess": post_id, "motion": motion_id, "particles": source["star"]},
            params={"s_vel": s_vel, "s_div": s_div, "s_acc": s_acc, "mpi": int(mpi), "threads": int(threads), "memory": memory},
            lineage={**source["lineage"], "images": "relion"},
        )
        if note:
            record["note"] = note
        commands: list[list[str]] = []
        reference: list[str] = []
        try:
            table["rlnMicrographName"] = np.array([relion_of[name] for name in micrograph_names.tolist()], dtype=object)
            record["polish"] = {"frame": frame, "micrographs": {relion: name for name, relion in relion_of.items()}}
            if frame == "flip_y":
                # RELION reads these movies upside down against CryoSPARC. The particles go into
                # RELION's frame with a mirrored reference; the polished images are flipped back.
                height = map_header(self._abs(next(iter(relion_of.values()))))["shape"][1]
                record["polish"]["height"] = height
                mirror_particles_y(star, height)
                (path / "reference").mkdir()
                refine_path = runner.job_dir(self.root, refine_id)
                post_record = runner.read_record(post_path)
                sources = {
                    "--m1": refine_path / "run_half1_class001_unfil.mrc",
                    "--m2": refine_path / "run_half2_class001_unfil.mrc",
                    "--mask": self._abs(post_record["inputs"]["mask"]),
                }
                for option, source_map in sources.items():
                    data, pixel_size = read_map(source_map)
                    target = path / "reference" / f"{option[2:]}.mrc"
                    write_map(target, mirror_map_y(data), pixel_size)
                    reference += [option, self._rel(target)]
                reference += ["--angpix_ref", _number(pixel_size)]
                commands.append(
                    [
                        "bash",
                        "-c",
                        'find "$0" -name "*_shiny.mrcs" | while read -r stack; do '
                        'relion_image_handler --i "$stack" --o "${stack%_shiny.mrcs}_shiny_cs.mrcs" --flipY '
                        '&& rm "$stack" || exit 1; done',
                        job_id,
                    ]
                )
            rstar.write_star(path / "particles_in.star", star)
        except Exception as exc:
            self._fail(path, record, exc)
            raise
        command = [
            *self._mpi("relion_motion_refine", mpi),
            "--i",
            f"{job_id}/particles_in.star",
            "--f",
            self._rel(post_path / "postprocess.star"),
            *reference,
            "--corr_mic",
            self._rel(motion_path / "corrected_micrographs.star"),
            "--first_frame",
            "1",
            "--last_frame",
            "-1",
            "--o",
            f"{job_id}/",
            "--float16",
            "--s_vel",
            _number(s_vel),
            "--s_div",
            _number(s_div),
            "--s_acc",
            _number(s_acc),
            "--combine_frames",
            "--bfac_minfreq",
            "20",
            "--bfac_maxfreq",
            "-1",
            "--j",
            str(int(threads)),
            *[str(argument) for argument in extra_args],
        ]
        return self._launch(job_id, path, record, [command, *commands], wait=wait)

    def _polished_star(self, path, record):
        """The STAR file of polished particles in CryoSPARC's frame."""

        polish = record.get("polish") or {}
        if polish.get("frame") != "flip_y":
            return path / "shiny.star"
        target = path / "shiny_cryosparc.star"
        if not target.is_file():
            star = rstar.read_star(path / "shiny.star")
            mirror_particles_y(star, polish["height"], back=True)
            table = star["particles"]
            table["rlnImageName"] = np.array(
                [name.replace("_shiny.mrcs", "_shiny_cs.mrcs") for name in table.strings("rlnImageName").tolist()],
                dtype=object,
            )
            names = polish.get("micrographs") or {}
            table["rlnMicrographName"] = np.array(
                [names.get(name, name) for name in table.strings("rlnMicrographName").tolist()], dtype=object
            )
            rstar.write_star(target, star)
        return target

    def multibody(
        self,
        refine_job,
        body_masks,
        *,
        sigma_angles_deg=10.0,
        sigma_offset_px=2.0,
        relative_to=None,
        blush=False,
        gpus=1,
        mpi=3,
        threads=6,
        min_free_gpu_mb=8000,
        ignore_cryosparc_jobs=False,
        extra_args=(),
        title=None,
        wait=False,
    ):
        """Multi-body refinement: refine rigid parts of the complex that move against each other.

        Continues a RELION ``refine3d`` job (the consensus refinement).
        ``body_masks`` has one soft mask per body, the largest first.
        ``relative_to`` gives, per body, the number (from 1) of the body it
        rotates against; the default is body 1 for every other body and body 2
        for body 1. ``sigma_angles_deg`` and ``sigma_offset_px`` are one value
        or one per body.
        """

        self._require("relion_refine", mpi=True, blush=blush)
        if int(mpi) < 3:
            raise RelionError("Multi-body refinement needs mpi=3 or more (an odd number).")
        refine_id, refine_path, refine_record = self._completed(refine_job, "multi-body refinement")
        # RELION continues from the last iteration with separate half-sets: the final
        # run_optimiser.star has the half-sets joined, and RELION refuses it.
        iterations = sorted(refine_path.glob("run_it[0-9][0-9][0-9]_optimiser.star"))
        if refine_record.get("type") != "Refine3D" or not iterations:
            raise RelionError("Multi-body refinement continues a completed rln.refine3d job.")
        optimiser = iterations[-1]
        masks = list(body_masks)
        if len(masks) < 2:
            raise RelionError("Give at least two body masks.")
        header = map_header(refine_path / "run_class001.mrc")
        mask_paths = [self._matched_mask(mask, header["box"], header["pixel_size_A"]) for mask in masks]

        def per_body(value, name):
            values = list(value) if isinstance(value, (list, tuple)) else [value] * len(masks)
            if len(values) != len(masks):
                raise RelionError(f"{name} needs one value, or one value per body ({len(masks)}).")
            return [float(item) for item in values]

        relative = list(relative_to) if relative_to else [2] + [1] * (len(masks) - 1)
        if len(relative) != len(masks) or any(
            not 1 <= int(other) <= len(masks) or int(other) == index + 1 for index, other in enumerate(relative)
        ):
            raise RelionError("relative_to needs, for each body, the number of another body (from 1).")
        chosen = self._gpus(gpus, min_free_gpu_mb, ignore_cryosparc_jobs)
        self._blush_needs_gpu(blush, chosen)
        job_id, path, record = self._new_job(
            "MultiBody",
            title or f"Multi-body refinement, {len(masks)} bodies",
            inputs={"refine": refine_id, "body_masks": mask_paths},
            params={
                "sigma_angles_deg": sigma_angles_deg,
                "sigma_offset_px": sigma_offset_px,
                "relative_to": relative,
                "blush": bool(blush),
            },
            lineage=refine_record.get("lineage") or {},
        )
        bodies = rstar.Table(
            {
                "rlnBodyMaskName": np.array(mask_paths, dtype=object),
                "rlnBodyRotateRelativeTo": np.array([int(other) for other in relative]),
                "rlnBodySigmaAngles": np.array(per_body(sigma_angles_deg, "sigma_angles_deg")),
                # RELION 3.1 and later read the offset prior in Angstrom; they do not use the old pixel label.
                "rlnBodySigmaOffsetAngst": np.array(per_body(sigma_offset_px, "sigma_offset_px")) * header["pixel_size_A"],
            }
        )
        rstar.write_star(path / "bodies.star", {"": bodies})
        command = [
            *self._mpi("relion_refine", mpi),
            "--continue",
            self._rel(optimiser),
            "--o",
            f"{job_id}/run",
            "--solvent_correct_fsc",
            "--multibody_masks",
            f"{job_id}/bodies.star",
            "--oversampling",
            "1",
            "--healpix_order",
            "4",
            "--auto_local_healpix_order",
            "4",
            "--offset_range",
            "3",
            "--offset_step",
            "1.5",
            "--reconstruct_subtracted_bodies",
            "--dont_combine_weights_via_disc",
            "--pool",
            "3",
            "--pad",
            "2",
            "--j",
            str(int(threads)),
            *self._gpu_argument(chosen, mpi),
            *[str(argument) for argument in extra_args],
        ]
        if blush:
            command.append("--blush")
        return self._launch(
            job_id, path, record, [command], gpus=chosen, wait=wait, debris=BLUSH_DEBRIS if blush else ()
        )

    def flex_analyse(self, multibody_job, *, components=3, maps_per_movie=10, title=None, wait=True):
        """Principal components of the body motions of a multi-body refinement, with maps along each."""

        self._require("relion_flex_analyse")
        body_id, body_path, body_record = self._completed(multibody_job, "the motion analysis")
        if body_record.get("type") != "MultiBody":
            raise RelionError(f"{body_id} is not a multi-body refinement.")
        job_id, path, record = self._new_job(
            "FlexAnalyse",
            title or f"Body motions of {body_id}",
            inputs={"multibody": body_id},
            params={"components": int(components), "maps_per_movie": int(maps_per_movie)},
            lineage=body_record.get("lineage") or {},
        )
        command = [
            "relion_flex_analyse",
            "--PCA_orient",
            "--model",
            self._rel(body_path / "run_model.star"),
            "--data",
            self._rel(body_path / "run_data.star"),
            "--bodies",
            self._rel(body_path / "bodies.star"),
            "--o",
            f"{job_id}/analyse",
            "--do_maps",
            "--k",
            str(int(components)),
            "--maps_per_movie",
            str(int(maps_per_movie)),
            "--write_pca_projections",
        ]
        return self._launch(job_id, path, record, [command], wait=wait)

    def _motion_projections(self, path, record):
        """The position of every particle along each motion component, in the order of the multi-body particles."""

        file = path / FLEX_PROJECTIONS
        if not file.is_file():
            raise RelionError(f"{record['id']} did not write {FLEX_PROJECTIONS}.")
        rows = [line.split()[1:] for line in file.read_text().splitlines() if line.strip()]
        return np.array(rows, dtype=np.float64)

    def select_by_motion(self, flex_job, component, *, minimum=None, maximum=None, title=None):
        """Keep the particles between ``minimum`` and ``maximum`` along one motion component.

        ``component`` counts from 1. Read the ranges from
        ``rln.result(flex_job)["components"]``. Use it when the histogram of a
        component has two peaks: refine each side by itself.
        """

        job_id, path, record = self._completed(flex_job, "the selection")
        if record.get("type") != "FlexAnalyse":
            raise RelionError(f"{job_id} is not a rln.flex_analyse job.")
        if minimum is None and maximum is None:
            raise RelionError("Give minimum, maximum, or both.")
        values = self._motion_projections(path, record)
        if not 1 <= int(component) <= values.shape[1]:
            raise RelionError(f"{job_id} has components 1 to {values.shape[1]}.")
        along = values[:, int(component) - 1]
        keep = np.ones(len(along), dtype=bool)
        if minimum is not None:
            keep &= along > float(minimum)
        if maximum is not None:
            keep &= along < float(maximum)
        if not keep.any():
            raise RelionError(f"No particle is in that range. Component {component} goes from {along.min():.1f} to {along.max():.1f}.")
        body_id = record["inputs"]["multibody"]
        star = rstar.read_star(self._abs(f"{body_id}/run_data.star"))
        if len(star["particles"]) != len(along):
            raise RelionError(f"{body_id} and {job_id} do not have the same number of particles.")
        new_id, new_path, new_record = self._new_job(
            "Select",
            title
            or f"Component {int(component)} of {job_id}, {'lowest' if minimum is None else f'{float(minimum):.3g}'} to {'highest' if maximum is None else f'{float(maximum):.3g}'}",
            inputs={"flex_analyse": job_id},
            params={"component": int(component), "minimum": minimum, "maximum": maximum},
            lineage=record.get("lineage") or {},
        )
        rstar.write_star(new_path / "particles.star", {"optics": star["optics"], "particles": star["particles"].select(keep)})
        summary = self._finish_now(new_id, new_path, new_record)
        summary["particles"] = int(keep.sum())
        return summary

    def local_resolution(self, refine_job, postprocess_job, *, mask=None, mpi=4, title=None, wait=False):
        """Local resolution of a refined map, from its half-maps.

        ``postprocess_job`` gives the B-factor for the locally filtered map.
        The result has the spread of the local resolution inside ``mask``
        (the mask of the post-processing by default): a wide spread means
        that part of the map moves or differs between particles.
        """

        self._require("relion_postprocess", *(["relion_postprocess_mpi"] if int(mpi) > 1 else []), mpi=int(mpi) > 1)
        job_id, path, record = self._completed(refine_job, "the local resolution")
        post_id, post_path, post_record = self._completed(postprocess_job, "the local resolution")
        if post_record.get("type") != "PostProcess":
            raise RelionError(f"{post_id} is not a rln.postprocess job.")
        body = (post_record.get("params") or {}).get("body")
        half = path / (f"run_half1_body{int(body):03d}_unfil.mrc" if body else "run_half1_class001_unfil.mrc")
        if not half.is_file():
            raise RelionError(f"{job_id} has no half-maps. Give a completed Refine3D or MultiBody job.")
        header = map_header(half)
        mask_path = self._matched_mask(mask if mask is not None else post_record["inputs"]["mask"], header["box"], header["pixel_size_A"])
        bfactor = self.result(post_id).get("bfactor")
        new_id, new_path, new_record = self._new_job(
            "LocalRes",
            title or f"Local resolution of {job_id}",
            inputs={"refine": job_id, "postprocess": post_id, "mask": mask_path},
            params={"bfactor": bfactor},
            lineage=record.get("lineage") or {},
        )
        command = [
            *self._mpi("relion_postprocess", mpi),
            "--locres",
            "--i",
            self._rel(half),
            "--o",
            f"{new_id}/relion",
            "--angpix",
            _number(header["pixel_size_A"]),
            "--mask",
            mask_path,
            "--adhoc_bfac",
            _number(bfactor if bfactor is not None else 0),
        ]
        return self._launch(new_id, new_path, new_record, [command], wait=wait)

    def particle_subtract(self, refine_job, mask, *, recenter=True, new_box=None, mpi=4, title=None, wait=False):
        """Subtract everything outside ``mask`` from the particle images.

        Uses the model and poses of a ``refine3d`` job. The new particle
        images keep only the masked part, for focused refinement or
        classification of that part. ``recenter`` centres them on the mask.
        """

        self._require("relion_particle_subtract", mpi=int(mpi) > 1)
        refine_id, refine_path, refine_record = self._completed(refine_job, "signal subtraction")
        optimiser = refine_path / "run_optimiser.star"
        if not optimiser.is_file():
            iterations = sorted(refine_path.glob("run_it[0-9][0-9][0-9]_optimiser.star"))
            if not iterations:
                raise RelionError("Signal subtraction needs a completed rln.refine3d or rln.class3d job.")
            optimiser = iterations[-1]
        maps = sorted(refine_path.glob("run_class[0-9][0-9][0-9].mrc")) or sorted(
            refine_path.glob(f"{optimiser.name[:9]}_class[0-9][0-9][0-9].mrc")
        )
        if not maps:
            raise RelionError(f"{refine_id} has no map to take the box size from.")
        header = map_header(maps[0])
        mask_path = self._matched_mask(mask, header["box"], header["pixel_size_A"])
        job_id, path, record = self._new_job(
            "Subtract",
            title or f"Signal subtraction from {refine_id}",
            inputs={"refine": refine_id, "mask": mask_path},
            params={"recenter": bool(recenter), "new_box": new_box},
            lineage={**(refine_record.get("lineage") or {}), "images": "relion"},
        )
        command = [
            *self._mpi("relion_particle_subtract", mpi),
            "--i",
            self._rel(optimiser),
            "--mask",
            mask_path,
            "--o",
            f"{job_id}/",
            "--float16",
        ]
        if recenter:
            command.append("--recenter_on_mask")
        if new_box:
            command += ["--new_box", str(int(new_box))]
        return self._launch(job_id, path, record, [command], wait=wait)

    def run(
        self,
        program,
        args,
        *,
        job_type="Custom",
        title=None,
        gpus=0,
        mpi=1,
        min_free_gpu_mb=8000,
        ignore_cryosparc_jobs=False,
        wait=False,
    ):
        """Run any RELION program as a job, for what the wrappers do not cover.

        ``program`` is a ``relion_*`` program name and ``args`` its argument
        list. ``{job}`` in an argument becomes the job folder (give output
        names inside it) and ``{gpu}`` the chosen GPU numbers. Paths are
        relative to the RELION folder. Check the options first with
        ``rln.program_help(program)``.
        """

        if not runner.PROGRAM.fullmatch(str(program)):
            raise RelionError("program must be the name of a RELION program, such as relion_star_handler.")
        self._require()
        chosen = self._gpus(gpus, min_free_gpu_mb, ignore_cryosparc_jobs)
        job_id, path, record = self._new_job(
            job_type, title or str(program), inputs={}, params={"program": program, "args": [str(arg) for arg in args]}
        )
        gpu_text = (":" if int(mpi) > 1 else ",").join(str(gpu) for gpu in chosen)
        arguments = [str(argument).replace("{job}", job_id).replace("{gpu}", gpu_text) for argument in args]
        base = self._mpi(str(program).removesuffix("_mpi"), mpi)
        return self._launch(job_id, path, record, [[*base, *arguments]], gpus=chosen, wait=wait)

    def program_help(self, program, search=None):
        """The option list of a RELION program; ``search`` keeps the lines that contain it."""

        if not runner.PROGRAM.fullmatch(str(program)):
            raise RelionError("program must be the name of a RELION program, such as relion_refine.")
        completed = runner._run_script(
            f"{self.settings.get('setup') or ':'}\n{shlex.quote(str(program))} --help 2>&1", timeout=120, cwd=None
        )
        lines = [line for line in completed.stdout.splitlines() if "--" in line or "=====" in line]
        if search:
            lines = [line for line in lines if str(search).lower() in line.lower()]
        return "\n".join(lines)

    # ---------------------------------------------------------------- results
    @staticmethod
    def _model_summary(model_star):
        blocks = rstar.read_star(model_star)
        summary: dict[str, Any] = {}
        general = blocks.get("model_general")
        if general is not None:
            for label, key in (("rlnCurrentResolution", "resolution_A"), ("rlnNrClasses", "classes"), ("rlnNrBodies", "bodies")):
                value = general.value(label)
                if value is not None and np.isfinite(float(value)):
                    summary[key] = round(float(value), 2) if key == "resolution_A" else int(float(value))
            if summary.get("bodies", 0) < 2:
                summary.pop("bodies", None)
        classes = blocks.get("model_classes")
        if classes is not None and len(classes):
            rows = []
            for index in range(len(classes)):
                row = {"class": index + 1, "map": str(classes["rlnReferenceImage"][index])}
                for label, key in (
                    ("rlnClassDistribution", "fraction"),
                    ("rlnEstimatedResolution", "resolution_A"),
                    ("rlnAccuracyRotations", "accuracy_rotations_deg"),
                    ("rlnAccuracyTranslationsAngst", "accuracy_translations_A"),
                ):
                    if label in classes:
                        row[key] = round(float(classes[label][index]), 4)
                rows.append(row)
            summary["class_table"] = rows
        bodies = blocks.get("model_bodies")
        if bodies is not None and len(bodies):
            summary["body_table"] = [
                {label[3:]: str(bodies[label][index]) for label in bodies.names} for index in range(len(bodies))
            ]
        curve = blocks.get("model_class_1")
        if curve is not None and "rlnGoldStandardFsc" in curve and "rlnAngstromResolution" in curve:
            summary["fsc"] = {
                "resolution_A": [round(float(value), 2) for value in curve.floats("rlnAngstromResolution")],
                "fsc": [round(float(value), 4) for value in curve.floats("rlnGoldStandardFsc")],
            }
        return summary

    @staticmethod
    def _pose_certainty(data_star):
        """How sure RELION is of the poses: the share of the probability that the best pose of a particle has."""

        table = rstar.read_star(data_star)["particles"]
        if "rlnMaxValueProbDistribution" not in table:
            return {}
        best = table.floats("rlnMaxValueProbDistribution")
        certainty = {
            "median_best_pose_probability": round(float(np.median(best)), 3),
            "particles_below_0.1": round(float(np.mean(best < 0.1)), 3),
        }
        if "rlnNrOfSignificantSamples" in table:
            certainty["median_significant_poses"] = float(np.median(table.floats("rlnNrOfSignificantSamples")))
        return {"pose_certainty": certainty}

    def _motion_shares(self, path):
        """The share of the variance that each motion component holds, in percent, for all components."""

        log = (path / runner.JOB_STDOUT).read_text(errors="replace")
        return [round(float(match), 2) for match in re.findall(r"Component\s+\d+\s+explains\s+([0-9.eE+-]+)% of variance", log)]

    def _motion_components(self, path, record):
        """For each motion component: its share of the variance and the histogram of the particles along it."""

        try:
            values = self._motion_projections(path, record)
        except RelionError:
            return []
        shares = self._motion_shares(path)
        components = []
        for index in range(min(values.shape[1], int((record.get("params") or {}).get("components") or values.shape[1]))):
            along = values[:, index]
            spread = along.std()
            centred = (along - along.mean()) / spread if spread > 0 else np.zeros_like(along)
            skew, kurtosis = float(np.mean(centred**3)), float(np.mean(centred**4))
            counts, edges = np.histogram(along, bins=20)
            components.append(
                {
                    "component": index + 1,
                    "variance_percent": shares[index] if index < len(shares) else None,
                    "minimum": round(float(along.min()), 2),
                    "maximum": round(float(along.max()), 2),
                    # Above about 0.555 the histogram has two peaks more likely than one.
                    "bimodality": round((skew**2 + 1) / kurtosis, 3) if kurtosis > 0 else None,
                    "histogram": {"edges": [round(float(edge), 2) for edge in edges], "counts": counts.tolist()},
                }
            )
        return components

    def result(self, job):
        """What a completed job produced: files, particle counts, resolution, and class sizes.

        File paths are relative to the RELION folder; pass them to other
        ``rln`` methods as they are.
        """

        job_id, path, record = self._completed(job, "the result")
        job_type = record.get("type")
        result: dict[str, Any] = {"id": job_id, "type": job_type, "title": record.get("title", "")}

        def rel(name):
            return self._rel(path / name)

        if job_type == "Export":
            result.update(record.get("export", {}))
            result.pop("micrographs", None)
            result["particles_star"] = rel(EXPORT_STAR)
        elif job_type == "Refine3D":
            result.update(self._model_summary(path / "run_model.star"))
            result.pop("class_table", None)
            result["map"] = rel("run_class001.mrc")
            result["half_maps"] = [rel("run_half1_class001_unfil.mrc"), rel("run_half2_class001_unfil.mrc")]
            result["particles_star"] = rel("run_data.star")
            result["note"] = "resolution_A is from the unmasked half-maps; rln.postprocess gives the masked value."
            result.update(self._pose_certainty(path / "run_data.star"))
        elif job_type == "Class3D":
            model = self._final_iteration(path, "model.star")
            result.update(self._model_summary(model))
            result.pop("fsc", None)
            data = rstar.read_star(self._final_iteration(path, "data.star"))["particles"]
            counts = np.bincount(data.ints("rlnClassNumber"))
            for row in result.get("class_table", []):
                row["particles"] = int(counts[row["class"]]) if row["class"] < len(counts) else 0
            result["maps"] = [row["map"] for row in result.get("class_table", [])]
            result["particles_star"] = self._rel(self._final_iteration(path, "data.star"))
            result["iteration"] = int(model.name[6:9])
            # The share of the particles that changed class in the last iteration: near zero when the classes are stable.
            general = rstar.read_star(self._final_iteration(path, "optimiser.star")).get("optimiser_general")
            changed = general.value("rlnChangesOptimalClasses") if general is not None else None
            if changed is not None:
                result["changed_class_last_iteration"] = round(float(changed), 4)
        elif job_type == "MultiBody":
            result.update(self._model_summary(path / "run_model.star"))
            result["maps"] = sorted(self._rel(item) for item in path.glob("run_body[0-9][0-9][0-9].mrc"))
            result["half_maps"] = sorted(self._rel(item) for item in path.glob("run_half?_body[0-9][0-9][0-9]_unfil.mrc"))
            result["particles_star"] = rel("run_data.star")
        elif job_type == "PostProcess":
            general = rstar.read_star(path / "postprocess.star").get("general")
            if general is not None:
                for label, key in (
                    ("rlnFinalResolution", "resolution_A"),
                    ("rlnBfactorUsedForSharpening", "bfactor"),
                    ("rlnRandomiseFrom", "randomized_from_A"),
                ):
                    value = general.value(label)
                    if value is not None:
                        result[key] = round(float(value), 3)
                # RELION stores 0.476 divided by the fraction of the box that is inside the mask.
                ratio = general.value("rlnParticleBoxFractionSolventMask")
                if ratio is not None and float(ratio) > 0:
                    result["mask_box_fraction"] = round(0.476 / float(ratio), 4)
            curve = rstar.read_star(path / "postprocess.star").get("fsc")
            randomized = "rlnCorrectedFourierShellCorrelationPhaseRandomizedMaskedMaps"
            if curve is not None and randomized in curve and result.get("resolution_A"):
                # The FSC that the mask alone gives at the reported resolution: near zero for a mask that is soft enough.
                shell = int(np.argmin(np.abs(curve.floats("rlnAngstromResolution") - result["resolution_A"])))
                result["phase_randomized_fsc"] = round(float(curve.floats(randomized)[shell]), 3)
            warnings = []
            if result.get("phase_randomized_fsc", 0) > 0.1:
                # RELION prints its own warning above 0.1.
                warnings.append(
                    "The mask adds FSC at the reported resolution, so the resolution is not reliable. "
                    "Use a mask with a wider soft edge: 1.5 to 2 times the resolution in Angstroms."
                )
            if (record.get("params") or {}).get("bfactor") is None and result.get("resolution_A", 0) > 6:
                warnings.append(
                    "The automatic B-factor is a line fit from 10 A to the resolution, which is too short here. "
                    "Post-process again with bfactor=0 or your own value before you use the sharpened map."
                )
            if warnings:
                result["warnings"] = warnings
            if curve is not None and "rlnFourierShellCorrelationCorrected" in curve:
                result["fsc"] = {
                    "resolution_A": [round(float(value), 2) for value in curve.floats("rlnAngstromResolution")],
                    "fsc": [round(float(value), 4) for value in curve.floats("rlnFourierShellCorrelationCorrected")],
                }
            result["map"] = rel("postprocess.mrc")
            result["map_masked"] = rel("postprocess_masked.mrc")
        elif job_type == "MotionCorr":
            motion = dict(record.get("motion") or {})
            written = [entry for entry in motion.pop("micrographs", []) if self._abs(entry["relion"]).is_file()]
            result.update(motion)
            result["micrographs_written"] = len(written)
            result["micrographs_star"] = rel("corrected_micrographs.star")
        elif job_type == "FlexAnalyse":
            result["maps"] = sorted(self._rel(item) for item in path.glob("analyse_component*_bin*.mrc"))
            result["files"] = sorted(self._rel(item) for item in path.iterdir() if item.suffix in (".dat", ".eps", ".star"))
            result["components"] = self._motion_components(path, record)
            result["variance_percent_all"] = self._motion_shares(path)
        elif job_type == "LocalRes":
            result["map"] = rel("relion_locres.mrc")
            result["map_filtered"] = rel("relion_locres_filtered.mrc")
            values = read_map(path / "relion_locres.mrc")[0]
            inside = read_map(self._abs(record["inputs"]["mask"]))[0] > 0.5
            values = values[inside & (values > 0)]
            if values.size:
                low, median, high = (round(float(value), 2) for value in np.percentile(values, [10, 50, 90]))
                result["local_resolution_A"] = {"best_10_percent": low, "median": median, "worst_10_percent": high}
        elif job_type in MAP_OUTPUTS:
            result["map"] = rel(MAP_OUTPUTS[job_type])
        if job_type in PARTICLE_OUTPUTS and job_type != "Export":
            star = self._polished_star(path, record) if job_type == "Polish" else path / PARTICLE_OUTPUTS[job_type]
            if star.is_file():
                result["particles_star"] = self._rel(star)
        if "particles_star" in result and "particles" not in result and job_type != "Export":
            try:
                result["particles"] = len(rstar.read_star(self._abs(result["particles_star"]))["particles"])
            except (rstar.StarError, KeyError):
                pass
        if "fsc" in result:
            curve = result["fsc"]
            below = next((index for index, value in enumerate(curve["fsc"]) if index and value < 0.143), None)
            result["fsc_0143_A"] = curve["resolution_A"][below - 1 if below else -1]
        if record.get("returned"):
            result["cryosparc_jobs"] = record["returned"]
        return result

    # ---------------------------------------------------------------- looking
    def map_stats(self, volume, lowpass_A=None):
        """Density statistics of a map, to choose a mask threshold."""

        data, pixel_size = read_map(self._abs(self._map(volume)))
        if lowpass_A:
            size = data.shape[0]
            frequency = np.fft.fftfreq(size, d=pixel_size)
            radius = np.sqrt(frequency[:, None, None] ** 2 + frequency[None, :, None] ** 2 + frequency[None, None, :] ** 2)
            data = np.fft.ifftn(np.fft.fftn(data) * (radius <= 1.0 / float(lowpass_A))).real
        percentiles = np.percentile(data, [50, 90, 99, 99.9])
        return {
            "box": int(data.shape[0]),
            "pixel_size_A": round(pixel_size, 4),
            "min": float(data.min()),
            "max": float(data.max()),
            "mean": float(data.mean()),
            "std": float(data.std()),
            "percentile_50": float(percentiles[0]),
            "percentile_90": float(percentiles[1]),
            "percentile_99": float(percentiles[2]),
            "percentile_99_9": float(percentiles[3]),
        }

    def compare_maps(self, first, second, mask_radius_fraction=0.4):
        """Compare two maps of the same box: correlation, FSC, sign, and hand.

        Use it after ``rln.reconstruct`` against the CryoSPARC map the
        particles came from. A good conversion gives ``same_hand`` and
        ``same_sign`` True and an FSC that stays high to the resolution the
        particle count allows.
        """

        path_a = self._map(first)
        data_a, pixel_a = read_map(self._abs(path_a))
        path_b = self._matched_map(second, data_a.shape[0], pixel_a)
        data_b, _ = read_map(self._abs(path_b))
        size = data_a.shape[0]
        mask = soft_sphere(size, mask_radius_fraction * size, 5.0)
        curve = fourier_shell_correlation(data_a, data_b, mask)
        mirrored = fourier_shell_correlation(data_a, data_b[:, :, ::-1], mask)

        def correlation(a, b):
            a, b = (a * mask).ravel(), (b * mask).ravel()
            return float(np.corrcoef(a, b)[0, 1])

        low_shells = slice(1, max(3, int(size * pixel_a / 15.0)))
        mid_shells = slice(max(3, int(size * pixel_a / 15.0)), max(4, int(size * pixel_a / 8.0)) + 1)
        result = {
            "correlation": round(correlation(data_a, data_b), 3),
            "fsc_05_A": resolution_at(np.abs(curve), 0.5, size, pixel_a),
            "same_sign": bool(np.mean(curve[low_shells]) > 0),
            "same_hand": bool(np.mean(np.abs(curve[mid_shells])) >= np.mean(np.abs(mirrored[mid_shells]))),
            "fsc": {
                f"{resolution:g}A": round(float(curve[min(len(curve) - 1, int(round(size * pixel_a / resolution)))]), 3)
                for resolution in (30, 20, 15, 10, 8, 6, 5, 4, 3.5, 3)
                if size * pixel_a / resolution <= len(curve) - 1
            },
            "maps": [path_a, path_b],
        }
        return result

    def render_map(self, volume, out=None, title=None):
        """Write a PNG of a map (central slices and projections along X, Y, Z) for view_image."""

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        path = self._map(volume)
        data, pixel_size = read_map(self._abs(path))
        size = data.shape[0]
        figure, axes = plt.subplots(2, 3, figsize=(9, 6.2))
        for column, axis_name in enumerate(("Z", "Y", "X")):
            central = np.take(data, size // 2, axis=column)
            projection = data.sum(axis=column)
            for row, (image, label) in enumerate(((central, "central slice"), (projection, "projection"))):
                axes[row, column].imshow(image, cmap="gray", origin="lower")
                axes[row, column].set_title(f"{label} along {axis_name}", fontsize=9)
                axes[row, column].axis("off")
        figure.suptitle(title or f"{path}  ({size} px, {pixel_size:.3f} A/px)", fontsize=10)
        figure.tight_layout()
        if out:
            target = Path(out)
        elif Path(path).is_absolute():
            target = self.root / MAPS_DIR / f"{Path(path).stem}.png"
        else:
            target = self._abs(path).with_suffix(".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(target, dpi=130)
        plt.close(figure)
        return str(target)

    def render_fsc(self, job, out=None):
        """Write a PNG of the FSC curve of a refine3d or postprocess job for view_image."""

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        result = self.result(job)
        if "fsc" not in result:
            raise RelionError(f"{result['id']} has no FSC curve.")
        resolution = np.array(result["fsc"]["resolution_A"], dtype=float)
        values = np.array(result["fsc"]["fsc"], dtype=float)
        valid = resolution > 0
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.plot(1.0 / resolution[valid], values[valid], color="black")
        axis.axhline(0.143, color="gray", linestyle="--", linewidth=0.8)
        ticks = [tick for tick in (20, 10, 6, 4, 3, 2.5, 2) if 1.0 / tick <= (1.0 / resolution[valid]).max()]
        axis.set_xticks([1.0 / tick for tick in ticks])
        axis.set_xticklabels([f"{tick:g}" for tick in ticks])
        axis.set_xlabel("Resolution (A)")
        axis.set_ylabel("FSC")
        axis.set_ylim(-0.05, 1.02)
        axis.set_title(f"{result['id']}  {result.get('title', '')}", fontsize=10)
        figure.tight_layout()
        _job_id_, path, _record = self._record(job)
        target = Path(out) if out else path / "fsc.png"
        figure.savefig(target, dpi=130)
        plt.close(figure)
        return str(target)

    # ------------------------------------------------------ back to CryoSPARC
    def _export_of(self, record):
        export_id = (record.get("lineage") or {}).get("export")
        if not export_id:
            return None
        export = dict(runner.read_record(runner.job_dir(self.root, export_id)).get("export") or {})
        export["id"] = export_id
        return export

    def _rows_in_export(self, star, export):
        exported = rstar.read_star(self._abs(f"{export['id']}/{EXPORT_STAR}"))["particles"].strings("rlnImageName")
        return rstar.match_rows(star["particles"].strings("rlnImageName").tolist(), exported.tolist())

    @staticmethod
    def _poses_only(lineage):
        """True when RELION changed only poses and classes: the images and CTF values are CryoSPARC's."""

        return lineage.get("images") == "cryosparc" and not lineage.get("ctf") and not lineage.get("expanded")

    def _volume_dataset(self, external, name, files):
        """The one-row dataset of a declared volume output, with the fields of each map file."""

        dataset = external.alloc_output(name, 1)
        present = set(dataset.fields())
        missing = [
            spec
            for slot in files
            for spec in ((f"{slot}/path", "O"), (f"{slot}/shape", "<u4", (3,)), (f"{slot}/psize_A", "<f4"))
            if spec[0] not in present
        ]
        if missing:
            dataset.add_fields(missing)
        return dataset

    def _fill_volume(self, external, name, files, dataset):
        """Copy the map files into the External job folder and save the volume output."""

        job_uid = str(external.uid)
        for slot, source in files.items():
            source_path = self._abs(source)
            header = map_header(source_path)
            target = f"relion_{name}_{slot}.mrc"
            external.upload(target, str(source_path), overwrite=True)
            dataset[f"{slot}/path"] = [f"{job_uid}/{target}"]
            dataset[f"{slot}/shape"] = np.array([header["shape"]], dtype=np.uint32)
            dataset[f"{slot}/psize_A"] = np.array([header["pixel_size_A"]], dtype=np.float32)
        external.save_output(name, dataset)

    def _particle_dataset(self, external, name, star, export, rows, source_data, with_class):
        """The original CryoSPARC particles of ``rows`` with RELION's poses in ``alignments3D``."""

        uids = np.load(self._abs(f"{export['id']}/{EXPORT_UIDS}"))[rows]
        dataset = external.alloc_output(name, uids)
        fields = set(dataset.fields())
        for required in ("alignments3D/pose", "alignments3D/shift", "alignments3D/psize_A"):
            if required not in fields:
                raise RelionError(f"CryoSPARC gave the External job no {required} field for output {name}.")
        # Start from CryoSPARC's own alignment values (per-particle scale and statistics).
        source_fields = set(rstar.field_names(source_data))
        source_uids = np.asarray(source_data["uid"])
        order = np.argsort(source_uids, kind="stable")
        positions = order[np.searchsorted(source_uids[order], uids)]
        if not np.array_equal(source_uids[positions], uids):
            raise RelionError(f"{export['job_uid']} {export['output']} no longer holds the exported particles.")
        for field in sorted(fields & source_fields):
            if field.startswith("alignments3D/"):
                dataset[field] = np.asarray(source_data[field])[positions]
        ones = ("alignments3D/alpha", "alignments3D/alpha_min", "alignments3D/class_posterior", "alignments3D/class_ess")
        for field in ones:
            if field in fields and field not in source_fields:
                dataset[field] = np.ones(len(uids), dtype=np.float32)
        alignments = rstar.star_alignments(star, pixel_size_A=export["pixel_size_A"])
        dataset["alignments3D/pose"] = alignments["pose"]
        dataset["alignments3D/shift"] = alignments["shift"]
        dataset["alignments3D/psize_A"] = alignments["psize_A"]
        if "split" in alignments and "alignments3D/split" in fields:
            dataset["alignments3D/split"] = alignments["split"]
        if "alignments3D/class" in fields:
            classes = alignments.get("class") if with_class else None
            dataset["alignments3D/class"] = classes if classes is not None else np.zeros(len(uids), dtype=np.uint32)
        if "alignments3D/class_posterior" in fields:
            dataset["alignments3D/class_posterior"] = np.ones(len(uids), dtype=np.float32)
        return dataset

    def _import_particles(self, star, title):
        imported = self.csw.import_particle_stack(
            particle_meta_path=str(self._abs(star)), particle_data_path=str(self.root), title=title
        )
        uid = str(imported.uid)
        return {
            "job_uid": uid,
            "kind": "import_particle_stack",
            "queued": False,
            "next": f"csw.queue_and_wait(csw.find_job('{uid}')); its imported_particles output holds the RELION particles.",
        }

    def _import_volumes(self, volumes, heading):
        imported = []
        for name, files, title in volumes:
            slot = "mask" if "mask" in files else "map"
            arguments = {"volume_blob_path": str(self._abs(files[slot])), "title": f"{heading}: {title}"}
            try:
                job = self.csw.import_volume(**arguments, **({"volume_type": "mask"} if slot == "mask" else {}))
            except Exception:
                if slot != "mask":
                    raise
                job = self.csw.import_volume(**arguments)
            imported.append({"job_uid": str(job.uid), "kind": "import_volumes", "queued": False, "volume": name})
        return imported

    def to_cryosparc(self, job, title=None, import_volumes=False):
        """Bring the result of a RELION job into the CryoSPARC workspace of this session.

        - Maps and masks (``refine3d``, ``class3d``, ``multibody``,
          ``postprocess``, ``mask_create``, ``reconstruct``) arrive as volume
          outputs of one External job. The files are copied into its folder.
        - Poses and classes (``refine3d``, ``class3d``, ``select_classes``)
          arrive in the same External job as particle outputs: the original
          CryoSPARC particles with RELION's poses, one output per class for a
          classification. They keep every other CryoSPARC result of the
          particles and connect to any CryoSPARC job.
        - Particles whose images or CTF values RELION changed (``polish``,
          ``particle_subtract``, ``ctf_refine``, and jobs that follow them)
          arrive as an Import Particle Stack job that reads RELION's STAR
          file. It is created, not queued; run it with ``csw.queue_and_wait``.

        ``import_volumes=True`` brings maps in as Import 3D Volumes jobs
        (created, not queued) and no External job; this is also what happens
        when CryoSPARC rejects the External job. Returns the CryoSPARC job
        UIDs and output names.
        """

        job_id, path, record = self._completed(job, "the return to CryoSPARC")
        job_type = record.get("type")
        lineage = record.get("lineage") or {}
        result = self.result(job_id)
        heading = title or f"RELION {record.get('title') or job_type} ({job_id})"
        description = (
            f"Result of RELION job {job_id} in {self.root}. The exact commands are in {path / runner.JOB_SCRIPT}."
        )

        # What this job has to give: (output name, {slot: file}, title) and
        # (output name, STAR blocks, rows of the export, title, keep classes).
        volumes: list[tuple[str, dict[str, str], str]] = []
        particle_sets: list[tuple[str, dict[str, Any], np.ndarray, str, bool]] = []
        particles_star = None
        if job_type == "Refine3D":
            files = {"map": result["map"], "map_half_A": result["half_maps"][0], "map_half_B": result["half_maps"][1]}
            if record.get("inputs", {}).get("mask"):
                files["mask_refine"] = record["inputs"]["mask"]
            volumes.append(("volume", files, "RELION refined map"))
            particles_star = result["particles_star"]
        elif job_type == "Class3D":
            for row in result.get("class_table", []):
                volumes.append((f"volume_class_{row['class']}", {"map": row["map"]}, f"Class {row['class']} map"))
            particles_star = result["particles_star"]
        elif job_type == "Select":
            particles_star = result["particles_star"]
        elif job_type == "MultiBody":
            halves = result.get("half_maps", [])
            for index, body_map in enumerate(result.get("maps", []), start=1):
                files = {"map": body_map}
                pair = [half for half in halves if f"_body{index:03d}_" in half]
                if len(pair) == 2:
                    files["map_half_A"], files["map_half_B"] = pair
                volumes.append((f"volume_body_{index}", files, f"Body {index} map"))
        elif job_type == "PostProcess":
            volumes.append(("volume", {"map": result["map"]}, "RELION post-processed map"))
        elif job_type == "MaskCreate":
            volumes.append(("mask", {"mask": result["map"]}, "RELION mask"))
        elif job_type == "Reconstruct":
            volumes.append(("volume", {"map": result["map"]}, "RELION reconstruction"))
        elif job_type in NEW_IMAGE_TYPES or job_type == "CtfRefine":
            particles_star = result["particles_star"]
        else:
            raise RelionError(f"A {job_type} job has no result that CryoSPARC can hold.")

        returned: list[dict[str, Any]] = []
        export = self._export_of(record)
        if particles_star and not (export and self._poses_only(lineage)):
            # The images or the CTF values are RELION's: CryoSPARC reads them from the STAR file.
            returned.append(self._import_particles(particles_star, heading))
        elif particles_star:
            star = rstar.read_star(self._abs(particles_star))
            rows = self._rows_in_export(star, export)
            if job_type == "Class3D":
                numbers = star["particles"].ints("rlnClassNumber")
                for row in result.get("class_table", []):
                    members = numbers == row["class"]
                    if members.any():
                        subset = {"optics": star["optics"], "particles": star["particles"].select(members)}
                        particle_sets.append(
                            (f"particles_class_{row['class']}", subset, rows[members], f"Class {row['class']} particles", False)
                        )
            else:
                titles = {"Refine3D": "Particles with RELION poses", "Select": "Selected particles"}
                particle_sets.append(("particles", star, rows, titles[job_type], False))

        if import_volumes and volumes:
            returned.extend(self._import_volumes(volumes, heading))
            volumes = []
        if volumes or particle_sets:
            try:
                returned.append(self._external_return(heading, description, volumes, particle_sets, export, result, job_id))
            except Exception as exc:
                if not volumes or import_volumes:
                    raise
                # CryoSPARC did not take the External job: import the maps instead.
                fallback = self._import_volumes(volumes, heading)
                for item in fallback:
                    item["note"] = f"{exc} This Import 3D Volumes job holds the map instead."
                returned.extend(fallback)
                if particle_sets:
                    returned.append(self._import_particles(particles_star, heading))
        record.setdefault("returned", []).extend(returned)
        runner.write_record(path, record)
        return returned[0] if len(returned) == 1 else {"jobs": returned}

    def _external_return(self, heading, description, volumes, particle_sets, export, result, job_id):
        """One External job with the given volume and particle outputs."""

        project_uid = self.csw.project.model.uid
        workspace_uid = self.csw.workspace.model.uid
        external = self.csw.cs.create_external_job(project_uid, workspace_uid, title=heading, desc=description)
        try:
            return self._fill_external(external, volumes, particle_sets, export, result, job_id)
        except Exception as exc:
            raise RelionError(f"External job {external.uid} did not take the result: {exc}") from exc

    def _fill_external(self, external, volumes, particle_sets, export, result, job_id):
        # Inputs and outputs are declared while the job is building; data is saved while it runs.
        source_data = None
        if particle_sets:
            external.connect("particles", export["job_uid"], export["output"], slots=["blob"])
            source_data = self._cs_source(export["job_uid"], export["output"])[0].load_output(export["output"])
        for name, files, title in volumes:
            output_type = "mask" if list(files) == ["mask"] else "volume"
            external.add_output(
                output_type, name=name, slots=[{"name": slot, "dtype": "blob"} for slot in files], title=title
            )
        for name, _star, _rows, title, _with_class in particle_sets:
            external.add_output("particle", name=name, slots=["alignments3D"], passthrough="particles", title=title)
        volume_data = [(name, files, self._volume_dataset(external, name, files)) for name, files, _title in volumes]
        particle_data = [
            (name, self._particle_dataset(external, name, star, export, rows, source_data, with_class))
            for name, star, rows, _title, with_class in particle_sets
        ]
        with external.run():
            for name, files, dataset in volume_data:
                self._fill_volume(external, name, files, dataset)
            for name, dataset in particle_data:
                external.save_output(name, dataset)
            lines = [f"RELION job {job_id}: {result.get('title', '')}"]
            for key in ("resolution_A", "fsc_0143_A", "bfactor", "particles"):
                if result.get(key) is not None:
                    lines.append(f"{key}: {result[key]}")
            for row in result.get("class_table", []):
                lines.append(
                    f"class {row['class']}: {row.get('particles', '?')} particles, "
                    f"{100 * row.get('fraction', 0):.1f}%, {row.get('resolution_A', '?')} A"
                )
            external.log("\n".join(lines))
        return {
            "job_uid": str(external.uid),
            "kind": "external",
            "outputs": [name for name, _files, _dataset in volume_data] + [name for name, _dataset in particle_data],
        }


def relion_root(project_dir, settings):
    """The RELION folder of a CryoSPARC project."""

    workdir = str((settings or {}).get("workdir") or "").strip()
    project_dir = Path(project_dir)
    if workdir:
        return Path(workdir).expanduser() / project_dir.name
    return project_dir / "relion"


def connect_relion(csw, environ=None, session_id=None):
    """The ``rln`` object for the project that ``csw`` is bound to."""

    settings = runner.settings_from_env(os.environ if environ is None else environ)
    # cryosparc-tools 5.1 has the folder as a value; earlier versions have a method.
    directory = csw.project.dir
    project_dir = Path(str(directory if isinstance(directory, (str, os.PathLike)) else directory()))
    return RelionWorkflow(csw, relion_root(project_dir, settings), project_dir, settings, session_id=session_id)


# The strategy rules in this help come from the RELION 5 source and tutorial, Scheres 2016
# (Methods Enzymol. 579), Bai 2015 (eLife 11182), Nakane 2018 (eLife 36861), Herzik 2019
# (Nat. Commun., particles below 100 kDa), Zivanov 2018 to 2020 (CTF refinement and polishing),
# Kimanius 2024 (Nat. Methods, Blush), and from the live runs of this integration.
RELION_HELP = """
RELION is available beside CryoSPARC through `rln` (a `RelionWorkflow`).

How it fits together
- CryoSPARC stays the record of the session. Take particles and maps out of a
  CryoSPARC job, run RELION jobs on them, and bring the result back with
  `rln.to_cryosparc(job)`, so every result you keep is a CryoSPARC job.
- RELION work is in `rln.root`, a `relion` folder for this project. A job has a
  folder such as `Refine3D/job004` with `run.sh` (the exact commands),
  `run.out`, and `run.err`. Paths that `rln` returns are relative to
  `rln.root`; pass them back as they are.
- A job method starts the job and returns a summary dict with `id` and
  `status`. Short jobs wait by default (`wait=True`); long jobs return at once.
  Wait for a long job with
  `run_and_wait(code="print(rln.status(job))", condition="rln.done(job)", poll_seconds=30)`.
  `rln.done(job)` is True for `completed`, `failed`, and `killed`; always read
  the status afterwards. A failed job has `log_tail` in its status.
- RELION jobs keep running when the agent stops. After a resume or a context
  compaction, `rln.jobs()` lists them with their state.
- CryoSPARC's scheduler does not see RELION. `rln` refuses to start a GPU job
  while a CryoSPARC job of this workspace is queued or running, and it picks
  GPUs with enough free memory. Do not queue a CryoSPARC GPU job while a RELION
  GPU job runs. If no GPU is free, wait and try again.
- The one/few-jobs rule holds for RELION jobs too: start one, inspect it, then
  decide the next.

When RELION is worth a job
Do the standard workflow in CryoSPARC first. A RELION job is a branch from a
good CryoSPARC result (clean particles, a refined map), for a limit that RELION
addresses. Find the symptom, then read the strategy below.
- Small particle (below about 150 kDa), low signal, or a streaky map that
  stops improving: Blush refinement.
- One region is weak, blurred, or bound in only some particles, and it is too
  small to align by itself: focused classification without alignment.
- A symmetric complex where a feature can differ between the subunits:
  symmetry expansion, then focused classification.
- Large rigid parts that move against each other: multi-body refinement.
- One large rigid part of a flexible complex: signal subtraction, then a
  focused refinement.
- A map better than about 4 A that CryoSPARC's CTF and motion refinement did
  not improve further: CTF refinement, then Bayesian polishing. Do it last.

Looking around
- `rln.info(refresh=False)`: RELION version, whether Blush and MPI are
  available, GPUs with free memory, and the folders. Call it once first.
- `rln.jobs(limit=30)`, `rln.status(job, log_lines=0)`, `rln.done(job)`,
  `rln.wait(job)`, `rln.log_tail(job, lines=60)`, `rln.kill(job)`.
- `rln.result(job)`: files, particle counts, resolution, class sizes, and the
  FSC curve of a completed job. A refinement also has `pose_certainty`.
- `rln.render_map(map)` and `rln.render_fsc(job)` write a PNG and return its
  path; look at it with the view_image tool.
- `rln.map_stats(map, lowpass_A=None)`: density statistics for a mask threshold.
- `rln.program_help(program, search=None)`: the options of a RELION program.

CryoSPARC to RELION
- `rln.export_particles(particles, output="particles", normalize=True)`:
  `particles` is a CryoSPARC job, a UID such as "J33", or `csw.out(job, name)`.
  Export a cleaned, refined particle set, not raw picks: poses, shifts, CTF
  values, and half-sets come along. With `normalize=True` RELION writes its own
  normalised copy of these particles (2 bytes for each pixel);
  `normalize=False` reads the CryoSPARC stacks in place. Read the
  `notes` in the result: CryoSPARC's refined beam tilt, trefoil, and
  anisotropic magnification do not always carry over, and `rln.ctf_refine` can
  estimate them again. To work at a smaller box, downsample in CryoSPARC first.
- A map or mask argument of any `rln` method takes a path, a RELION job, or a
  CryoSPARC output such as `csw.out("J33", "volume")`. A CryoSPARC map is
  resampled to the particle box when needed. For a specific result inside an
  output use `rln.export_volume(job, output="volume", slot="mask_refine")`
  (slots: map, map_sharp, map_half_A, map_half_B, mask_refine, mask_fsc, mask).
- Check every export once before a long job:
  `rec = rln.reconstruct(export, symmetry="D2")`, then
  `rln.compare_maps(rec, csw.out("J33", "volume"))`. `same_sign` and
  `same_hand` must be True and the FSC must stay high to the resolution that
  the particle count allows. If `same_sign` is False, export again with
  `invert_contrast=True`.
- Symmetry names are RELION's (C1, C2, D2, T, O, I1, ...). C and D groups use
  the same axes in both programs; check higher groups with the reconstruction.

RELION jobs
- `rln.refine3d(particles, reference, particle_diameter_A=..., mask=None,
  symmetry="C1", local=None, blush=False, gpus=1, mpi=3, threads=6)`:
  gold-standard auto-refinement. `local=True` (the default for particles with
  poses) starts from the current poses with 1.8 degree local searches;
  `local=False` searches all orientations from a 40 A reference. With a `mask`
  the FSC during refinement is taken inside it. `blush=True` turns on Blush
  (RELION 5). A Blush job always needs a GPU (`gpus=1` or more), also in
  `rln.class3d` and `rln.multibody`.
- `rln.class3d(particles, reference, particle_diameter_A=..., classes=4,
  mask=None, align=False, tau=4, max_resolution_A=None, iterations=25)`:
  3D classification. The default keeps the poses fixed and runs on CPUs
  (`mpi`, `threads`). `align=True` also searches orientations on GPUs;
  `local_sigma_deg` limits that search to the current poses.
  `rln.select_classes(job, [1, 3])` keeps classes for further jobs.
- `rln.symmetry_expand(particles, "C2")`: one row for each symmetry copy of
  each particle.
- `rln.mask_create(map, threshold=..., lowpass_A=15, extend_px=3,
  soft_edge_px=6, within=None)` and `rln.sphere_mask(like, center_A=(x, y, z),
  radius_A=..., soft_edge_A=12)` make masks. A mask must have the box and
  pixel size of the particles. A mask for an FSC needs a soft edge of 1.5 to
  2 times the resolution of the map in Angstroms (`soft_edge_px` = that width
  / pixel size): 6 pixels fit a 3 A map, not an 8 A map. In the 80 kDa test,
  edges of 5.5 and 8 A gave a mask warning and 8.5 and 7.9 A for half-maps
  that gave 6.8 A with a 12 A edge.
- `rln.postprocess(refine_job, mask=..., randomize_at_A=None)`: masked FSC,
  resolution, and a sharpened map. The result has `randomized_from_A`, where
  the phase randomisation of the mask correction starts; RELION takes it from
  each refinement. To compare two refinements, post-process both with the
  same mask and the same `randomize_at_A` (the larger of the two values).
  For a multi-body job give `body=N`; the mask is then that body's mask.
  The B-factor is automatic, from a line fit between 10 A and the resolution.
  For a map worse than about 6 A that fit is too short (one 8.5 A map got
  -1995): give `bfactor=0` for no sharpening, or your own value. Read
  `warnings` in the result.
- `rln.local_resolution(refine_job, postprocess_job)`: a local resolution map
  and the best, median, and worst local resolution inside the mask (CPU).
- `rln.ctf_refine(refine_job, postprocess_job, defocus="particle",
  astigmatism="micrograph", beamtilt=False, trefoil=False, fourth_order=False,
  anisotropic_magnification=False)`: fit anisotropic magnification alone,
  in a job of its own. Refine again afterwards.
- Bayesian polishing needs RELION's own motion correction of the movies:
  `mc = rln.motion_correct(csw.out("J4", "micrographs"), particles=export)`
  (CPU, long), then `rln.check_micrograph_orientation(mc)`, then
  `rln.polish(refine_job, postprocess_job, mc)` (CPU, long). The check must
  give `identity` or `flip_y` (RELION reads TIFF movies with the rows in
  reverse order; `rln.polish` allows for it and returns the polished
  particles the way CryoSPARC sees them). If the check result has a
  `gain_note`, run the motion correction again as the note says.
  `refine_job` is a `rln.refine3d` job of these particles. Polishing needs
  much memory (tens of GB for each MPI process with a large box): the job
  starts fewer processes than `mpi` when the free memory does not hold them,
  and says so in `note`.
- `rln.multibody(refine_job, [mask1, mask2, ...], sigma_angles_deg=10,
  sigma_offset_px=2, relative_to=None, blush=False)`: multi-body refinement,
  continued from a `rln.refine3d` job. `rln.flex_analyse(multibody_job,
  components=3)` describes the motions, and `rln.select_by_motion(flex_job,
  component, minimum=None, maximum=None)` keeps the particles of one range.
- `rln.particle_subtract(refine_job, mask, recenter=True, new_box=None)`:
  keep only the masked part of each particle image.
- `rln.run(program, args, job_type="Custom", gpus=0, mpi=1)`: any other RELION
  program as a job. `{job}` in an argument is the job folder.

Strategy: small particles and low signal (Blush)
- Blush helps where a plain refinement fits noise: published cases are a
  40 kDa complex that gave no usable map without it, and small membrane
  proteins that went from 3.8 to 3.4 A. High-signal data does not need it.
- First run `rln.refine3d(export, reference, blush=True)` from the CryoSPARC
  poses. In a test of this integration (80 kDa dimer, 33,000 particles, 7 A)
  it removed most of the radial streaks of the plain map and raised the FSC
  from 9.5 to 7.2 A, with about the same final resolution. If the poses themselves
  are in doubt (low `pose_certainty`, streaks that stay), run it again with
  `local=False`.
- Leave T at 1 in a refinement: a higher `--tau2_fudge` inflates the
  resolution. Give a `mask` when the protein fills little of the box. A masked
  refinement needs about 150 kDa or more inside the mask to align.
- The final map of a Blush refinement is not denoised, so post-process it as
  usual. The class maps of a Blush classification are denoised: a clean class
  map is not evidence by itself.
- Blush lowers the risk of invented density and does not remove it. Confirm a
  gain with the masked FSC, with features that fit the known structure, and
  with `rln.compare_maps` against the CryoSPARC map.
- `pose_certainty` in the result of a refinement:
  `median_best_pose_probability` near zero and many `median_significant_poses`
  mean that the images do not fix the poses. More refinement does not help
  then; clean the particles, use Blush, or stop at this resolution. (The
  80 kDa test above gave 0.10 and 27 poses at 8 A.)
- Preferred orientation: Blush helps most together with fewer particles of
  the dominant views. Remove part of the dominant views in CryoSPARC
  (Rebalance Orientations) before the export, and check the orientation
  diagnostics of the returned result there.

Strategy: a weak or partly occupied region (focused classification)
- Make a soft mask on the region alone, with a soft edge of 5 to 12 A:
  `rln.sphere_mask`, or a mask that follows the density inside a sphere,
  `rln.mask_create(map, threshold=..., within=sphere)`.
- `rln.class3d(particles, reference, mask=focus, align=False, classes=K,
  tau=T, max_resolution_A=10)`. The poses stay fixed, so the region can be
  small (30 kDa has worked).
- K: 5,000 particles or more for each class on average, seldom more than 8.
  Small sets take 2 to 6 classes.
- T: 4 is for whole particles with alignment. With a focus mask use 10 to 40,
  higher for a smaller region (published: 8 to 20 for 64 to 82 kDa proteins,
  40 to 80 for a small domain). Streaky class maps mean that T is too high.
  Try two or three values, one job at a time.
- `max_resolution_A` of 7 to 15 keeps noise out of the comparison.
- Classification has no convergence test. `changed_class_last_iteration` in
  the result is the fraction of the particles that changed class in the last
  iteration. It must be below about 0.05; if not, run more iterations.
- Keep a result only if the classes differ inside the mask in a way that
  makes structural sense (a feature is there or not, a domain is in another
  place). Classes that differ in the direction of their streaks have sorted
  views, not states. Run it once more with another K: real classes come back.
- Then `rln.select_classes`, `rln.to_cryosparc`, and refine each kept class
  by itself, in CryoSPARC or with `rln.refine3d(selection, ..., local=True)`.

Strategy: a symmetric complex with a feature that differs between subunits
- The poses must come from a refinement with that symmetry (the CryoSPARC
  job, or `rln.refine3d(..., symmetry="C2")`).
- `expanded = rln.symmetry_expand(particles, "C2")`, then a focused
  classification as above with a mask on ONE subunit and `symmetry="C1"`.
- Refine a kept class with `rln.refine3d(selection, reference, symmetry="C1",
  local=True, mask=...)`. Expanded particles allow only fixed poses or local
  searches and only C1; `rln` refuses other settings, because the copies of
  one image could take the same orientation. The copies stay in one half-set,
  so the FSC stays honest.
- Expanded particles return to CryoSPARC as an import with the copies. For a
  final symmetric map use the particles before the expansion.

Strategy: rigid parts that move (multi-body refinement)
- Use it when every particle holds the same complex and whole parts move as
  rigid bodies: `rln.local_resolution` shows one part much worse than the
  other. A domain that changes inside, or separate states, need
  classification instead.
- Each body needs about 150 kDa to align by itself; 100 to 150 kDa is
  marginal, and `blush=True` helps small bodies most. Use a focused
  classification for a smaller part.
- Use 2 to 4 bodies. Make each mask from the consensus map with
  `rln.mask_create(consensus, threshold=..., within=sphere, lowpass_A=15)`
  and `extend_px` and `soft_edge_px` that give about 15 A and 1.5 to 2 times
  the consensus resolution (8 A or more). Look at each mask with
  `rln.render_map`. Masks may overlap a little at the interface. Give the
  largest, most stable body first. By default every body rotates against
  body 1, and body 1 against body 2.
- Priors: 10 degrees and 2 pixels for a stable body, 15 and 3, and up to 20
  and 5 for the most mobile one (one value, or a list with one for each
  body). Values in that range change the resolution little; do not sweep.
- The consensus is a `rln.refine3d` job of these particles, and its files
  must still be there. The run takes 3 to 4 times as long as the consensus.
- Afterwards post-process each body (`rln.postprocess(job, body=N)`) and
  report a resolution for each body. Keep the body maps apart: a joined map
  is wrong at the interfaces. To know if a body gained, post-process the
  consensus with the same mask, `randomize_at_A`, and `bfactor`, and compare
  the FSC curves. Compare like with like: for a consensus that used Blush,
  run the multi-body refinement with `blush=True` also.
- `flex = rln.flex_analyse(job)`, then `rln.result(flex)`:
  `variance_percent_all` has the share of each component (6 for each body).
  A real motion holds much more than the even share. (The test above gave
  15.7, 14.9, 13.7, 12.8, and 12.0 % for the first five of 12: no main
  motion.) In `components`, a histogram with one peak is continuous motion,
  and there is nothing to split. Two peaks
  (`bimodality` above about 0.55) are two states: take each side with
  `rln.select_by_motion` and refine it by itself.
- When it fails: a log warning that the FSC went below 0.5 and came back
  means masks that are too tight. A body that the log says stays fixed has
  too little signal: try `blush=True`, or a subtraction and focused refinement.
  Bodies that end in the same place need smaller priors.

Strategy: one large part (signal subtraction and focused refinement)
- `sub = rln.particle_subtract(refine_job, keep_mask, new_box=...)`: the mask
  is the part to KEEP, and the images are centred on it. The part needs about
  100 to 150 kDa.
- The old map and masks do not fit the new images.
  `rec = rln.reconstruct(sub, max_resolution_A=R)`, with R the resolution of
  the consensus, shows whether the subtraction worked (the kept part in the
  centre of the box, the rest gone) and is the new reference; make the new
  mask from it. Without the limit the map is mostly noise. Then
  `rln.refine3d(sub, rec, mask=..., local=True)`.
- This can give a better map of one part than multi-body refinement, with
  more work. Subtracted particles return to CryoSPARC as an import.

Strategy: CTF refinement and polishing
- They need a good map. Per-particle defocus with per-micrograph astigmatism
  needs about 4 A or better; beam tilt 4.5 A, trefoil 3.5 A, fourth-order
  aberrations 3 A. Skip them for a map that is worse.
- Order: the largest error first. Aberrations and anisotropic magnification
  (in separate jobs), then defocus, then `rln.refine3d` again, then polishing,
  then one more CTF refinement and refinement.
- Polishing gains are small for small particles (one 82 kDa case went from
  2.9 to 2.7 A, one 64 kDa case did not change). Polish only a good particle
  set with a good reference.

Judging a RELION result
- Radial streaks or hairy density in the solvent mean overfitting, also when
  the FSC looks good. A resolution number that is better than the map looks
  is not to be trusted.
- `phase_randomized_fsc` in the result of `rln.postprocess` is what the mask
  alone adds to the FSC at the reported resolution. It must be near zero
  (RELION warns above 0.1, and the result then has `warnings`); if not, give
  the mask a wider soft edge. Report the resolution with a mask around the
  whole complex.
- Compare the whole FSC curves of two results (`rln.result(job)["fsc"]`), not
  only the 0.143 values: a noisy end of a curve moves that value by 1 A.
- Keep the result that the evidence supports (masked FSC, map features, and
  an orientation check in CryoSPARC), and say in the final report which
  program made each result.

RELION to CryoSPARC
- `rln.to_cryosparc(job)`: maps and pose or class results arrive as an External
  job in this session's workspace, with `volume...` outputs and particle
  outputs (`particles`, or `particles_class_N`) that hold the original
  CryoSPARC particles with RELION's poses and connect to any CryoSPARC job.
  Read the returned `job_uid` and `outputs`, then check the job with
  `csw.job_summary` before you connect it.
- Particles whose images or CTF values RELION changed (polished, subtracted,
  CTF-refined, symmetry-expanded, and every job after those) arrive as an
  Import Particle Stack job instead. It is created, not queued: run it with
  `csw.queue_and_wait`, then run one Homogeneous Reconstruction Only job on
  `imported_particles` and look at the map, to confirm the data sign and the
  poses before you go on.
- `rln.to_cryosparc(job, import_volumes=True)` brings maps in as Import 3D
  Volumes jobs. `rln` does this by itself when CryoSPARC rejects the External
  job; the result then has a `note`.
- Report RELION resolutions as RELION's (FSC 0.143 from `rln.postprocess`), and
  name the program when you compare numbers between the two programs.
""".strip()
