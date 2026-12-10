"""VESPER map-to-map search, with rigid transforms applied to atomic models.

VESPER is part of the compiled CryoPilot program. Each fit runs in a process of its own
(vesper_fit.py), with VESPER's original method and DOT score (mode "V").
A pose places a point x of the simulated model map at M x + t in physical angstrom
coordinates, and the model was simulated in its own coordinates, so the same transform
moves the model: target_xyz = M @ source_xyz + t.
"""
from __future__ import annotations

import json
import hashlib
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import gemmi
import numpy as np

from map_utils import read_mrc, resample_to_1a, write_mrc


FIT_SCRIPT = Path(__file__).resolve().with_name("vesper_fit.py")
FIT_TIMEOUT_SECONDS = 1800


def _run_fit_script(arguments: list[str], timeout: float) -> dict:
    # sys.executable is this Python, or the CryoPilot program itself, which runs the
    # compiled script when given its path (packaging/cryopilot.py).
    try:
        completed = subprocess.run([sys.executable, str(FIT_SCRIPT), *arguments], capture_output=True, text=True,
                                   timeout=timeout, stdin=subprocess.DEVNULL, start_new_session=True, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"VESPER did not finish within {timeout:.0f} s.") from exc
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    try:
        result = json.loads(lines[-1]) if lines else None
    except ValueError:
        result = None
    if not isinstance(result, dict):
        output = (completed.stdout + completed.stderr).strip()[-2000:] or "no output"
        raise RuntimeError(f"VESPER stopped (exit code {completed.returncode}): {output}")
    if result.get("missing"):
        raise RuntimeError(result["error"])
    if not result.get("ok"):
        raise RuntimeError(f"VESPER failed: {result.get('error', 'no reason given')}")
    return result


def describe(found: dict) -> str:
    """Where VESPER computes, from `status()`: the GPUs of its preferred backend, or the CPU."""
    gpus = found.get("gpus") or {}
    # Vulkan also lists software renderers (llvmpipe), which are slower than the CPU backend.
    hardware = {name: sorted({gpu for gpu in gpus.get(name) or [] if "[software]" not in gpu}) for name in ("cuda", "vulkan")}
    if hardware["cuda"]:
        return "CUDA on " + ", ".join(hardware["cuda"])
    if hardware["vulkan"]:
        return "Vulkan on " + ", ".join(hardware["vulkan"])
    if "metal" in found.get("backends", []):
        return "Metal"
    return "CPU (no usable GPU)"


def run_fit(config: dict) -> dict:
    """One VESPER fit, configured as `align` writes it, in a process of its own."""
    config_path = Path(config["output_path"]).with_name("vesper_config.json")
    config_path.write_text(json.dumps(config))
    return _run_fit_script([str(config_path)], FIT_TIMEOUT_SECONDS)


def status() -> dict:
    """The VESPER version and its compute backends, as {"version", "backends", "gpus"}."""
    return _run_fit_script(["--status"], 120)


def parse_fits(result: dict) -> list[dict]:
    fits = []
    for rank, pose in enumerate(result.get("poses") or []):
        rotation = np.asarray(pose["rotation"], dtype=float)
        translation = np.asarray(pose["translation"], dtype=float)
        if rotation.shape != (3, 3) or translation.shape != (3,) or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            raise ValueError("Invalid VESPER physical-coordinate transform.")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
            raise ValueError("Refusing a VESPER transform that changes model chirality.")
        score, zscore = pose.get("score"), pose.get("normalized_score")
        if score is None or not math.isfinite(float(score)):
            continue
        fits.append({"rank": rank, "rotation_translation_matrix": np.column_stack([rotation, translation]).tolist(),
                     "dot_score": float(score),
                     "zscore": float(zscore) if zscore is not None and math.isfinite(float(zscore)) else None})
    if not fits:
        raise RuntimeError("VESPER returned no valid fitted transforms; stale outputs will not be used.")
    return sorted(fits, key=lambda fit: fit["dot_score"], reverse=True)


def transformed_structure(structure, matrix):
    fitted = structure.clone()
    matrix = np.asarray(matrix)
    transform = gemmi.Transform()
    transform.mat.fromlist(matrix[:, :3].tolist())
    transform.vec.fromlist(matrix[:, 3].tolist())
    fitted[0].transform_pos_and_adp(transform)
    return fitted


def align(model: Path, density: Path, destination: Path, *, resolution: float, contour: float,
          candidate_index: int, grid_spacing: float, angular_step: float, top_n: int,
          bandwidth: float, cores: int, simulate, search=run_fit) -> dict:
    """Fit one candidate. `simulate(model, output, resolution)` writes the model's density
    map; `search(config)` runs the VESPER fit and returns its poses."""
    if not all(math.isfinite(v) and v > 0 for v in (resolution, grid_spacing, angular_step, bandwidth)):
        raise ValueError("Resolution, grid spacing, angular step and bandwidth must be finite and positive.")
    if not math.isfinite(contour) or not 0.5 <= grid_spacing <= 10 or not 5 <= angular_step <= 90:
        raise ValueError("Contour must be finite; grid spacing must be 0.5..10 Å and angular step 5..90 degrees.")
    if not 1 <= top_n <= 20 or not 1 <= cores <= 32:
        raise ValueError("top_n must be 1..20; cores must be 1..32.")
    structure = gemmi.read_structure(str(model))
    if not 1 <= candidate_index <= len(structure):
        raise ValueError(f"candidate_index must be 1..{len(structure)}.")
    selected = structure.clone()
    for index in reversed(range(len(selected))):
        if index != candidate_index - 1:
            del selected[index]
    destination.mkdir(parents=True, exist_ok=True)
    # Stage every run in a fresh directory so failed searches cannot return old fits.
    with tempfile.TemporaryDirectory(prefix="vesper_", dir=destination) as temporary:
        work = Path(temporary)
        selected.make_mmcif_document().write_file(str(work / "candidate_input.cif"))
        simulate(work / "candidate_input.cif", work / "model_density.mrc", resolution)
        data, origin, step = read_mrc(density)
        data, origin, step = resample_to_1a(data, origin, step)
        if not np.any(data > contour):
            raise ValueError("No experimental density exceeds the selected contour.")
        write_mrc(work / "map_unified.mrc", data, origin, step)
        settings = {"resolution_A": resolution, "contour": contour, "grid_spacing_A": grid_spacing,
                    "angular_step_degrees": angular_step, "top_n": top_n, "bandwidth": bandwidth, "cores": cores}
        found = search({"map_path": str(work / "map_unified.mrc"),
                        "fit_map_path": str(work / "model_density.mrc"), "output_path": str(work / "vesper.json"),
                        "contour": contour, "grid_spacing": grid_spacing, "angular_step": angular_step,
                        "top_n": top_n, "bandwidth": bandwidth, "cores": cores})
        (work / "vesper.json").write_text(json.dumps(found, indent=2, allow_nan=False))
        fits = parse_fits(found)
        for index, fit in enumerate(fits):
            filename = f"placement_{index:03d}.cif"
            transformed_structure(selected, fit["rotation_translation_matrix"]).make_mmcif_document().write_file(str(work / filename))
            fit["model_path"] = str((destination / filename).resolve())
        shutil.copyfile(work / "placement_000.cif", work / "aligned_model.cif")
        result = {"ok": True, "aligner": "VESPER", "aligner_version": found.get("version"),
                  "method": "VESPER original method, DOT score",
                  "backend": found.get("backend"), "device": found.get("device"),
                  "source_model": str(model), "map_path": str(density), "candidate_index": candidate_index,
                  "source_model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                  "aligned_model": str((destination / "aligned_model.cif").resolve()),
                  "rotation_translation_matrix": fits[0]["rotation_translation_matrix"],
                  "dot_score": fits[0]["dot_score"], "placements": fits,
                  "model_handedness_changed": False, "coordinate_frame": "input map physical coordinates",
                  "settings": settings,
                  "note": "DOT ranks VESPER placements; compare the best DOT score between map hands only when both fits used identical settings."}
        result["result_path"] = str((destination / "fit_result.json").resolve())
        (work / "fit_result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        files = list(work.iterdir())
        if any((destination / path.name).resolve() in (model.resolve(), density.resolve()) for path in files):
            raise ValueError("Alignment outputs must not overwrite input files.")
        for path in files:
            shutil.copyfile(path, destination / path.name)
    return result
