"""Runs VESPER in a process of its own and prints the result as JSON.

    python vesper_fit.py CONFIG.json     one fit, configured as vesper_align.align writes it
    python vesper_fit.py --status        the installed version and its compute backends

VESPER is part of the compiled CryoPilot program, not of source installs: a Python
package with a native core and CUDA, Vulkan, and CPU backends. The modeling agent starts this script, the way it starts the DAQ
script, so a fit that crashes in native code or on the GPU fails as one tool call and
leaves the agent running, and the GPU memory is freed when the fit ends. VESPER
chooses the backend and the GPU itself; VESPER_BACKEND (cuda, vulkan, metal, or cpu)
overrides the backend.

The fit uses VESPER's original method (mode "V") and DOT score. A pose places a point x
of the simulated model map at M x + t.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


MISSING = "VESPER is included in the compiled CryoPilot program, not in source installs."


class Missing(RuntimeError):
    pass


def _vesper():
    try:
        import vesper
    except ImportError as exc:
        raise Missing(MISSING) from exc
    return vesper


def status() -> dict:
    vesper = _vesper()
    from vesper import _core

    backends = [entry.strip().split(" ")[0] for entry in _core.backends().split(",") if entry.strip()]
    # The GPUs each GPU backend can use here: none when the driver or the GPU is missing.
    gpus = {}
    for name in backends:
        if name in ("cuda", "vulkan"):
            try:
                gpus[name] = list(_core.devices(name))
            except Exception:  # A driver that fails to start leaves the other backends usable.
                gpus[name] = []
    return {"ok": True, "version": str(vesper.__version__), "backends": backends, "gpus": gpus}


def fit(config: dict) -> dict:
    vesper = _vesper()

    found = vesper.fit(config["map_path"], config["fit_map_path"], method="original", mode="V",
                            threshold1=float(config["contour"]), threshold2=0.0,
                            voxel_spacing=float(config["grid_spacing"]), angle_spacing=float(config["angular_step"]),
                            top_n=int(config["top_n"]), bandwidth=float(config["bandwidth"]),
                            threads=int(config["cores"]), quiet=True)
    mean, std = (float(value) for value in found.preliminary)
    poses = []
    for matrix, shift, score in zip(found.matrices, found.translations, found.scores):
        score = float(score)
        poses.append({"rotation": [[float(v) for v in row] for row in matrix],
                      "translation": [float(v) for v in shift], "score": score,
                      "normalized_score": (score - mean) / std if std > 0 else None})
    return {"ok": True, "version": str(vesper.__version__), "backend": found.backend,
            "device": found.device, "rotations": int(found.rotations), "poses": poses}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv == ["--status"]:
            result = status()
        elif len(argv) == 1:
            result = fit(json.loads(Path(argv[0]).read_text()))
        else:
            raise ValueError("usage: vesper_fit.py CONFIG.json | --status")
    except Missing as exc:
        result = {"ok": False, "missing": True, "error": str(exc)}
    except Exception as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
