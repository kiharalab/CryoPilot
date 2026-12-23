"""Entry point of the packaged CryoPilot executable.

The executable is the web server, and it also stands in for the Python
interpreter the server uses to start agent processes. The server launches
``<executable> .../reconstruction_driver.py ...`` exactly as it would launch
``python .../reconstruction_driver.py ...`` from source; given the path of a
known script as its first argument, the executable runs that script's
compiled module instead of reading the file.

The Linux build is one file: a short launcher that unpacks this program
into a cache folder on first start and then runs it (packaging/launcher.sh).
The programs shipped with it (ripgrep) are added to the end of PATH.

    cryopilot [--port 8790] [--host 127.0.0.1] [--no-open]
    cryopilot reconstruct|model [options]
    cryopilot start|stop|restart|status|log|password|update
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from app.version import VERSION


def _reconstruction_driver() -> int:
    import reconstruction_driver

    return reconstruction_driver.main()


def _modeling_driver() -> int:
    import modeling_driver

    return modeling_driver.main()


def _daq_compute() -> int:
    from daq import daq_compute

    # Mirrors the script's own __main__ block.
    try:
        daq_compute.main()
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    return 0


def _vesper_fit() -> int:
    import vesper_fit

    return vesper_fit.main()


def _cryozeta_local() -> int:
    import cryozeta_local

    return cryozeta_local.main()


SCRIPTS = {
    "reconstruction_driver.py": _reconstruction_driver,
    "modeling_driver.py": _modeling_driver,
    "daq_compute.py": _daq_compute,
    # One VESPER fit, or its status, in a process of its own (modeling_agent/vesper_fit.py).
    "vesper_fit.py": _vesper_fit,
    # The background runner of a local CryoZeta job (modeling_agent/cryozeta_local.py).
    "cryozeta_local.py": _cryozeta_local,
}


def main() -> int:
    # Nuitka reports a nonexistent <dist>/python as sys.executable. Everything
    # that relaunches "Python" (the server's drivers, the DAQ tool) must run
    # this executable instead, so fix it before any of that code is imported.
    # Compiled modules keep source-like paths inside <dist>: app/__init__.py.
    if "__compiled__" in globals():
        import app

        dist = Path(app.__file__).resolve().parent.parent
        # Nuitka's onefile mode names the program cryopilot.bin; the folder build, cryopilot.
        inner = dist / "cryopilot.bin"
        sys.executable = str(inner if inner.is_file() else dist / "cryopilot")
        # The unpacked folder stays as unpacked: the DAQ code loaded from it
        # would otherwise leave __pycache__ folders there.
        sys.dont_write_bytecode = True
        # Agents and terminals inherit PATH, so rg works in the terminal and in the
        # modeling agent's shell commands.
        # Appended, so an rg the user already has comes first.
        ripgrep = str(dist / ".deps" / "ripgrep")
        path = [entry for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
        if os.path.isdir(ripgrep) and ripgrep not in path:
            os.environ["PATH"] = os.pathsep.join([*path, ripgrep])
        # The NVIDIA libraries for VESPER's CUDA backend (CUDA runtime, cuFFT, NVRTC).
        # VESPER otherwise looks for them in pip's nvidia folders.
        cuda = dist / ".deps" / "cuda"
        if cuda.is_dir():
            os.environ["VESPER_CUDA_LIB_DIR"] = str(cuda)
    argv = sys.argv[1:]
    if argv and argv[0] in {"reconstruct", "model"}:
        sys.argv = [f"cryopilot {argv[0]}", *argv[1:]]
        if argv[0] == "reconstruct":
            import harness

            return harness.main()
        # tools.ROOT is set at import time. Keep terminal data out of the unpack cache.
        if not os.environ.get("MODELING_AGENT_SANDBOX"):
            os.environ["MODELING_AGENT_SANDBOX"] = str(Path.home() / ".cryopilot" / "modeling")
        import modeller

        return modeller.main()
    if argv and Path(argv[0]).name in SCRIPTS:
        sys.argv = argv
        return SCRIPTS[Path(argv[0]).name]()

    from app.server import modeling_toolchain

    if argv and argv[0] == modeling_toolchain.PROBE_ARGUMENT:
        exec(modeling_toolchain._PROBE, {"__name__": "__main__"})
        return 0
    if argv and argv[0] in {"--version", "-V"}:
        print(f"cryopilot {VERSION}")
        return 0

    from app.server import updates

    if argv and argv[0] == updates.REMOVE_OLD_ARGUMENT:
        for version in updates.remove_old_versions():
            print(f"Removed the unpacked files of CryoPilot {version}.")
        return 0

    from app import serve

    return serve.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
