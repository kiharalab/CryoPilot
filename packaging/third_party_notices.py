"""Write THIRD_PARTY_NOTICES.txt for a compiled CryoPilot folder.

    python packaging/third_party_notices.py DIST_DIR

Run it with the build's Python (the one Nuitka compiled with), on the build
host. It lists every Python package pinned in packaging/requirements.lock with
its licence texts, then every shared library in DIST_DIR that came from the
operating system (found with rpm on the AlmaLinux build image), with its
package, licence, licence texts, and source package. Bundled programs that
carry their own notices (ripgrep, the NVIDIA libraries) are listed with where to
find them. VESPER is the lab's own and is listed without a licence of its own.
"""

from __future__ import annotations

import importlib.metadata as metadata
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LICENSE_FILE = re.compile(r"(^|/)(LICEN[CS]E|COPYING|NOTICE|AUTHORS|COPYRIGHT)[^/]*$", re.IGNORECASE)
RULE = "=" * 78


def pinned_packages() -> list[str]:
    names = []
    for line in (HERE / "requirements.lock").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            names.append(line.split("==", 1)[0].strip())
    return names


def package_section(name: str) -> str:
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return f"{name}: not installed in the build environment\n"
    meta = dist.metadata
    licence = meta.get("License-Expression") or meta.get("License") or ""
    if not licence or len(licence) > 200:
        classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
        licence = ", ".join(classifiers) or (licence[:200] + "…" if licence else "see the licence text below")
    lines = [RULE, f"{meta['Name']} {dist.version}", f"Licence: {licence}"]
    if meta.get("Home-page"):
        lines.append(f"Home page: {meta['Home-page']}")
    for url in meta.get_all("Project-URL") or []:
        lines.append(f"Project URL: {url}")
    texts = []
    for file in dist.files or []:
        name = str(file)
        # Only licence documents, not code that happens to be named license.py.
        if not LICENSE_FILE.search(name) or "__pycache__" in name or name.endswith((".py", ".pyc", ".pyi", ".so")):
            continue
        try:
            data = Path(dist.locate_file(file)).read_bytes()
        except OSError:
            continue
        if b"\x00" in data:
            continue
        texts.append((name, data.decode("utf-8", errors="replace")))
    for file, text in texts:
        lines += ["", f"--- {file} ---", text.rstrip()]
    return "\n".join(lines) + "\n"


def rpm(*args: str) -> str:
    completed = subprocess.run(["rpm", *args], capture_output=True, text=True, check=False)
    return completed.stdout.strip() if completed.returncode == 0 else ""


def system_library_owner(name: str) -> str:
    for folder in ("/usr/lib64", "/lib64", "/usr/lib", "/lib"):
        candidate = Path(folder) / name
        if candidate.exists():
            owner = rpm("-qf", "--qf", "%{NAME}\n", str(candidate.resolve()))
            if owner:
                return owner.splitlines()[0]
    return ""


def system_libraries_section(dist_dir: Path, skip: str | None = None) -> str:
    libraries = sorted(
        path for path in dist_dir.rglob("*.so*")
        if path.is_file() and not path.name.endswith(".py") and (skip is None or skip not in path.parts)
    )
    if not shutil.which("rpm"):
        return "System libraries: rpm is not available on this build host, so they are not listed.\n"
    packages: dict[str, list[str]] = {}
    for library in libraries:
        owner = system_library_owner(library.name)
        if owner:
            packages.setdefault(owner, []).append(str(library.relative_to(dist_dir)))
    sections = []
    for package, files in sorted(packages.items()):
        info = rpm("-q", "--qf", "%{NAME} %{VERSION}-%{RELEASE}\n%{LICENSE}\n%{URL}\n%{SOURCERPM}\n", package)
        title, licence, url, source = (info.splitlines() + ["", "", "", ""])[:4]
        lines = [
            RULE,
            title,
            f"Licence: {licence}",
            f"Home page: {url}",
            f"Source: {source} (AlmaLinux 8, https://vault.almalinux.org/)",
            "Files: " + ", ".join(sorted(files)),
        ]
        for licence_file in rpm("-qL", package).splitlines():
            path = Path(licence_file)
            if path.is_file():
                lines += ["", f"--- {licence_file} ---", path.read_text(encoding="utf-8", errors="replace").rstrip()]
        sections.append("\n".join(lines) + "\n")
    return "\n".join(sections)


def main() -> int:
    dist_dir = Path(sys.argv[1]).resolve()
    parts = [
        "CryoPilot third-party notices",
        "",
        "CryoPilot is free for noncommercial use under the PolyForm Noncommercial License 1.0.0",
        "(see LICENSE). For commercial use, contact Daisuke Kihara (dkihara@purdue.edu).",
        "This executable also contains the components below, each under its own licence.",
        "",
        RULE,
        "Bundled programs with their own notices",
        "- ripgrep (MIT or Unlicense): .deps/ripgrep/ (COPYING, LICENSE-MIT, UNLICENSE)",
        "- DAQ scoring code and model, part of CryoPilot under its license: vendor/daqcore/LICENSE",
        "- VESPER, from the Kihara lab, part of CryoPilot under its license: vesper/",
        "- NVIDIA CUDA runtime, cuFFT, and NVRTC (NVIDIA software license): .deps/cuda/, from the",
        "  nvidia-cuda-runtime, nvidia-cufft, and nvidia-cuda-nvrtc packages; their licence texts are",
        "  in those sections below.",
        "",
        RULE,
        f"Python {sys.version.split()[0]} and the Python packages compiled into CryoPilot",
        "",
    ]
    # Python is built from source in the build image, so rpm does not list it below.
    python_licence = Path(sys.base_prefix) / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "LICENSE.txt"
    if python_licence.is_file():
        parts += [RULE, f"Python {sys.version.split()[0]}", "Licence: PSF-2.0", "Home page: https://www.python.org/",
                  "", f"--- {python_licence.name} ---", python_licence.read_text(encoding="utf-8").rstrip(), ""]
    parts += [package_section(name) for name in pinned_packages()]
    parts += [RULE, "System libraries copied from the build image", "", system_libraries_section(dist_dir, skip=".deps")]
    output = dist_dir / "THIRD_PARTY_NOTICES.txt"
    output.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {output} ({output.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
