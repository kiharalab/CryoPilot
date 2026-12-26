#!/usr/bin/env bash
# Compile CryoPilot with Nuitka and pack it into one executable file.
#
#   packaging/build_binary.sh [PYTHON]
#
# PYTHON must have packaging/requirements.lock and Nuitka installed. The
# frontend must already be built (app/frontend/dist). Produces
# build/<os>-<arch>/cryopilot-<version>-<os>-<arch>: both agents, the web
# app, the DAQ model, VESPER with the CUDA libraries, and ripgrep in one file (see pack_single_file.sh
# and launcher.sh), plus its .sha256 and README.txt.
#
# CRYOPILOT_BUILD_JOBS limits parallel C compiler jobs. The generated C files
# are large, so lower it when the build is killed for running out of memory.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${1:-python3}"
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"
BUILD="$REPO/build/$OS-$ARCH"
VERSION="$("$PYTHON" -c 'import re,sys; print(re.search(r"VERSION = \"(.+?)\"", open(sys.argv[1]).read()).group(1))' "$REPO/app/version.py")"

if [[ ! -f "$REPO/app/frontend/dist/index.html" ]]; then
    echo "app/frontend/dist is missing; run 'npm ci && npm run build' in app/frontend first." >&2
    exit 2
fi

# The release wheel is a local input. Only the VESPER modules used at runtime
# and their native libraries go into the distribution.
VESPER_PACKAGE="$BUILD/vesper_package"
VESPER_WHEEL="$("$REPO/packaging/vesper_wheel.sh" "$OS" "$ARCH")"
VESPER_MODULE="${VESPER_WHEEL##*/}"
VESPER_MODULE="${VESPER_MODULE%%-*}"
rm -rf "$VESPER_PACKAGE"
"$PYTHON" - "$VESPER_PACKAGE/vesper" "$VESPER_WHEEL" "$VESPER_MODULE" <<'EOF'
import re, sys, zipfile
from pathlib import Path
target, wheel = Path(sys.argv[1]), zipfile.ZipFile(sys.argv[2])
source = sys.argv[3]
target.mkdir(parents=True)
for name in ("__init__.py", "_core.py", "api.py", "_search.py"):
    text = wheel.read(f"{source}/{name}").decode()
    text = re.sub(re.escape(source), lambda m: "vesper" if m[0].islower() else "VESPER", text, flags=re.I)
    (target / name).write_text(text)
libraries = [n for n in wheel.namelist() if re.fullmatch(rf"{re.escape(source)}/libvesper_\w+\.(so|dylib)", n)]
if not libraries:
    sys.exit("No VESPER libraries in the release wheel")
for name in libraries:
    data = wheel.read(name)
    if source != "vesper":
        # The native kernel cache name must keep the same byte length.
        if len(source.encode()) != len(b"cryo-vesper"):
            sys.exit("Unexpected VESPER package name length")
        data = data.replace(source.encode(), b"cryo-vesper")
        if source.encode() in data.lower():
            sys.exit("The native library still uses the build-time package name")
    path = target / Path(name).name
    path.write_bytes(data)
    path.chmod(0o755)
EOF

# Source layout -> import names: the reconstruction and modeling agents'
# modules are top-level modules, the drivers too (they import 'protocol').
export PYTHONPATH="$VESPER_PACKAGE:$REPO:$REPO/reconstruction_agent:$REPO/modeling_agent:$REPO/app/server/drivers"

# Modules that agent-written code commonly imports at run time. Nuitka only
# includes what it can see imported, and both agents run generated code in a
# persistent Python namespace.
RUNTIME_MODULES=(
    _bisect _json abc argparse array ast base64 bisect bz2 calendar cmath codecs collections
    concurrent.futures configparser contextlib copy csv dataclasses datetime decimal
    difflib enum fnmatch fractions functools getpass glob gzip hashlib heapq html
    http.client importlib inspect io json locale logging lzma math mimetypes
    numbers operator os pathlib pickle platform pprint queue random re secrets
    shlex shutil signal socket sqlite3 statistics string struct subprocess tarfile
    tempfile textwrap threading timeit traceback types typing unicodedata
    urllib.parse urllib.request uuid warnings weakref xml.etree.ElementTree zipfile zlib
)
RUNTIME_PACKAGES=(
    numpy scipy matplotlib mrcfile gemmi PIL cryosparc onnxruntime uvicorn websockets cryptography charset_normalizer
)

if [[ "$OS-$ARCH" == "linux-x86_64" ]]; then
    # ripgrep, for searches in the terminal and in the modeling agent's shell commands.
    if [[ ! -x "$BUILD/ripgrep/rg" ]]; then
        "$REPO/packaging/fetch_ripgrep.sh"
    fi
fi

args=(
    # A folder build; pack_single_file.sh turns it into one file below. (Nuitka's
    # own onefile mode does not pass signals on to the program on Linux and
    # rewrites its unpacked files in place, which breaks parallel first starts.)
    --mode=standalone
    --output-dir="$BUILD/nuitka"
    --output-filename=cryopilot
    # Agent code may run sys.executable; let Nuitka's guard against that go.
    --no-deployment-flag=self-execution
    --assume-yes-for-downloads
    --remove-output
    # Never add no_docstrings: tools() and help() show the modeling functions' docstrings.
    --python-flag=unbuffered
    --enable-plugin=anti-bloat
    --enable-plugin=no-qt
    --lto=no
    --include-module=reconstruction_driver
    --include-module=modeling_driver
    # The modeling harness, its Python environment, and the modeling functions. Some
    # are imported inside functions, so name them here.
    --include-module=modeling_harness
    --include-module=modeling_env
    --include-module=prompts
    --include-module=tools
    --include-module=process_group
    --include-module=daq.daq_compute
    --include-module=cryozeta_local
    --include-package=app.server
    --include-module=app.serve
    --include-module=app.service
    --nofollow-import-to='*.tests'
    --nofollow-import-to='*.test'
    --nofollow-import-to=pytest
    --nofollow-import-to=IPython
    --nofollow-import-to=mlx
    --nofollow-import-to=tkinter
    --include-data-dir="$REPO/app/frontend/dist=app/frontend/dist"
    --include-data-files="$REPO/reconstruction_agent/guides/cryoem-data-processing.md=guides/cryoem-data-processing.md"
    --include-data-files="$REPO/reconstruction_agent/guides/self-evolution-summary.md=guides/self-evolution-summary.md"
    # modeling_env finds the modeling guide in guides/ beside its module, as the harness finds its guides.
    --include-data-files="$REPO/modeling_agent/guides/modeling-guide.md=guides/modeling-guide.md"
    --include-data-files="$REPO/modeling_agent/models/Multimodel.onnx=models/Multimodel.onnx"
    # Files that run outside the executable and so stay as source: ChimeraX
    # runs chimerax_support.py in its own Python, CryoZeta over SSH sends
    # cryozeta_local.py to the other computer as its job runner, and the DAQ
    # script loads the vendored (open-source) DAQ code from disk.
    --include-data-files="$REPO/modeling_agent/chimerax_support.py=chimerax_support.py"
    --include-data-files="$REPO/modeling_agent/cryozeta_local.py=cryozeta_local.py"
    --include-data-files="$REPO/modeling_agent/vendor/daqcore/LICENSE=vendor/daqcore/LICENSE"
    --include-data-files="$REPO/LICENSE=LICENSE"
    --include-data-files="$REPO/COMMERCIAL_LICENSE.md=COMMERCIAL_LICENSE.md"
    --include-data-files="$REPO/packaging/README.txt=README.txt"
)
for name in __init__ compute constants onnx_model; do
    args+=(--include-data-files="$REPO/modeling_agent/vendor/daqcore/daqcolor/src/$name.py=vendor/daqcore/daqcolor/src/$name.py")
done
# Programs shipped as they are ("raw", or Nuitka would leave out their .so files).
if [[ -x "$BUILD/ripgrep/rg" ]]; then args+=(--include-raw-dir="$BUILD/ripgrep=.deps/ripgrep"); fi
for module in "${RUNTIME_MODULES[@]}"; do args+=(--include-module="$module"); done
for package in "${RUNTIME_PACKAGES[@]}"; do args+=(--include-package="$package"); done
# VESPER imports its modules on first use, so Nuitka cannot follow them; the package
# under its own name must not be compiled in.
for module in vesper vesper._core vesper.api vesper._search; do args+=(--include-module="$module"); done
# VESPER's CUDA backend links against these; the copies in .deps/cuda (below) are
# the ones it loads, so Nuitka must not add a second copy of each.
for dll in 'libcudart.so*' 'libcufft.so*' 'libcufftw.so*' 'libnvJitLink.so*' 'libnvrtc*.so*'; do args+=(--noinclude-dlls="$dll"); done
if [[ -n "${CRYOPILOT_BUILD_JOBS:-}" ]]; then args+=(--jobs="$CRYOPILOT_BUILD_JOBS"); fi

"$PYTHON" -m nuitka "${args[@]}" "$REPO/packaging/cryopilot.py"

DIST="$BUILD/nuitka/cryopilot.dist"
# VESPER's native core and backends, which it loads with ctypes from beside its
# modules, and on Linux the NVIDIA libraries its CUDA backend loads (CUDA runtime,
# cuFFT, NVRTC). cryopilot.py points VESPER at .deps/cuda.
"$PYTHON" - "$DIST" "$VESPER_PACKAGE/vesper" <<'EOF'
import shutil, sys
from pathlib import Path
dist, package = Path(sys.argv[1]), Path(sys.argv[2])
libraries = sorted(package.glob("libvesper_*.so")) + sorted(package.glob("libvesper_*.dylib"))
(dist / "vesper").mkdir(exist_ok=True)
for library in libraries:
    shutil.copy2(library, dist / "vesper" / library.name)
if sys.platform == "linux":
    cuda = next((Path(entry) / "nvidia/cu13/lib" for entry in sys.path if (Path(entry) / "nvidia/cu13/lib").is_dir()), None)
    if cuda is None:
        sys.exit("The NVIDIA CUDA libraries (nvidia/cu13/lib) are not installed")
    names = ["libcudart.so.13", "libcufft.so.12", "libnvrtc.so.13"] + [p.name for p in cuda.glob("libnvrtc-builtins.so.13.*")]
    (dist / ".deps/cuda").mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(cuda / name, dist / ".deps/cuda" / name)
    # Nuitka was told to leave these out; fail rather than ship them twice.
    doubles = [p.name for p in dist.glob("lib*.so*") if p.name.split(".so")[0] in ("libcudart", "libcufft", "libcufftw", "libnvJitLink", "libnvrtc")]
    if doubles:
        sys.exit("Nuitka copied CUDA libraries that are already in .deps/cuda: " + ", ".join(doubles))
    print("VESPER:", ", ".join(p.name for p in libraries), "| CUDA:", ", ".join(names))
EOF
"$PYTHON" "$REPO/packaging/third_party_notices.py" "$DIST"
if [[ "$VESPER_MODULE" != vesper ]] && leaks=$(grep -rlaiF "$VESPER_MODULE" "$DIST"); then
    echo "These files still name the build-time package:" >&2; echo "$leaks" >&2; exit 1
fi

RESULT="$BUILD/cryopilot-$VERSION-$OS-$ARCH"
# Earlier builds made a folder and a tarball; only the single file remains.
rm -rf "$BUILD/cryopilot" "$BUILD/cryopilot-$VERSION-$OS-$ARCH.tar.gz"
"$REPO/packaging/pack_single_file.sh" "$DIST" "$RESULT" "$VERSION"
# A file manager on the host may drop a .DS_Store here while it is removed.
rm -rf "$BUILD/nuitka" 2>/dev/null || echo "Note: could not remove $BUILD/nuitka; delete it by hand." >&2
(cd "$BUILD" && sha256sum "$(basename "$RESULT")" > "$(basename "$RESULT").sha256")
cp "$REPO/packaging/README.txt" "$BUILD/README.txt"
echo "Built $RESULT"
