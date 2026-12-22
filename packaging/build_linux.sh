#!/usr/bin/env bash
# Build the Linux x86_64 CryoPilot bundle in a container. Works from macOS
# (Docker Desktop emulates x86_64) or from any Linux host with Docker.
#
#   packaging/build_linux.sh
#
# Output: build/linux-x86_64/cryopilot-<version>-linux-x86_64, one executable.
#
# CRYOPILOT_BUILD_AS_VERSION=x.y.z builds the same source under another version
# number, without changing app/version.py. A build like that is for testing
# updates between two real builds (packaging/test_update.sh), so do not publish it.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE=cryopilot-build
"$REPO/packaging/vesper_wheel.sh" linux x86_64 >/dev/null

echo "Building the frontend…"
(cd "$REPO/app/frontend" && npm ci --no-audit --no-fund && npm run build)
"$REPO/packaging/fetch_ripgrep.sh"

docker build --platform linux/amd64 -t "$IMAGE" "$REPO/packaging"
version_mount=()
if [[ -n "${CRYOPILOT_BUILD_AS_VERSION:-}" ]]; then
    version_file="$(mktemp)"
    trap 'rm -f "$version_file"' EXIT
    printf 'VERSION = "%s"\n' "$CRYOPILOT_BUILD_AS_VERSION" > "$version_file"
    version_mount=(-v "$version_file:/src/app/version.py:ro")
fi
# The Nuitka cache volume makes rebuilds much faster. Parallel compiler jobs
# are capped because Docker Desktop's default 8 GB VM runs out of memory.
docker run --rm --platform linux/amd64 \
    -v "$REPO:/src" ${version_mount[@]+"${version_mount[@]}"} \
    -v cryopilot-build-cache:/root/.cache -e CCACHE_DIR=/root/.cache/ccache \
    -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
    -e CRYOPILOT_BUILD_JOBS="${CRYOPILOT_BUILD_JOBS:-4}" \
    "$IMAGE" bash -c '
        set -e
        packaging/build_binary.sh /opt/build/bin/python
        chown -R "$HOST_UID:$HOST_GID" build
    '
