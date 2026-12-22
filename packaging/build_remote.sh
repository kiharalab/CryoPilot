#!/usr/bin/env bash
# Build on a Linux x86_64 host using the same AlmaLinux 8 image as build_linux.sh.
# Set CRYOPILOT_BUILD_SSH and CRYOPILOT_BUILD_DIR (an absolute path on that host).
# Optional CRYOPILOT_BUILD_SSH_OPTS, CRYOPILOT_BUILD_JOBS and CRYOPILOT_BUILD_AS_VERSION.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${CRYOPILOT_BUILD_SSH:?Set CRYOPILOT_BUILD_SSH to the SSH destination}"
REMOTE="${CRYOPILOT_BUILD_DIR:?Set CRYOPILOT_BUILD_DIR to the remote build directory}"
WHEEL="$("$REPO/packaging/vesper_wheel.sh" linux x86_64)"
read -r -a SSH_OPTS <<< "${CRYOPILOT_BUILD_SSH_OPTS:-}"
SSH=(ssh -o BatchMode=yes -o ServerAliveInterval=30 ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$TARGET")
JOBS="${CRYOPILOT_BUILD_JOBS:-32}"
IMAGE=cryopilot-build
OUT="$REPO/build/linux-x86_64"
started=$SECONDS

echo "Building the frontend…"
(cd "$REPO/app/frontend" && npm ci --no-audit --no-fund && npm run build)
"$REPO/packaging/fetch_ripgrep.sh"

# The image changes only with the Dockerfile or the locked requirements.
tag="$(cat "$REPO/packaging/Dockerfile" "$REPO/packaging/requirements.lock" | shasum -a 256 | cut -c1-12)"
sif="$REMOTE/images/$IMAGE-$tag.sif"
"${SSH[@]}" "mkdir -p '$REMOTE/images' '$REMOTE/cache/nuitka' '$REMOTE/cache/ccache' '$REMOTE/cache/home' '$REMOTE/logs'"
if ! "${SSH[@]}" "test -s '$sif'"; then
    echo "The server has no build image $tag; building it here and copying it over…"
    docker build --platform linux/amd64 -t "$IMAGE" "$REPO/packaging"
    docker save "$IMAGE" | "${SSH[@]}" -C "cat > '$REMOTE/images/$IMAGE-$tag.tar'"
    "${SSH[@]}" "cd '$REMOTE/images' && APPTAINER_CACHEDIR='$REMOTE/cache/apptainer' APPTAINER_TMPDIR=/dev/shm \
        apptainer build --force '$IMAGE-$tag.sif.partial' 'docker-archive://$IMAGE-$tag.tar' \
        && mv '$IMAGE-$tag.sif.partial' '$IMAGE-$tag.sif' && rm -f '$IMAGE-$tag.tar'"
fi

work="$("${SSH[@]}" "mktemp -d /dev/shm/cryopilot-build-XXXXXX")"
cleanup() { "${SSH[@]}" "rm -rf '$work'" || true; }
trap cleanup EXIT

echo "Copying the source to $TARGET:$work ..."
list="$(mktemp)"
trap 'rm -f "$list"; cleanup' EXIT
# Send tracked sources and the three build inputs. Leave local settings and workspaces behind.
(
    cd "$REPO"
    git ls-files
    find app/frontend/dist build/linux-x86_64/ripgrep -type f
    printf 'packaging/wheels/%s\n' "${WHEEL##*/}"
) > "$list"
rsync -a --files-from="$list" -e "ssh -o BatchMode=yes ${SSH_OPTS[*]:-}" "$REPO/" "$TARGET:$work/"
if [[ -n "${CRYOPILOT_BUILD_AS_VERSION:-}" ]]; then
    "${SSH[@]}" "printf 'VERSION = \"%s\"\n' '$CRYOPILOT_BUILD_AS_VERSION' > '$work/app/version.py'"
fi

log="$REMOTE/logs/build-$(date +%Y%m%d-%H%M%S).log"
echo "Compiling on $TARGET with $JOBS jobs (log: $log)…"
"${SSH[@]}" "cd '$work' && apptainer exec --cleanenv --no-home \
    --bind '$work:/src,$REMOTE/cache:/cache' --pwd /src \
    --env HOME=/cache/home,XDG_CACHE_HOME=/cache,NUITKA_CACHE_DIR=/cache/nuitka,CCACHE_DIR=/cache/ccache,CRYOPILOT_BUILD_JOBS=$JOBS \
    '$sif' bash -c 'set -e; packaging/build_binary.sh /opt/build/bin/python' 2>&1 | tee '$log'; exit \${PIPESTATUS[0]}"

mkdir -p "$OUT"
rsync -a -e "ssh -o BatchMode=yes ${SSH_OPTS[*]:-}" \
    --include='cryopilot-*-linux-x86_64' --include='cryopilot-*-linux-x86_64.sha256' --include='README.txt' \
    --exclude='*' "$TARGET:$work/build/linux-x86_64/" "$OUT/"
built="$(cd "$OUT" && ls -t cryopilot-*-linux-x86_64 | head -1)"
(cd "$OUT" && shasum -a 256 -c "$built.sha256")
echo "Built $OUT/$built in $(( (SECONDS - started) / 60 )) min $(( (SECONDS - started) % 60 )) s"
