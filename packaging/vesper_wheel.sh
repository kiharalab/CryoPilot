#!/usr/bin/env bash
# Resolve the same local input for Docker, remote builds, and direct compilation.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
shopt -s nullglob
case "$1" in
    linux) wheels=("$here"/wheels/*vesper-*-manylinux*_"$2"*.whl) ;;
    darwin) wheels=("$here"/wheels/*vesper-*-macosx_*.whl) ;;
    *) echo "Unsupported build platform: $1" >&2; exit 2 ;;
esac
if [[ ${#wheels[@]} != 1 || ! -f "${wheels[0]:-}" ]]; then
    echo "Place exactly one VESPER wheel for $1-$2 in packaging/wheels/ before building." >&2
    exit 2
fi
printf '%s\n' "${wheels[0]}"
