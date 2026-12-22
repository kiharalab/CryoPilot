#!/usr/bin/env bash
# Fetch the static (musl) ripgrep build that the Linux bundle ships, so rg works
# on machines that do not have it. The archive is
# checked against a pinned SHA-256. build_binary.sh puts it in .deps/ripgrep/,
# which packaging/cryopilot.py adds to PATH for the agents and the terminal.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION=14.1.1
NAME="ripgrep-$VERSION-x86_64-unknown-linux-musl"
SHA256=4cf9f2741e6c465ffdb7c26f38056a59e2a2544b51f7cc128ef28337eeae4d8e
OUT="$REPO/build/linux-x86_64/ripgrep"

if [[ -x "$OUT/rg" ]] && grep -qx "$VERSION" "$OUT/VERSION" 2>/dev/null; then
    echo "ripgrep $VERSION already in $OUT"
    exit 0
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
curl -fsSL -o "$work/$NAME.tar.gz" "https://github.com/BurntSushi/ripgrep/releases/download/$VERSION/$NAME.tar.gz"
if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$work/$NAME.tar.gz" | cut -d' ' -f1)"
else
    actual="$(shasum -a 256 "$work/$NAME.tar.gz" | cut -d' ' -f1)"
fi
if [[ "$actual" != "$SHA256" ]]; then
    echo "ripgrep checksum mismatch: expected $SHA256, got $actual" >&2
    exit 1
fi
tar -xzf "$work/$NAME.tar.gz" -C "$work"
rm -rf "$OUT"
mkdir -p "$OUT"
cp "$work/$NAME/rg" "$work/$NAME/COPYING" "$work/$NAME/LICENSE-MIT" "$work/$NAME/UNLICENSE" "$OUT/"
chmod 755 "$OUT/rg"
echo "$VERSION" > "$OUT/VERSION"
echo "Fetched ripgrep $VERSION into $OUT"
