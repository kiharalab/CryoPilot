#!/usr/bin/env bash
# Pack a compiled CryoPilot folder into one executable file: launcher.sh as a
# header, followed by the folder as a gzip-compressed tar archive.
#
#   packaging/pack_single_file.sh DIST_DIR OUTPUT VERSION
#
# DIST_DIR must contain the program as DIST_DIR/cryopilot. The build ID in the
# unpack folder's name is the start of the archive's SHA-256, so a rebuild never
# unpacks over the files of a CryoPilot that is still running.
set -euo pipefail

DIST="$1"
OUTPUT="$2"
VERSION="$3"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -x "$DIST/cryopilot" ]]; then
    echo "$DIST/cryopilot is missing or not executable." >&2
    exit 2
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# No extended attributes: GNU tar on the target warns about the ones macOS adds.
xattrs=()
if tar --help 2>&1 | grep -q -- --no-xattrs; then xattrs=(--no-xattrs); fi
COPYFILE_DISABLE=1 tar ${xattrs[@]+"${xattrs[@]}"} -C "$DIST" -czf "$work/payload.tar.gz" .
if command -v sha256sum >/dev/null 2>&1; then
    build_id="$(sha256sum "$work/payload.tar.gz" | cut -c1-12)"
else
    build_id="$(shasum -a 256 "$work/payload.tar.gz" | cut -c1-12)"
fi
payload_size="$(wc -c < "$work/payload.tar.gz" | tr -d ' ')"
unpacked_mb="$(( $(du -sk "$DIST" | cut -f1) / 1024 + 1 ))"

render() {
    sed -e "s/@VERSION@/$VERSION/g" -e "s/@BUILD_ID@/$build_id/g" -e "s/@OFFSET@/$1/g" \
        -e "s/@PAYLOAD_SIZE@/$payload_size/g" -e "s/@UNPACKED_MB@/$unpacked_mb/g" "$HERE/launcher.sh"
}

# The header states its own length, so render until the number is stable.
offset=0
for _ in 1 2 3 4; do
    length="$(render "$offset" | wc -c | tr -d ' ')"
    [[ "$length" == "$offset" ]] && break
    offset="$length"
done
[[ "$length" == "$offset" ]] || { echo "Could not settle the header length." >&2; exit 1; }

render "$offset" > "$work/output"
cat "$work/payload.tar.gz" >> "$work/output"
chmod 755 "$work/output"
mv -f "$work/output" "$OUTPUT"
echo "Packed $OUTPUT: $(du -h "$OUTPUT" | cut -f1), unpacks to about $unpacked_mb MB as $VERSION-$build_id"
