#!/bin/sh
# CryoPilot @VERSION@ for Linux x86_64, in one file: this short script followed
# by the compiled program as a gzip-compressed tar archive.
#
# The first start unpacks the program into $CRYOPILOT_CACHE, or else
# $XDG_CACHE_HOME/cryopilot, or else ~/.cache/cryopilot, in a folder named after
# this build. Every start then replaces this script with the unpacked program
# (exec), so signals and the exit status reach CryoPilot itself.
set -eu

version='@VERSION@'
build='@BUILD_ID@'
offset=@OFFSET@
payload_size=@PAYLOAD_SIZE@
needed='@UNPACKED_MB@ MB'

cache_root=${CRYOPILOT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/cryopilot}
case $cache_root in
    /*) ;;
    *) cache_root=$PWD/$cache_root ;;
esac
target=$cache_root/$version-$build

fail() {
    echo "cryopilot: $1" >&2
    echo "cryopilot: set CRYOPILOT_CACHE to a folder you can write to that has $needed free, then start it again." >&2
    exit 2
}

unpack() {
    [ -f "$target/.complete" ] && return 0
    # The build ID is the start of the archive's SHA-256.
    if command -v sha256sum >/dev/null 2>&1; then
        sum=$(tail -c +$((offset + 1)) "$0" | sha256sum | cut -c1-12)
        if [ "$sum" != "$build" ]; then
            echo "cryopilot: this file is damaged (its checksum does not match). Download it again." >&2
            exit 2
        fi
    fi
    echo "Unpacking CryoPilot $version into $target (first start only)..." >&2
    tmp=$(mktemp -d "$cache_root/.unpack-$version-$build.XXXXXX" 2>/dev/null) || fail "cannot create a folder in $cache_root."
    # An interrupted start must not leave the half-unpacked folder behind.
    trap 'rm -rf "$tmp"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    trap 'exit 129' HUP
    if ! tail -c +$((offset + 1)) "$0" | tar -xzf - -C "$tmp"; then
        fail "unpacking into $cache_root failed; the disk may be full."
    fi
    : > "$tmp/.complete"
    # A folder without .complete was not made by a start in progress (those
    # are renamed only when complete); it is left from a partial cleanup.
    if [ -d "$target" ] && [ ! -f "$target/.complete" ]; then
        rm -rf "$target" 2>/dev/null || fail "cannot replace the incomplete folder $target; delete it, then start again."
    fi
    # -T: fail rather than move into a folder that another start just finished.
    if ! mv -T "$tmp" "$target" 2>/dev/null; then
        [ -f "$target/.complete" ] || fail "cannot move the unpacked files to $target."
    fi
    rm -rf "$tmp"
    trap - EXIT INT TERM HUP
}

# On every start: a cut-off file must not pass because its version is already unpacked.
actual=$(($(wc -c < "$0") - offset))
if [ "$actual" -ne "$payload_size" ]; then
    echo "cryopilot: this file is incomplete ($actual of $payload_size bytes after the header). Download it again." >&2
    exit 2
fi

if [ ! -f "$target/.complete" ]; then
    mkdir -p "$cache_root" 2>/dev/null || fail "cannot create $cache_root."
    [ -w "$cache_root" ] || fail "cannot write to $cache_root."
    if command -v flock >/dev/null 2>&1; then
        # One start unpacks; the others wait for it and then reuse its files.
        exec 9>>"$cache_root/.lock" || fail "cannot write to $cache_root."
        flock 9
        # Holding the lock, no other start is unpacking: remove what interrupted ones left.
        rm -rf "$cache_root/.unpack-$version-$build."* 2>/dev/null || :
        unpack
        exec 9>&-
    else
        unpack
    fi
fi

# cryopilot update replaces this file, so the program needs to know where it is.
CRYOPILOT_BINARY=$(readlink -f "$0" 2>/dev/null) || CRYOPILOT_BINARY=$0
export CRYOPILOT_BINARY

exec "$target/cryopilot" "$@"
exit 127
