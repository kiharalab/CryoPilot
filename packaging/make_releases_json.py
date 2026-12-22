#!/usr/bin/env python3
"""Write the releases.json that CryoPilot reads to find newer versions.

    packaging/make_releases_json.py BINARY OUTPUT

BINARY is the built cryopilot-<version>-linux-x86_64, which becomes the newest
release; the notes of every release come from CHANGELOG.md. Run this after the
build and publish OUTPUT as cryopilot-website/public/releases.json, after the
binary is online.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DOWNLOADS = "https://kiharalab.org/CryoPilot/app"
HEADING = re.compile(r"## (\d+\.\d+\.\d+) - (\d{4}-\d{2}-\d{2})")


def read_changelog(text: str) -> list[dict]:
    releases: list[dict] = []
    for line in text.splitlines():
        if line.startswith("## "):
            match = HEADING.fullmatch(line.strip())
            if match is None:
                raise SystemExit(f"CHANGELOG.md: write the heading as '## 1.2.3 - 2026-01-31', not: {line}")
            releases.append({"version": match[1], "date": match[2], "notes": []})
        elif line.startswith("- ") and releases:
            releases[-1]["notes"].append(line[2:].strip())
    return releases


def read_header(binary: Path) -> tuple[str, int]:
    """The version and unpacked size that packaging/launcher.sh states at the start of the file."""

    with open(binary, "rb") as stream:
        header = stream.read(4096).decode("utf-8", errors="replace")
    version = re.search(r"^version='(.+)'$", header, re.MULTILINE)
    needed = re.search(r"^needed='(\d+) MB'$", header, re.MULTILINE)
    if version is None or needed is None:
        raise SystemExit(f"{binary} is not a CryoPilot binary.")
    return version[1], int(needed[1])


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    binary, output = Path(sys.argv[1]), Path(sys.argv[2])
    version, unpacked_mb = read_header(binary)
    releases = read_changelog((REPO / "CHANGELOG.md").read_text(encoding="utf-8"))
    newest = next((release for release in releases if release["version"] == version), None)
    if newest is None or not newest["notes"]:
        raise SystemExit(f"CHANGELOG.md has no notes for {version}.")
    digest = hashlib.sha256()
    with open(binary, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    manifest = {
        "latest": {
            "version": version,
            "date": newest["date"],
            "url": f"{DOWNLOADS}/v{version.replace('.', '_')}/cryopilot-{version}-linux-x86_64",
            "sha256": digest.hexdigest(),
            "size": binary.stat().st_size,
            "unpacked_mb": unpacked_mb,
        },
        "releases": releases,
    }
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output} for {version}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
