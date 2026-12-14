"""Sequence and alignment files for the Sequence and MSA panels.

``read_sequences`` reads FASTA. ``read_alignment`` reads A3M (lowercase
letters are insertions relative to the query and are dropped, so every row has
the query's columns), Stockholm, Clustal, and aligned FASTA. Both stop at
``MAX_RECORDS`` records and ``MAX_BYTES`` of input, and say so with
``truncated``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

SEQUENCE_SUFFIXES = (".fasta", ".fa", ".faa", ".fas", ".fna", ".seq")
ALIGNMENT_SUFFIXES = (".a3m", ".sto", ".stockholm", ".aln", ".clustal", ".afa", ".msa")
MAX_RECORDS = 4000
MAX_SEQUENCE_RECORDS = 500
MAX_BYTES = 64 * 1024 * 1024
MAX_COLUMNS = 20_000
# Residue range suffixes such as "name/12-140" in Stockholm and A3M names.
RANGE_SUFFIX = re.compile(r"/(\d+)-(\d+)$")


class SequenceError(ValueError):
    pass


def _lines(path: Path):
    read = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            read += len(line)
            if read > MAX_BYTES:
                yield None  # the caller marks the result truncated
                return
            yield line.rstrip("\r\n")


def _fasta_records(path: Path, limit: int) -> tuple[list[dict[str, str]], bool]:
    records: list[dict[str, str]] = []
    truncated = False
    name = None
    parts: list[str] = []

    def close() -> None:
        if name is not None:
            records.append({"name": name, "sequence": "".join(parts)})

    for line in _lines(path):
        if line is None:
            truncated = True
            break
        if line.startswith(">"):
            close()
            if len(records) >= limit:
                truncated = True
                name = None
                break
            name, parts = line[1:].strip(), []
        elif line.startswith(";") or (name is None and line.startswith("#")):
            continue  # comments, and the "#<length> <count>" line HHblits and ColabFold put first in an A3M
        elif name is not None:
            parts.append("".join(line.split()))
        elif line.strip():
            raise SequenceError("This is not a FASTA file: it does not start with a '>' header line")
    else:
        close()
    if name is not None and truncated and len(records) < limit:
        close()
    return records, truncated


def _clean_sequence(text: str) -> str:
    return re.sub(r"[^A-Za-z*]", "", text).upper().rstrip("*")


def chain_ids_from_header(name: str) -> list[str]:
    """Chain ids a header names: '>A', '>chain_B', '>1ABC_1|Chains A, B|...', '>model.cif:C'."""

    first = name.split()[0] if name.split() else ""
    match = re.search(r"\|Chains? ([^|]+)\|", name)
    if match:
        ids = []
        for part in match.group(1).split(","):
            part = part.strip()
            # RCSB writes "A[auth B]": the author id is the one models use.
            auth = re.search(r"\[auth ([^\]]+)\]", part)
            ids.append((auth.group(1) if auth else part.split("[")[0]).strip())
        return [chain for chain in ids if chain]
    match = re.fullmatch(r"(?:chain[_ ]?)?([A-Za-z0-9]{1,4})", first, re.IGNORECASE)
    if match and (len(first) <= 2 or first.lower().startswith("chain")):
        return [match.group(1)]
    match = re.search(r"[:_|]([A-Za-z0-9]{1,2})$", first)
    if match:
        return [match.group(1)]
    return []


def read_sequences(path: Path) -> dict[str, Any]:
    """Records of a FASTA file: name, sequence (letters only), length, and the chains the header names."""

    records, truncated = _fasta_records(path, MAX_SEQUENCE_RECORDS)
    if not records:
        raise SequenceError("No sequences were found in this file")
    out = []
    for record in records:
        sequence = _clean_sequence(record["sequence"])
        out.append(
            {
                "name": record["name"],
                "sequence": sequence,
                "length": len(sequence),
                "chains": chain_ids_from_header(record["name"]),
            }
        )
    return {"format": "fasta", "records": out, "truncated": truncated}


# ------------------------------------------------------------------ alignments
def _alignment_format(path: Path, first: str) -> str:
    suffix = path.suffix.lower()
    if first.startswith("# STOCKHOLM") or suffix in (".sto", ".stockholm"):
        return "stockholm"
    if first.upper().startswith(("CLUSTAL", "MUSCLE")) or suffix in (".aln", ".clustal"):
        return "clustal"
    if suffix == ".a3m":
        return "a3m"
    return "fasta"


def _first_line(path: Path) -> str:
    for line in _lines(path):
        if line is None:
            return ""
        if line.strip():
            return line.strip()
    return ""


def _a3m_rows(records: list[dict[str, str]]) -> list[dict[str, str]]:
    rows = []
    for record in records:
        text = record["sequence"]
        if record["name"].startswith("#"):
            continue
        # Lowercase letters and '.' are insertions relative to the query.
        rows.append({"name": record["name"], "sequence": re.sub(r"[a-z.]", "", text).replace(".", "-")})
    return rows


def _stockholm_rows(path: Path) -> tuple[list[dict[str, str]], bool]:
    order: list[str] = []
    parts: dict[str, list[str]] = {}
    truncated = False
    for line in _lines(path):
        if line is None:
            truncated = True
            break
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped == "//":
            if stripped == "//" and order:
                break  # the first alignment of the file
            continue
        fields = stripped.split()
        if len(fields) < 2:
            continue
        name, chunk = fields[0], fields[1]
        if name not in parts:
            if len(order) >= MAX_RECORDS:
                truncated = True
                continue
            order.append(name)
            parts[name] = []
        parts[name].append(chunk)
    return [{"name": name, "sequence": "".join(parts[name]).replace(".", "-")} for name in order], truncated


def _clustal_rows(path: Path) -> tuple[list[dict[str, str]], bool]:
    order: list[str] = []
    parts: dict[str, list[str]] = {}
    truncated = False
    for index, line in enumerate(_lines(path)):
        if line is None:
            truncated = True
            break
        if index == 0 or not line.strip() or line.startswith((" ", "\t")):
            continue  # header, blank lines, and the conservation line
        fields = line.split()
        if len(fields) < 2:
            continue
        name, chunk = fields[0], fields[1]
        if name not in parts:
            if len(order) >= MAX_RECORDS:
                truncated = True
                continue
            order.append(name)
            parts[name] = []
        parts[name].append(chunk)
    return [{"name": name, "sequence": "".join(parts[name])} for name in order], truncated


def read_alignment(path: Path) -> dict[str, Any]:
    """Rows of an alignment, all as long as the first (the query), uppercase, '-' for gaps."""

    kind = _alignment_format(path, _first_line(path))
    if kind == "stockholm":
        rows, truncated = _stockholm_rows(path)
    elif kind == "clustal":
        rows, truncated = _clustal_rows(path)
    else:
        records, truncated = _fasta_records(path, MAX_RECORDS)
        rows = _a3m_rows(records) if kind == "a3m" else [
            {"name": record["name"], "sequence": record["sequence"].replace(".", "-")} for record in records
        ]
    rows = [row for row in rows if row["sequence"]]
    if not rows:
        raise SequenceError("No aligned sequences were found in this file")
    width = len(rows[0]["sequence"])
    if width > MAX_COLUMNS:
        raise SequenceError(f"The alignment has {width} columns; the panel shows at most {MAX_COLUMNS}")
    out = []
    ragged = 0
    for row in rows:
        sequence = re.sub(r"[^A-Za-z*\-]", "-", row["sequence"]).upper()
        if len(sequence) != width:
            ragged += 1
            sequence = sequence[:width].ljust(width, "-")
        name = row["name"]
        span = RANGE_SUFFIX.search(name.split()[0]) if name.split() else None
        residues = len(sequence) - sequence.count("-")
        out.append(
            {
                "name": name,
                "sequence": sequence,
                "start": int(span.group(1)) if span else None,
                "residues": residues,
                "identity": None,
            }
        )
    query = out[0]["sequence"]
    for row in out:
        pairs = [(a, b) for a, b in zip(query, row["sequence"]) if a != "-" and b != "-"]
        row["identity"] = round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else 0.0
    query_residues = query.replace("-", "")
    return {
        "format": kind,
        "rows": out,
        "columns": width,
        "query": {"name": out[0]["name"], "sequence": query_residues, "length": len(query_residues)},
        "truncated": truncated,
        "ragged_rows": ragged,
    }


def summarize_alignment(data: dict[str, Any]) -> dict[str, Any]:
    """Counts for the agent: rows, columns, the query, and the spread of identity to it."""

    identities = sorted(row["identity"] for row in data["rows"][1:])
    middle = identities[len(identities) // 2] if identities else None
    return {
        "format": data["format"],
        "sequences": len(data["rows"]),
        "columns": data["columns"],
        "query": {"name": data["query"]["name"], "length": data["query"]["length"]},
        "median_identity_to_query": middle,
        "truncated": data["truncated"],
    }


def kind_of(path: str) -> str | None:
    """'sequence' or 'alignment' by file name, or None."""

    lower = path.lower()
    if lower.endswith(ALIGNMENT_SUFFIXES):
        return "alignment"
    if lower.endswith(SEQUENCE_SUFFIXES):
        return "sequence"
    return None
