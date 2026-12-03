"""STAR files, and particle metadata between CryoSPARC and RELION.

CryoSPARC keeps particle metadata in ``.cs`` datasets and RELION in STAR
files. This module reads and writes STAR files (RELION 3.1 and later, with an
optics table) and converts the fields that both programs share:

- image: stack file and index, box size, pixel size
- CTF: defocus, astigmatism angle, phase shift, voltage, spherical
  aberration, amplitude contrast, and beam tilt when the spherical aberration
  is not zero
- pose: CryoSPARC's axis-angle vector and RELION's rot/tilt/psi angles
- shift: CryoSPARC pixels and RELION Angstroms
- half-set assignment, class number, and position in the micrograph

CryoSPARC's trefoil, tetrafoil, and anisotropic magnification have no shared
form and are not carried over; ``rln.ctf_refine`` estimates them again in
RELION.

The pose, shift, and contrast conventions were checked on real data: a RELION
reconstruction from converted CryoSPARC particles reproduces the CryoSPARC
map, with the same hand and the same sign.
"""

from __future__ import annotations

import shlex
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

STAR_VERSION = 30001
STACK_SUFFIX = ".mrcs"


class StarError(ValueError):
    """A STAR file or particle dataset that cannot be read or converted."""


# ---------------------------------------------------------------------- tables
class Table:
    """One STAR data block: named columns of equal length.

    A block read from a file holds strings; ``floats``, ``ints``, and
    ``strings`` return a column as a NumPy array of that type. ``loop`` is
    False for a block of ``_name value`` pairs, which has one row.
    """

    def __init__(self, columns: Mapping[str, Any] | None = None, *, loop: bool = True):
        self.loop = loop
        self.columns: dict[str, np.ndarray] = {}
        for name, values in (columns or {}).items():
            self[name] = values

    def __len__(self) -> int:
        for values in self.columns.values():
            return len(values)
        return 0

    def __contains__(self, name: str) -> bool:
        return name in self.columns

    def __getitem__(self, name: str) -> np.ndarray:
        try:
            return self.columns[name]
        except KeyError:
            raise StarError(f"The STAR block has no column {name}. It has: {', '.join(self.columns)}.") from None

    def __setitem__(self, name: str, values: Any) -> None:
        array = np.asarray(values)
        if array.ndim == 0:
            array = array.reshape(1)
        if array.ndim != 1:
            raise StarError(f"Column {name} must be one-dimensional.")
        if self.columns and len(array) != len(self):
            raise StarError(f"Column {name} has {len(array)} rows; the block has {len(self)}.")
        self.columns[name] = array

    @property
    def names(self) -> list[str]:
        return list(self.columns)

    def floats(self, name: str) -> np.ndarray:
        return np.asarray(self[name], dtype=np.float64)

    def ints(self, name: str) -> np.ndarray:
        column = self[name]
        if column.dtype.kind in "iu":
            return column.astype(np.int64)
        return np.asarray(column, dtype=np.float64).astype(np.int64)

    def strings(self, name: str) -> np.ndarray:
        return np.asarray(self[name], dtype=object).astype(str)

    def value(self, name: str, default: Any = None) -> Any:
        """The first value of a column, for one-row blocks."""

        if name not in self.columns or not len(self):
            return default
        return self.columns[name][0]

    def select(self, rows: Any) -> "Table":
        return Table({name: values[rows] for name, values in self.columns.items()}, loop=self.loop)


def _split_row(line: str) -> list[str]:
    if '"' in line or "'" in line:
        return shlex.split(line)
    return line.split()


def read_star(path: str | Path) -> dict[str, Table]:
    """Read every data block of a STAR file. Block names have no ``data_`` prefix."""

    blocks: dict[str, Table] = {}
    name: str | None = None
    labels: list[str] = []
    rows: list[list[str]] = []
    pairs: dict[str, str] = {}
    in_loop = False

    def finish() -> None:
        if name is None:
            return
        if in_loop:
            if rows:
                width = len(labels)
                for index, row in enumerate(rows):
                    if len(row) != width:
                        raise StarError(
                            f"{path}: row {index + 1} of data_{name} has {len(row)} values for {width} columns."
                        )
                columns = {label: np.array(column, dtype=object) for label, column in zip(labels, zip(*rows))}
            else:
                columns = {label: np.array([], dtype=object) for label in labels}
            blocks[name] = Table(columns, loop=True)
        else:
            blocks[name] = Table({key: np.array([value], dtype=object) for key, value in pairs.items()}, loop=False)

    try:
        handle = open(path, encoding="utf-8", errors="replace")
    except OSError as exc:
        raise StarError(f"Could not read the STAR file {path}: {exc}") from exc
    with handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("data_"):
                finish()
                name, labels, rows, pairs, in_loop = line[5:], [], [], {}, False
                continue
            if name is None:
                continue
            if line == "loop_":
                in_loop = True
                continue
            if line.startswith("_") and not (in_loop and rows):
                parts = _split_row(line)
                if in_loop:
                    labels.append(parts[0][1:])
                else:
                    pairs[parts[0][1:]] = parts[1] if len(parts) > 1 else ""
                continue
            if in_loop:
                rows.append(_split_row(line))
    finish()
    if not blocks:
        raise StarError(f"{path} has no STAR data block.")
    return blocks


def _format_column(values: np.ndarray) -> list[str]:
    kind = values.dtype.kind
    if kind == "b":
        return [str(int(value)) for value in values]
    if kind in "iu":
        return [str(int(value)) for value in values]
    if kind == "f":
        return [f"{value:.6f}" for value in values]
    texts = []
    for value in values:
        text = value.decode() if isinstance(value, bytes) else str(value)
        if not text:
            text = '""'
        elif any(character.isspace() for character in text):
            text = '"' + text + '"'
        texts.append(text)
    return texts


def write_star(path: str | Path, blocks: Mapping[str, Table] | Iterable[tuple[str, Table]]) -> None:
    """Write data blocks to a STAR file in the given order."""

    items = list(blocks.items()) if isinstance(blocks, Mapping) else list(blocks)
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        for name, table in items:
            handle.write(f"\n# version {STAR_VERSION}\n\ndata_{name}\n\n")
            formatted = [_format_column(table.columns[label]) for label in table.names]
            if table.loop:
                handle.write("loop_\n")
                for index, label in enumerate(table.names, start=1):
                    handle.write(f"_{label} #{index}\n")
                for row in zip(*formatted):
                    handle.write(" ".join(row) + "\n")
            else:
                for label, column in zip(table.names, formatted):
                    handle.write(f"_{label} {column[0] if column else ''}\n")
            handle.write("\n")
    temporary.replace(path)


# -------------------------------------------------------------------- geometry
def rodrigues_to_matrix(vectors: Any) -> np.ndarray:
    """Rotation matrices of axis-angle vectors (axis times angle in radians)."""

    vectors = np.asarray(vectors, dtype=np.float64).reshape(-1, 3)
    theta = np.linalg.norm(vectors, axis=1)
    axis = vectors / np.where(theta > 1e-12, theta, 1.0)[:, None]
    cross = np.zeros((len(vectors), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2] = -axis[:, 2], axis[:, 1]
    cross[:, 1, 0], cross[:, 1, 2] = axis[:, 2], -axis[:, 0]
    cross[:, 2, 0], cross[:, 2, 1] = -axis[:, 1], axis[:, 0]
    sine = np.sin(theta)[:, None, None]
    cosine = np.cos(theta)[:, None, None]
    return np.eye(3)[None] + sine * cross + (1.0 - cosine) * (cross @ cross)


def matrix_to_rodrigues(matrices: Any) -> np.ndarray:
    """Axis-angle vectors of rotation matrices, with the angle in 0 to pi."""

    m = np.asarray(matrices, dtype=np.float64).reshape(-1, 3, 3)
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    # Four ways to get the quaternion; each row uses the one with the largest
    # denominator, which keeps the result exact near a half turn.
    candidates = np.stack(
        [
            np.stack([1 + trace, m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], axis=1),
            np.stack(
                [
                    m[:, 2, 1] - m[:, 1, 2],
                    1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
                    m[:, 0, 1] + m[:, 1, 0],
                    m[:, 0, 2] + m[:, 2, 0],
                ],
                axis=1,
            ),
            np.stack(
                [
                    m[:, 0, 2] - m[:, 2, 0],
                    m[:, 0, 1] + m[:, 1, 0],
                    1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
                    m[:, 1, 2] + m[:, 2, 1],
                ],
                axis=1,
            ),
            np.stack(
                [
                    m[:, 1, 0] - m[:, 0, 1],
                    m[:, 0, 2] + m[:, 2, 0],
                    m[:, 1, 2] + m[:, 2, 1],
                    1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2],
                ],
                axis=1,
            ),
        ],
        axis=1,
    )
    choice = np.argmax(np.stack([trace, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], axis=1), axis=1)
    quaternion = candidates[np.arange(len(m)), choice]
    quaternion /= np.linalg.norm(quaternion, axis=1)[:, None]
    quaternion[quaternion[:, 0] < 0] *= -1
    vector_norm = np.linalg.norm(quaternion[:, 1:], axis=1)
    angle = 2.0 * np.arctan2(vector_norm, quaternion[:, 0])
    scale = np.where(vector_norm > 1e-12, angle / np.where(vector_norm > 1e-12, vector_norm, 1.0), 2.0)
    return quaternion[:, 1:] * scale[:, None]


def euler_to_matrix(rot: Any, tilt: Any, psi: Any) -> np.ndarray:
    """RELION's rotation matrix for rot, tilt, and psi in degrees (Euler_angles2matrix)."""

    alpha, beta, gamma = (np.deg2rad(np.asarray(value, dtype=np.float64)).reshape(-1) for value in (rot, tilt, psi))
    ca, sa, cb, sb, cg, sg = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta), np.cos(gamma), np.sin(gamma)
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    matrix = np.empty((len(alpha), 3, 3))
    matrix[:, 0, 0], matrix[:, 0, 1], matrix[:, 0, 2] = cg * cc - sg * sa, cg * cs + sg * ca, -cg * sb
    matrix[:, 1, 0], matrix[:, 1, 1], matrix[:, 1, 2] = -sg * cc - cg * sa, -sg * cs + cg * ca, sg * sb
    matrix[:, 2, 0], matrix[:, 2, 1], matrix[:, 2, 2] = sc, ss, cb
    return matrix


def matrix_to_euler(matrices: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """rot, tilt, and psi in degrees of RELION rotation matrices, with tilt in 0 to 180."""

    m = np.asarray(matrices, dtype=np.float64).reshape(-1, 3, 3)
    sine_tilt = np.hypot(m[:, 0, 2], m[:, 1, 2])
    regular = sine_tilt > 16 * np.finfo(np.float32).eps
    tilt = np.arctan2(sine_tilt, m[:, 2, 2])
    psi = np.where(regular, np.arctan2(m[:, 1, 2], -m[:, 0, 2]), 0.0)
    rot = np.where(regular, np.arctan2(m[:, 2, 1], m[:, 2, 0]), 0.0)
    # With the view along the Z axis only rot + psi is defined; RELION puts it in psi.
    up = m[:, 2, 2] > 0
    psi = np.where(
        regular,
        psi,
        np.where(up, np.arctan2(-m[:, 1, 0], m[:, 0, 0]), np.arctan2(m[:, 1, 0], -m[:, 0, 0])),
    )
    tilt = np.where(regular, tilt, np.where(up, 0.0, np.pi))
    return np.rad2deg(rot), np.rad2deg(tilt), np.rad2deg(psi)


def cryosparc_pose_to_euler(poses: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RELION rot, tilt, and psi (degrees) of CryoSPARC ``alignments3D/pose`` vectors.

    RELION's matrix is the transpose of the rotation that the CryoSPARC
    axis-angle vector describes.
    """

    return matrix_to_euler(np.transpose(rodrigues_to_matrix(poses), (0, 2, 1)))


def euler_to_cryosparc_pose(rot: Any, tilt: Any, psi: Any) -> np.ndarray:
    """CryoSPARC ``alignments3D/pose`` vectors of RELION angles in degrees."""

    return matrix_to_rodrigues(np.transpose(euler_to_matrix(rot, tilt, psi), (0, 2, 1)))


# ------------------------------------------------------- CryoSPARC -> RELION
def field_names(data: Any) -> list[str]:
    if hasattr(data, "fields") and callable(data.fields):
        return list(data.fields())
    names = getattr(getattr(data, "dtype", None), "names", None)
    if names:
        return list(names)
    if isinstance(data, Mapping):
        return list(data)
    raise StarError("The particle data is not a CryoSPARC dataset or a NumPy record array.")


def _text(values: Any) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind == "S":
        return np.char.decode(array, "utf-8").astype(object)
    return np.array([value.decode() if isinstance(value, bytes) else str(value) for value in array], dtype=object)


def stack_link_path(blob_path: str, link_prefix: str) -> str:
    """Where the ``.mrcs`` link to a CryoSPARC particle stack goes, relative to the RELION folder.

    RELION reads a file as a particle stack only when its name ends in
    ``.mrcs``; CryoSPARC writes ``.mrc``. The link keeps the stack's path
    inside the project, so stacks with the same file name stay apart.
    """

    source = PurePosixPath(blob_path)
    if source.is_absolute() or ".." in source.parts:
        raise StarError(f"Particle stack path {blob_path!r} is not inside the CryoSPARC project.")
    return str(PurePosixPath(link_prefix) / source.with_suffix(STACK_SUFFIX))


def optics_and_groups(data: Any) -> tuple[Table, np.ndarray, list[str]]:
    """The RELION optics table of a particle dataset, and each particle's optics group.

    Particles share an optics group when they share the CryoSPARC exposure
    group, pixel size, box size, voltage, spherical aberration, amplitude
    contrast, and beam tilt.
    """

    names = field_names(data)
    notes: list[str] = []
    count = len(data["blob/path"])
    for required in ("blob/psize_A", "blob/shape", "ctf/accel_kv", "ctf/cs_mm", "ctf/amp_contrast"):
        if required not in names:
            raise StarError(f"The particles have no {required} field; RELION needs it. Connect particles with CTF values.")

    psize = np.asarray(data["blob/psize_A"], dtype=np.float64)
    box = np.asarray(data["blob/shape"], dtype=np.int64).reshape(count, -1)
    if np.any(box[:, 0] != box[:, -1]):
        raise StarError("The particle images are not square.")
    voltage = np.asarray(data["ctf/accel_kv"], dtype=np.float64)
    aberration = np.asarray(data["ctf/cs_mm"], dtype=np.float64)
    amplitude = np.asarray(data["ctf/amp_contrast"], dtype=np.float64)
    exposure_group = (
        np.asarray(data["ctf/exp_group_id"], dtype=np.float64) if "ctf/exp_group_id" in names else np.zeros(count)
    )

    beam_tilt = np.zeros((count, 2))
    if "ctf/tilt_A" in names:
        tilt_angstrom = np.asarray(data["ctf/tilt_A"], dtype=np.float64).reshape(count, 2)
        has_aberration = aberration > 0
        # CryoSPARC stores beam tilt as (spherical aberration x tilt angle), in Angstroms.
        ratio = np.divide(
            tilt_angstrom,
            (aberration * 1e7)[:, None],
            out=np.zeros_like(tilt_angstrom),
            where=has_aberration[:, None],
        )
        beam_tilt = np.arcsin(np.clip(ratio, -1.0, 1.0)) * 1e3
        if np.any(tilt_angstrom[~has_aberration] != 0):
            notes.append(
                "The refined beam tilt was not carried over, because the spherical aberration is 0 mm and RELION "
                "writes beam tilt as an angle that needs it."
            )
    dropped = [
        label
        for field, label in (
            ("ctf/trefoil_A", "trefoil"),
            ("ctf/tetra_A", "tetrafoil"),
            ("ctf/anisomag", "anisotropic magnification"),
        )
        if field in names and np.any(np.asarray(data[field]) != 0)
    ]
    if dropped:
        notes.append(
            f"CryoSPARC's refined {', '.join(dropped)} values were not carried over. "
            "rln.ctf_refine estimates the higher-order aberrations again in RELION."
        )

    keys = np.column_stack(
        [exposure_group, psize, box[:, 0], voltage, aberration, amplitude, np.round(beam_tilt, 6)]
    )
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    optics = Table(
        {
            "rlnOpticsGroupName": np.array([f"opticsGroup{index + 1}" for index in range(len(unique))], dtype=object),
            "rlnOpticsGroup": np.arange(1, len(unique) + 1),
            "rlnVoltage": unique[:, 3],
            "rlnSphericalAberration": unique[:, 4],
            "rlnAmplitudeContrast": unique[:, 5],
            "rlnImagePixelSize": unique[:, 1],
            "rlnImageSize": unique[:, 2].astype(np.int64),
            "rlnImageDimensionality": np.full(len(unique), 2, dtype=np.int64),
            "rlnBeamTiltX": unique[:, 6],
            "rlnBeamTiltY": unique[:, 7],
        }
    )
    if "location/micrograph_psize_A" in names:
        micrograph_psize = np.asarray(data["location/micrograph_psize_A"], dtype=np.float64)
        optics["rlnMicrographOriginalPixelSize"] = np.array(
            [float(np.median(micrograph_psize[inverse == index])) for index in range(len(unique))]
        )
    return optics, inverse + 1, notes


def cryosparc_particles_to_star(data: Any, *, link_prefix: str = "links") -> tuple[dict[str, Table], dict[str, Any]]:
    """Convert a CryoSPARC particle dataset to RELION ``optics`` and ``particles`` tables.

    ``data`` is a cryosparc-tools Dataset or a NumPy record array with at
    least the ``blob`` and ``ctf`` fields. Image names point at ``.mrcs``
    links under ``link_prefix`` (see ``stack_link_path``); the second return
    value lists them under ``links`` (link path to stack path in the project),
    with ``uids``, ``sign`` (CryoSPARC's ``blob/sign``), ``has_poses``, and
    ``notes``. Stacks that CryoSPARC extracted have sign -1 and already hold
    the light-on-dark images that RELION expects; a stack with sign +1 needs
    its contrast inverted for RELION.
    """

    names = field_names(data)
    for required in ("uid", "blob/path", "blob/idx", "ctf/df1_A", "ctf/df2_A", "ctf/df_angle_rad"):
        if required not in names:
            raise StarError(
                f"The particles have no {required} field. Connect extracted particles with CTF values, "
                "for example the particles output of a refinement."
            )
    count = len(data["uid"])
    if count == 0:
        raise StarError("The particle output is empty.")

    optics, groups, notes = optics_and_groups(data)
    blob_paths = _text(data["blob/path"])
    links: dict[str, str] = {}
    link_of: dict[str, str] = {}
    for blob_path in dict.fromkeys(blob_paths.tolist()):
        link = stack_link_path(blob_path, link_prefix)
        link_of[blob_path] = link
        links[link] = blob_path
    indices = np.asarray(data["blob/idx"], dtype=np.int64) + 1
    image_names = np.array(
        [f"{index:06d}@{link_of[blob_path]}" for index, blob_path in zip(indices.tolist(), blob_paths.tolist())],
        dtype=object,
    )

    particles = Table({"rlnImageName": image_names})
    if "location/micrograph_path" in names:
        particles["rlnMicrographName"] = _text(data["location/micrograph_path"])
        if {"location/center_x_frac", "location/center_y_frac", "location/micrograph_shape"} <= set(names):
            shape = np.asarray(data["location/micrograph_shape"], dtype=np.float64).reshape(count, 2)
            # CryoSPARC cuts the box around the nearest whole pixel, and the shifts count from there.
            particles["rlnCoordinateX"] = np.floor(
                np.asarray(data["location/center_x_frac"], dtype=np.float64) * shape[:, 1] + 0.5
            )
            particles["rlnCoordinateY"] = np.floor(
                np.asarray(data["location/center_y_frac"], dtype=np.float64) * shape[:, 0] + 0.5
            )
    else:
        # RELION groups particles by micrograph; without one, the stack file stands in.
        particles["rlnMicrographName"] = blob_paths

    has_poses = "alignments3D/pose" in names and "alignments3D/shift" in names
    if has_poses:
        rot, tilt, psi = cryosparc_pose_to_euler(data["alignments3D/pose"])
        particles["rlnAngleRot"], particles["rlnAngleTilt"], particles["rlnAnglePsi"] = rot, tilt, psi
        shift = np.asarray(data["alignments3D/shift"], dtype=np.float64).reshape(count, 2)
        shift_psize = (
            np.asarray(data["alignments3D/psize_A"], dtype=np.float64)
            if "alignments3D/psize_A" in names
            else np.asarray(data["blob/psize_A"], dtype=np.float64)
        )
        particles["rlnOriginXAngst"] = shift[:, 0] * shift_psize
        particles["rlnOriginYAngst"] = shift[:, 1] * shift_psize
        if "alignments3D/split" in names:
            particles["rlnRandomSubset"] = np.asarray(data["alignments3D/split"], dtype=np.int64) + 1
        if "alignments3D/class" in names:
            particles["rlnClassNumber"] = np.asarray(data["alignments3D/class"], dtype=np.int64) + 1

    particles["rlnDefocusU"] = np.asarray(data["ctf/df1_A"], dtype=np.float64)
    particles["rlnDefocusV"] = np.asarray(data["ctf/df2_A"], dtype=np.float64)
    particles["rlnDefocusAngle"] = np.rad2deg(np.asarray(data["ctf/df_angle_rad"], dtype=np.float64))
    phase = np.asarray(data["ctf/phase_shift_rad"], dtype=np.float64) if "ctf/phase_shift_rad" in names else np.zeros(count)
    particles["rlnPhaseShift"] = np.rad2deg(phase)
    particles["rlnOpticsGroup"] = groups.astype(np.int64)

    signs = np.asarray(data["blob/sign"], dtype=np.float64) if "blob/sign" in names else np.full(count, -1.0)
    if np.any(signs != signs[0]):
        raise StarError("The particles mix dark-on-light and light-on-dark images; export them separately.")
    info = {
        "count": count,
        "uids": np.asarray(data["uid"], dtype=np.uint64),
        "links": links,
        "sign": float(signs[0]),
        "has_poses": has_poses,
        "box": int(optics.ints("rlnImageSize")[0]),
        "pixel_size_A": float(optics.floats("rlnImagePixelSize")[0]),
        "notes": notes,
    }
    return {"optics": optics, "particles": particles}, info


# ------------------------------------------------------- RELION -> CryoSPARC
def particle_pixel_sizes(star: Mapping[str, Table]) -> np.ndarray:
    """The pixel size of each particle, from its optics group."""

    optics = star["optics"]
    particles = star["particles"]
    size_of = dict(zip(optics.ints("rlnOpticsGroup").tolist(), optics.floats("rlnImagePixelSize").tolist()))
    groups = particles.ints("rlnOpticsGroup") if "rlnOpticsGroup" in particles else np.ones(len(particles), dtype=np.int64)
    try:
        return np.array([size_of[group] for group in groups.tolist()], dtype=np.float64)
    except KeyError as exc:
        raise StarError(f"A particle uses optics group {exc.args[0]}, which the optics table does not have.") from None


def star_alignments(star: Mapping[str, Table], *, pixel_size_A: Any = None) -> dict[str, np.ndarray]:
    """CryoSPARC ``alignments3D`` values of the particles in a RELION STAR file.

    Returns ``pose`` (axis-angle), ``shift`` in pixels of ``pixel_size_A``
    (default: each particle's own pixel size in the STAR file), ``psize_A``,
    and, when the file has them, ``split`` (0 or 1) and ``class`` (from 0).
    """

    particles = star["particles"]
    for required in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"):
        if required not in particles:
            raise StarError(f"The STAR file has no {required} column, so it has no 3D poses.")
    count = len(particles)
    psize = (
        np.full(count, float(pixel_size_A)) if np.isscalar(pixel_size_A) and pixel_size_A else None
    )
    if psize is None:
        psize = particle_pixel_sizes(star) if pixel_size_A is None else np.asarray(pixel_size_A, dtype=np.float64)
    if "rlnOriginXAngst" in particles:
        shift = np.column_stack([particles.floats("rlnOriginXAngst"), particles.floats("rlnOriginYAngst")]) / psize[:, None]
    elif "rlnOriginX" in particles:
        # RELION 3.0 and earlier: shifts in pixels of the image itself.
        own = particle_pixel_sizes(star)
        shift = np.column_stack([particles.floats("rlnOriginX"), particles.floats("rlnOriginY")]) * (own / psize)[:, None]
    else:
        shift = np.zeros((count, 2))
    result = {
        "pose": euler_to_cryosparc_pose(
            particles.floats("rlnAngleRot"), particles.floats("rlnAngleTilt"), particles.floats("rlnAnglePsi")
        ).astype(np.float32),
        "shift": shift.astype(np.float32),
        "psize_A": psize.astype(np.float32),
    }
    if "rlnRandomSubset" in particles:
        result["split"] = (particles.ints("rlnRandomSubset") - 1).clip(0, 1).astype(np.uint32)
    if "rlnClassNumber" in particles:
        result["class"] = (particles.ints("rlnClassNumber") - 1).clip(0).astype(np.uint32)
    return result


def match_rows(image_names: Sequence[str], exported_names: Sequence[str]) -> np.ndarray:
    """For each particle of a RELION result, its row in the export it came from.

    RELION keeps ``rlnImageName`` through refinement and classification, so
    the name ties a result row to the CryoSPARC particle that was exported.
    """

    row_of = {name: row for row, name in enumerate(exported_names)}
    try:
        return np.array([row_of[name] for name in image_names], dtype=np.int64)
    except KeyError as exc:
        raise StarError(
            f"Particle image {exc.args[0]!r} of the RELION result is not in the export it should come from."
        ) from None
