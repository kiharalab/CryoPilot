"""Small, cached previews and crops of large density maps for the map viewers.

CryoSPARC maps are often 320-512 voxels a side (130-540 MB), too much to send
to Mol* in a browser or on a phone. Two views of a map are served:

* ``preview`` mean-pools a map by an integer factor so its longest side is at
  most ``max_size`` voxels (an overview of the whole map).
* ``crop`` cuts a native-resolution box of at most ``crop_size`` voxels a side
  around a point given in Å (a close-up of one region).

Both write a new MRC file whose voxel size, cell, and origin describe the new
grid, so it overlays the full map and any model built into it. Output files
always use the standard axis order (columns X, rows Y, sections Z) whatever the
source's MAPC/MAPR/MAPS, so every viewer places them the same way.

Either view can be quantized to 8 bits with the scaled-int8 convention Mol*
reads (header words 39-40 = -128, 127; DMIN/DMAX give the value range) and
gzip-compressed. The full map's statistics (min, max, mean, rms) are computed
during the overview pass and cached next to the previews.

Map files are read a few sections at a time, memory-mapped where the
filesystem allows it, so a 1 GB map is never loaded into memory.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import threading
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import APP_HOME

PREVIEW_DIR = APP_HOME / "cache" / "volume-previews"
MAX_PREVIEW_SIZE = 256
PREVIEW_CACHE_BYTES = 4 * 1024**3

# Limits for request options (see ``VolumeRequest``).
PREVIEW_SIZE_RANGE = (32, 256)
CROP_SIZE_RANGE = (32, 128)
DEFAULT_CROP_SIZE = 96
QUANTIZE_MODES = ("int8",)
COMPRESS_MODES = ("gzip",)

# Mol* reads a mode-0 map as scaled bytes when header words 39 and 40 (byte
# offsets 156 and 160) hold -128 and 127. It then decodes q as s * q + c with
# s = (DMAX - DMIN) / 255 and c = (DMIN + DMAX + s) / 2.
SCALED_INT8_FLAGS_OFFSET = 156
SCALED_INT8_FLAGS = (-128, 127)

# Sections read per step when only statistics are needed.
_SCAN_CHUNK_BYTES = 16 * 1024**2

_locks_guard = threading.Lock()
# A new crop position can create a new key on every tap. Retain locks only
# while a reader/writer (including one waiting for a lock) still owns them.
_locks = weakref.WeakValueDictionary()
_CACHE_FILE = re.compile(r"[0-9a-f]{40}(?:\.json|(?:\.int8)?\.mrc(?:\.gz)?)")


class VolumeError(ValueError):
    pass


class VolumeRequestError(VolumeError):
    """The request options are invalid, or ask for a region outside the map."""


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = threading.Lock()
        return lock


def _cache_key(source: Path, variant: object) -> str:
    stat = source.stat()
    raw = f"v2|{source.resolve()}|{stat.st_ino}|{stat.st_mtime_ns}|{stat.st_size}|{variant}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def bin_factor(shape: tuple[int, ...] | list[int], max_size: int | None = None) -> int:
    """The smallest integer factor that brings every side to ``max_size`` or less."""

    max_size = max_size or MAX_PREVIEW_SIZE
    longest = max(int(n) for n in shape) if shape else 0
    return max(1, math.ceil(longest / max_size)) if longest else 1


# ------------------------------------------------------------ request options
@dataclass(frozen=True)
class VolumeQuery:
    """Viewer options from a map request's query string, as sent; ``serve_query`` checks them.

    Routes take it as a FastAPI dependency (``options: VolumeQuery = Depends()``).
    ``max_size`` (32-256, default ``MAX_PREVIEW_SIZE``) bounds an overview;
    ``cx``/``cy``/``cz`` (Å) ask for a ``crop_size`` (32-128) box instead;
    ``quantize="int8"`` and ``compress="gzip"`` shrink either.
    """

    # Defer parsing until a preview is requested. An unrelated, malformed
    # viewer option must never prevent downloading the original file.
    max_size: int | str | None = None
    quantize: str | None = None
    compress: str | None = None
    cx: float | str | None = None
    cy: float | str | None = None
    cz: float | str | None = None
    crop_size: int | str = DEFAULT_CROP_SIZE


@dataclass(frozen=True)
class VolumeRequest:
    """What a viewer asked for: an overview (the default) or a crop around ``center`` (Å).

    ``max_size=None`` means ``MAX_PREVIEW_SIZE``.
    """

    max_size: int | None = None
    quantize: str | None = None
    compress: str | None = None
    center: tuple[float, float, float] | None = None
    crop_size: int = DEFAULT_CROP_SIZE

    @classmethod
    def from_query(cls, query: VolumeQuery) -> VolumeRequest:
        """Validate ``query``; raise ``VolumeRequestError`` naming the first bad option."""

        max_size = None if query.max_size is None else _size("max_size", query.max_size, PREVIEW_SIZE_RANGE)
        crop_size = _size("crop_size", query.crop_size, CROP_SIZE_RANGE)
        _check_choice("quantize", query.quantize, QUANTIZE_MODES)
        _check_choice("compress", query.compress, COMPRESS_MODES)
        coordinates = (query.cx, query.cy, query.cz)
        center = None
        if any(value is not None for value in coordinates):
            try:
                center = tuple(float(value) for value in coordinates if value is not None)
            except ValueError:
                center = ()
            if len(center) != 3 or not all(map(math.isfinite, center)):
                raise VolumeRequestError("A crop needs cx, cy, and cz, all finite numbers in Å")
        return cls(
            max_size=max_size,
            quantize=query.quantize,
            compress=query.compress,
            center=center,
            crop_size=crop_size,
        )


def _size(name: str, value: int | str, bounds: tuple[int, int]) -> int:
    low, high = bounds
    try:
        value = int(value)
    except ValueError:
        raise VolumeRequestError(f"{name} must be an integer") from None
    if not low <= value <= high:
        raise VolumeRequestError(f"{name} must be between {low} and {high}")
    return value


def _check_choice(name: str, value: str | None, choices: tuple[str, ...]) -> None:
    if value is not None and value not in choices:
        raise VolumeRequestError(f"{name} must be one of: {', '.join(choices)}")


@dataclass(frozen=True)
class ServedVolume:
    """A file to send for a ``VolumeRequest``, with its response headers.

    ``suffix`` is ``""`` when the source map is sent unchanged, else
    ``"_preview"`` or ``"_crop"``; ``extension`` is ``".mrc"`` or ``".mrc.gz"``.
    """

    path: Path
    stats: dict[str, Any]
    suffix: str
    extension: str
    headers: dict[str, str]


def serve_query(source: Path, query: VolumeQuery, display_name: str) -> ServedVolume:
    """Validate ``query`` and serve it for ``source``.

    Every failure raises ``VolumeError`` with a message fit for an HTTP 422:
    invalid options or a crop outside the map as they are, anything else as
    "Could not read <display_name>: ...".
    """

    request = VolumeRequest.from_query(query)
    try:
        return serve(source, request)
    except VolumeRequestError:
        raise
    except (VolumeError, OSError, ValueError) as exc:
        raise VolumeError(f"Could not read {display_name}: {exc}") from exc


def serve(source: Path, request: VolumeRequest) -> ServedVolume:
    """The overview or crop that ``request`` asks for, ready for a file response."""

    if request.center is not None:
        path, stats = crop(
            source, request.center, crop_size=request.crop_size, quantize=request.quantize, compress=request.compress
        )
        suffix = "_crop"
    else:
        path, stats = preview(source, request.max_size, quantize=request.quantize, compress=request.compress)
        suffix = "" if path == Path(source) else "_preview"
    headers = {"X-Map-Stats": stats_header(stats)}
    if request.compress == "gzip":
        # Not Content-Encoding: clients, the relay, and tests all receive the
        # gzip bytes as they are and decompress them once, themselves.
        headers["X-Map-Encoding"] = "gzip"
    extension = ".mrc.gz" if request.compress == "gzip" else ".mrc"
    return ServedVolume(path=path, stats=stats, suffix=suffix, extension=extension, headers=headers)


# ------------------------------------------------------------------ geometry
@dataclass(frozen=True)
class _Geometry:
    """Layout of a 3D map file and where its grid sits in space.

    ``shape`` is the numpy shape of the data in the file: (sections, rows,
    columns). ``axes`` gives the spatial axis (0 = X, 1 = Y, 2 = Z) of the
    columns, rows, and sections (MAPC, MAPR, MAPS minus one). ``voxel`` and
    ``origin`` (the centre of voxel (0, 0, 0)) are in Å along X, Y, Z.
    """

    name: str
    shape: tuple[int, int, int]
    dtype: np.dtype
    data_offset: int
    axes: tuple[int, int, int]
    voxel: np.ndarray
    origin: np.ndarray
    scaling: tuple[float, float] | None

    @property
    def size_xyz(self) -> list[int]:
        """Number of voxels along X, Y, Z."""

        size = [0, 0, 0]
        for file_axis, count in enumerate(reversed(self.shape)):  # columns, rows, sections
            size[self.axes[file_axis]] = count
        return size

    def to_xyz(self, block: np.ndarray) -> np.ndarray:
        """Reorder a (sections, rows, columns) block to the standard (Z, Y, X) order."""

        # numpy axis 2 - a holds file axis a (0 = columns); output axis k holds spatial axis 2 - k.
        file_axis_of = {spatial: file_axis for file_axis, spatial in enumerate(self.axes)}
        order = [2 - file_axis_of[2 - k] for k in range(3)]
        return block if order == [0, 1, 2] else np.ascontiguousarray(block.transpose(order))

    def summary(self) -> dict[str, Any]:
        return {
            "shape": self.size_xyz,
            "voxel_size": [float(v) for v in self.voxel],
            "origin": [float(v) for v in self.origin],
        }


def _geometry(source: Path) -> _Geometry:
    from mrcfile.dtypes import HEADER_DTYPE
    from mrcfile.utils import byte_order_from_machine_stamp, data_dtype_from_header, data_shape_from_header

    # mrcfile.open(header_only=True) also allocates NSYMBT bytes. Read just
    # the fixed header, then skip any extended header even on a FUSE mount.
    with source.open("rb") as handle:
        raw = handle.read(HEADER_DTYPE.itemsize)
    if len(raw) != HEADER_DTYPE.itemsize:
        raise VolumeError(f"{source.name} has an incomplete MRC header")
    header = np.frombuffer(raw, dtype=HEADER_DTYPE).reshape(()).view(np.recarray)
    try:
        order = byte_order_from_machine_stamp(header.machst)
    except ValueError:
        order = "<"  # Legacy files sometimes omit the machine stamp.
    header.dtype = HEADER_DTYPE.newbyteorder(order)
    try:
        dtype = data_dtype_from_header(header)
    except ValueError:
        header.dtype = header.dtype.newbyteorder()  # Incorrect stamp, as in mrcfile's permissive reader.
        dtype = data_dtype_from_header(header)
    if dtype.kind == "c":
        raise VolumeError(f"{source.name} contains complex data, not a density map")
    if min(header.mx, header.my, header.mz) <= 0 or header.nsymbt < 0:
        raise VolumeError(f"{source.name} has invalid MRC grid dimensions or data offset")
    shape = data_shape_from_header(header)
    if len(shape) != 3 or min(shape) <= 0:
        raise VolumeError(f"{source.name} is not a 3D map")
    data_offset = len(raw) + int(header.nsymbt)
    if source.stat().st_size < data_offset + math.prod(shape) * dtype.itemsize:
        raise VolumeError(f"{source.name} is shorter than its header says")
    voxel = np.array([header.cella.x, header.cella.y, header.cella.z], dtype=float) / [header.mx, header.my, header.mz]
    scaling = None
    if header.mode == 0:
        flags = np.frombuffer(raw, dtype=header.dtype["nx"], count=2, offset=SCALED_INT8_FLAGS_OFFSET)
        if tuple(flags) == SCALED_INT8_FLAGS:
            low, high = float(header.dmin), float(header.dmax)
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise VolumeError(f"{source.name} has an invalid scaled density range")
            step = (high - low) / 255
            scaling = (step, (low + high + step) / 2)
    axes = (int(header.mapc) - 1, int(header.mapr) - 1, int(header.maps) - 1)
    if sorted(axes) != [0, 1, 2]:
        axes = (0, 1, 2)  # As ChimeraX does with an invalid axis order.
    origin = _origin_xyz(header, voxel, axes)
    if not np.isfinite(voxel).all() or not np.isfinite(origin).all():
        raise VolumeError(f"{source.name} has a non-finite voxel size or origin")
    return _Geometry(
        name=source.name,
        shape=shape,
        dtype=dtype,
        data_offset=data_offset,
        axes=axes,
        voxel=voxel,
        origin=origin,
        scaling=scaling,
    )


def _origin_xyz(header: Any, voxel_size: Any, axes: tuple[int, int, int] = (0, 1, 2)) -> np.ndarray:
    """Position of voxel (0, 0, 0) in Å, following ChimeraX: ORIGIN if set, else the start indices.

    NCSTART, NRSTART, NSSTART count along columns, rows, and sections, so they
    are reordered to X, Y, Z by the axis order.
    """

    origin = np.array([float(header.origin.x), float(header.origin.y), float(header.origin.z)])
    if np.any(origin != 0):
        return origin
    start = np.zeros(3)
    for file_axis, index in enumerate((header.nxstart, header.nystart, header.nzstart)):
        start[axes[file_axis]] = float(index)
    return start * np.asarray(voxel_size, dtype=float)


SectionReader = Callable[[int, int, int, int, int, int], np.ndarray]


@contextlib.contextmanager
def _sections(source: Path, geometry: _Geometry) -> Iterator[SectionReader]:
    """Read a (section, row, column) box in physical density units, in file order."""

    _, nr, nc = geometry.shape
    dtype = geometry.dtype
    with source.open("rb") as handle:
        try:
            mapped = np.memmap(handle, dtype=dtype, mode="r", offset=geometry.data_offset, shape=geometry.shape)
        except (OSError, ValueError):
            mapped = None  # Some FUSE mounts reject mmap with ENODEV.

        def read(s0: int, count: int, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
            if mapped is not None:
                block = mapped[s0:s0 + count, r0:r1, c0:c1]
            elif (r0, r1, c0, c1) == (0, nr, 0, nc):
                handle.seek(geometry.data_offset + s0 * nr * nc * dtype.itemsize)
                block = np.fromfile(handle, dtype=dtype, count=count * nr * nc).reshape(count, nr, nc)
            else:
                # Only retain the requested columns, even for very wide source files.
                block = np.empty((count, r1 - r0, c1 - c0), dtype=dtype)
                for k in range(count):
                    offset = ((s0 + k) * nr + r0) * nc
                    handle.seek(geometry.data_offset + offset * dtype.itemsize)
                    rows = np.fromfile(handle, dtype=dtype, count=(r1 - r0) * nc)
                    block[k] = rows.reshape(r1 - r0, nc)[:, c0:c1]
            if geometry.scaling is not None:
                step, intercept = geometry.scaling
                return block.astype(np.float64) * step + intercept
            return block

        yield read


# ---------------------------------------------------------------- statistics
STAT_NAMES = ("min", "max", "mean", "rms")


def _array_stats(data: np.ndarray) -> dict[str, float]:
    if not data.size:
        return dict.fromkeys(STAT_NAMES, 0.0)
    return {
        "min": float(data.min()),
        "max": float(data.max()),
        "mean": float(data.mean(dtype=np.float64)),
        "rms": float(data.std(dtype=np.float64)),
    }


def _finite(block: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(block, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


# --------------------------------------------------------------------- binning
def _scan(source: Path, geometry: _Geometry, factor: int) -> tuple[dict[str, Any], np.ndarray | None]:
    """The full map's stats and, for ``factor > 1``, the map mean-pooled by ``factor``.

    The binned array keeps the file's axis order. Memory stays near one slab
    of ``factor`` sections even for very large maps.
    """

    ns, nr, nc = geometry.shape
    out_s, out_r, out_c = ns // factor, nr // factor, nc // factor
    if factor > 1 and min(out_s, out_r, out_c) < 1:
        raise VolumeError(f"{source.name} is too small to bin by {factor}")
    binned = np.empty((out_s, out_r, out_c), dtype=np.float32) if factor > 1 else None
    mean = squared_deviations = 0.0
    low, high = math.inf, -math.inf
    count = 0
    step = factor if factor > 1 else max(1, _SCAN_CHUNK_BYTES // max(nr * nc * 4, 1))
    with _sections(source, geometry) as read:
        for z0 in range(0, ns, step):
            slab = np.asarray(read(z0, min(step, ns - z0), 0, nr, 0, nc), dtype=np.float64)
            finite = slab[np.isfinite(slab)]
            if finite.size:
                # Merge per-slab variances. E[x²] - E[x]² loses small
                # variations when a map has a large constant background.
                n = int(finite.size)
                delta = float(finite.mean()) - mean
                squared_deviations += n * float(finite.var()) + delta * delta * count * n / (count + n)
                mean += delta * n / (count + n)
                count += n
                low = min(low, float(finite.min()))
                high = max(high, float(finite.max()))
            if binned is not None:
                k = z0 // factor
                if k >= out_s or slab.shape[0] < factor:
                    continue
                block = slab[:, : out_r * factor, : out_c * factor]
                block = np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0)
                binned[k] = block.reshape(factor, out_r, factor, out_c, factor).mean(axis=(0, 2, 4))
    stats: dict[str, Any] = {
        "min": low if count else 0.0, "max": high if count else 0.0,
        "mean": mean, "rms": math.sqrt(squared_deviations / count) if count else 0.0,
    }
    stats.update(geometry.summary())
    return stats, binned


def _binned_grid(geometry: _Geometry, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Voxel size and origin (Å, X/Y/Z) of the map binned by ``factor``."""

    # The first binned voxel is the mean of voxels 0..factor-1, so its centre
    # sits (factor - 1) / 2 original voxels further along every axis.
    return geometry.voxel * factor, geometry.origin + (factor - 1) / 2.0 * geometry.voxel


def _pool(source: Path, target: Path, factor: int) -> dict[str, Any]:
    """Mean-pool ``source`` by ``factor`` into ``target``; return the full map's stats.

    Nothing is written when ``factor`` is 1.
    """

    geometry = _geometry(source)
    stats, binned = _scan(source, geometry, factor)
    if binned is None:
        return stats
    voxel, origin = _binned_grid(geometry, factor)
    grid = geometry.to_xyz(binned)
    _write_map(target, grid, voxel, origin, label=f"CryoPilot preview: {source.name} mean-pooled by {factor}")
    stats.update(
        {
            "bin_factor": factor,
            "preview_shape": [int(n) for n in reversed(grid.shape)],
            "preview_voxel_size": [float(v) for v in voxel],
            "preview_origin": [float(v) for v in origin],
        }
    )
    return stats


# ------------------------------------------------------------------- writing
def quantize_int8(data: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Encode ``data`` as Mol* scaled int8; return the codes and the header stats.

    The value range runs from ``max(min, mean - 3 rms)`` to ``max``: densities
    below three standard deviations under the mean are noise in a cryo-EM map
    and clip to the lowest code, so the 256 codes cover the useful range.
    ``dmin``/``dmax`` are that range (what Mol* decodes with); ``dmean`` and
    ``rms`` are those of ``data`` itself.
    """

    stats = _array_stats(data)
    low, high, mean, rms = stats["min"], stats["max"], stats["mean"], stats["rms"]
    floor = max(low, mean - 3.0 * rms)
    qmin = float(np.float32(floor)) if rms > 0 and high > floor else low
    qmax = high
    scale = (qmax - qmin) / 255.0
    if scale > 0:
        # Invert the decoder using exactly the endpoints stored in the float32
        # header. Wider arithmetic avoids overflow and subnormal step loss.
        normalized = np.subtract(data, qmin, dtype=np.float64)
        normalized /= scale
        np.rint(normalized, out=normalized)
        normalized -= 128
        np.clip(normalized, -128, 127, out=normalized)
        codes = normalized.astype(np.int8)
    else:
        # A constant map: every voxel decodes to qmin (Mol*: s = 0, c = qmin).
        codes = np.full(data.shape, -128, dtype=np.int8)
    return codes, {"dmin": qmin, "dmax": qmax, "dmean": mean, "rms": rms}


def _temporary(path: Path, tag: str = "") -> Path:
    return path.with_name(f".{path.name}{tag}.{os.getpid()}.{threading.get_ident()}.tmp")


def _write_map(
    target: Path,
    grid: np.ndarray,
    voxel: np.ndarray,
    origin: np.ndarray,
    *,
    label: str,
    quantize: str | None = None,
    compress: str | None = None,
) -> None:
    """Atomically write ``grid`` (Z, Y, X order) as an MRC file, optionally int8 and gzip."""

    import mrcfile

    tmp = _temporary(target, ".mrc")
    packed = _temporary(target, ".gz")
    try:
        quantized = None
        if quantize == "int8":
            codes, quantized = quantize_int8(grid)
        with mrcfile.new(str(tmp), overwrite=True) as out:
            out.set_data(codes if quantized else np.asarray(grid, dtype=np.float32))
            out.voxel_size = tuple(float(v) for v in voxel)
            out.header.mapc, out.header.mapr, out.header.maps = 1, 2, 3
            out.header.nxstart = out.header.nystart = out.header.nzstart = 0
            out.header.origin.x, out.header.origin.y, out.header.origin.z = (float(v) for v in origin)
            if quantized:
                # After set_data, which fills the stats from the int8 codes.
                for name, value in quantized.items():
                    setattr(out.header, name, value)
            # One label and no mrcfile creation timestamp, so the same grid
            # always gives the same bytes (and the same gzip).
            out.header.label[:] = b""
            out.header.label[0] = label.encode("ascii", "replace")[:80]
            out.header.nlabl = 1
            flags = np.array(SCALED_INT8_FLAGS, dtype=out.header.dtype["nx"]).tobytes()
        if quantized:
            # Patch the flags into the closed file so nothing in mrcfile can reset them.
            with tmp.open("r+b") as handle:
                handle.seek(SCALED_INT8_FLAGS_OFFSET)
                handle.write(flags)
        if compress == "gzip":
            with tmp.open("rb") as raw, packed.open("wb") as handle:
                # mtime=0: no timestamp in the gzip header either.
                with gzip.GzipFile(filename="", mode="wb", fileobj=handle, compresslevel=6, mtime=0) as stream:
                    shutil.copyfileobj(raw, stream, 1024**2)
            os.replace(packed, target)
        else:
            os.replace(tmp, target)
    finally:
        for leftover in (tmp, packed):
            with contextlib.suppress(FileNotFoundError):
                leftover.unlink()


def _read_grid(source: Path) -> tuple[np.ndarray, _Geometry]:
    """A whole (small) map as finite float32 in (Z, Y, X) order."""

    geometry = _geometry(source)
    ns, nr, nc = geometry.shape
    with _sections(source, geometry) as read:
        block = _finite(read(0, ns, 0, nr, 0, nc))
    return geometry.to_xyz(block), geometry


def _variant(quantize: str | None, compress: str | None) -> str:
    """Cache file extension for an encoding."""

    return (".int8" if quantize else "") + (".mrc.gz" if compress else ".mrc")


# --------------------------------------------------------------------- cache
def _prune(directory: Path, max_bytes: int, keep: set[Path]) -> None:
    """Delete the least recently used previews until the cache fits ``max_bytes``."""

    try:
        files = [
            path for path in directory.iterdir()
            if _CACHE_FILE.fullmatch(path.name) and not path.is_symlink() and path.is_file()
        ]
    except OSError:
        return
    entries = []
    for path in files:
        try:
            stat = path.stat()
        except OSError:
            continue
        entries.append((stat.st_mtime, stat.st_size, path))
    used = sum(size for _, size, _ in entries)
    for _, size, path in sorted(entries):
        if used <= max_bytes:
            break
        if path in keep:
            continue
        with _locks_guard:
            if path.name.split(".", 1)[0] in _locks:
                continue  # Another request is still preparing this variant.
        try:
            path.unlink()
            used -= size
        except OSError:
            continue


def _touch(*paths: Path) -> None:
    for path in paths:
        try:
            os.utime(path)
        except OSError:
            pass


def _map_stats_path(source: Path) -> Path:
    """Where the full map's stats are kept, whatever preview size computed them."""

    return PREVIEW_DIR / f"{_cache_key(source, 'map')}.json"


# ------------------------------------------------------------------ overview
def preview(
    source: Path, max_size: int | None = None, *, quantize: str | None = None, compress: str | None = None
) -> tuple[Path, dict[str, Any]]:
    """Return a map file of at most ``max_size`` voxels a side, plus the full map's stats.

    A plain request for a map that is already small enough returns the map as
    it is. An int8 or gzip request always gets a new file. Results are cached
    by source path, modification time, size, ``max_size``, and encoding.
    """

    source = Path(source)
    max_size = max_size or MAX_PREVIEW_SIZE
    if not source.is_file():
        raise VolumeError(f"Map file not found: {source.name}")
    key = _cache_key(source, max_size)
    binned_path = PREVIEW_DIR / f"{key}.mrc"
    stats_path = PREVIEW_DIR / f"{key}.json"
    map_stats_path = _map_stats_path(source)
    target = PREVIEW_DIR / f"{key}{_variant(quantize, compress)}"
    with _lock_for(key):
        stats = _read_json(stats_path)
        if stats is not None and "origin" not in stats:
            stats = None  # Written before previews recorded their geometry.
        factor = stats.get("bin_factor", 1) if stats else None
        wrote = False
        if stats is None or (factor > 1 and not binned_path.is_file() and not target.is_file()):
            PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
            factor = bin_factor(_geometry(source).shape, max_size)
            stats = _pool(source, binned_path, factor)
            stats.setdefault("bin_factor", 1)
            _write_json(stats_path, stats)
            wrote = True
        if wrote or not map_stats_path.is_file():
            _write_json(map_stats_path, {name: stats[name] for name in STAT_NAMES})
            wrote = True
        unencoded = binned_path if factor > 1 else source
        served = target if (quantize or compress) else unencoded
        if served != unencoded and not target.is_file():
            grid, geometry = _read_grid(unencoded)
            label = f"CryoPilot preview: {source.name}" + (f" mean-pooled by {factor}" if factor > 1 else "")
            _write_map(target, grid, geometry.voxel, geometry.origin, label=label, quantize=quantize, compress=compress)
            wrote = True
        if wrote:
            _prune(PREVIEW_DIR, PREVIEW_CACHE_BYTES, keep={binned_path, target, stats_path, map_stats_path})
        else:
            _touch(stats_path, map_stats_path)
            if served != source:
                _touch(served)
    return served, _described(dict(stats, stats_scope="map"), "overview", quantize)


# ---------------------------------------------------------------------- crop
def _crop_window(geometry: _Geometry, center: tuple[float, float, float], crop_size: int) -> list[tuple[int, int]]:
    """Voxel index range [start, stop) along X, Y, Z of the box around ``center`` (Å)."""

    if np.any(geometry.voxel <= 0):
        raise VolumeError(f"{geometry.name} has no voxel size, so a point in Å cannot be found in it")
    window = []
    for axis, count in enumerate(geometry.size_xyz):
        index = (center[axis] - float(geometry.origin[axis])) / float(geometry.voxel[axis])
        if not -0.5 <= index < count - 0.5:
            raise VolumeRequestError("The point ({:.1f}, {:.1f}, {:.1f}) Å is outside the map".format(*center))
        nearest = math.floor(index + 0.5)
        start = nearest - crop_size // 2
        lo, hi = max(start, 0), min(start + crop_size, count)
        window.append((lo, hi))
    return window


def crop(
    source: Path,
    center_xyz: tuple[float, float, float],
    *,
    crop_size: int = DEFAULT_CROP_SIZE,
    quantize: str | None = None,
    compress: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Return a native-resolution box of at most ``crop_size`` voxels a side around ``center_xyz`` (Å).

    The box is centred on the voxel nearest the point and cut off at the map's
    edges. Only the sections it covers are read. The stats describe the full
    map when an earlier preview has measured it (``stats_scope: "map"``), else
    the box itself (``stats_scope: "crop"``).
    """

    source = Path(source)
    if not source.is_file():
        raise VolumeError(f"Map file not found: {source.name}")
    center = tuple(float(v) for v in center_xyz)
    if len(center) != 3 or not all(math.isfinite(v) for v in center):
        raise VolumeRequestError("A crop centre needs three finite coordinates in Å")
    geometry = _geometry(source)
    window = _crop_window(geometry, center, crop_size)  # X, Y, Z
    start = np.array([lo for lo, _ in window], dtype=float)
    crop_origin = geometry.origin + start * geometry.voxel
    key = _cache_key(source, f"crop|{crop_size}|" + ",".join(f"{lo}:{hi}" for lo, hi in window))
    target = PREVIEW_DIR / f"{key}{_variant(quantize, compress)}"

    grid_stats_path = PREVIEW_DIR / f"{key}.json"
    map_stats_path = _map_stats_path(source)

    with _lock_for(key):
        grid_stats = _read_json(grid_stats_path) if target.is_file() else None
        if grid_stats is not None:
            _touch(target, grid_stats_path)
        else:
            PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
            # File axis a (0 = columns) runs along spatial axis geometry.axes[a].
            (c0, c1), (r0, r1), (s0, s1) = (window[axis] for axis in geometry.axes)
            with _sections(source, geometry) as read:
                block = _finite(read(s0, s1 - s0, r0, r1, c0, c1))
            grid = geometry.to_xyz(block)
            label = f"CryoPilot crop: {source.name} around ({center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f}) A"
            _write_map(target, grid, geometry.voxel, crop_origin, label=label, quantize=quantize, compress=compress)
            grid_stats = _array_stats(grid)
            _write_json(grid_stats_path, grid_stats)
            _prune(PREVIEW_DIR, PREVIEW_CACHE_BYTES, keep={target, grid_stats_path, map_stats_path})

    stats: dict[str, Any] = dict(geometry.summary())
    map_stats = _read_json(map_stats_path)
    if map_stats is not None and all(name in map_stats for name in STAT_NAMES):
        stats.update({name: map_stats[name] for name in STAT_NAMES}, stats_scope="map")
    else:
        stats.update({name: grid_stats[name] for name in STAT_NAMES}, stats_scope="crop")
    stats.update(
        {
            "bin_factor": 1,
            "crop_shape": [hi - lo for lo, hi in window],
            "crop_origin": [float(v) for v in crop_origin],
            "center": list(center),
        }
    )
    return target, _described(stats, "crop", quantize)


# --------------------------------------------------------------- stats output
_HEADER_KEYS = (
    *STAT_NAMES,
    "bin_factor",
    "shape",
    "voxel_size",
    "origin",
    "mode",
    "quantized",
    "stats_scope",
    "preview_shape",
    "preview_voxel_size",
    "preview_origin",
    "crop_shape",
    "crop_origin",
    "center",
)


def _described(stats: dict[str, Any], mode: str, quantize: str | None) -> dict[str, Any]:
    described = {**stats, "mode": mode}
    if quantize:
        described["quantized"] = quantize
    return described


def cached_stats(source: Path, max_size: int | None = None) -> dict[str, Any] | None:
    """Stats recorded by an earlier ``preview`` of this exact file, if any."""

    try:
        key = _cache_key(Path(source), max_size or MAX_PREVIEW_SIZE)
    except OSError:
        return None
    stats = _read_json(PREVIEW_DIR / f"{key}.json")
    if stats is None:
        return None
    return {name: stats[name] for name in STAT_NAMES if name in stats}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write_json(path: Path, value: dict[str, Any]) -> None:
    tmp = _temporary(path)
    try:
        tmp.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def stats_header(stats: dict[str, Any] | None) -> str:
    """Compact JSON for the ``X-Map-Stats`` response header.

    The ``stats_scope`` identifies full-map statistics unless a crop was
    requested before an overview. DMEAN/RMS in the MRC header always
    describe the delivered grid before quantization.

    Holds ``min``, ``max``, ``mean``, ``rms``, ``shape``
    (voxels along X, Y, Z), ``voxel_size`` and ``origin`` (Å), the
    ``bin_factor``, the ``mode`` (``"overview"`` or ``"crop"``), ``quantized``
    (``"int8"`` when encoded), and the geometry of the grid sent:
    ``preview_shape``/``preview_voxel_size``/``preview_origin`` for a binned
    overview, ``crop_shape``/``crop_origin``/``center`` for a crop.
    """

    if not stats:
        return ""
    return json.dumps({key: stats[key] for key in _HEADER_KEYS if stats.get(key) is not None}, separators=(",", ":"))
