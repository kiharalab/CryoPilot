"""Tests for map overviews and crops: binning, Mol* scaled int8, gzip, and axis order.

Maps are built from first principles: a Gaussian peak at a known point in Å,
written with a chosen MAPC/MAPR/MAPS. Served maps are decoded the way Mol*
reads them, from the raw header bytes, so the tests do not reuse the code
under test to interpret its own output.

Run from the repository root:
    .venv/bin/python -m pytest app/tests/test_volumes.py -q
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
import mmap
import struct
import sys
import warnings
from pathlib import Path
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mrcfile  # noqa: E402

from app.server import config  # noqa: E402

if config.APP_HOME == Path("~/.cryopilot/app").expanduser():
    pytest.skip("the app home is the user's real one; run with CRYOPILOT_APP_HOME set", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from app.server import auth, cryosparc_jobs, files as file_roots, relay, routes_cryosparc, volumes  # noqa: E402
from app.server.main import app  # noqa: E402
from app.server.state import store  # noqa: E402

HEADERS = {"Authorization": f"Bearer {auth.TOKEN}"}
VOXEL = np.array([1.1, 1.2, 1.3])
ORIGIN = np.array([-20.9, 6.0, 13.0])


# ----------------------------------------------------------------- helpers
def gaussian(size_xyz, peak_index, *, voxel=VOXEL, origin=ORIGIN, sigma=2.6, noise=0.01, seed=0) -> np.ndarray:
    """A (Z, Y, X) float32 map with a unit Gaussian centred on voxel ``peak_index`` (X, Y, Z), plus noise."""

    peak = origin + np.asarray(peak_index) * voxel
    axes = [origin[a] + np.arange(size_xyz[a]) * voxel[a] for a in range(3)]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    r2 = (x - peak[0]) ** 2 + (y - peak[1]) ** 2 + (z - peak[2]) ** 2
    data = np.exp(-r2 / (2 * sigma**2))
    data += noise * np.random.default_rng(seed).standard_normal(data.shape)
    return data.astype(np.float32)


def write_map(path: Path, data_zyx: np.ndarray, *, voxel=VOXEL, origin=ORIGIN, axes=(1, 2, 3), use_start=False) -> Path:
    """Write ``data_zyx`` with columns, rows, sections along the spatial axes ``axes`` (MAPC, MAPR, MAPS).

    With ``use_start`` the position goes in NCSTART/NRSTART/NSSTART (in
    column/row/section order) instead of ORIGIN.
    """

    mapc, mapr, maps = axes
    # numpy axis k of data_zyx is spatial axis 2 - k; the file stores (sections, rows, columns).
    stored = np.ascontiguousarray(data_zyx.transpose([3 - maps, 3 - mapr, 3 - mapc]))
    size_xyz = data_zyx.shape[::-1]
    with mrcfile.new(str(path), overwrite=True) as mrc:
        mrc.set_data(stored)
        mrc.header.mx, mrc.header.my, mrc.header.mz = size_xyz
        mrc.header.cella.x, mrc.header.cella.y, mrc.header.cella.z = (float(v) for v in np.asarray(voxel) * size_xyz)
        mrc.header.mapc, mrc.header.mapr, mrc.header.maps = axes
        if use_start:
            start_xyz = np.rint(np.asarray(origin) / np.asarray(voxel)).astype(int)
            mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart = (int(start_xyz[a - 1]) for a in axes)
            mrc.header.origin.x = mrc.header.origin.y = mrc.header.origin.z = 0.0
        else:
            mrc.header.origin.x, mrc.header.origin.y, mrc.header.origin.z = (float(v) for v in origin)
    return path


def raw_bytes(path_or_bytes, gzipped=None) -> bytes:
    raw = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    if gzipped or (gzipped is None and raw[:2] == b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    return raw


def as_viewer(path_or_bytes, gzipped=None) -> SimpleNamespace:
    """Read a served map as Mol* would: standard axis order, scaled int8 decoded from the raw header."""

    raw = raw_bytes(path_or_bytes, gzipped)
    nx, ny, nz, mode = struct.unpack_from("<4i", raw, 0)
    mx, my, mz = struct.unpack_from("<3i", raw, 28)
    cella = np.array(struct.unpack_from("<3f", raw, 40))
    mapc_r_s = struct.unpack_from("<3i", raw, 64)
    dmin, dmax, dmean = struct.unpack_from("<3f", raw, 76)
    nsymbt = struct.unpack_from("<i", raw, 92)[0]
    flags = struct.unpack_from("<ii", raw, 156)
    origin = np.array(struct.unpack_from("<3f", raw, 196))
    rms = struct.unpack_from("<f", raw, 216)[0]
    assert mapc_r_s == (1, 2, 3), "served maps use the standard axis order"
    dtype = {0: np.int8, 2: np.float32}[mode]
    values = np.frombuffer(raw, dtype=dtype, offset=1024 + nsymbt, count=nx * ny * nz).reshape(nz, ny, nx)
    if mode == 0 and flags == (-128, 127):
        s = (dmax - dmin) / 255.0
        c = 0.5 * (dmin + dmax + s)
        data = s * values.astype(np.float64) + c
    else:
        data = values.astype(np.float64)
    return SimpleNamespace(
        data=data, codes=values, mode=mode, flags=flags, voxel=cella / np.array([mx, my, mz]), origin=origin,
        dmin=dmin, dmax=dmax, dmean=dmean, rms=rms, shape_xyz=[nx, ny, nz],
    )


def peak_world(view: SimpleNamespace) -> np.ndarray:
    """World position (Å) of the brightest voxel."""

    k, j, i = np.unravel_index(int(np.argmax(view.data)), view.data.shape)
    return view.origin + np.array([i, j, k]) * view.voxel


def centroid_world(view: SimpleNamespace, threshold=0.2) -> np.ndarray:
    """Density-weighted centre (Å) of everything above ``threshold``."""

    weights = np.where(view.data > threshold, view.data, 0.0)
    k, j, i = np.indices(view.data.shape)
    index = np.array([(weights * a).sum() for a in (i, j, k)]) / weights.sum()
    return view.origin + index * view.voxel


@pytest.fixture(autouse=True)
def preview_dir(tmp_path, monkeypatch):
    directory = tmp_path / "previews"
    monkeypatch.setattr(volumes, "PREVIEW_DIR", directory)
    return directory


# ----------------------------------------------------------- overview binning
SIZE = (200, 150, 136)  # X, Y, Z; longest side 200 -> factor 2 at max_size 128
PEAK = (101, 66, 40)


@pytest.fixture
def big_map(tmp_path):
    return write_map(tmp_path / "big.mrc", gaussian(SIZE, PEAK))


def test_overview_bins_to_max_size_and_is_cached(big_map, monkeypatch):
    served, stats = volumes.preview(big_map, 128)
    view = as_viewer(served)
    assert view.shape_xyz == [100, 75, 68]
    assert view.voxel == pytest.approx(VOXEL * 2, abs=1e-5)
    # Mean-pooling by 2 moves the first voxel centre half an original voxel along every axis.
    assert view.origin == pytest.approx(ORIGIN + 0.5 * VOXEL, abs=1e-4)
    # Binning keeps the peak in place (noise-free twin: thresholds bias a coarse centroid).
    clean = write_map(big_map.with_name("clean.mrc"), gaussian(SIZE, PEAK, noise=0))
    clean_view = as_viewer(volumes.preview(clean, 128)[0])
    peak = ORIGIN + np.array(PEAK) * VOXEL
    assert centroid_world(clean_view, threshold=1e-3) == pytest.approx(peak, abs=5e-3)

    data = gaussian(SIZE, PEAK).astype(np.float64)
    assert stats["mode"] == "overview" and stats["bin_factor"] == 2
    assert stats["min"] == pytest.approx(data.min(), rel=1e-6)
    assert stats["max"] == pytest.approx(data.max(), rel=1e-6)
    assert stats["mean"] == pytest.approx(data.mean(), abs=1e-6)
    assert stats["rms"] == pytest.approx(data.std(), rel=1e-5)
    assert stats["shape"] == list(SIZE)
    assert stats["voxel_size"] == pytest.approx(list(VOXEL))
    assert stats["origin"] == pytest.approx(list(ORIGIN))
    assert stats["preview_shape"] == [100, 75, 68]
    assert stats["preview_voxel_size"] == pytest.approx(list(VOXEL * 2))
    assert "quantized" not in stats

    def no_rescan(*args, **kwargs):
        raise AssertionError("scanned the map again although the preview is cached")

    monkeypatch.setattr(volumes, "_scan", no_rescan)
    again, cached = volumes.preview(big_map, 128)
    assert again == served and cached == stats
    # Every encoding of the same overview is made from the cached binned map.
    int8_path, int8_stats = volumes.preview(big_map, 128, quantize="int8", compress="gzip")
    assert int8_path != served and int8_stats["quantized"] == "int8"
    assert as_viewer(int8_path).shape_xyz == [100, 75, 68]


def test_stats_header_is_compact_json_with_the_wire_fields(big_map):
    _, stats = volumes.preview(big_map, 128, quantize="int8")
    header = volumes.stats_header(stats)
    assert " " not in header
    decoded = json.loads(header)
    for key in ("min", "max", "mean", "rms", "bin_factor", "shape", "voxel_size", "origin", "mode",
                "preview_shape", "preview_voxel_size"):
        assert key in decoded
    assert decoded["mode"] == "overview" and decoded["quantized"] == "int8"
    assert volumes.stats_header(None) == ""


def test_default_preview_is_unchanged(tmp_path, monkeypatch):
    # Desktop calls preview(path): 256 voxels a side, float32, uncompressed; small maps as they are.
    small = write_map(tmp_path / "small.mrc", gaussian((40, 36, 30), (20, 18, 15)))
    served, stats = volumes.preview(small)
    assert served == small and stats["bin_factor"] == 1
    assert "preview_shape" not in stats

    monkeypatch.setattr(volumes, "MAX_PREVIEW_SIZE", 16)
    served, stats = volumes.preview(small)
    view = as_viewer(served)
    assert view.mode == 2 and stats["bin_factor"] == 3 and view.shape_xyz == [13, 12, 10]
    assert volumes.cached_stats(small)["max"] == pytest.approx(stats["max"])


def test_stats_written_before_geometry_was_recorded_are_rebuilt(big_map, preview_dir):
    served, stats = volumes.preview(big_map, 128)
    stats_path = preview_dir / f"{volumes._cache_key(big_map, 128)}.json"
    old = {name: stats[name] for name in ("min", "max", "mean", "rms", "bin_factor")}
    stats_path.write_text(json.dumps(old))
    _, rebuilt = volumes.preview(big_map, 128)
    assert rebuilt["origin"] == pytest.approx(list(ORIGIN))


# ------------------------------------------------------------- scaled int8
def test_int8_overview_uses_the_mol_star_scaled_header(big_map):
    float_path, _ = volumes.preview(big_map, 128)
    int8_path, stats = volumes.preview(big_map, 128, quantize="int8")
    raw = int8_path.read_bytes()
    assert struct.unpack_from("<i", raw, 12)[0] == 0  # MODE 0, signed bytes
    assert struct.unpack_from("<ii", raw, 156) == (-128, 127)
    assert stats["quantized"] == "int8"
    with mrcfile.open(str(int8_path), permissive=True) as mrc:
        assert mrc.data.dtype == np.int8

    reference = as_viewer(float_path).data
    view = as_viewer(int8_path)
    mean, rms = reference.mean(), reference.std()
    qmin, qmax = max(reference.min(), mean - 3 * rms), reference.max()
    assert view.dmin == pytest.approx(qmin, rel=1e-5) and view.dmax == pytest.approx(qmax, rel=1e-5)
    # DMEAN and RMS describe the real densities, not the codes.
    assert view.dmean == pytest.approx(mean, abs=1e-5) and view.rms == pytest.approx(rms, rel=1e-4)
    assert view.codes.min() == -128 and view.codes.max() == 127

    step = (qmax - qmin) / 255
    inside = reference >= qmin
    assert np.abs(view.data - reference)[inside].max() <= step / 2 + 1e-6
    assert view.data[~inside] == pytest.approx(qmin, abs=1e-6)
    assert np.allclose(view.origin, as_viewer(float_path).origin) and np.allclose(view.voxel, as_viewer(float_path).voxel)


def test_quantize_int8_matches_the_mol_star_formula():
    data = np.linspace(-1.0, 4.0, 1000, dtype=np.float32).reshape(10, 10, 10)
    codes, header = volumes.quantize_int8(data)
    s = (header["dmax"] - header["dmin"]) / 255
    c = 0.5 * (header["dmin"] + header["dmax"] + s)
    decoded = s * codes.astype(np.float64) + c
    kept = data >= header["dmin"]
    assert np.abs(decoded - data)[kept].max() <= s / 2 + 1e-6
    assert header["dmean"] == pytest.approx(float(data.mean()), abs=1e-6)
    assert header["rms"] == pytest.approx(float(data.std()), rel=1e-5)
    # The lowest code decodes to DMIN and the highest to DMAX.
    assert s * -128 + c == pytest.approx(header["dmin"]) and s * 127 + c == pytest.approx(header["dmax"])


def test_constant_map_quantizes_cleanly(tmp_path):
    flat = write_map(tmp_path / "flat.mrc", np.full((20, 20, 20), 3.5, dtype=np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        served, stats = volumes.preview(flat, quantize="int8")
    view = as_viewer(served)
    assert view.flags == (-128, 127)
    assert view.dmin == view.dmax == pytest.approx(3.5)
    assert np.all(view.codes == -128)
    assert view.data == pytest.approx(np.full((20, 20, 20), 3.5))
    assert stats["rms"] == 0 and stats["min"] == stats["max"] == pytest.approx(3.5)


def test_small_map_still_gets_an_encoded_copy(tmp_path):
    data = gaussian((40, 36, 30), (20, 18, 15))
    small = write_map(tmp_path / "small.mrc", data)
    plain, _ = volumes.preview(small, 128)
    assert plain == small

    packed, stats = volumes.preview(small, 128, compress="gzip")
    assert packed != small and packed.name.endswith(".mrc.gz") and stats["bin_factor"] == 1
    view = as_viewer(packed, gzipped=True)
    assert view.mode == 2 and np.array_equal(view.data, data)
    assert view.origin == pytest.approx(ORIGIN, abs=1e-4)

    quantized, _ = volumes.preview(small, 128, quantize="int8")
    assert quantized != small and as_viewer(quantized).flags == (-128, 127)


def test_gzip_overview_round_trips(big_map):
    plain, _ = volumes.preview(big_map, 128)
    packed, _ = volumes.preview(big_map, 128, quantize="int8", compress="gzip")
    unpacked, _ = volumes.preview(big_map, 128, quantize="int8")
    assert packed.read_bytes()[:2] == b"\x1f\x8b"
    assert gzip.decompress(packed.read_bytes()) == unpacked.read_bytes()
    # Written again later, the same overview gives the same bytes (no timestamps).
    unpacked.unlink()
    assert volumes.preview(big_map, 128, quantize="int8")[0].read_bytes() == gzip.decompress(packed.read_bytes())
    label = raw_bytes(packed)[224:304].rstrip(b"\0 ")
    assert label.startswith(b"CryoPilot preview: big.mrc mean-pooled by 2")
    assert struct.unpack_from("<i", raw_bytes(packed), 220)[0] == 1
    assert packed.stat().st_size < unpacked.stat().st_size < plain.stat().st_size


# ---------------------------------------------------------------- axis order
CROP_SIZE_XYZ = (64, 56, 48)
CROP_PEAK = (37, 21, 30)


@pytest.fixture(params=list(permutations((1, 2, 3))), ids=lambda axes: "".join("xyz"[a - 1] for a in axes))
def axes(request):
    return request.param


@pytest.fixture
def crop_maps(tmp_path, axes):
    """The same map stored in the standard order and in ``axes`` order (position in NxSTART)."""

    origin = np.array([-8, 5, 3]) * VOXEL  # whole voxels, so NxSTART can hold it
    data = gaussian(CROP_SIZE_XYZ, CROP_PEAK, origin=origin)
    standard = write_map(tmp_path / "standard.mrc", data, origin=origin)
    permuted = write_map(tmp_path / f"permuted_{''.join(map(str, axes))}.mrc", data, origin=origin, axes=axes, use_start=True)
    peak = origin + np.array(CROP_PEAK) * VOXEL
    return SimpleNamespace(data=data, origin=origin, standard=standard, permuted=permuted, peak=peak)


def test_crop_places_the_peak_where_it_is_in_the_map(crop_maps):
    # The density's centre in the whole map (standard order, read directly).
    full_centroid = centroid_world(as_viewer(crop_maps.standard))
    for source in (crop_maps.standard, crop_maps.permuted):
        served, stats = volumes.crop(source, tuple(crop_maps.peak + 0.3), crop_size=32)
        view = as_viewer(served)
        assert view.voxel == pytest.approx(VOXEL, abs=1e-5)
        assert peak_world(view) == pytest.approx(crop_maps.peak, abs=1e-4)
        assert centroid_world(view) == pytest.approx(full_centroid, abs=1e-4)
        assert stats["mode"] == "crop" and stats["bin_factor"] == 1
        assert stats["crop_shape"] == [32, 32, 32] == view.shape_xyz
        assert stats["crop_origin"] == pytest.approx(list(view.origin), abs=1e-4)
        assert stats["center"] == pytest.approx(list(crop_maps.peak + 0.3))
        assert stats["shape"] == list(CROP_SIZE_XYZ)
        assert stats["origin"] == pytest.approx(list(crop_maps.origin))


def test_permuted_map_crops_and_bins_like_its_standard_twin(crop_maps):
    center = tuple(crop_maps.peak)
    standard = as_viewer(volumes.crop(crop_maps.standard, center, crop_size=40)[0])
    permuted = as_viewer(volumes.crop(crop_maps.permuted, center, crop_size=40)[0])
    assert np.array_equal(standard.data, permuted.data)
    assert permuted.origin == pytest.approx(standard.origin, abs=1e-5)

    standard_preview = as_viewer(volumes.preview(crop_maps.standard, 32)[0])
    permuted_path, permuted_stats = volumes.preview(crop_maps.permuted, 32)
    permuted_preview = as_viewer(permuted_path)
    assert np.allclose(standard_preview.data, permuted_preview.data, atol=1e-6)
    assert permuted_preview.origin == pytest.approx(standard_preview.origin, abs=1e-5)
    assert permuted_preview.voxel == pytest.approx(standard_preview.voxel, abs=1e-6)
    assert permuted_stats["shape"] == list(CROP_SIZE_XYZ)
    assert permuted_stats["origin"] == pytest.approx(list(crop_maps.origin))


def test_crop_reads_only_the_sections_it_needs(crop_maps, monkeypatch):
    reads = []
    real = volumes._sections

    def recording(source, geometry):
        cm = real(source, geometry)

        class Wrapper:
            def __enter__(self):
                read = cm.__enter__()

                def tracked(z0, count, r0, r1, c0, c1):
                    reads.append((z0, count, r0, r1, c0, c1))
                    return read(z0, count, r0, r1, c0, c1)

                return tracked

            def __exit__(self, *exc):
                return cm.__exit__(*exc)

        return Wrapper()

    monkeypatch.setattr(volumes, "_sections", recording)
    volumes.crop(crop_maps.standard, tuple(crop_maps.peak), crop_size=32)
    # Sections run along Z; the box is 32 voxels along each axis.
    assert reads == [(CROP_PEAK[2] - 16, 32, CROP_PEAK[1] - 16, CROP_PEAK[1] + 16, CROP_PEAK[0] - 16, CROP_PEAK[0] + 16)]


def test_crop_works_where_mmap_is_refused(crop_maps, monkeypatch):
    center = tuple(crop_maps.peak)
    mapped = as_viewer(volumes.crop(crop_maps.permuted, center, crop_size=32)[0]).data

    def refuse(*args, **kwargs):
        raise OSError(19, "No such device")

    monkeypatch.setattr(volumes, "PREVIEW_DIR", volumes.PREVIEW_DIR / "no-mmap")
    monkeypatch.setattr(mmap, "mmap", refuse)
    read = as_viewer(volumes.crop(crop_maps.permuted, center, crop_size=32)[0]).data
    assert np.array_equal(mapped, read)


def test_crop_is_clamped_at_the_map_edges(crop_maps):
    corner = crop_maps.origin + np.array([2, 1, 3]) * VOXEL
    served, stats = volumes.crop(crop_maps.standard, tuple(corner), crop_size=32)
    view = as_viewer(served)
    # Centred on voxel (2, 1, 3): the box keeps indices 0..(i + 16) on each axis.
    assert stats["crop_shape"] == [18, 17, 19] == view.shape_xyz
    assert view.origin == pytest.approx(crop_maps.origin, abs=1e-4)
    expected = crop_maps.data[:19, :17, :18]
    assert np.array_equal(view.data, expected)


def test_crop_outside_the_map_is_refused(crop_maps):
    far = crop_maps.origin + np.array([CROP_SIZE_XYZ[0] + 60, 10, 10]) * VOXEL  # beyond half a 96 box
    with pytest.raises(volumes.VolumeRequestError, match="outside the map"):
        volumes.crop(crop_maps.standard, tuple(far))
    with pytest.raises(volumes.VolumeRequestError):
        volumes.crop(crop_maps.standard, (float("nan"), 0.0, 0.0))


def test_crop_stats_describe_the_full_map_once_previewed(crop_maps):
    _, before = volumes.crop(crop_maps.standard, tuple(crop_maps.peak), crop_size=32)
    assert before["stats_scope"] == "crop"
    _, full = volumes.preview(crop_maps.standard, 32)
    _, after = volumes.crop(crop_maps.standard, tuple(crop_maps.peak), crop_size=32, quantize="int8", compress="gzip")
    assert after["stats_scope"] == "map"
    assert {k: after[k] for k in volumes.STAT_NAMES} == {k: full[k] for k in volumes.STAT_NAMES}
    assert after["quantized"] == "int8"


def test_crop_is_cached_by_voxel(crop_maps, monkeypatch):
    first, _ = volumes.crop(crop_maps.standard, tuple(crop_maps.peak), crop_size=32)

    def no_reads(*args, **kwargs):
        raise AssertionError("read the map although the crop is cached")

    monkeypatch.setattr(volumes, "_sections", no_reads)
    # A point in the same voxel gives the same box.
    again, _ = volumes.crop(crop_maps.standard, tuple(crop_maps.peak + 0.2 * VOXEL), crop_size=32)
    assert again == first


# ---------------------------------------------------------- option parsing
@pytest.mark.parametrize(
    "query",
    [
        {"max_size": 16},
        {"max_size": 512},
        {"crop_size": 16},
        {"crop_size": 256},
        {"quantize": "int16"},
        {"compress": "br"},
        {"cx": 1.0, "cy": 2.0},
        {"cz": 1.0},
        {"cx": float("nan"), "cy": 0.0, "cz": 0.0},
        {"cx": 0.0, "cy": float("inf"), "cz": 0.0},
    ],
)
def test_invalid_options_are_refused(query):
    with pytest.raises(volumes.VolumeRequestError):
        volumes.VolumeRequest.from_query(volumes.VolumeQuery(**query))


def test_options_default_to_the_desktop_preview():
    request = volumes.VolumeRequest.from_query(volumes.VolumeQuery())
    assert request == volumes.VolumeRequest(max_size=None, quantize=None, compress=None, center=None, crop_size=96)
    crop = volumes.VolumeRequest.from_query(volumes.VolumeQuery(cx=1, cy=-2.5, cz=3, crop_size=128, quantize="int8"))
    assert crop.center == (1.0, -2.5, 3.0) and crop.crop_size == 128 and crop.quantize == "int8"


# ------------------------------------------------------------------ routes
@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def project_map(tmp_path):
    project = store.create_project(title=f"Volumes {tmp_path.name}", parent_directory=str(tmp_path))
    file_roots.ensure_project_dirs(project["slug"])
    folder = file_roots.root_path(project["slug"], "files")
    folder.mkdir(parents=True, exist_ok=True)
    origin = np.array([-8, 5, 3]) * VOXEL
    data = gaussian(SIZE, PEAK, origin=origin)
    write_map(folder / "emd_1.map", data, origin=origin)
    return SimpleNamespace(project=project, path=folder / "emd_1.map", origin=origin, data=data)


def raw(client, project_map, **params):
    return client.get(
        f"/api/projects/{project_map.project['id']}/files/raw",
        params={"root": "files", "path": "emd_1.map", **params},
        headers=HEADERS,
    )


def test_files_route_default_preview_is_unchanged(client, project_map):
    response = raw(client, project_map, preview=1)
    assert response.status_code == 200, response.text
    served, stats = volumes.preview(project_map.path)
    assert response.content == served.read_bytes()
    assert "x-map-encoding" not in response.headers and "content-encoding" not in response.headers
    header = json.loads(response.headers["x-map-stats"])
    assert header["bin_factor"] == 1 and header["mode"] == "overview"
    assert response.content == project_map.path.read_bytes()  # under 256 a side: the map as it is

    full = raw(client, project_map)
    assert full.content == project_map.path.read_bytes() and "x-map-stats" not in full.headers


def test_files_route_default_preview_bins_large_maps(client, project_map, monkeypatch):
    monkeypatch.setattr(volumes, "MAX_PREVIEW_SIZE", 128)
    response = raw(client, project_map, preview=1)
    assert response.status_code == 200, response.text
    served, _ = volumes.preview(project_map.path)
    assert response.content == served.read_bytes()
    assert 'filename="emd_1_preview.mrc"' in response.headers["content-disposition"]
    view = as_viewer(response.content)
    assert view.mode == 2 and view.shape_xyz == [100, 75, 68]
    assert json.loads(response.headers["x-map-stats"])["bin_factor"] == 2


def test_files_route_serves_a_quantized_gzip_overview(client, project_map):
    response = raw(client, project_map, preview=1, max_size=128, quantize="int8", compress="gzip")
    assert response.status_code == 200, response.text
    assert response.headers["x-map-encoding"] == "gzip"
    assert "content-encoding" not in response.headers
    assert 'filename="emd_1_preview.mrc.gz"' in response.headers["content-disposition"]
    view = as_viewer(response.content, gzipped=True)
    assert view.mode == 0 and view.flags == (-128, 127) and view.shape_xyz == [100, 75, 68]
    stats = json.loads(response.headers["x-map-stats"])
    assert stats["bin_factor"] == 2 and stats["quantized"] == "int8" and stats["preview_shape"] == [100, 75, 68]


def test_files_route_serves_a_crop(client, project_map):
    peak = project_map.origin + np.array(PEAK) * VOXEL
    response = raw(client, project_map, preview=1, cx=peak[0], cy=peak[1], cz=peak[2], crop_size=48)
    assert response.status_code == 200, response.text
    assert 'filename="emd_1_crop.mrc"' in response.headers["content-disposition"]
    view = as_viewer(response.content)
    assert view.shape_xyz == [48, 48, 48]
    assert peak_world(view) == pytest.approx(peak, abs=1e-4)
    stats = json.loads(response.headers["x-map-stats"])
    assert stats["mode"] == "crop" and stats["crop_shape"] == [48, 48, 48]
    assert stats["center"] == pytest.approx(list(peak))


@pytest.mark.parametrize(
    "params",
    [
        {"max_size": 16},
        {"max_size": 300},
        {"crop_size": 8, "cx": 0, "cy": 0, "cz": 0},
        {"crop_size": 200},
        {"quantize": "fp16"},
        {"compress": "zstd"},
        {"cx": 1.0},
        {"cx": 1.0, "cy": 2.0},
        {"cx": "nan", "cy": 0, "cz": 0},
        {"cx": 0, "cy": 0, "cz": "inf"},
        {"cx": 1e6, "cy": 0, "cz": 0},
    ],
)
def test_files_route_refuses_bad_options(client, project_map, params):
    response = raw(client, project_map, preview=1, **params)
    assert response.status_code == 422, response.text


def test_files_route_ignores_options_unless_previewing(client, project_map):
    response = raw(client, project_map, max_size=1, quantize="nope")
    assert response.status_code == 200 and response.content == project_map.path.read_bytes()
    download = raw(client, project_map, preview=1, download=1, compress="gzip")
    assert download.status_code == 200 and download.content == project_map.path.read_bytes()
    assert "x-map-encoding" not in download.headers


@pytest.fixture
def cryosparc_map(tmp_path, monkeypatch):
    origin = np.array([-8, 5, 3]) * VOXEL
    data = gaussian(SIZE, PEAK, origin=origin, noise=0)
    path = write_map(tmp_path / "J9_map_sharp.mrc", data, origin=origin, axes=(3, 1, 2))
    session = {"id": "s1", "kind": "reconstruction"}
    monkeypatch.setattr(routes_cryosparc, "_reconstruction_session", lambda session_id: session)
    monkeypatch.setattr(
        cryosparc_jobs,
        "volume_file",
        lambda session, job, name: (path, {"name": name}, {"uid": job}, SimpleNamespace(project_uid="P1")),
    )
    return SimpleNamespace(path=path, origin=origin, peak=origin + np.array(PEAK) * VOXEL)


def cryosparc_volume(client, **params):
    return client.get("/api/sessions/s1/cryosparc/volume", params={"job": "J9", "name": "map_sharp", **params}, headers=HEADERS)


def test_cryosparc_route_keeps_the_desktop_defaults(client, cryosparc_map, monkeypatch):
    full = cryosparc_volume(client, preview=0)
    assert full.content == cryosparc_map.path.read_bytes()
    assert 'filename="P1_J9_map_sharp.mrc"' in full.headers["content-disposition"]

    monkeypatch.setattr(volumes, "MAX_PREVIEW_SIZE", 128)
    response = cryosparc_volume(client)
    assert response.status_code == 200, response.text
    assert 'filename="P1_J9_map_sharp_preview.mrc"' in response.headers["content-disposition"]
    served, _ = volumes.preview(cryosparc_map.path)
    assert response.content == served.read_bytes()
    assert as_viewer(response.content).mode == 2
    assert json.loads(response.headers["x-map-stats"])["bin_factor"] == 2


def test_cryosparc_route_serves_mobile_overview_and_crop(client, cryosparc_map):
    overview = cryosparc_volume(client, max_size=128, quantize="int8", compress="gzip")
    assert overview.status_code == 200, overview.text
    assert overview.headers["x-map-encoding"] == "gzip" and "content-encoding" not in overview.headers
    assert 'filename="P1_J9_map_sharp_preview.mrc.gz"' in overview.headers["content-disposition"]
    view = as_viewer(overview.content, gzipped=True)
    assert view.flags == (-128, 127) and view.shape_xyz == [100, 75, 68]
    assert centroid_world(view, threshold=1e-2) == pytest.approx(cryosparc_map.peak, abs=0.02)

    cx, cy, cz = cryosparc_map.peak
    crop = cryosparc_volume(client, cx=cx, cy=cy, cz=cz, quantize="int8", compress="gzip")
    assert crop.status_code == 200, crop.text
    assert 'filename="P1_J9_map_sharp_crop.mrc.gz"' in crop.headers["content-disposition"]
    view = as_viewer(crop.content, gzipped=True)
    assert view.shape_xyz == [96, 96, 88]  # z: peak at voxel 40 < 48, cut at the map edge
    assert peak_world(view) == pytest.approx(cryosparc_map.peak, abs=1e-4)
    stats = json.loads(crop.headers["x-map-stats"])
    assert stats["mode"] == "crop" and stats["stats_scope"] == "map" and stats["quantized"] == "int8"

    assert cryosparc_volume(client, cx=cx, cy=cy).status_code == 422
    assert cryosparc_volume(client, cx=cx + 1e5, cy=cy, cz=cz).status_code == 422
    assert cryosparc_volume(client, max_size=1024).status_code == 422


def test_scaled_input_preserves_density_units_when_binned_and_cropped(tmp_path):
    data = gaussian((67, 55, 53), (33, 29, 27))
    source = write_map(tmp_path / "float.mrc", data)
    scaled, _ = volumes.preview(source, quantize="int8")
    decoded = as_viewer(scaled).data
    binned, stats = volumes.preview(scaled, 32)
    assert stats["mean"] == pytest.approx(decoded.mean(), abs=1e-7)
    assert stats["rms"] == pytest.approx(decoded.std(), abs=1e-7)
    assert as_viewer(binned).data[9, 9, 11] == pytest.approx(decoded[27:30, 27:30, 33:36].mean())
    cropped, _ = volumes.crop(scaled, tuple(ORIGIN + [33, 29, 27] * VOXEL), crop_size=32)
    assert np.allclose(as_viewer(cropped).data, decoded[11:43, 13:45, 17:49], atol=1e-7)


def test_nonfinite_density_and_mixed_origin_on_odd_grid(tmp_path):
    data = gaussian((67, 55, 53), (33, 29, 27))
    source = write_map(tmp_path / "odd.mrc", data, axes=(3, 2, 1), origin=[0, 4, -3])
    with mrcfile.mmap(source, mode="r+") as mrc:
        mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart = 7, 8, 9
        mrc.data[0, 0, :3] = [np.nan, np.inf, -np.inf]
    path, stats = volumes.preview(source, 32, quantize="int8")
    grid = as_viewer(path)
    assert grid.shape_xyz == [22, 18, 17]
    assert grid.origin == pytest.approx([0, 4, -3] + VOXEL)
    assert np.isfinite(grid.data).all()
    data[:3, 0, 0] = np.nan
    assert stats["rms"] == pytest.approx(np.nanstd(data), rel=1e-5)
    assert stats["stats_scope"] == "map"
    assert grid.rms != pytest.approx(stats["rms"])


def test_crop_center_must_be_inside_even_when_box_overlaps(tmp_path):
    source = write_map(tmp_path / "box.mrc", np.zeros((64, 64, 64), np.float32), voxel=[0.5] * 3, origin=[0] * 3)
    for x in (-1, 32, 1.7e308):
        with pytest.raises(volumes.VolumeRequestError, match="outside"):
            volumes.crop(source, (x, 10, 10))


def test_prune_leaves_unrelated_files_and_links_alone(preview_dir):
    preview_dir.mkdir()
    unowned = preview_dir / "user.mrc"
    unowned.write_bytes(b"untouched")
    link = preview_dir / ("a" * 40 + ".mrc")
    link.symlink_to(unowned)
    old = preview_dir / ("b" * 40 + ".int8.mrc.gz")
    old.write_bytes(b"evict me")
    volumes._prune(preview_dir, 0, keep=set())
    assert unowned.read_bytes() == b"untouched" and link.is_symlink()
    assert not old.exists()


def test_download_and_gzipped_sources_bypass_preview_validation(client, project_map):
    original = project_map.path.read_bytes()
    packed = gzip.compress(original, compresslevel=1)
    project_map.path.with_suffix(".mrc.gz").write_bytes(packed)
    for params, expected in [
        ({"preview": 0}, original), ({"preview": 1, "download": True}, original),
        ({"preview": 1, "path": "emd_1.mrc.gz"}, packed),
    ]:
        response = raw(client, project_map, **params, cx="invalid", compress="gzip")
        assert response.status_code == 200 and response.content == expected
        assert "x-map-encoding" not in response.headers and "x-map-stats" not in response.headers


def test_cryosparc_preview_off_ignores_malformed_options(client, cryosparc_map):
    response = cryosparc_volume(client, preview=0, max_size="bad", crop_size="bad")
    assert response.status_code == 200 and response.content == cryosparc_map.path.read_bytes()


def test_stats_keep_small_variations_on_a_large_baseline(tmp_path):
    data = np.full((64, 64, 64), 1e8, dtype=np.float32)
    data[::7] += np.spacing(data[0, 0, 0])
    source = write_map(tmp_path / "baseline.mrc", data)
    _, stats = volumes.preview(source, 32)
    assert stats["rms"] == pytest.approx(data.std(dtype=np.float64), rel=1e-6)


@pytest.mark.parametrize("offset, value", [(28, 0), (92, -1), (92, 2**31 - 1), (0, -2)])
def test_rejects_invalid_geometry_before_allocating(tmp_path, offset, value):
    source = write_map(tmp_path / "invalid.mrc", np.ones((10, 10, 10), dtype=np.float32))
    with source.open("r+b") as handle:
        handle.seek(offset)
        handle.write(struct.pack("<i", value))
    with pytest.raises(volumes.VolumeError):
        volumes.preview(source, 32)


def test_cached_overview_recovers_pruned_map_statistics(tmp_path):
    data = gaussian((64, 63, 62), (32, 35, 36))
    source = write_map(tmp_path / "cache.mrc", data)
    path, original = volumes.preview(source, 32, quantize="int8")
    volumes._map_stats_path(source).unlink()
    assert volumes.preview(source, 32, quantize="int8")[0] == path
    _, stats = volumes.crop(source, tuple(ORIGIN + [32, 35, 36] * VOXEL), crop_size=32)
    assert stats["stats_scope"] == "map"
    assert stats["rms"] == original["rms"]


def test_gzip_and_stats_survive_the_real_tunnel_handler(project_map):
    async def get(max_response):
        frames = []

        async def emit(frame):
            frames.append(frame)

        request = {
            "rid": "preview", "method": "GET", "path": f"/api/projects/{project_map.project['id']}/files/raw",
            "query": {"root": "files", "path": "emd_1.map", "preview": "1", "max_size": "128",
                      "quantize": "int8", "compress": "gzip"},
        }
        await relay.serve_request(app, request, emit, asyncio.Event(), max_response=max_response)
        assert frames[-1]["op"] == "res_end" and frames[-1]["error"] is None
        return frames[0], b"".join(base64.b64decode(frame["b64"]) for frame in frames[1:-1])

    head, body = asyncio.run(get(relay.MAX_RESPONSE_BODY))
    assert head["status"] == 200 and len(body) < 12 * 1024**2
    assert head["headers"]["x-map-encoding"] == "gzip" and "content-encoding" not in head["headers"]
    assert json.loads(head["headers"]["x-map-stats"])["stats_scope"] == "map"
    assert as_viewer(body, gzipped=True).shape_xyz == [100, 75, 68]
    assert asyncio.run(get(len(body) - 1))[0]["status"] == 413
