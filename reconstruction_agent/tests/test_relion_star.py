"""Tests for the CryoSPARC <-> RELION metadata conversion. All offline."""

import numpy as np
import pytest

import relion_star as rstar


def random_poses(count, seed=0):
    rng = np.random.default_rng(seed)
    axes = rng.normal(size=(count, 3))
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    return axes * rng.uniform(0.05, np.pi - 0.05, size=(count, 1))


def particles(count=6, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "uid": np.arange(1000, 1000 + count, dtype=np.uint64),
        "blob/path": np.array(["J9/extract/a_particles.mrc"] * (count // 2) + ["J9/extract/b_particles.mrc"] * (count - count // 2)),
        "blob/idx": np.array(list(range(count // 2)) + list(range(count - count // 2)), dtype=np.uint32),
        "blob/shape": np.tile(np.array([64, 64], dtype=np.uint32), (count, 1)),
        "blob/psize_A": np.full(count, 1.25, dtype=np.float32),
        "blob/sign": np.full(count, -1.0, dtype=np.float32),
        "ctf/df1_A": rng.uniform(8000, 20000, count).astype(np.float32),
        "ctf/df2_A": rng.uniform(8000, 20000, count).astype(np.float32),
        "ctf/df_angle_rad": rng.uniform(0, np.pi, count).astype(np.float32),
        "ctf/phase_shift_rad": np.zeros(count, dtype=np.float32),
        "ctf/accel_kv": np.full(count, 300.0, dtype=np.float32),
        "ctf/cs_mm": np.full(count, 2.7, dtype=np.float32),
        "ctf/amp_contrast": np.full(count, 0.1, dtype=np.float32),
        "ctf/exp_group_id": np.array([1] * (count // 2) + [2] * (count - count // 2), dtype=np.uint32),
        "alignments3D/pose": random_poses(count, seed).astype(np.float32),
        "alignments3D/shift": rng.uniform(-4, 4, (count, 2)).astype(np.float32),
        "alignments3D/psize_A": np.full(count, 1.25, dtype=np.float32),
        "alignments3D/split": (np.arange(count) % 2).astype(np.uint32),
        "location/micrograph_uid": np.array([7] * (count // 2) + [8] * (count - count // 2), dtype=np.uint64),
        "location/micrograph_path": np.array(["J2/mic_a.mrc"] * (count // 2) + ["J2/mic_b.mrc"] * (count - count // 2)),
        "location/center_x_frac": rng.uniform(0.1, 0.9, count).astype(np.float32),
        "location/center_y_frac": rng.uniform(0.1, 0.9, count).astype(np.float32),
        "location/micrograph_shape": np.tile(np.array([4092, 5760], dtype=np.uint32), (count, 1)),
    }


def test_star_file_round_trip(tmp_path):
    optics = rstar.Table({"rlnOpticsGroup": np.array([1]), "rlnImagePixelSize": np.array([1.25])})
    table = rstar.Table(
        {
            "rlnImageName": np.array(["000001@a/b.mrcs", "000002@a/b.mrcs"], dtype=object),
            "rlnAngleRot": np.array([12.5, -170.25]),
            "rlnClassNumber": np.array([1, 3]),
        }
    )
    path = tmp_path / "particles.star"
    rstar.write_star(path, {"optics": optics, "particles": table})
    text = path.read_text()
    assert "data_optics" in text and "data_particles" in text and "# version 30001" in text
    blocks = rstar.read_star(path)
    assert list(blocks) == ["optics", "particles"]
    assert blocks["particles"].strings("rlnImageName").tolist() == ["000001@a/b.mrcs", "000002@a/b.mrcs"]
    assert np.allclose(blocks["particles"].floats("rlnAngleRot"), [12.5, -170.25])
    assert blocks["particles"].ints("rlnClassNumber").tolist() == [1, 3]


def test_reads_a_block_of_name_value_pairs(tmp_path):
    path = tmp_path / "model.star"
    path.write_text("data_model_general\n\n_rlnCurrentResolution  3.42\n_rlnNrClasses 4\n\ndata_model_classes\n\nloop_\n_rlnReferenceImage #1\n_rlnClassDistribution #2\na.mrc 0.25\nb.mrc 0.75\n")
    blocks = rstar.read_star(path)
    assert float(blocks["model_general"].value("rlnCurrentResolution")) == 3.42
    assert blocks["model_general"].value("rlnMissing", "none") == "none"
    assert np.allclose(blocks["model_classes"].floats("rlnClassDistribution"), [0.25, 0.75])


def test_euler_and_axis_angle_round_trips():
    poses = random_poses(200, seed=3)
    matrices = rstar.rodrigues_to_matrix(poses)
    assert np.allclose(rstar.rodrigues_to_matrix(rstar.matrix_to_rodrigues(matrices)), matrices, atol=1e-9)
    rot, tilt, psi = rstar.matrix_to_euler(matrices)
    assert np.allclose(rstar.euler_to_matrix(rot, tilt, psi), matrices, atol=1e-9)
    # Tilt of 0 and 180 degrees, where rot and psi are not separate.
    for tilt_value in (0.0, 180.0):
        matrix = rstar.euler_to_matrix(np.array([30.0]), np.array([tilt_value]), np.array([50.0]))
        assert np.allclose(rstar.euler_to_matrix(*rstar.matrix_to_euler(matrix)), matrix, atol=1e-9)


def test_relion_rotation_is_the_transpose_of_the_cryosparc_pose():
    """The convention that the reconstruction test on real data confirmed."""

    poses = random_poses(50, seed=5)
    rot, tilt, psi = rstar.cryosparc_pose_to_euler(poses)
    assert np.allclose(rstar.euler_to_matrix(rot, tilt, psi), np.transpose(rstar.rodrigues_to_matrix(poses), (0, 2, 1)), atol=1e-9)
    # A pose of +30 degrees about Z in CryoSPARC is an in-plane angle of +30 degrees in RELION.
    rot, tilt, psi = rstar.cryosparc_pose_to_euler(np.array([[0.0, 0.0, np.pi / 6]]))
    assert np.isclose(tilt[0], 0.0, atol=1e-9)
    assert np.isclose((rot[0] + psi[0] + 180) % 360 - 180, 30.0, atol=1e-6)


def test_cryosparc_to_star_and_back_is_the_identity():
    data = particles(40, seed=2)
    star, info = rstar.cryosparc_particles_to_star(data, link_prefix="Export/job001/links")
    assert info["count"] == 40 and info["has_poses"] and info["sign"] == -1.0
    assert info["box"] == 64 and info["pixel_size_A"] == pytest.approx(1.25)
    back = rstar.star_alignments(star, pixel_size_A=1.25)
    assert np.allclose(rstar.rodrigues_to_matrix(back["pose"]), rstar.rodrigues_to_matrix(data["alignments3D/pose"]), atol=1e-5)
    assert np.allclose(back["shift"], data["alignments3D/shift"], atol=1e-5)
    assert back["split"].tolist() == data["alignments3D/split"].tolist()
    assert np.allclose(back["psize_A"], 1.25)


def test_star_columns_of_an_export():
    data = particles(6)
    star, info = rstar.cryosparc_particles_to_star(data, link_prefix="Export/job001/links")
    table = star["particles"]
    assert table.strings("rlnImageName")[0] == "000001@Export/job001/links/J9/extract/a_particles.mrcs"
    assert table.strings("rlnImageName")[3] == "000001@Export/job001/links/J9/extract/b_particles.mrcs"
    assert info["links"] == {
        "Export/job001/links/J9/extract/a_particles.mrcs": "J9/extract/a_particles.mrc",
        "Export/job001/links/J9/extract/b_particles.mrcs": "J9/extract/b_particles.mrc",
    }
    # Shifts are in Angstroms with CryoSPARC's sign; positions are in micrograph pixels.
    assert np.allclose(table.floats("rlnOriginXAngst"), data["alignments3D/shift"][:, 0] * 1.25, atol=1e-5)
    # Positions are whole pixels: the pixel that CryoSPARC cut the box around.
    for column, positions in (("rlnCoordinateX", data["location/center_x_frac"] * 5760), ("rlnCoordinateY", data["location/center_y_frac"] * 4092)):
        assert np.array_equal(table.floats(column), np.round(table.floats(column)))
        assert np.abs(table.floats(column) - positions).max() <= 0.501
    assert table.ints("rlnRandomSubset").tolist() == [1, 2, 1, 2, 1, 2]
    assert np.allclose(table.floats("rlnDefocusAngle"), np.rad2deg(data["ctf/df_angle_rad"]), atol=1e-4)
    # One optics group per CryoSPARC exposure group.
    assert len(star["optics"]) == 2
    assert table.ints("rlnOpticsGroup").tolist() == [1, 1, 1, 2, 2, 2]


def test_beam_tilt_and_higher_aberrations():
    data = particles(4)
    tilt_mrad = np.array([0.2, -0.1])
    data["ctf/tilt_A"] = np.tile(np.sin(tilt_mrad * 1e-3) * 2.7e7, (4, 1)).astype(np.float64)
    data["ctf/trefoil_A"] = np.full((4, 2), 30.0)
    star, info = rstar.cryosparc_particles_to_star(data)
    assert np.allclose(star["optics"].floats("rlnBeamTiltX"), 0.2, atol=1e-5)
    assert np.allclose(star["optics"].floats("rlnBeamTiltY"), -0.1, atol=1e-5)
    assert any("trefoil" in note for note in info["notes"])

    data["ctf/cs_mm"] = np.zeros(4, dtype=np.float32)
    star, info = rstar.cryosparc_particles_to_star(data)
    assert np.allclose(star["optics"].floats("rlnBeamTiltX"), 0.0)
    assert any("beam tilt was not carried over" in note for note in info["notes"])


def test_particles_without_poses_or_positions():
    data = {name: values for name, values in particles(4).items() if not name.startswith(("alignments3D/", "location/"))}
    star, info = rstar.cryosparc_particles_to_star(data)
    assert not info["has_poses"]
    assert "rlnAngleRot" not in star["particles"]
    assert star["particles"].strings("rlnMicrographName")[0] == "J9/extract/a_particles.mrc"
    with pytest.raises(rstar.StarError, match="no 3D poses"):
        rstar.star_alignments(star)


def test_export_refuses_bad_input():
    data = particles(4)
    del data["ctf/df1_A"]
    with pytest.raises(rstar.StarError, match="ctf/df1_A"):
        rstar.cryosparc_particles_to_star(data)
    data = particles(4)
    data["blob/sign"] = np.array([-1.0, 1.0, -1.0, -1.0], dtype=np.float32)
    with pytest.raises(rstar.StarError, match="mix"):
        rstar.cryosparc_particles_to_star(data)
    data = particles(4)
    data["blob/path"] = np.array(["/abs/a.mrc"] * 4)
    with pytest.raises(rstar.StarError, match="not inside the CryoSPARC project"):
        rstar.cryosparc_particles_to_star(data)


def test_match_rows_ties_results_to_the_export():
    exported = ["000001@a.mrcs", "000002@a.mrcs", "000001@b.mrcs"]
    assert rstar.match_rows(["000001@b.mrcs", "000001@a.mrcs"], exported).tolist() == [2, 0]
    with pytest.raises(rstar.StarError, match="not in the export"):
        rstar.match_rows(["000009@a.mrcs"], exported)


def test_shifts_from_an_old_star_file_in_pixels():
    optics = rstar.Table({"rlnOpticsGroup": np.array([1]), "rlnImagePixelSize": np.array([2.0])})
    table = rstar.Table(
        {
            "rlnAngleRot": np.array([0.0]),
            "rlnAngleTilt": np.array([0.0]),
            "rlnAnglePsi": np.array([0.0]),
            "rlnOriginX": np.array([3.0]),
            "rlnOriginY": np.array([-1.0]),
            "rlnOpticsGroup": np.array([1]),
        }
    )
    back = rstar.star_alignments({"optics": optics, "particles": table}, pixel_size_A=1.0)
    assert np.allclose(back["shift"], [[6.0, -2.0]])
