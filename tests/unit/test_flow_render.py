"""Frames of a coupled run: the saved states, the discs, packing, the camera and one frame."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from openonda import flow_render as render
from openonda import gallery
from openonda.video import collection_files

FVM_BOX = (0.0, 4.0, 0.0, 4.0, 0.0, 4.0)


def _scene(**changes):
    scene = render.Scene(
        name="test",
        title="Test",
        fvm_bounds=FVM_BOX,
        spacing=0.5,
        period=2.0,
        view={
            "toward_camera": (1.0, 0.0, 0.0),
            "focal_point": (2.0, 2.0, 2.0),
            "distance": 10.0,
            "view_angle": 30.0,
        },
        maximum=4.0,
        cut=1.0,
        opaque=3.0,
        forces=(render.Force("drag_coefficient", r"$C_x$", "#9bd75a"),),
        size=(384, 216),
    )
    return replace(scene, **changes)


def _fvm_grid():
    """Four cells of volume 1 and 8 on a line, with vorticity that the cut separates."""
    grid = pv.ImageData(dimensions=(5, 2, 2), spacing=(1.0, 1.0, 1.0)).cast_to_unstructured_grid()
    vorticity = np.zeros((grid.n_cells, 3))
    vorticity[:, 2] = [0.5, 2.0, -3.0, 5.0]
    grid.cell_data["vorticity"] = vorticity
    grid.cell_data["cell_volume"] = np.array([1.0, 1.0, 8.0, 8.0])
    return grid


def _particles():
    """Two particles inside the FVM box and three outside it, one of them weak."""
    points = np.array(
        [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [5.0, 1.0, 1.0], [6.0, 1.0, 1.0], [7.0, 1.0, 1.0]]
    )
    cloud = pv.PolyData(points)
    vorticity = np.zeros((5, 3))
    vorticity[:, 2] = [9.0, 9.0, 2.5, -2.0, 0.2]
    cloud["vorticity"] = vorticity
    return cloud


def _write_run(folder: Path, times=(0.0, 0.5), vpm_offset=0.0):
    """Write the fvm, vpm and walls files of two states and their .pvd indexes."""
    for name, mesh in (
        ("fvm", _fvm_grid()),
        ("vpm", _particles().cast_to_unstructured_grid()),
        ("walls", pv.Sphere()),
    ):
        (folder / name).mkdir(parents=True)
        entries = []
        for number, time in enumerate(times):
            suffix = "vtp" if name == "walls" else "vtu"
            path = folder / name / f"{name}_{number:06d}.{suffix}"
            mesh.save(path)
            stamp = time + (vpm_offset if name == "vpm" else 0.0)
            entries.append(f'<DataSet timestep="{stamp!r}" file="{name}/{path.name}"/>')
        (folder / f"{name}.pvd").write_text(
            '<?xml version="1.0"?><VTKFile type="Collection"><Collection>'
            + "".join(entries)
            + "</Collection></VTKFile>"
        )


def test_saved_states_match_times_within_the_tolerance(tmp_path):
    _write_run(tmp_path, vpm_offset=1.0e-12)
    states = render.saved_states(tmp_path)
    assert [state.time for state in states] == [0.0, 0.5]
    assert states[1].vpm.name == "vpm_000001.vtu"


def test_saved_states_leave_out_a_state_that_a_collection_lacks(tmp_path):
    _write_run(tmp_path, vpm_offset=0.1)
    assert render.saved_states(tmp_path) == []


def test_disc_cloud_keeps_cells_and_outside_particles_above_the_cut():
    cloud = render.disc_cloud(_fvm_grid(), _particles(), _scene())
    assert sorted(np.round(cloud.values, 3)) == [2.0, 2.0, 2.5, 3.0, 5.0]
    on_particles = cloud.positions[:, 0] >= 5.0
    assert np.allclose(cloud.sizes[~on_particles], np.cbrt([1.0, 8.0, 8.0]))
    assert np.allclose(cloud.sizes[on_particles], 0.5)


def test_disc_cloud_follows_a_box_that_turns_about_z():
    """The box turned by a quarter circle covers x from -4 to 0."""
    scene = _scene(box_angle=lambda time: 0.5 * np.pi * time)
    particles = _particles()
    particles.points[0] = [-1.0, 1.0, 1.0]
    cloud = render.disc_cloud(_fvm_grid(), particles, scene, 1.0)
    on_particles = cloud.positions[np.isclose(cloud.sizes, 0.5)]
    assert np.allclose(np.sort(on_particles[:, 0]), [2.0, 5.0, 6.0])


def test_disc_cloud_signed_component_keeps_the_sign():
    cloud = render.disc_cloud(_fvm_grid(), _particles(), _scene(component="z"))
    assert sorted(cloud.values) == [-3.0, -2.0, 2.0, 2.5, 5.0]


def test_packed_discs_read_back(tmp_path):
    cloud = render.disc_cloud(_fvm_grid(), _particles(), _scene())
    render.write_packed(cloud, 0.25, tmp_path / "points.vtp", _scene())
    packed = render.read_packed(tmp_path / "points.vtp", _scene())
    assert np.array_equal(packed.positions, cloud.positions)
    assert np.allclose(packed.values, cloud.values)
    assert np.allclose(packed.sizes, cloud.sizes)


def test_packed_discs_of_another_cut_are_refused(tmp_path):
    cloud = render.disc_cloud(_fvm_grid(), _particles(), _scene())
    render.write_packed(cloud, 0.25, tmp_path / "points.vtp", _scene())
    with pytest.raises(ValueError, match="pack again"):
        render.read_packed(tmp_path / "points.vtp", _scene(cut=2.0))


def test_pack_lists_the_states_when_all_workers_are_done(tmp_path):
    _write_run(tmp_path / "solution")
    samples = tmp_path / "samples"
    render.pack(tmp_path / "solution", samples, _scene(), worker=(0, 2))
    assert not (samples / "flow_points.pvd").exists()
    render.pack(tmp_path / "solution", samples, _scene(), worker=(1, 2))
    states = collection_files(samples / "flow_points.pvd")
    assert [time for time, _ in states] == [0.0, 0.5]
    assert all(path.exists() for _, path in states)


def test_camera_turns_about_the_vertical_axis():
    view = {
        "toward_camera": (1.0, 0.0, 0.0),
        "focal_point": (1.0, 2.0, 3.0),
        "distance": 4.0,
        "view_angle": 20.0,
    }
    turned = render.camera(view, azimuth=90.0)
    assert np.allclose(turned["position"], (1.0, 6.0, 3.0))
    assert np.allclose(turned["view_up"], (0.0, 0.0, 1.0))
    raised = render.camera(dict(view, toward_camera=(1.0, 0.0, 1.0)))
    assert np.isclose(np.linalg.norm(raised["position"] - raised["focal_point"]), 4.0)
    assert np.isclose(np.dot(raised["view_up"], (1.0, 0.0, 1.0)), 0.0)


def test_discs_near_the_wall_are_left_out():
    cloud = render.DiscCloud(
        np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [3.0, 0.0, 0.0]]), np.ones(3), np.ones(3)
    )
    body = pv.PolyData(np.array([[0.0, 0.1, 0.0], [0.0, 0.0, 0.1]]))
    kept = render.keep_clear_of_wall(cloud, body, clearance=0.3)
    assert np.allclose(kept.positions[:, 0], [0.5, 3.0])
    assert render.keep_clear_of_wall(cloud, body, clearance=0.0) is cloud


def test_discs_beyond_the_clearance_fade_in():
    cloud = render.DiscCloud(
        np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.6, 0.0, 0.0]]), np.ones(3), np.ones(3)
    )
    body = pv.PolyData(np.array([[-0.3, 0.0, 0.0]]))
    kept = render.keep_clear_of_wall(cloud, body, clearance=0.5, fade=0.4)
    assert np.allclose(kept.positions[:, 0], [0.4, 0.6])
    assert np.allclose(kept.fade, [0.5, 1.0])


def test_a_forces_file_with_one_row_reads(tmp_path):
    path = tmp_path / "forces_history.csv"
    path.write_text("time,patch,drag_coefficient\n0.0,a,1.0\n")
    assert render.read_forces(path)["time"].tolist() == [0.0]


def test_forces_keep_the_later_row_of_a_repeated_time(tmp_path):
    path = tmp_path / "forces_history.csv"
    path.write_text("time,patch,drag_coefficient\n0.0,a,1.0\n0.1,a,2.0\n0.1,a,3.0\n")
    forces = render.read_forces(path)
    assert forces["time"].tolist() == [0.0, 0.1]
    assert forces["drag_coefficient"].tolist() == [1.0, 3.0]


def test_command_line_overrides_the_scene():
    arguments = render._arguments(
        ["frames", "--index", "3", "--maximum", "7", "--size", "64", "36"]
    )
    scene = render._with_overrides(_scene(), arguments)
    assert (scene.maximum, scene.size, scene.cut) == (7.0, (64, 36), 1.0)


def test_one_frame_has_the_body_the_discs_and_the_text(tmp_path):
    scene = _scene(wall_clearance=0.0)
    try:
        plotter = gallery.new_plotter(scene.size, "ssaa")
    except RuntimeError as error:  # no OpenGL context on this machine
        pytest.skip(f"no off-screen rendering: {error}")
    cloud = render.disc_cloud(_fvm_grid(), _particles(), scene)
    image = render.render_scene(
        plotter, cloud, pv.Sphere(radius=0.5, center=(2.0, 2.0, 2.0)), scene, 0.0
    )
    plotter.close()
    assert image.shape == (216, 384, 3) and image.max() > 0
    forces = {"time": np.array([0.0, 1.0, 2.0]), "drag_coefficient": np.array([0.3, 0.2, 0.1])}
    frame = render.compose(image, 1.0, forces, scene)
    assert frame.size == scene.size
