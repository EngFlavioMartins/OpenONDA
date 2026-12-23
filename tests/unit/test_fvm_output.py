"""Restart files, mesh files, VTK grids and time-step sizes of the FVM solver."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import pyvista as pv

from openonda import fvm
from openonda.fvm.core.time_step import (
    event_aligned_time_step_size,
    maximum_courant_time_step_size,
)
from openonda.fvm.io.mesh_storage import load_native_mesh, mesh_digest, save_native_mesh
from openonda.fvm.io.state_encoding import decode_state, encode_state
from openonda.fvm.io.vtk_exporter import build_grid
from openonda.fvm.mesher import box_mesh_3d


def _case(directory, *, viscosity=0.01, end_time=1.0, motion=None) -> fvm.FVMCase:
    """Return a channel with moving fluid, an eddy viscosity and an open outlet."""
    points = np.linspace(0.0, 1.0, 7)
    boundary = fvm.BoundaryConfig
    return fvm.FVMCase(
        name="channel",
        directory=directory,
        mesh=box_mesh_3d(points, points, points),
        boundaries=(
            boundary.inlet("inlet", (1.0, 0.0, 0.0)),
            boundary.outlet("outlet"),
            boundary.wall("ymin"),
            boundary.wall("ymax"),
            boundary.slip("zmin"),
            boundary.slip("zmax"),
        ),
        numerics=fvm.Numerics(
            time_step_size=0.01,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=viscosity),
            turbulence=fvm.TurbulenceConfig.wale(),
        ),
        run=fvm.RunPlan(end_time=end_time, initial_output=False, final_output=False),
        backup=fvm.Backup(write_at_end=False),
        logging=fvm.LoggingConfig(console=False),
        mesh_motion=motion,
    )


@pytest.fixture
def backup(tmp_path):
    """Return a case, its backup after two steps and the velocity after the third."""
    case = _case(tmp_path / "first")
    with fvm.FVMSolver(case) as solver:
        solver.advance()
        solver.advance()
        path = solver.save_backup(tmp_path / "state.npz")
        solver.advance()
        return case, path, solver.velocity.copy()


def test_restart_repeats_the_uninterrupted_run(tmp_path, backup):
    case, path, velocity = backup
    with fvm.FVMSolver(replace(case, directory=tmp_path / "second")) as solver:
        solver.load_backup(path)
        solver.advance()
        np.testing.assert_array_equal(solver.velocity, velocity)
        assert solver.step == 3


def test_backup_of_another_case_is_refused(tmp_path, backup):
    _, path, _ = backup
    with (
        fvm.FVMSolver(_case(tmp_path / "other", viscosity=0.02)) as solver,
        pytest.raises(ValueError, match="configuration"),
    ):
        solver.load_backup(path)
    with (
        fvm.FVMSolver(_case(tmp_path / "short", end_time=0.01)) as solver,
        pytest.raises(ValueError, match="end time"),
    ):
        solver.load_backup(path)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("step", np.asarray(5), "step counters"),
        ("time_step_size", np.asarray(0.0), "must be positive"),
        ("time", np.asarray(np.nan), "finite"),
        ("eddy_viscosity", np.zeros(3), "shape"),
        ("n_consecutive_accepted_steps", np.zeros(1), "acceptance counters"),
    ],
)
def test_damaged_backup_leaves_the_solver_unchanged(tmp_path, backup, name, value, message):
    case, path, _ = backup
    with np.load(path) as archive:
        state = decode_state({key: archive[key] for key in archive.files})
    np.savez(tmp_path / "damaged.npz", **encode_state({**state, name: value}))
    with fvm.FVMSolver(replace(case, directory=tmp_path / "second")) as solver:
        velocity = solver.velocity.copy()
        with pytest.raises(ValueError, match=message):
            solver.load_backup(tmp_path / "damaged.npz")
        np.testing.assert_array_equal(solver.velocity, velocity)
        assert solver.step == 0


def test_state_encoding_is_lossless():
    generator = np.random.default_rng(1)
    velocity = generator.normal(size=(400, 3))
    state = {
        "velocity": velocity,
        "velocity_old": velocity * (1.0 + 1e-9),
        "velocity_older": np.asfortranarray(generator.normal(size=(400, 3))),
        "counter": np.asarray(7),
        "empty": np.empty(0),
    }
    decoded = decode_state(encode_state(state))
    assert decoded.keys() == state.keys()
    for name, values in state.items():
        np.testing.assert_array_equal(decoded[name], values)
        assert decoded[name].dtype == values.dtype


def _split_cube() -> dict:
    """Return a cube below two half cubes, whose shared edge ends in the middle of its edges."""
    points = np.array(
        [[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0)]
        + [[x, y, 2.0] for y in (0.0, 1.0) for x in (0.0, 0.5, 1.0)]
        + [[0.5, 0.0, 1.0], [0.5, 1.0, 1.0]]
    )
    interior = [(0, 1, (4, 14, 15, 6)), (0, 2, (14, 5, 7, 15)), (1, 2, (14, 9, 12, 15))]
    boundary = [
        (0, (0, 2, 3, 1)),
        (0, (0, 1, 5, 4)),
        (0, (2, 6, 7, 3)),
        (0, (0, 4, 6, 2)),
        (0, (1, 3, 7, 5)),
        (1, (4, 14, 9, 8)),
        (1, (6, 11, 12, 15)),
        (1, (4, 8, 11, 6)),
        (1, (8, 9, 12, 11)),
        (2, (14, 5, 10, 9)),
        (2, (15, 12, 13, 7)),
        (2, (5, 7, 13, 10)),
        (2, (9, 10, 13, 12)),
    ]
    return {
        "vertex_position": points,
        "faces": [np.array(face) for *_, face in (*interior, *boundary)],
        "owners": np.array([row[0] for row in (*interior, *boundary)]),
        "neighbours": np.array([row[1] for row in interior]),
        "n_cells": 3,
        "n_faces": 16,
        "n_interior_faces": 3,
        "boundary": [{"name": "outside", "start_face": 3, "n_faces": 13, "type": "wall"}],
    }


def test_vtk_grid_of_a_cell_with_hanging_nodes():
    grid = build_grid(_split_cube())
    kinds = [pv.CellType.POLYHEDRON, pv.CellType.HEXAHEDRON, pv.CellType.HEXAHEDRON]
    assert grid.celltypes.tolist() == kinds
    # The two hanging nodes also belong to the side faces of the lower cube.
    assert len(set(grid.get_cell(0).point_ids)) == 10
    volumes = grid.compute_cell_sizes().cell_data["Volume"]
    np.testing.assert_allclose(volumes, [1.0, 0.5, 0.5], rtol=1e-6)


def test_vtk_grid_rejects_an_open_cell():
    mesh = _split_cube()
    mesh["faces"][3] = np.array([0, 2, 3])
    with pytest.raises(ValueError, match="cell 0"):
        build_grid(mesh)


@pytest.mark.parametrize("mesh", [_split_cube(), box_mesh_3d(*[np.linspace(0.0, 1.0, 3)] * 3)])
def test_mesh_file_keeps_the_mesh(tmp_path, mesh):
    loaded = load_native_mesh(save_native_mesh(mesh, tmp_path / "mesh.npz"))
    assert mesh_digest(loaded) == mesh_digest(mesh)
    assert loaded["boundary"] == mesh["boundary"]
    moved = {**mesh, "vertex_position": mesh["vertex_position"] + 1e-12}
    assert mesh_digest(moved) != mesh_digest(mesh)
    with pytest.raises(ValueError, match="npz"):
        save_native_mesh(mesh, tmp_path / "mesh.vtk")


def test_courant_control_shrinks_at_once_and_grows_slowly():
    control = fvm.MaximumCourantTimeStep(maximum=0.8, maximum_time_step_size=0.05)
    assert maximum_courant_time_step_size(0.01, 1.6, control) == pytest.approx(0.005)
    assert maximum_courant_time_step_size(0.01, 0.8 / 1.05, control) == pytest.approx(0.0105)
    assert maximum_courant_time_step_size(0.01, 0.1, control) == pytest.approx(0.012)
    assert maximum_courant_time_step_size(0.01, 0.0, control) == pytest.approx(0.012)
    assert maximum_courant_time_step_size(0.049, 0.1, control) == 0.05
    with pytest.raises(ValueError, match="finite"):
        maximum_courant_time_step_size(0.01, float("nan"), control)


def test_steps_to_an_event_are_equal():
    assert event_aligned_time_step_size(0.03, 0.1) == pytest.approx(0.025)
    assert event_aligned_time_step_size(0.03, 0.02) == 0.02
    # Round-off in a difference of times adds no step.
    interval = 60.04 - 60.0
    assert interval != 0.04
    assert event_aligned_time_step_size(0.01, interval) == pytest.approx(0.01, rel=1e-9)
