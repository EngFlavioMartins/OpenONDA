"""Samplers of the FVM solver: interpolation, wall loads, wall resolution and their files."""

from __future__ import annotations

import csv

import numpy as np
import pytest
import pyvista as pv

from openonda import fvm
from openonda.core.output_events import OutputEvent
from openonda.fvm.diagnostics.wall_loads import WallResolution, merge_patch_results
from openonda.fvm.mesher import box_mesh_3d
from openonda.fvm.sampling.executor import execute_samplers

DENSITY = 1.3  # kg/m^3
VISCOSITY = 0.02  # m^2/s
SPEED = 0.7  # m/s, velocity of the upper wall


def _solver(directory, samplers, *, motion=None, turbulence=None):
    """Return a solver on a box of 1 x 0.5 x 0.4 m with walls below and above."""
    x, y, z = np.linspace(0.0, 1.0, 9), np.linspace(0.0, 0.5, 6), np.linspace(0.0, 0.4, 5)
    wall = fvm.BoundaryConfig.wall
    case = fvm.FVMCase(
        name="samplers",
        directory=directory,
        mesh=box_mesh_3d(x, y, z),
        boundaries=(
            fvm.BoundaryConfig.inlet("inlet", (SPEED, 0.0, 0.0)),
            fvm.BoundaryConfig.outlet("outlet"),
            wall("ymin"),
            wall("ymax"),
            fvm.BoundaryConfig.slip("zmin"),
            fvm.BoundaryConfig.slip("zmax"),
        ),
        numerics=fvm.Numerics(
            time_step_size=0.01,
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=VISCOSITY),
            turbulence=turbulence or fvm.TurbulenceConfig.dns(),
        ),
        samplers=fvm.Samplers(samplers),
        run=fvm.RunPlan(end_time=1.0, initial_output=False, final_output=False),
        backup=fvm.Backup(write_at_end=False),
        logging=fvm.LoggingConfig(console=False),
        mesh_motion=motion,
    )
    return fvm.FVMSolver(case)


def _set_fields(solver, velocity, pressure):
    """Set the cell and boundary values of ``solver`` to functions of the position."""
    faces = solver.geo_data["face_centre"][solver.mesh_data["n_interior_faces"] :]
    points = np.vstack((solver.geo_data["cell_centre"], faces))
    solver.velocity[:] = velocity(points)
    solver.kinematic_pressure[:] = pressure(points)
    solver._fields_changed()


def _rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _linear_velocity(points):
    slope = np.array([[0.2, 0.3, -0.5], [0.4, -0.1, 0.6], [-0.7, 0.8, -0.1]])
    return np.array([1.0, -2.0, 0.5]) + points @ slope


def test_affine_line_sample_is_exact_for_a_linear_field(tmp_path):
    sampler = fvm.LineSampler(
        (0.1, 0.1, 0.1), (0.9, 0.4, 0.3), n_points=7, n_neighbours=14, reconstruction="affine"
    )
    with _solver(tmp_path, (sampler,)) as solver:
        _set_fields(solver, _linear_velocity, lambda points: 3.0 - 2.0 * points[:, 1])
        sample = sampler.sample(solver)
        points = np.linspace((0.1, 0.1, 0.1), (0.9, 0.4, 0.3), 7)
        for column, axis in enumerate("xyz"):
            np.testing.assert_allclose(sample[f"position_{axis}"], points[:, column])
            expected = _linear_velocity(points)[:, column]
            np.testing.assert_allclose(sample[f"velocity_{axis}"], expected, atol=1e-12)
        np.testing.assert_allclose(sample["kinematic_pressure"], 3.0 - 2.0 * points[:, 1])
        # curl of the linear velocity: d u_z/dy - d u_y/dz, d u_x/dz - d u_z/dx, d u_y/dx - d u_x/dy
        for axis, value in zip("xyz", (0.6 - 0.8, -0.7 + 0.5, 0.3 - 0.4), strict=True):
            np.testing.assert_allclose(sample[f"vorticity_{axis}"], value, atol=1e-10)
        execute_samplers(solver, OutputEvent.initial)
        rows = _rows(solver.samples_dir / "line.csv")
        assert [float(row["velocity_x"]) for row in rows] == sample["velocity_x"].tolist()


def test_sample_at_a_cell_centre_takes_the_cell_value(tmp_path):
    centre = (1.5 / 8.0, 0.25, 0.05)
    sampler = fvm.LineSampler(centre, (0.9, 0.25, 0.05), n_points=2)
    with _solver(tmp_path, (sampler,)) as solver:
        solver.velocity[:] = np.random.default_rng(2).standard_normal(solver.velocity.shape)
        distance = np.linalg.norm(solver.geo_data["cell_centre"] - centre, axis=1)
        cell = int(np.argmin(distance))
        assert distance[cell] < 1e-12
        assert sampler.sample(solver)["velocity_y"][0] == pytest.approx(solver.velocity[cell, 1])


def _bump(points, time):
    """Displacement in m of the middle of the lower wall; the first and last cells stay in place."""
    result = np.zeros_like(points)
    height = np.maximum(np.sin(2.0 * np.pi * (points[:, 0] - 0.25)), 0.0)
    result[:, 1] = 0.6 * time * height * (0.5 - points[:, 1])
    return result


def test_field_sampler_follows_a_deforming_mesh(tmp_path):
    line = {"start": (0.2, 0.05, 0.1), "end": (0.8, 0.4, 0.3), "n_points": 9}
    motion = fvm.MeshMotion(
        fvm.StaticMotion(),
        deformation=fvm.MeshDeformation(
            fvm.FunctionDeformation(_bump, lambda points, time: _bump(points, 1.0)),
            patches=("ymin",),
            rigid_distance=0.05,
            blend_distance=0.3,
        ),
    )
    kept = fvm.LineSampler(**line)
    with _solver(tmp_path, (kept,), motion=motion) as solver:
        first = kept.sample(solver)
        centres = np.array(solver.geo_data["cell_centre"])
        for _ in range(4):
            solver.advance()
        moved = np.any(solver.geo_data["cell_centre"] != centres, axis=1)
        assert moved.any() and not moved[0] and not moved[-1]
        sample, fresh = kept.sample(solver), fvm.LineSampler(**line).sample(solver)
        assert not np.array_equal(sample["velocity_x"], first["velocity_x"])
        for name in sample:
            np.testing.assert_array_equal(sample[name], fresh[name])


def test_plane_sample_blanks_the_body(tmp_path):
    sampler = fvm.SurfaceSampler(
        (0.0, 0.2, 0.0), (0, 1, 0), (0.1, 0.9, 0.1, 0.3), 0.1, body_bounds=(0.35, 0.65, 0, 1, 0, 1)
    )
    with _solver(tmp_path, (sampler,)) as solver:
        execute_samplers(solver, OutputEvent.initial)
        frame = pv.read(solver.samples_dir / "surface_000000.vts")
        assert (solver.samples_dir / "surface.pvd").is_file()
    assert frame.n_points == 9 * 3
    inside = (frame.points[:, 0] > 0.35) & (frame.points[:, 0] < 0.65)
    assert inside.sum() == 9
    np.testing.assert_array_equal(frame["vtkValidPointMask"] == 0, inside)
    np.testing.assert_array_equal(np.isnan(frame["velocity"][:, 0]), inside)
    assert frame["velocity"].dtype == np.float32


def _couette(points):
    """Velocity between a wall at rest and one that moves with ``SPEED``."""
    result = np.zeros_like(points)
    result[:, 0] = SPEED * points[:, 1] / 0.5
    return result


def test_wall_loads_of_a_shear_flow(tmp_path):
    sampler = fvm.ForceSampler(
        ["ymin", "ymax"], reference_velocity=2.0, reference_area=0.4, reference_length=0.5
    )
    with _solver(tmp_path, (sampler, fvm.YPlusSampler(file_name="y_plus"))) as solver:
        _set_fields(solver, _couette, lambda points: 5.0 + 0.0 * points[:, 0])
        loads = sampler.sample(solver)
        shear = DENSITY * VISCOSITY * SPEED / 0.5 * 0.4  # N on each wall of 0.4 m^2
        pressure = 5.0 * DENSITY * 0.4
        np.testing.assert_allclose(loads["ymin"].viscous_force, (shear, 0, 0), atol=1e-14)
        np.testing.assert_allclose(loads["ymax"].viscous_force, (-shear, 0, 0), atol=1e-14)
        np.testing.assert_allclose(loads["ymin"].pressure_force, (0, -pressure, 0), atol=1e-14)
        np.testing.assert_allclose(loads["ymax"].wall_power, -shear * SPEED)
        both = loads["ymin"] + loads["ymax"]
        np.testing.assert_allclose(both.total_force, 0.0, atol=1e-14)
        np.testing.assert_allclose(both.moment, (0.0, -shear * 0.0, shear * 0.5), atol=1e-13)

        execute_samplers(solver, OutputEvent.initial)
        force_rows = _rows(solver.samples_dir / "forces_history.csv")
        assert [row["patch"] for row in force_rows] == ["ymin", "ymax"]
        assert float(force_rows[0]["drag_coefficient"]) == pytest.approx(
            shear / (0.5 * DENSITY * 2.0**2 * 0.4)
        )
        assert {float(row["power"]) for row in force_rows} == {0.0}
        y_plus = np.sqrt(SPEED / 0.5 / VISCOSITY) * 0.05
        for row in _rows(solver.samples_dir / "y_plus.csv"):
            np.testing.assert_allclose([float(row[k]) for k in ("min", "max", "avg")], y_plus)


def test_forces_on_parts_of_a_patch_have_their_own_rows(tmp_path):
    """The parts share the load of the patch by their area and add up to it."""
    parts = {
        "front": lambda centres: centres[:, 0] < 0.25,
        "rear": lambda centres: centres[:, 0] >= 0.25,
    }
    sampler = fvm.ForceSampler(["ymin"], parts=parts)
    with _solver(tmp_path, (sampler,)) as solver:
        _set_fields(solver, _couette, lambda points: 5.0 + points[:, 0])
        loads = sampler.sample(solver)
        assert list(loads) == ["ymin", "ymin/front", "ymin/rear"]
        front, rear = loads["ymin/front"], loads["ymin/rear"]
        np.testing.assert_allclose(3.0 * front.viscous_force, rear.viscous_force, atol=1e-14)
        both = front + rear
        np.testing.assert_allclose(both.total_force, loads["ymin"].total_force, atol=1e-14)
        np.testing.assert_allclose(both.moment, loads["ymin"].moment, atol=1e-14)

        execute_samplers(solver, OutputEvent.initial)
        rows = _rows(solver.samples_dir / "forces_history.csv")
        assert [row["patch"] for row in rows] == ["ymin", "ymin/front", "ymin/rear"]


def test_forces_use_the_eddy_viscosity(tmp_path):
    sampler = fvm.ForceSampler(["ymin"])
    model = fvm.TurbulenceConfig.smagorinsky(0.17)
    with _solver(tmp_path, (sampler,), turbulence=model) as solver:
        _set_fields(solver, _couette, lambda points: 0.0 * points[:, 0])
        molecular = sampler.sample(solver)["ymin"].viscous_force[0]
        solver.compute_effective_viscosity()
        width = (0.125 * 0.1 * 0.1) ** (1.0 / 3.0)
        ratio = 1.0 + (0.17 * width) ** 2 * (SPEED / 0.5) / VISCOSITY
        assert sampler.sample(solver)["ymin"].viscous_force[0] == pytest.approx(molecular * ratio)


def test_unknown_patch_is_an_error(tmp_path):
    sampler = fvm.ForceSampler(["wing"])
    with _solver(tmp_path, (sampler,)) as solver, pytest.raises(ValueError, match="wing"):
        sampler.sample(solver)


def test_samplers_reject_wrong_settings():
    with pytest.raises(TypeError):
        fvm.Samplers((object(),))
    with pytest.raises(ValueError, match="positive"):
        fvm.ForceSampler(reference_area=0.0)
    with pytest.raises(ValueError, match="n_neighbours"):
        fvm.LineSampler((0, 0, 0), (1, 0, 0), n_points=2, n_neighbours=0)


def test_wall_resolution_of_two_ranks():
    first = {"body": WallResolution(0.1, 0.5, 0.2, 10)}
    second = {"body": WallResolution(0.05, 0.4, 0.3, 30), "plate": WallResolution(1, 1, 1, 1)}
    merged = merge_patch_results([first, second])
    assert merged["body"] == WallResolution(0.05, 0.5, pytest.approx(0.275), 40)
    assert merged["plate"].n_faces == 1
