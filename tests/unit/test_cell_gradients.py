"""Gradients in cells, on boundary faces and at a coupling patch, for a linear field."""

from __future__ import annotations

import numpy as np
import pytest

from openonda import fvm
from openonda.fvm.fields import gradients
from openonda.fvm.fields.least_squares import boundary_stencil
from openonda.fvm.fields.mixed_velocity_boundary import update_mixed_velocity_boundary
from openonda.fvm.mesh.data import patch_slices
from openonda.fvm.mesher import box_mesh_3d

MEAN = np.array([1.0, -0.4, 0.2])
SLOPE = np.array([[0.7, 0.3, -0.5], [0.2, -1.1, 0.4], [-0.6, 0.1, 0.4]])  # d(u_j)/d(x_i)
PATCHES = ("inlet", "outlet", "ymin", "ymax", "zmin", "zmax")


def _solver(directory, scheme="lsq", *, skew=0.0, layers=4, span=fvm.BoundaryConfig.slip):
    """Return a solver on a sheared box whose inner vertices move by ``skew``; faces stay planar."""
    nodes = np.linspace(0.0, 1.0, 6) ** 1.2
    mesh = box_mesh_3d(nodes, nodes, np.linspace(0.0, 0.2 * layers, layers + 1))
    points = np.array(mesh["vertex_position"])
    inner = np.prod(np.sin(np.pi * points[:, :2]), axis=1)
    points[:, 0] += 0.3 * points[:, 1] + skew * inner * np.sin(9.0 * points[:, 1])
    points[:, 1] += skew * inner * np.sin(8.0 * points[:, 0])
    mesh["vertex_position"] = points
    inlet = fvm.BoundaryConfig.inlet
    case = fvm.FVMCase(
        name="gradients",
        directory=directory,
        mesh=mesh,
        boundaries=(
            *(inlet(name, tuple(MEAN)) for name in PATCHES[:4]),
            *(span(name) for name in PATCHES[4:]),
        ),
        numerics=fvm.Numerics(
            time_step_size=0.01,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
            schemes=fvm.DiscretizationConfig(gradient_scheme=scheme),
        ),
        run=fvm.RunPlan(end_time=1.0, initial_output=False, final_output=False),
        backup=fvm.Backup(write_at_end=False),
        logging=fvm.LoggingConfig(console=False),
    )
    return fvm.FVMSolver(case)


def _linear_field(solver) -> np.ndarray:
    """Return the linear velocity in the cells and on the boundary faces."""
    faces = solver.geo_data["face_centre"][solver.mesh_data["n_interior_faces"] :]
    return MEAN + np.vstack((solver.geo_data["cell_centre"], faces)) @ SLOPE


def test_least_squares_is_exact_on_skewed_cells(tmp_path):
    with _solver(tmp_path, "lsq", skew=0.05) as solver:
        result = gradients.gradient(_linear_field(solver), solver.mesh_data, solver.geo_data)
        np.testing.assert_allclose(result, np.broadcast_to(SLOPE, result.shape), atol=1e-11)


def test_gauss_is_exact_on_sheared_cells(tmp_path):
    with _solver(tmp_path, "gauss") as solver:
        result = gradients.gradient(_linear_field(solver), solver.mesh_data, solver.geo_data)
        np.testing.assert_allclose(result, np.broadcast_to(SLOPE, result.shape), atol=1e-11)


def test_gauss_corrections_reduce_the_error_of_skewed_cells(tmp_path, monkeypatch):
    with _solver(tmp_path, "gauss", skew=0.05) as solver:
        field = _linear_field(solver)
        errors = []
        for passes in (0, 1, 2, 12):
            monkeypatch.setattr(gradients, "GAUSS_SKEW_CORRECTIONS", passes)
            result = gradients.gradient(field, solver.mesh_data, solver.geo_data)
            errors.append(np.abs(result - SLOPE).max())
        assert errors[0] > 0.1
        assert errors[2] < 0.5 * errors[1] < 0.25 * errors[0]
        assert errors[3] < 1e-4 * errors[0]


@pytest.mark.parametrize("scheme", ["gauss", "lsq"])
def test_boundary_gradient_meets_the_face_value(tmp_path, scheme):
    with _solver(tmp_path, scheme, skew=0.05) as solver:
        mesh, geo = solver.mesh_data, solver.geo_data
        n_cells, faces = mesh["n_cells"], slice(mesh["n_interior_faces"], None)
        field = np.random.default_rng(1).standard_normal(solver.velocity.shape)
        result = gradients.gradient(field, mesh, geo)
        owners = mesh["owners"][faces]
        change = np.einsum("fi,fic->fc", geo["cell_connection_vector"][faces], result[n_cells:])
        np.testing.assert_allclose(change, field[n_cells:] - field[owners], atol=1e-12)
        # Only the part along the face normal differs from the gradient of the cell.
        normals = geo["face_area_vector"][faces]
        added = result[n_cells:] - result[owners]
        for component in range(3):
            np.testing.assert_allclose(np.cross(normals, added[..., component]), 0.0, atol=1e-12)


def test_scalar_gradient_has_no_component_axis(tmp_path):
    with _solver(tmp_path) as solver:
        field = _linear_field(solver)
        vector = gradients.gradient(field, solver.mesh_data, solver.geo_data)
        scalar = gradients.gradient(field[:, 0], solver.mesh_data, solver.geo_data)
        np.testing.assert_allclose(scalar, vector[:, :, 0], atol=1e-13)


def test_boundary_stencil_reports_the_direction_across_one_layer(tmp_path):
    with _solver(tmp_path, layers=1, span=fvm.BoundaryConfig.empty) as solver:
        mesh = solver.mesh_data
        faces = np.arange(mesh["n_interior_faces"], mesh["n_faces"])
        stencil = boundary_stencil(mesh, solver.geo_data, faces)
        assert boundary_stencil(mesh, solver.geo_data, faces) is stencil
        displacement = np.tile([0.1, -0.2, 0.3], (len(faces), 1))
        expected = np.tile([0.0, 0.0, 0.3], (len(faces), 1))
        np.testing.assert_allclose(stencil.unresolved(displacement), expected, atol=1e-10)
        assert not np.any(stencil.unresolved(displacement - expected))
        increment = stencil.increment(_linear_field(solver), displacement)
        planar = (displacement - expected) @ SLOPE
        np.testing.assert_allclose(increment, planar, atol=1e-10)


@pytest.mark.parametrize("skew", [0.0, 0.05])
def test_mixed_velocity_boundary_continues_a_linear_field(tmp_path, skew):
    with _solver(tmp_path, skew=skew) as solver:
        mesh, geo = solver.mesh_data, solver.geo_data
        exact = _linear_field(solver)
        for name in ("inlet", "ymax"):
            faces, ghosts = patch_slices(
                next(patch for patch in solver.boundaries if patch["name"] == name), mesh
            )
            normals = geo["face_area_vector"][faces] / geo["face_area"][faces, np.newaxis]
            normal_velocity = np.einsum("fi,fi->f", exact[ghosts], normals)
            normal_gradient = normals @ SLOPE
            velocity = exact.copy()
            velocity[ghosts] = np.nan
            solver.velocity[:] = exact
            solver.set_mixed_velocity_boundary_condition(normal_velocity, normal_gradient, name)
            patch = next(patch for patch in solver.boundaries if patch["name"] == name)
            update_mixed_velocity_boundary(velocity, patch, mesh, geo)
            np.testing.assert_allclose(velocity[ghosts], exact[ghosts], atol=1e-11)
