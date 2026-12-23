"""Discrete momentum and pressure equations on a sheared, stretched box.

On a linear field the least-squares gradient and the linear face values are
exact, so fluxes and stresses follow from the analytic field.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from openonda import fvm
from openonda.core.errors import NonFiniteSolutionError
from openonda.fvm.assemble.convection import add_convection_fluxes, compute_volumetric_face_flux
from openonda.fvm.assemble.diffusion import add_diffusion_fluxes
from openonda.fvm.assemble.face_fluxes import MomentumFaceFluxes
from openonda.fvm.assemble.matrix_assembly import MatrixAssemblyWorkspace, assemble_rhs
from openonda.fvm.assemble.momentum import assemble_momentum_equation, transpose_stress_force
from openonda.fvm.assemble.time_integration import TimeLevels, backward_coefficients
from openonda.fvm.fields.boundary_values import update_velocity_boundaries
from openonda.fvm.fields.gradients import gradient
from openonda.fvm.mesher import box_mesh_3d
from openonda.fvm.solve.linear_interface import (
    LinearSolveError,
    LinearSolveSettings,
    solve_linear_system,
)
from openonda.fvm.solve.pressure_equation import balance_boundary_flux

VISCOSITY = 0.03
# u_j = MEAN[j] + x_i SLOPE[i, j], free of divergence.
MEAN = np.array([1.0, -0.4, 0.2])
SLOPE = np.array([[0.7, 0.3, -0.5], [0.2, -1.1, 0.4], [-0.6, 0.1, 0.4]])
SCHEMES = ("upwind", "central", "linear_upwind", "lust", "limited_linear")
PATCHES = ("inlet", "outlet", "ymin", "ymax", "zmin", "zmax")


def _solver(directory, boundary, shear=0.3) -> fvm.FVMSolver:
    x = np.linspace(0.0, 1.0, 6) ** 1.3
    mesh = box_mesh_3d(x, x, np.linspace(0.0, 0.8, 5))
    points = np.array(mesh["vertex_position"], dtype=float)
    points[:, 0] += shear * points[:, 1]
    mesh["vertex_position"] = points
    case = fvm.FVMCase(
        name="equations",
        directory=directory,
        mesh=mesh,
        boundaries=tuple(boundary(name) for name in PATCHES),
        numerics=fvm.Numerics(
            time_step_size=0.01,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=VISCOSITY),
            schemes=fvm.DiscretizationConfig(gradient_scheme="lsq"),
        ),
        initial_conditions=fvm.InitialFields(velocity=tuple(MEAN)),
        run=fvm.RunPlan(end_time=1.0, initial_output=False, final_output=False),
        backup=fvm.Backup(write_at_end=False),
        logging=fvm.LoggingConfig(console=False),
    )
    return fvm.FVMSolver(case)


@pytest.fixture(scope="module")
def closed(tmp_path_factory):
    """Solver with a prescribed velocity on every side."""
    folder = tmp_path_factory.mktemp("closed")
    with _solver(folder, lambda name: fvm.BoundaryConfig.inlet(name, tuple(MEAN))) as solver:
        yield solver


def _linear_field(solver) -> tuple[np.ndarray, np.ndarray]:
    """Return the linear velocity in cells and on boundary faces, and its gradient."""
    faces = solver.geo_data["face_centre"][solver.mesh_data["n_interior_faces"] :]
    points = np.vstack((solver.geo_data["cell_centre"], faces))
    velocity = MEAN + points @ SLOPE
    return velocity, gradient(velocity, solver.mesh_data, solver.geo_data)


def _net_flux(solver, fluxes: MomentumFaceFluxes, velocity: np.ndarray) -> np.ndarray:
    """Return the flux leaving each cell from the matrix and the right-hand side."""
    matrix = MatrixAssemblyWorkspace(solver.mesh_data).assemble(fluxes.owner, fluxes.neighbour)
    cells = velocity[: solver.mesh_data["n_cells"]]
    net = matrix @ cells - assemble_rhs(fluxes.explicit, solver.mesh_data)
    if fluxes.component_diagonal is not None:
        net += fluxes.component_diagonal * cells
    return net


def _divergence(solver, face_values: np.ndarray) -> np.ndarray:
    """Sum face fluxes over the faces of each cell."""
    mesh = solver.mesh_data
    interior = mesh["n_interior_faces"]
    total = np.zeros((mesh["n_cells"], *face_values.shape[1:]))
    np.add.at(total, mesh["owners"], face_values)
    np.subtract.at(total, mesh["neighbours"][:interior], face_values[:interior])
    return total


def test_least_squares_gradient_is_exact_for_a_linear_field(closed):
    _, velocity_gradient = _linear_field(closed)
    cells = velocity_gradient[: closed.mesh_data["n_cells"]]
    np.testing.assert_allclose(cells, np.broadcast_to(SLOPE, cells.shape), atol=1e-12)


def test_diffusion_of_a_linear_field_is_zero_in_every_cell(closed):
    velocity, velocity_gradient = _linear_field(closed)
    fluxes = MomentumFaceFluxes.zeros(closed.mesh_data)
    add_diffusion_fluxes(
        fluxes,
        velocity,
        velocity_gradient,
        VISCOSITY,
        np.zeros(closed.mesh_data["n_faces"]),
        closed.mesh_data,
        closed.geo_data,
        closed.boundaries,
    )
    assert np.abs(fluxes.explicit).max() > 1e-4
    np.testing.assert_allclose(_net_flux(closed, fluxes, velocity), 0.0, atol=1e-14)


@pytest.mark.parametrize("scheme", ["central", "linear_upwind", "lust"])
def test_second_order_schemes_convect_a_linear_field_exactly(closed, scheme):
    velocity, velocity_gradient = _linear_field(closed)
    mesh, geo = closed.mesh_data, closed.geo_data
    flux = compute_volumetric_face_flux(velocity, mesh, geo)
    fluxes = MomentumFaceFluxes.zeros(mesh)
    add_convection_fluxes(
        fluxes, velocity, velocity_gradient, flux, mesh, geo, closed.boundaries, scheme
    )
    face_velocity = MEAN + geo["face_centre"] @ SLOPE
    expected = _divergence(closed, flux[:, np.newaxis] * face_velocity)
    np.testing.assert_allclose(_net_flux(closed, fluxes, velocity), expected, atol=1e-14)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_every_scheme_keeps_a_uniform_velocity(closed, scheme):
    mesh = closed.mesh_data
    velocity = np.broadcast_to(MEAN, closed.velocity.shape).copy()
    flux = compute_volumetric_face_flux(velocity, mesh, closed.geo_data)
    fluxes = MomentumFaceFluxes.zeros(mesh)
    add_convection_fluxes(
        fluxes,
        velocity,
        np.zeros((len(velocity), 3, 3)),
        flux,
        mesh,
        closed.geo_data,
        closed.boundaries,
        scheme,
    )
    np.testing.assert_allclose(_net_flux(closed, fluxes, velocity), 0.0, atol=1e-14)


def test_upwind_coefficients_follow_the_flux_direction(closed):
    velocity, velocity_gradient = _linear_field(closed)
    mesh = closed.mesh_data
    flux = compute_volumetric_face_flux(velocity, mesh, closed.geo_data)
    fluxes = MomentumFaceFluxes.zeros(mesh)
    add_convection_fluxes(
        fluxes,
        velocity,
        velocity_gradient,
        flux,
        mesh,
        closed.geo_data,
        closed.boundaries,
        "upwind",
    )
    interior = slice(0, mesh["n_interior_faces"])
    np.testing.assert_array_equal(fluxes.owner[interior], np.maximum(flux[interior], 0.0))
    np.testing.assert_array_equal(fluxes.neighbour[interior], np.minimum(flux[interior], 0.0))
    assert np.all(fluxes.explicit[interior] == 0.0)


def test_limited_scheme_rejects_a_velocity_that_is_not_finite(closed):
    velocity, velocity_gradient = _linear_field(closed)
    velocity[3, 1] = np.nan
    arguments = (closed.mesh_data, closed.geo_data, closed.boundaries)
    fluxes = MomentumFaceFluxes.zeros(closed.mesh_data)
    flux = np.ones(closed.mesh_data["n_faces"])
    with pytest.raises(NonFiniteSolutionError):
        add_convection_fluxes(
            fluxes, velocity, velocity_gradient, flux, *arguments, "limited_linear"
        )
    with pytest.raises(ValueError, match="Unknown convection scheme"):
        add_convection_fluxes(fluxes, velocity, velocity_gradient, flux, *arguments, "quick")


def test_transpose_stress_of_a_linear_viscosity(closed):
    velocity, velocity_gradient = _linear_field(closed)
    slope = np.array([0.02, -0.01, 0.03])
    mesh, geo = closed.mesh_data, closed.geo_data
    viscosity = VISCOSITY + geo["cell_centre"] @ slope
    force = transpose_stress_force(velocity_gradient, viscosity, mesh, geo)
    # div(nu (grad u)^T) = (grad u) . grad(nu) for a linear field without divergence.
    inside = np.ones(mesh["n_cells"], dtype=bool)
    inside[mesh["owners"][mesh["n_interior_faces"] :]] = False
    expected = geo["cell_volume"][:, np.newaxis] * (SLOPE @ slope)
    np.testing.assert_allclose(force[inside], expected[inside], rtol=1e-10)
    constant = transpose_stress_force(velocity_gradient, VISCOSITY, mesh, geo)
    np.testing.assert_allclose(constant, 0.0, atol=1e-14)


def test_slip_faces_oppose_only_the_normal_velocity(tmp_path):
    with _solver(tmp_path, fvm.BoundaryConfig.slip, shear=0.0) as solver:
        mesh, geo = solver.mesh_data, solver.geo_data
        velocity = np.broadcast_to(MEAN, solver.velocity.shape).copy()
        update_velocity_boundaries(
            velocity, np.zeros(mesh["n_faces"]), solver.boundaries, mesh, geo
        )
        ghosts = velocity[mesh["n_cells"] :]
        normals = geo["face_area_vector"][mesh["n_interior_faces"] :]
        np.testing.assert_allclose(np.einsum("fi,fi->f", ghosts, normals), 0.0, atol=1e-16)
        fluxes = MomentumFaceFluxes.zeros(mesh)
        add_diffusion_fluxes(
            fluxes,
            velocity,
            np.zeros((len(velocity), 3, 3)),
            VISCOSITY,
            np.zeros(mesh["n_faces"]),
            mesh,
            geo,
            solver.boundaries,
        )
        net = _net_flux(solver, fluxes, velocity)
        touched = np.zeros((mesh["n_cells"], 3), dtype=bool)
        axis = np.argmax(np.abs(normals), axis=1)
        touched[mesh["owners"][mesh["n_interior_faces"] :], axis] = True
        assert np.all(net[touched] * np.broadcast_to(MEAN, net.shape)[touched] > 0.0)
        np.testing.assert_allclose(net[~touched], 0.0, atol=1e-16)


def test_relaxation_keeps_the_solution_of_the_current_velocity(closed):
    velocity, velocity_gradient = _linear_field(closed)
    mesh, geo = closed.mesh_data, closed.geo_data
    flux = compute_volumetric_face_flux(velocity, mesh, geo)
    workspace = MatrixAssemblyWorkspace(mesh)
    equation = assemble_momentum_equation(
        velocity,
        velocity_gradient,
        np.zeros_like(velocity),
        flux,
        VISCOSITY,
        TimeLevels(0.01, velocity, flux),
        mesh,
        geo,
        closed.boundaries,
        "lust",
        workspace,
    )
    cells = velocity[: mesh["n_cells"]]

    def residual() -> np.ndarray:
        products = [matrix @ cells[:, i] for i, matrix in enumerate(equation.matrices)]
        return np.column_stack(products) - equation.right_hand_side

    before, diagonal = residual(), equation.matrices[0].diagonal()
    equation.relax(0.7, velocity)
    np.testing.assert_allclose(residual(), before, atol=1e-13)
    np.testing.assert_allclose(equation.matrices[0].diagonal(), diagonal / 0.7, rtol=1e-14)
    np.testing.assert_array_equal(equation.diagonal[:, 0], diagonal)


@pytest.mark.parametrize("previous", [0.05, 0.1, 0.3])
def test_backward_derivative_is_exact_for_a_parabola(previous):
    step, time = 0.1, 1.7
    new, old, older = backward_coefficients(step, previous)
    values = [t**2 - 3.0 * t for t in (time, time - step, time - step - previous)]
    derivative = (new * values[0] - old * values[1] + older * values[2]) / step
    assert derivative == pytest.approx(2.0 * time - 3.0, rel=1e-12)


def test_backward_derivative_rejects_a_step_of_zero():
    with pytest.raises(ValueError, match="time_step_size"):
        backward_coefficients(0.0, 0.1)


def _open_box(name: str) -> fvm.BoundaryConfig:
    if name == "outlet":
        return fvm.BoundaryConfig.outlet(name)
    return fvm.BoundaryConfig.inlet(name, tuple(MEAN))


def test_time_step_leaves_a_flux_without_divergence(tmp_path):
    with _solver(tmp_path, _open_box) as solver:
        centres = solver.geo_data["cell_centre"][: solver.mesh_data["n_cells"]]
        solver.set_initial_velocity(MEAN + 0.3 * np.sin(5.0 * centres[:, [1, 2, 0]]))
        solver.advance()
        flux = np.asarray(solver.volumetric_face_flux)
        assert np.abs(_divergence(solver, flux)).max() < 1e-6 * np.abs(flux).max()


def test_outflow_is_scaled_to_the_inflow(tmp_path):
    with _solver(tmp_path, _open_box, shear=0.0) as solver:
        mesh, geo = solver.mesh_data, solver.geo_data
        velocity = np.broadcast_to(MEAN, solver.velocity.shape).copy()
        flux = compute_volumetric_face_flux(velocity, mesh, geo)
        outlet = next(patch for patch in solver.boundaries if patch["name"] == "outlet")
        faces = slice(outlet["start_face"], outlet["start_face"] + outlet["n_faces"])
        flux[faces] *= 1.25
        original = flux.copy()
        balance_boundary_flux(flux, mesh, geo, solver.boundaries)
        assert flux[mesh["n_interior_faces"] :].sum() == pytest.approx(0.0, abs=1e-14)
        np.testing.assert_allclose(flux[faces], original[faces] / 1.25, rtol=1e-12)
        unchanged = np.ones(len(flux), dtype=bool)
        unchanged[faces] = False
        np.testing.assert_array_equal(flux[unchanged], original[unchanged])


def _pressure_matrix(solver) -> csr_matrix:
    """Return a diffusion matrix that a shift of the diagonal makes regular."""
    mesh, geo = solver.mesh_data, solver.geo_data
    interior = mesh["n_interior_faces"]
    conductance = np.zeros(mesh["n_faces"])
    distance = np.linalg.norm(geo["cell_connection_vector"][:interior], axis=1)
    conductance[:interior] = geo["face_area"][:interior] / distance
    conductance[interior:] = 0.01
    return MatrixAssemblyWorkspace(mesh).assemble(conductance, -conductance)


@pytest.mark.parametrize("method", ["bicgstab", "amg", "spsolve"])
def test_linear_methods_agree_with_a_dense_solve(closed, method):
    matrix = _pressure_matrix(closed)
    b = np.random.default_rng(0).standard_normal(matrix.shape[0])
    workspace = MatrixAssemblyWorkspace(closed.mesh_data)
    settings = LinearSolveSettings(method, 1e-12, 0.0, 200)
    solution, result = solve_linear_system(
        matrix, b, equation="kinematic_pressure", settings=settings, workspace=workspace
    )
    np.testing.assert_allclose(solution, np.linalg.solve(matrix.toarray(), b), rtol=1e-8)
    assert result.converged and result.method == method and result.final_residual < 1e-11
    if method != "spsolve":
        repeated, result = solve_linear_system(
            matrix,
            b,
            equation="kinematic_pressure",
            settings=LinearSolveSettings(method, 1e-6, 0.0, 200),
            workspace=workspace,
            x0=solution,
        )
        assert result.iterations == 0
        np.testing.assert_array_equal(repeated, solution)


def test_linear_solve_reports_a_missed_tolerance(closed):
    matrix = _pressure_matrix(closed)
    b = np.random.default_rng(0).standard_normal(matrix.shape[0])
    workspace = MatrixAssemblyWorkspace(closed.mesh_data)
    one_iteration = LinearSolveSettings("bicgstab", 1e-12, 0.0, 1)
    with pytest.raises(LinearSolveError, match="did not converge"):
        solve_linear_system(
            matrix, b, equation="momentum", settings=one_iteration, workspace=workspace
        )
    with pytest.raises(ValueError, match="pressure"):
        solve_linear_system(
            matrix,
            b,
            equation="momentum",
            settings=LinearSolveSettings("amg", 1e-8, 0.0, 50),
            workspace=workspace,
        )
