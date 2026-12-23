"""Fields and boundary conditions that the FVM solver exchanges with a driver."""

import numpy as np
import pytest

from openonda import fvm
from openonda.fvm.core.boundary_setup import configure_boundaries
from openonda.fvm.coupling.coupler_interface import _fan_triangles
from openonda.fvm.mesh.topology import pack_face_nodes
from openonda.fvm.mesher import box_mesh_3d

VERTICES = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.5, 0.5, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [3.0, 0.0, 0.0],
    ]
)


def _box_mesh():
    x, y, z = np.linspace(0.0, 2.0, 5), np.linspace(0.0, 1.0, 4), np.linspace(0.0, 1.0, 3)
    return box_mesh_3d(x, y, z)


@pytest.fixture
def solver(tmp_path):
    """A box with walls below and above and an outer flow on the other sides."""
    boundary = fvm.BoundaryConfig
    case = fvm.FVMCase(
        name="box",
        directory=tmp_path,
        mesh=_box_mesh(),
        boundaries=(
            boundary.inlet("inlet", (1.0, 0.0, 0.0)),
            boundary.outlet("outlet"),
            boundary.wall("ymin"),
            boundary.wall("ymax"),
            boundary.slip("zmin"),
            boundary.slip("zmax"),
        ),
        numerics=fvm.Numerics(
            time_step_size=0.02,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
        ),
        run=fvm.RunPlan(end_time=0.06, initial_output=False, final_output=False),
        backup=fvm.Backup(write_at_end=False),
        logging=fvm.LoggingConfig(console=False),
    )
    with fvm.FVMSolver(case) as solver:
        yield solver


def _reference_fan(faces):
    triangles = []
    for nodes in faces:
        polygon = VERTICES[nodes]
        centre = polygon.mean(axis=0)
        for index in range(len(polygon)):
            triangle = np.array([centre, polygon[index], polygon[(index + 1) % len(polygon)]])
            if np.linalg.norm(np.cross(triangle[1] - centre, triangle[2] - centre)) > 0.0:
                triangles.append(triangle)
    return np.asarray(triangles)


def test_centroid_fan_follows_the_polygon_order():
    # The last polygon repeats a vertex: that edge has no area.
    faces = [np.array(nodes) for nodes in ([0, 1, 2, 3], [1, 5, 6, 2, 4], [1, 4, 2], [5, 7, 7, 6])]
    result = _fan_triangles(VERTICES, *pack_face_nodes(faces))
    np.testing.assert_allclose(result, _reference_fan(faces), rtol=0.0, atol=1.0e-14)


def test_centroid_fan_without_polygons_is_empty():
    empty = np.empty(0, dtype=np.int64)
    assert _fan_triangles(VERTICES, empty, np.zeros(1, dtype=np.int64)).shape == (0, 3, 3)


def test_wall_triangles_cover_the_walls_and_point_out_of_the_fluid(solver):
    corners = solver.gather_wall_surface_triangles()
    vectors = 0.5 * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    is_top = np.isclose(corners[:, 0, 1], 1.0)
    # Two walls of 2 m by 1 m.
    np.testing.assert_allclose(vectors[is_top].sum(axis=0), [0.0, 2.0, 0.0], atol=1.0e-13)
    np.testing.assert_allclose(vectors[~is_top].sum(axis=0), [0.0, -2.0, 0.0], atol=1.0e-13)


def test_patch_geometry_is_that_of_the_box(solver):
    centres = solver.gather_boundary_face_centre_coordinates("outlet")
    assert centres.shape == (6, 3)
    np.testing.assert_allclose(centres[:, 0], 2.0)
    np.testing.assert_allclose(solver.gather_boundary_face_area("outlet"), 1.0 / 6.0)
    np.testing.assert_allclose(solver.gather_boundary_face_normal("outlet"), [[1.0, 0.0, 0.0]] * 6)
    offsets = solver.gather_boundary_face_owner_offset("outlet")
    np.testing.assert_allclose(offsets, [[0.25, 0.0, 0.0]] * 6, atol=1.0e-13)
    assert solver.gather_cell_volume().sum() == pytest.approx(2.0)


def test_prescribed_velocity_reaches_the_faces_and_the_derived_fields(solver):
    before = solver.gather_velocity_gradient_field().copy()
    velocity = np.random.default_rng(0).uniform(0.5, 1.5, size=(6, 3))
    solver.set_dirichlet_velocity_boundary_condition(velocity, "outlet")
    np.testing.assert_array_equal(solver.gather_boundary_face_velocity("outlet"), velocity)
    assert not np.array_equal(solver.gather_velocity_gradient_field(), before)


def test_mixed_condition_prescribes_the_normal_velocity_and_a_tangential_gradient(solver):
    solver.set_initial_velocity(np.tile([1.0, 2.0, 3.0], (24, 1)))
    normal_velocity = np.linspace(0.5, 1.0, 6)
    # The normal component of the gradient has no effect.
    gradient = np.tile([7.0, 0.4, -0.2], (6, 1))
    solver.set_mixed_velocity_boundary_condition(normal_velocity, gradient, "outlet")
    velocity = solver.gather_boundary_face_velocity("outlet")
    np.testing.assert_allclose(velocity[:, 0], normal_velocity)
    # The owner centres are 0.25 m from the outlet.
    np.testing.assert_allclose(velocity[:, 1:], [[2.0 + 0.1, 3.0 - 0.05]] * 6)


@pytest.mark.parametrize(
    "values", [np.zeros((5, 3)), np.zeros(6), np.full((6, 3), np.nan)], ids=["rows", "shape", "nan"]
)
def test_values_that_do_not_fit_the_patch_are_refused(solver, values):
    with pytest.raises(ValueError, match="'outlet' must be finite with shape \\(6, 3\\)"):
        solver.set_dirichlet_velocity_boundary_condition(values, "outlet")


def test_unknown_patch_is_refused(solver):
    with pytest.raises(KeyError, match="no boundary patch 'hull'"):
        solver.gather_boundary_face_area("hull")


def test_boundary_set_up_refuses_unknown_patches_and_wrong_velocities():
    mesh = _box_mesh()
    with pytest.raises(ValueError, match="'hull' was not found in the mesh"):
        configure_boundaries(mesh, [fvm.BoundaryConfig.wall("hull")])
    with pytest.raises(ValueError, match="expected \\(3,\\) or \\(6, 3\\)"):
        configure_boundaries(mesh, [fvm.BoundaryConfig.inlet("inlet", np.ones((5, 3)))])


def test_boundary_set_up_selects_the_faces_of_a_rank():
    mesh = _box_mesh()
    velocity = np.arange(18.0).reshape(6, 3)
    patch = next(patch for patch in mesh["boundary"] if patch["name"] == "inlet")
    start = patch["start_face"]
    # A rank that holds the third and the sixth face of the inlet, and no outlet.
    mesh["global_boundary_ranges"] = {"inlet": (start, 6), "outlet": (start + 6, 6)}
    mesh["global_face_id"] = np.array([start + 2, start + 5])
    mesh["boundary"] = [{"name": "inlet", "start_face": 0, "n_faces": 2}]
    conditions = [fvm.BoundaryConfig.inlet("inlet", velocity), fvm.BoundaryConfig.outlet("outlet")]
    configure_boundaries(mesh, conditions)
    np.testing.assert_array_equal(mesh["boundary"][0]["velocity_value_field"], velocity[[2, 5]])
