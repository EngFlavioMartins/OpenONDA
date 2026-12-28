"""Deforming FVM meshes: a uniform stream stays uniform, and the zone geometry is exact.

The lower wall of a unit square deforms in its plane and the deformation fades
into the mesh. With the swept-volume mesh flux the space conservation law holds
to round-off, so a uniform stream is preserved on the moving mesh, with a rigid
motion on top and across cyclic patches. The geometry, recomputed in the
deforming zone only, equals that of the whole moved mesh.
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from openonda import fvm
from openonda.fvm.mesh.geometry import compute_mesh_geometry
from openonda.fvm.mesher import box_mesh_3d

SPEED = 1.0  # m/s, the uniform stream
AMPLITUDE = 0.04  # m, largest wall displacement
FREQUENCY = 2.0  # Hz


def _displacement(points, time):
    """In-plane displacement that keeps the inlet and outlet of the unit square in place."""
    x, y = points[:, 0], points[:, 1]
    scale = AMPLITUDE * math.sin(2.0 * math.pi * FREQUENCY * time)
    result = np.zeros_like(points)
    result[:, 0] = scale * np.sin(2.0 * np.pi * x) * (1.0 + y)
    result[:, 1] = scale * np.sin(2.0 * np.pi * x) * np.sin(np.pi * y)
    return result


def _velocity(points, time):
    shape = _displacement(points, 0.25 / FREQUENCY)
    return shape * 2.0 * math.pi * FREQUENCY * math.cos(2.0 * math.pi * FREQUENCY * time)


def _case(directory, *, time_scheme="backward", rigid=None, cyclic=False):
    axis = np.linspace(0.0, 1.0, 17)
    if cyclic:
        span = (
            fvm.BoundaryConfig.cyclic("zmin", "zmax"),
            fvm.BoundaryConfig.cyclic("zmax", "zmin"),
        )
    else:
        span = (fvm.BoundaryConfig.empty("zmin"), fvm.BoundaryConfig.empty("zmax"))
    return fvm.FVMCase(
        name="deforming_free_stream",
        directory=directory,
        numerics=fvm.Numerics(
            time_step_size=0.01,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
            schemes=fvm.DiscretizationConfig(time_scheme=time_scheme),
        ),
        initial_conditions=fvm.InitialFields(velocity=(SPEED, 0.0, 0.0)),
        run=fvm.RunPlan(end_time=0.1),
        mesh=box_mesh_3d(axis, axis, np.array([0.0, 0.1])),
        boundaries=(
            fvm.BoundaryConfig.inlet("inlet", (SPEED, 0.0, 0.0)),
            fvm.BoundaryConfig.outlet("outlet"),
            fvm.BoundaryConfig.slip("ymin"),
            fvm.BoundaryConfig.slip("ymax"),
            *span,
        ),
        mesh_motion=fvm.MeshMotion(
            rigid or fvm.StaticMotion(),
            deformation=fvm.MeshDeformation(
                fvm.FunctionDeformation(_displacement, _velocity),
                patches=("ymin",),
                rigid_distance=0.1,
                blend_distance=0.6,
            ),
        ),
    )


def _advance(solver, steps):
    for _ in range(steps):
        solver.solve_step()
        solver.accept_step()


def test_uniform_stream_on_deforming_meshes(tmp_path):
    variants = {
        "euler": {"time_scheme": "euler_implicit"},
        "backward": {},
        "heaving": {"rigid": fvm.HeavingMotion(0.05, 1.0, direction=(1.0, 0.0, 0.0))},
        "translating": {"rigid": fvm.TranslatingMotion((0.3, 0.0, 0.0))},
        "cyclic": {"cyclic": True},
    }
    for name, options in variants.items():
        with fvm.FVMSolver(_case(tmp_path / name, **options)) as solver:
            _advance(solver, 10)
            velocity = solver.velocity[: solver.mesh_data["n_cells"]]
            assert np.abs(velocity - [SPEED, 0.0, 0.0]).max() < 1.0e-9, name


def test_continued_run_equals_the_uninterrupted_run(tmp_path):
    def run(name, end_time):
        rigid = fvm.HeavingMotion(0.05, 1.0, direction=(1.0, 0.0, 0.0))
        case = _case(tmp_path / name, rigid=rigid)
        walls = tuple(
            fvm.BoundaryConfig.wall("ymin") if patch.name == "ymin" else patch
            for patch in case.boundaries
        )
        case = replace(case, boundaries=walls, run=fvm.RunPlan(end_time=end_time))
        with fvm.FVMSolver(case) as solver:
            solver.run()
            return (
                solver.step,
                solver.mesh_data["vertex_position"].copy(),
                solver.geo_data["cell_volume"].copy(),
                solver.velocity.copy(),
                solver.kinematic_pressure.copy(),
            )

    whole = run("whole", 0.1)
    run("parts", 0.05)
    parts = run("parts", 0.1)
    assert np.ptp(whole[3][:, 0]) > 0.5 * SPEED  # the wall slows the stream
    for expected, continued in zip(whole, parts, strict=True):
        np.testing.assert_allclose(continued, expected, rtol=0.0, atol=1.0e-11)


def test_zone_geometry_equals_whole_mesh_geometry(tmp_path):
    with fvm.FVMSolver(_case(tmp_path)) as solver:
        _advance(solver, 7)
        mesh, geometry = solver.mesh_data, solver.geo_data
        assert 0 < len(solver.mesh_motion.zone.cells) < mesh["n_cells"]
        whole = compute_mesh_geometry(mesh)
        # A prism with a warped side face has two volumes: that of the pyramids
        # to its face centres and that of its fan triangles, which the walls sweep.
        triangles = _fan_triangles(mesh)
        whole["cell_volume"] = np.array(
            [np.linalg.det(triangles[cell]).sum() / 6.0 for cell in range(mesh["n_cells"])]
        )
        for key, values in whole.items():
            scale = max(float(np.abs(values).max()), 1.0e-30)
            error = float(np.abs(geometry[key][: len(values)] - values).max())
            assert error <= 1.0e-12 * scale, key


def test_wall_motion_is_evaluated_once_for_each_wall_point(tmp_path):
    points_of_calls = []

    def displacement(points, time):
        points_of_calls.append(len(points))
        return _displacement(points, time)

    case = _case(tmp_path)
    deformation = replace(
        case.mesh_motion.deformation, kinematics=fvm.FunctionDeformation(displacement, _velocity)
    )
    case = replace(case, mesh_motion=replace(case.mesh_motion, deformation=deformation))
    with fvm.FVMSolver(case) as solver:
        _advance(solver, 3)
        motion, geometry = solver.mesh_motion, solver.geo_data
        patch = next(patch for patch in solver.boundaries if patch["name"] == "ymin")
        faces = slice(patch["start_face"], patch["start_face"] + patch["n_faces"])
        points_of_calls.clear()
        _, area, velocity = motion.wall_elements(solver.time)
        assert points_of_calls == [2 * (patch["n_faces"] + 1)]
        # Two triangles make up a face.
        area_of_faces = area.reshape(-1, 2, 3).sum(axis=1)
        np.testing.assert_allclose(area_of_faces, geometry["face_area_vector"][faces], atol=1e-15)
        corners = motion.wall_triangles
        expected = _velocity(corners.reshape(-1, 3), solver.time).reshape(-1, 3, 3).mean(axis=1)
        np.testing.assert_allclose(velocity, expected, atol=1e-14)
        of_wall = motion._face_mesh_velocity(faces)
        of_all = motion._face_mesh_velocity(slice(0, solver.mesh_data["n_faces"]))
        np.testing.assert_allclose(of_wall, of_all[faces], atol=1e-14)
        assert np.abs(of_wall).max() > 0.1 * SPEED


def _fan_triangles(mesh):
    """Return the triangles that bound each cell, with outward normals."""
    points, triangles = mesh["vertex_position"], [[] for _ in range(mesh["n_cells"])]
    for face, nodes in enumerate(mesh["faces"]):
        corners = points[nodes]
        for first, second in zip(corners, np.roll(corners, -1, axis=0), strict=True):
            triangle = np.array([corners.mean(axis=0), first, second])
            triangles[mesh["owners"][face]].append(triangle)
            if face < mesh["n_interior_faces"]:
                triangles[mesh["neighbours"][face]].append(triangle[::-1])
    return triangles
