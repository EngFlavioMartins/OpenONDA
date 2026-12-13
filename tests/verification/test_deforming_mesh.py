"""Deforming FVM meshes: a uniform stream stays uniform, and the zone geometry is exact.

The lower wall of a unit square deforms in its plane and the deformation fades
into the mesh. With the swept-volume mesh flux the space conservation law holds
to round-off, so a uniform stream is preserved on the moving mesh, with a rigid
motion on top and across cyclic patches. The geometry, recomputed in the
deforming zone only, equals that of the whole moved mesh.
"""

from __future__ import annotations

import math

import numpy as np

from openonda import fvm
from openonda.fvm.mesh.geometry import compute_geometry
from openonda.fvm.mesher import box_mesh_3d
from openonda.fvm.motion.deforming import _face_means, exact_cell_volumes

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


def test_zone_geometry_equals_whole_mesh_geometry(tmp_path):
    with fvm.FVMSolver(_case(tmp_path)) as solver:
        _advance(solver, 7)
        mesh = solver.mesh_data
        points = mesh["vertex_position"]
        motion = solver.mesh_motion
        assert 0 < len(motion._zone_cells) < mesh["n_cells"]
        whole = compute_geometry(
            points,
            mesh["faces"],
            mesh["owners"],
            mesh["neighbours"],
            mesh["n_cells"],
            mesh["n_faces"],
            mesh["n_interior_faces"],
            (mesh["cell_face_indices"], mesh["cell_face_offset"]),
        )
        means = np.empty((mesh["n_faces"], 3))
        _face_means(motion._faces, motion._counts, points, means)
        whole["cell_volume"] = exact_cell_volumes(
            means,
            whole["face_area_vector"],
            whole["cell_centre"],
            np.asarray(mesh["owners"]),
            np.asarray(mesh["neighbours"]),
            mesh["n_cells"],
            mesh["n_interior_faces"],
        )
        for key, values in whole.items():
            scale = max(float(np.abs(values).max()), 1.0e-30)
            error = float(np.abs(solver.geo_data[key][: len(values)] - values).max())
            assert error <= 1.0e-12 * scale, key
