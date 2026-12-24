"""Freestream boundary on every side of a box: it keeps a stream and lets a vortex leave."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from openonda import fvm
from openonda.fvm.mesher import box_mesh_3d

STREAM = np.array([0.8, 0.6, 0.0])  # m/s, oblique to every side
SIDES = ("inlet", "outlet", "ymin", "ymax")


def _case(directory, *, end_time):
    axis = np.linspace(-0.5, 0.5, 49)
    return fvm.FVMCase(
        name="freestream",
        directory=directory,
        numerics=fvm.Numerics(
            time_step_size=0.01,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=1.0e-3),
        ),
        initial_conditions=fvm.InitialFields(velocity=tuple(STREAM)),
        run=fvm.RunPlan(end_time=end_time),
        mesh=box_mesh_3d(axis, axis, np.array([0.0, 0.1])),
        boundaries=(
            *(fvm.BoundaryConfig.freestream(side, tuple(STREAM)) for side in SIDES),
            fvm.BoundaryConfig.empty("zmin"),
            fvm.BoundaryConfig.empty("zmax"),
        ),
    )


@pytest.mark.parametrize("mesh_speed", [0.0, 1.5])
def test_oblique_stream_stays_uniform(tmp_path, mesh_speed):
    case = _case(tmp_path, end_time=0.2)
    if mesh_speed:
        motion = fvm.MeshMotion(fvm.TranslatingMotion((mesh_speed, 0.0, 0.0)))
        case = replace(case, mesh_motion=motion)
    with fvm.FVMSolver(case) as solver:
        solver.run()
        cells = slice(solver.mesh_data["n_cells"])
        assert np.abs(solver.velocity[cells] - STREAM).max() < 1.0e-9
        assert np.abs(solver.kinematic_pressure[cells]).max() < 1.0e-9


def test_vortex_leaves_with_the_stream(tmp_path):
    with fvm.FVMSolver(_case(tmp_path, end_time=2.0)) as solver:
        cells = slice(solver.mesh_data["n_cells"])
        centre = solver.geo_data["cell_centre"][cells]
        x, y = centre[:, 0], centre[:, 1]
        swirl = 4.0 * np.exp(-(x**2 + y**2) / 0.1**2)  # 1/s
        solver.set_initial_velocity(STREAM + np.column_stack((-y * swirl, x * swirl, 0.0 * x)))

        def disturbance():
            return np.linalg.norm(solver.velocity[cells] - STREAM, axis=1)

        initial = disturbance().max()
        for _ in range(30):
            solver.advance()
        weight = disturbance() ** 2
        middle = weight @ centre / weight.sum()
        assert disturbance().max() > 0.5 * initial
        assert middle[:2] == pytest.approx(STREAM[:2] * solver.time, abs=0.02)
        for _ in range(170):
            solver.advance()
        assert disturbance().max() < 1.0e-3 * initial
