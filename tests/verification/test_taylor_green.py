"""Planar Taylor-Green vortex on a periodic FVM mesh: second-order spatial accuracy.

The exact velocity decays as exp(-2 nu t). The time step is small enough that the
spatial error dominates on the three meshes.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np

from openonda import fvm
from openonda.fvm.mesher import box_mesh_3d

KINEMATIC_VISCOSITY = 0.1  # m^2/s
TIME_STEP = 0.0025  # s
END_TIME = 0.05  # s


def _periodic_square(n_cells: int) -> dict:
    spacing = 2.0 * np.pi / n_cells
    axis = np.linspace(0.0, 2.0 * np.pi, n_cells + 1)
    mesh = box_mesh_3d(axis, axis, np.array([0.0, spacing]))
    for patch in mesh["boundary"]:
        patch["name"] = {"inlet": "xmin", "outlet": "xmax"}.get(patch["name"], patch["name"])
        if patch["name"].startswith("z"):
            patch["type"] = "empty"
    return mesh


def _exact_velocity(centres: np.ndarray, time: float) -> np.ndarray:
    x, y = centres[:, 0], centres[:, 1]
    decay = np.exp(-2.0 * KINEMATIC_VISCOSITY * time)
    return np.column_stack(
        (decay * np.sin(x) * np.cos(y), -decay * np.cos(x) * np.sin(y), np.zeros_like(x))
    )


def _rms_velocity_error(n_cells: int, directory) -> float:
    mesh = _periodic_square(n_cells)
    case = fvm.FVMCase(
        name=f"taylor_green_{n_cells}",
        directory=directory,
        numerics=fvm.Numerics(
            time_step_size=TIME_STEP,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=KINEMATIC_VISCOSITY),
            schemes=fvm.DiscretizationConfig(convection_scheme="central"),
            linear=fvm.LinearSolverConfig(linear_solver="spsolve"),
        ),
        run=fvm.RunPlan(end_time=END_TIME),
        logging=fvm.LoggingConfig(console=False),
        mesh=mesh,
        boundaries=(
            fvm.BoundaryConfig.cyclic("xmin", "xmax"),
            fvm.BoundaryConfig.cyclic("xmax", "xmin"),
            fvm.BoundaryConfig.cyclic("ymin", "ymax"),
            fvm.BoundaryConfig.cyclic("ymax", "ymin"),
            fvm.BoundaryConfig.empty("zmin"),
            fvm.BoundaryConfig.empty("zmax"),
        ),
    )
    with contextlib.redirect_stdout(io.StringIO()), fvm.FVMSolver(case) as solver:
        solver.auto_write = False
        centres = solver.geo_data["cell_centre"][: mesh["n_cells"]]
        solver.set_initial_velocity(_exact_velocity(centres, 0.0))
        while solver.time < END_TIME - 1e-12:
            solver.advance()
        velocity = np.asarray(solver.velocity[: mesh["n_cells"]])
        error = velocity - _exact_velocity(centres, solver.time)
    return float(np.sqrt(np.mean(np.sum(error**2, axis=1))))


def test_second_order_in_space(tmp_path):
    errors = [_rms_velocity_error(n, tmp_path) for n in (8, 16, 32)]
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert errors[-1] < 1e-4
    assert np.all(orders > 1.8), orders
