#!/usr/bin/env python3
"""Body-fitted FVM reference for the coupled cube flow at Re = 1000.

The same vortex behind the cube as in the coupled case breaks the wake symmetry.
Distant slip walls and inlet approximate the unbounded stream.
"""

import argparse
from pathlib import Path

import numpy as np

import openonda.fvm as fvm
import openonda.fvm.mesher as msh

CASE_DIR = Path(__file__).resolve().parent
CUBE_STL = CASE_DIR.parent / "geometry/cube.stl"  # of the coupled case

# Flow
CUBE_SIDE = 1.0  # m
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s
DENSITY = 1.0  # kg/m^3
REYNOLDS_NUMBER = 1000.0
KINEMATIC_VISCOSITY = FREESTREAM_VELOCITY[0] * CUBE_SIDE / REYNOLDS_NUMBER  # m^2/s

# Startup vortex, matching the coupled case
DISTURBANCE_AMPLITUDE = 5.0e-2  # m^2/s, vector-potential peak
DISTURBANCE_RADIUS = 0.5  # m
DISTURBANCE_CENTRE = (1.0, 0.0, 0.0)  # m, half a side behind the rear face
DISTURBANCE_AXIS = (0.0, -1.0, 2.0)

# Outer domain and mesh refinement, in cells of the requested size h
DOMAIN = (-6.48, 12.96, -6.48, 6.48, -6.48, 6.48)  # m
BACKGROUND_CELL_SIZE_RATIO = 8.0
WAKE_CELL_SIZE_RATIO = 2.0
# 0.0056 m at h = 0.045 m: the front-edge layer is about 0.03 m thick
WALL_CELL_SIZE_RATIO = 1.0 / 8.0
NEAR_BODY = (-1.8, 4.3, -1.8, 1.8, -1.8, 1.8)  # m, cells of h away from the wall
WAKE = (-2.0, 12.0, -2.0, 2.0, -2.0, 2.0)  # m, wake refinement

# Time integration and output
CORES = 4
END_TIME = 98.0  # s
MAX_TIME_STEP = 0.005  # s
MAX_COURANT_NUMBER = 0.5
OUTPUT_INTERVAL = 2.0  # s, FVM fields
BACKUP_INTERVAL = 1.0  # s
FORCE_SAMPLE_INTERVAL = 0.04  # s
PROFILE_SAMPLE_INTERVAL = 0.24  # s
PROFILE_SPACING = 0.06  # m
SLICE_INTERVAL = 1.0  # s
SLICE_WINDOW = (-1.8, 12.0, -2.0, 2.0)  # m, mid-plane bounds
SLICE_SPACING = 0.09  # m

PROFILE_LINES = {"centreline": 0.0, "offaxis_y075": 0.75}  # m, height of each line along x


def initial_velocity(position: np.ndarray) -> np.ndarray:
    """Return the freestream plus the curl of A (1 - r^2/R^2)^4 along the disturbance axis."""
    offset = position - np.asarray(DISTURBANCE_CENTRE)
    support = np.maximum(1.0 - np.sum(offset**2, axis=1) / DISTURBANCE_RADIUS**2, 0.0)
    swirl = 8.0 * DISTURBANCE_AMPLITUDE / DISTURBANCE_RADIUS**2 * support**3
    axis = np.asarray(DISTURBANCE_AXIS) / np.linalg.norm(DISTURBANCE_AXIS)
    return np.asarray(FREESTREAM_VELOCITY) + swirl[:, None] * np.cross(axis, offset)


def cube_mesh(h: float) -> msh.CartesianMesher:
    """Return the mesher of the outer domain, refined to ``h`` around the cube and h/8 on it."""
    return msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=DOMAIN,
            patches=msh.BoxPatches(
                xmin="inlet", xmax="outlet", ymin="ymin", ymax="ymax", zmin="zmin", zmax="zmax"
            ),
        ),
        surfaces=(msh.STLSurface(CUBE_STL, patch="cube"),),
        max_cell_size=BACKGROUND_CELL_SIZE_RATIO * h,
        cell_size_anchor=WALL_CELL_SIZE_RATIO * h,
        refinements=(
            msh.BoxRefinement("nearBody", NEAR_BODY, h),
            msh.BoxRefinement("wake", WAKE, WAKE_CELL_SIZE_RATIO * h),
        ),
        patch_refinements=(msh.PatchRefinement("cube", WALL_CELL_SIZE_RATIO * h),),
    )


def flow_samplers() -> tuple[fvm.ForceSampler | fvm.LineSampler | fvm.SurfaceSampler, ...]:
    """Return the samplers of the forces, the lines along x and the mid-plane."""
    return (
        fvm.ForceSampler(
            patch_names=["cube"],
            reference_velocity=FREESTREAM_VELOCITY[0],
            reference_area=CUBE_SIDE**2,
            reference_length=CUBE_SIDE,
            schedule=fvm.EveryTime(FORCE_SAMPLE_INTERVAL),
        ),
        *(
            fvm.LineSampler(
                (DOMAIN[0], y, 0.0),
                (DOMAIN[1], y, 0.0),
                spacing=PROFILE_SPACING,
                n_neighbours=12,
                reconstruction="affine",
                file_name=name,
                schedule=fvm.EveryTime(PROFILE_SAMPLE_INTERVAL),
            )
            for name, y in PROFILE_LINES.items()
        ),
        fvm.SurfaceSampler(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            SLICE_WINDOW,
            SLICE_SPACING,
            n_neighbours=12,
            reconstruction="affine",
            body_bounds=(-0.5 * CUBE_SIDE, 0.5 * CUBE_SIDE) * 3,
            file_name="slice_z0",
            schedule=fvm.EveryTime(SLICE_INTERVAL),
        ),
    )


def build_case(
    name: str, h: float, time_step: float | None = None, end_time: float = END_TIME
) -> fvm.FVMCase:
    """Return the FVM case of one grid, written under ``solution/<name>``.

    A ``time_step`` in s is fixed; without one the Courant number sets the step.
    """
    courant_limit = fvm.MaximumCourantTimeStep(
        maximum=MAX_COURANT_NUMBER, maximum_time_step_size=MAX_TIME_STEP
    )
    return fvm.FVMCase(
        name=name,
        directory=CASE_DIR,
        variant=name,
        numerics=fvm.Numerics(
            time_step_size=time_step or MAX_TIME_STEP,
            time_step_control=None if time_step else courant_limit,
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=KINEMATIC_VISCOSITY),
            schemes=fvm.DiscretizationConfig(
                convection_scheme="linear_upwind", gradient_scheme="gauss", time_scheme="backward"
            ),
            linear=fvm.LinearSolverConfig(
                pressure_solver="amg", pressure_tolerance=1.0e-7, pressure_relative_tolerance=0.005
            ),
            pimple=fvm.PimpleConfig(
                n_outer_correctors=2,
                n_nonorthogonal_correctors=1,
                velocity_relaxation=0.7,
                pressure_relaxation=0.3,
            ),
            execution=fvm.ComputeConfig(operator_backend="numba"),
            turbulence=fvm.TurbulenceConfig.wale(),
        ),
        initial_conditions=fvm.InitialFields(velocity=FREESTREAM_VELOCITY),
        run=fvm.RunPlan(end_time=end_time),
        output=fvm.Output(schedule=fvm.EveryTime(OUTPUT_INTERVAL)),
        samplers=fvm.Samplers(flow_samplers()),
        backup=fvm.Backup(schedule=fvm.EveryTime(BACKUP_INTERVAL)),
        logging=fvm.LoggingConfig(detailed_timing=True),  # wall time per step
        mesh=cube_mesh(h),
        boundaries=(
            fvm.BoundaryConfig.inlet("inlet", FREESTREAM_VELOCITY),
            fvm.BoundaryConfig.outlet("outlet", kinematic_pressure=0.0),
            fvm.BoundaryConfig.slip("ymin"),
            fvm.BoundaryConfig.slip("ymax"),
            fvm.BoundaryConfig.slip("zmin"),
            fvm.BoundaryConfig.slip("zmax"),
            fvm.BoundaryConfig.wall("cube"),
        ),
        cores=CORES,
    )


def parse_options() -> argparse.Namespace:
    """Return the options of the command line."""
    # -h is the cell size, as in the names of the grids, so argparse must not use it for the help.
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--help", action="help", help="show this message and exit")
    parser.add_argument("--name", default="grid_h0045", help="run: solution/<name>, samples/<name>")
    parser.add_argument("-h", type=float, default=0.045, help="cell size around the cube [m]")
    parser.add_argument(
        "--time-step",
        type=float,
        help="fixed step [s], 0.0025 in the coupled case; by default the Courant number sets it",
    )
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end time [s]")
    return parser.parse_args()


def main() -> None:
    options = parse_options()
    case = build_case(options.name, options.h, options.time_step, options.end_time)
    with fvm.FVMSolver(case) as solver:
        # The startup vortex behind the cube; a restart replaces it with the backup
        solver.set_initial_velocity(initial_velocity)
        solver.run(start_from="latest")
        if not options.time_step:
            # A run with a fixed step repeats a grid and stays out of the grid study.
            fvm.update_grid_study(solver, options.h, profiles=tuple(PROFILE_LINES))


if __name__ == "__main__":
    main()
