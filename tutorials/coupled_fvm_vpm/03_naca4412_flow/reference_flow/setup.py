#!/usr/bin/env python3
"""Body-fitted FVM reference for the coupled NACA 4412 wing at 10 degrees and Re = 1000.

The same pitched wing as in the coupled case sits in a large box. The inlet and
the freestream faces carry the stream along x; distant slip faces bound the span.
"""

import argparse
import math
from pathlib import Path
import sys

import openonda.fvm as fvm
import openonda.fvm.mesher as msh

CASE_DIR = Path(__file__).resolve().parent
COUPLED_CASE_DIR = CASE_DIR.parent
sys.path.append(str(COUPLED_CASE_DIR))  # the wing geometry of the coupled case

from geometry.naca_surface import write_wing_stl
from geometry.wing_mesh import edge_refinements, on_lattice

# Wing geometry
NACA_CODE = "4412"
CHORD = 1.0  # m
SPAN = 5.0  # m
N_SECTION_POINTS = 161  # per surface
WING_STL = COUPLED_CASE_DIR / "geometry/naca4412_wing.stl"

# Flow
ANGLE_OF_ATTACK = 10.0  # degrees
FREESTREAM_SPEED = 1.0  # m/s
REYNOLDS_NUMBER = 1000.0
DENSITY = 1.0  # kg/m^3
KINEMATIC_VISCOSITY = FREESTREAM_SPEED * CHORD / REYNOLDS_NUMBER  # m^2/s
ALPHA = math.radians(ANGLE_OF_ATTACK)
FREESTREAM_VELOCITY = (FREESTREAM_SPEED, 0.0, 0.0)

# Mesh, from the wing into the wake. The wing surface has cells of half the cell size; its leading
# and trailing edges and their corners with the tip caps have cells of a quarter of it.
CELL_SIZE = 0.03  # m, as the coupled case; --cell-size 0.04 is the 25-cell grid
BACKGROUND = 16  # background cells in units of the cell size
# Boxes in m, moved outward onto the lattice of the cells: the domain and the regions with cells of
# 1, 2 and 4 times the cell size
DOMAIN = (-10.24, 30.72, -12.8, 12.8, -12.8, 12.8)
NEAR_BODY = (-1.6, 2.72, -1.28, 1.24, -3.6, 3.6)
NEAR_WAKE = (-2.0, 6.0, -1.84, 1.84, -4.0, 4.0)
WAKE = (-2.4, 14.0, -3.2, 3.2, -4.8, 4.8)

# Time integration, as the FVM of the coupled case (setup.py one level up): the step adapts to a
# Courant number of 0.9.
FVM_INITIAL_TIME_STEP = 0.008  # s
FVM_MAX_TIME_STEP = 0.04  # s
SLICE_START = 12.0  # s, first slice and field output
END_TIME = 48.0  # s
CORES = 4

# Output at the times of the coupled case, on which the adaptive step lands
FORCE_INTERVAL = 0.03  # s
PROFILE_INTERVAL = 0.2  # s
SLICE_INTERVAL = 0.2  # s
FIELD_INTERVAL = 1.0  # s
BACKUP_INTERVAL = 0.48  # s
WAKE_STATIONS = (2.0, 5.0)  # m
PROFILE_SPACING = 2.0  # cells
# Trailing-edge height and the centre of the force moment
WAKE_HEIGHT = -0.5 * CHORD * math.sin(ALPHA)  # m
QUARTER_CHORD = (-0.25 * CHORD * math.cos(ALPHA), 0.25 * CHORD * math.sin(ALPHA), 0.0)  # m
SLICE_Z0 = (-1.6, 8.0, -2.4, 2.4)  # m, x and y bounds of the mid-span plane
SLICE_CROSS = (-2.4, 2.4, -4.0, 4.0)  # m, y and z bounds of the cross-flow planes
STARTING_VORTEX_PLANES = (4.0, 8.0)  # m, cross-flow planes of the starting-vortex passage
STARTING_VORTEX_SPACING = 0.04  # m


def wing_mesh(cell_size: float) -> msh.CartesianMesher:
    """Return the mesher of the outer domain, refined towards the wing."""
    write_wing_stl(WING_STL, NACA_CODE, CHORD, SPAN, N_SECTION_POINTS, ANGLE_OF_ATTACK)
    regions = {"nearBody": (NEAR_BODY, 1), "nearWake": (NEAR_WAKE, 2), "wake": (WAKE, 4)}
    return msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=on_lattice(DOMAIN, BACKGROUND * cell_size),
            patches=msh.BoxPatches(
                xmin="inlet", xmax="outlet", ymin="ymin", ymax="ymax", zmin="zmin", zmax="zmax"
            ),
        ),
        surfaces=(msh.STLSurface(WING_STL, patch="wing"),),
        max_cell_size=BACKGROUND * cell_size,
        cell_size_anchor=0.25 * cell_size,
        refinements=(
            *edge_refinements(cell_size, SPAN),
            *(
                msh.BoxRefinement(name, on_lattice(box, cell_size), ratio * cell_size)
                for name, (box, ratio) in regions.items()
            ),
        ),
        patch_refinements=(msh.PatchRefinement("wing", 0.5 * cell_size),),
    )


def flow_samplers(
    cell_size: float,
) -> tuple[fvm.ForceSampler | fvm.LineSampler | fvm.SurfaceSampler, ...]:
    """Return the samplers of the loads, the wake profiles and the slices of the coupled case."""
    y_min, y_max, z_min, z_max = SLICE_CROSS

    def line(
        start: tuple[float, float, float], end: tuple[float, float, float], name: str
    ) -> fvm.LineSampler:
        return fvm.LineSampler(
            start,
            end,
            spacing=PROFILE_SPACING * cell_size,
            n_neighbours=12,
            reconstruction="affine",
            file_name=name,
            schedule=fvm.EveryTime(PROFILE_INTERVAL),
        )

    def plane(
        point: tuple[float, float, float],
        normal: tuple[float, float, float],
        bounds: tuple[float, float, float, float],
        name: str,
        spacing: float,
        start_time: float,
    ) -> fvm.SurfaceSampler:
        return fvm.SurfaceSampler(
            point,
            normal,
            bounds,
            spacing,
            n_neighbours=12,
            reconstruction="affine",
            file_name=name,
            schedule=fvm.EveryTime(SLICE_INTERVAL, start_time=start_time),
            initial=start_time == 0.0,
        )

    def cross_plane(x: float, spacing: float, start_time: float) -> fvm.SurfaceSampler:
        point, normal = (x, 0.0, 0.0), (1.0, 0.0, 0.0)
        return plane(point, normal, SLICE_CROSS, f"slice_x{x:g}", spacing, start_time)

    spacing = PROFILE_SPACING * cell_size
    return (
        # Drag and lift coefficients on the planform area; the moment about the quarter chord
        fvm.ForceSampler(
            patch_names=["wing"],
            reference_velocity=FREESTREAM_SPEED,
            reference_area=CHORD * SPAN,
            reference_length=CHORD,
            moment_centre=QUARTER_CHORD,
            schedule=fvm.EveryTime(FORCE_INTERVAL),
        ),
        *(line((x, y_min, 0.0), (x, y_max, 0.0), f"transverse_x{x:g}") for x in WAKE_STATIONS),
        *(
            line((x, WAKE_HEIGHT, z_min), (x, WAKE_HEIGHT, z_max), f"spanwise_x{x:g}")
            for x in WAKE_STATIONS
        ),
        plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), SLICE_Z0, "slice_z0", spacing, SLICE_START),
        *(cross_plane(x, spacing, SLICE_START) for x in WAKE_STATIONS),
        # The planes that the starting vortex crosses, from t = 0
        *(cross_plane(x, STARTING_VORTEX_SPACING, 0.0) for x in STARTING_VORTEX_PLANES),
    )


def build_case(cell_size: float = CELL_SIZE, cores: int = CORES) -> fvm.FVMCase:
    """Return the FVM case of the wing in the large domain."""
    return fvm.FVMCase(
        name="reference_naca4412_flow",
        directory=CASE_DIR,
        numerics=fvm.Numerics(
            time_step_size=FVM_INITIAL_TIME_STEP,
            time_step_control=fvm.MaximumCourantTimeStep(
                maximum=0.9, maximum_time_step_size=FVM_MAX_TIME_STEP
            ),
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
            turbulence=fvm.TurbulenceConfig.wale(),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=FREESTREAM_VELOCITY),
        run=fvm.RunPlan(end_time=END_TIME),
        output=fvm.Output(
            schedule=fvm.EveryTime(FIELD_INTERVAL, start_time=SLICE_START),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(flow_samplers(cell_size)),
        backup=fvm.Backup(schedule=fvm.EveryTime(BACKUP_INTERVAL)),
        logging=fvm.LoggingConfig(detailed_timing=True),  # wall time per step
        mesh=wing_mesh(cell_size),
        boundaries=(
            fvm.BoundaryConfig.inlet("inlet", FREESTREAM_VELOCITY),
            fvm.BoundaryConfig.outlet("outlet", kinematic_pressure=0.0),
            # The stream runs along the lateral faces.
            fvm.BoundaryConfig.freestream("ymin", FREESTREAM_VELOCITY),
            fvm.BoundaryConfig.freestream("ymax", FREESTREAM_VELOCITY),
            fvm.BoundaryConfig.slip("zmin"),
            fvm.BoundaryConfig.slip("zmax"),
            fvm.BoundaryConfig.wall("wing"),
        ),
        cores=cores,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cell-size",
        type=float,
        default=CELL_SIZE,
        help="cell size around the wing [m]; 0.03 (default) or 0.04",
    )
    parser.add_argument("--cores", type=int, default=CORES, help="MPI ranks")
    options = parser.parse_args()
    with fvm.FVMSolver(build_case(options.cell_size, options.cores)) as solver:
        solver.run(start_from="latest")
