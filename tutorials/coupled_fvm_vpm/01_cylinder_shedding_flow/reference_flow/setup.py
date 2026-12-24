#!/usr/bin/env python3
"""Body-fitted FVM reference for the coupled cylinder flow at Re = 150.

One periodic cell spans the cylinder. Distant slip walls and inlet approximate
the unbounded stream that the coupled case models. The WALE model is that of the
coupled FVM; ``--closure dns`` switches it off.
"""

import argparse
from pathlib import Path

import numpy as np

import openonda.fvm as fvm
import openonda.fvm.mesher as msh

CASE_DIR = Path(__file__).resolve().parent
CYLINDER_STL = CASE_DIR.parent / "geometry/cylinder_long.stl"  # of the coupled case

# Flow
DIAMETER = 1.0  # m
SPAN = 1.0  # m
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s
REYNOLDS_NUMBER = 150.0
DENSITY = 1.0  # kg/m^3

# Startup: the same near-wake vortex as the coupled case
DISTURBANCE_AMPLITUDE = 5.0e-2  # m^2/s, streamfunction peak
DISTURBANCE_RADIUS = 0.5  # m
DISTURBANCE_CENTRE = 0.65  # m, downstream of the cylinder axis

# Domain sizing, Behr et al. (1995, CMAME 123)
DOMAIN = (-16.0, 30.0, -16.0, 16.0)  # m, x and y bounds

# Mesh: cells of CELL_SIZE over the FVM domain of the coupled case, then of 2 CELL_SIZE along the
# wake to the outlet
CELL_SIZE = 0.04  # m
FINE_BOX_MARGIN = 2.4  # D, upstream and sideways, 2 D farther downstream: the coupled FVM domain
WAKE = (-3.0, DOMAIN[1], -3.0, 3.0)  # m, cells of 2 CELL_SIZE
BACKGROUND = 16  # background cells in units of CELL_SIZE

# Time: a fixed step, as in the coupled case, refined with the cells
TIME_STEP = 0.008  # s, at CELL_SIZE
END_TIME = 60.0  # s, statistics from 30 s

# Output at the intervals of the coupled case (setup.py one level up), rounded to whole steps
FORCE_INTERVAL = 0.04  # s
PROFILE_INTERVAL = 0.2  # s, transverse wake profiles at x = 2 and 4 m
FIELD_INTERVAL = 0.2  # s
FIELD_START = 30.0  # s, developed shedding
BACKUP_INTERVAL = 1.0  # s


def initial_velocity(position: np.ndarray) -> np.ndarray:
    """Return the freestream plus the curl of psi = A (1 - r^2/R^2)^4 behind the cylinder."""
    x = position[:, 0] - DISTURBANCE_CENTRE
    y = position[:, 1]
    support = np.maximum(1.0 - (x**2 + y**2) / DISTURBANCE_RADIUS**2, 0.0)
    swirl = 8.0 * DISTURBANCE_AMPLITUDE / DISTURBANCE_RADIUS**2 * support**3

    velocity = np.tile(FREESTREAM_VELOCITY, (len(position), 1))
    velocity[:, 0] -= swirl * y
    velocity[:, 1] += swirl * x
    return velocity


def parse_options() -> argparse.Namespace:
    """Return the parameters of one reference; allrun.sh lists those of the study."""
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("--name", required=True, help="case name: solution/<name>, samples/<name>")
    add("--reynolds-number", type=float, default=REYNOLDS_NUMBER, help="Reynolds number U D / nu")
    add("--cell-size", type=float, default=CELL_SIZE, help="cell size near the body [m]")
    add(
        "--fine-box-margin",
        type=float,
        default=FINE_BOX_MARGIN,
        help="box margin of the coupled FVM domain that the cells of --cell-size fill [D]",
    )
    add("--end-time", type=float, default=END_TIME, help="end time [s]")
    add(
        "--closure",
        default="wale",
        choices=("wale", "dns"),
        help="LES model: wale, or dns for none",
    )
    add(
        "--domain-scale",
        type=float,
        default=1.0,
        help="factor on the distances of the outer boundaries; the far wake keeps its cell size",
    )
    return parser.parse_args()


def cylinder_mesh(
    cell_size: float, fine_box_margin: float, domain_scale: float
) -> msh.ExtrudedCartesianMesher:
    """Return the mesher of a slab around the long cylinder, cut to one periodic cell."""
    margin = fine_box_margin * DIAMETER
    fine_box = (-margin, margin + 2.0 * DIAMETER, -margin, margin)
    domain = tuple(domain_scale * bound for bound in DOMAIN)
    wake = (WAKE[0], domain[1], WAKE[2], WAKE[3])
    # Requested sizes sit between octree levels, which then select 1 and 2 cell sizes.
    request = 4.0 * cell_size / 3.0
    # The slab holds the whole cylinder STL (|z| <= 0.6 m): the mesh optimisation stalls on a slab
    # that cuts through it.
    slab = 16 * request

    patches = msh.BoxPatches(
        xmin="inlet", xmax="outlet", ymin="ymin", ymax="ymax", zmin="zmin", zmax="zmax"
    )
    span = (-0.5 * SPAN, 0.5 * SPAN)
    return msh.ExtrudedCartesianMesher(
        source=msh.CartesianMesher(
            domain=msh.BoxDomain(bounds=(*domain, -slab, slab), patches=patches),
            surfaces=(msh.STLSurface(CYLINDER_STL, patch="cylinder"),),
            max_cell_size=BACKGROUND * cell_size,
            refinements=(
                msh.BoxRefinement("coupledDomain", (*fine_box, -slab, slab), request),
                msh.BoxRefinement("wake", (*wake, -slab, slab), 2 * request),
            ),
            patch_refinements=(msh.PatchRefinement("cylinder", request),),
            surface_may_cross_domain_boundary=True,
        ),
        domain=msh.BoxDomain(bounds=(*domain, *span), patches=patches),
        levels=span,
    )


def profile(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    n_points: int,
    name: str,
    schedule: fvm.EveryTime,
) -> fvm.LineSampler:
    """Return a sampler of velocity and vorticity along a line."""
    return fvm.LineSampler(
        start,
        end,
        n_points=n_points,
        n_neighbours=12,
        reconstruction="affine",
        file_name=name,
        schedule=schedule,
    )


def build_case(options: argparse.Namespace) -> fvm.FVMCase:
    """Return the FVM case of the cylinder flow, written under ``solution/<name>``."""
    kinematic_viscosity = FREESTREAM_VELOCITY[0] * DIAMETER / options.reynolds_number  # m^2/s
    time_step = options.cell_size / CELL_SIZE * TIME_STEP

    # Output times are whole steps, because a fixed step is shortened to land on any other time.
    # All steps of the study have at most 3 decimals, and so have their multiples.
    def on_steps(interval: float) -> float:
        return round(max(1, round(interval / time_step)) * time_step, 3)

    profiles = fvm.EveryTime(on_steps(PROFILE_INTERVAL))
    samplers = (
        # Drag and lift coefficients per unit span
        fvm.ForceSampler(
            patch_names=["cylinder"],
            reference_velocity=FREESTREAM_VELOCITY[0],
            reference_area=DIAMETER * SPAN,
            reference_length=DIAMETER,
            schedule=fvm.EveryTime(on_steps(FORCE_INTERVAL)),
        ),
        # Recirculation and vortex formation on the wake centreline
        profile((0.55, 0.0, 0.0), (5.95, 0.0, 0.0), 109, "centreline", profiles),
        # Transverse wake profiles
        *(
            profile((x, -2.0, 0.0), (x, 2.0, 0.0), 41, f"transverse_x{x:g}", profiles)
            for x in (2.0, 4.0)
        ),
    )
    models = {"wale": fvm.TurbulenceConfig.wale, "dns": fvm.TurbulenceConfig.dns}
    return fvm.FVMCase(
        name=options.name,
        directory=CASE_DIR,
        variant=options.name,
        numerics=fvm.Numerics(
            time_step_size=time_step,
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=kinematic_viscosity),
            schemes=fvm.DiscretizationConfig(time_scheme="backward"),
            linear=fvm.LinearSolverConfig(
                pressure_tolerance=1.0e-7, pressure_relative_tolerance=0.005
            ),
            pimple=fvm.PimpleConfig(
                n_outer_correctors=2, velocity_relaxation=0.7, pressure_relaxation=0.3
            ),
            turbulence=models[options.closure](),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=FREESTREAM_VELOCITY),
        run=fvm.RunPlan(end_time=options.end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(on_steps(FIELD_INTERVAL), start_time=on_steps(FIELD_START)),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(samplers),
        backup=fvm.Backup(schedule=fvm.EveryTime(on_steps(BACKUP_INTERVAL))),
        logging=fvm.LoggingConfig(detailed_timing=True),  # wall time per step
        mesh=cylinder_mesh(options.cell_size, options.fine_box_margin, options.domain_scale),
        boundaries=(
            fvm.BoundaryConfig.inlet("inlet", FREESTREAM_VELOCITY),
            fvm.BoundaryConfig.outlet("outlet", kinematic_pressure=0.0),
            fvm.BoundaryConfig.slip("ymin"),
            fvm.BoundaryConfig.slip("ymax"),
            fvm.BoundaryConfig.cyclic("zmin", "zmax"),
            fvm.BoundaryConfig.cyclic("zmax", "zmin"),
            fvm.BoundaryConfig.wall("cylinder"),
        ),
    )


def main() -> None:
    with fvm.FVMSolver(build_case(parse_options())) as solver:
        # The startup vortex behind the cylinder; a restart replaces it with the backup
        solver.set_initial_velocity(initial_velocity)
        solver.run(start_from="latest")


if __name__ == "__main__":
    main()
