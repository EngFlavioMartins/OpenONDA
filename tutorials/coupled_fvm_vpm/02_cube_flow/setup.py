#!/usr/bin/env python3
"""Coupled LES FVM-VPM flow past a cube at Re = 1000.

The FVM resolves the no-slip cube and its near wake on a body-fitted Cartesian
mesh; vortex particles carry the outer wake. The FVM uses the WALE model, the
particles the spectral eddy viscosity of the Kraichnan cusp. A vortex behind the
cube breaks the symmetry of the impulsively started flow so that the wake sheds.
"""

import argparse
from pathlib import Path

import numpy as np

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm

CASE_DIR = Path(__file__).resolve().parent

# Flow
CUBE_SIDE = 1.0  # m
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s
REYNOLDS_NUMBER = 1000.0
DENSITY = 1.0  # kg/m^3
KINEMATIC_VISCOSITY = FREESTREAM_VELOCITY[0] * CUBE_SIDE / REYNOLDS_NUMBER  # m^2/s

# Startup vortex: breaks both wake symmetries.
DISTURBANCE_AMPLITUDE = 5.0e-2  # m^2/s, vector-potential peak
DISTURBANCE_RADIUS = 0.5  # m
DISTURBANCE_CENTRE = (1.0, 0.0, 0.0)  # m, half a side behind the rear face
DISTURBANCE_AXIS = (0.0, -1.0, 2.0)

# FVM mesh and particle spacing
CELL_SIZE = 0.045  # m
WALL_CELL_SIZE = CELL_SIZE / 8  # m, 0.0056: the front-edge layer is about 0.03 m thick
BOX_MARGIN = 1.8  # m, clearance around the cube and separated shear layers
BOX_DOWNSTREAM = 5.05  # m, 1.8 recirculation lengths; 3.6 m is too short (README)
FVM_MAX_TIME_STEP = 0.0025  # s, fixed; Courant number about 0.9 at 2 U in the wall cells
FVM_CORES = 8

# VPM: particles in the outer wake
VPM_DOMAIN = (-4.5, 18.0, -3.0, 3.0, -3.0, 3.0)  # m
OUTFLOW_FRINGE = 6.0  # m, smooth vorticity removal near the downstream boundary
VORTICITY_FLOOR = 0.01  # 1/s, weaker diffused particles are removed
CORE_RADIUS_RATIO = 1.05  # core radius over particle spacing
PARTICLE_LIMIT = 2_500_000

# FVM-VPM transfer and run duration
FVM_SUBSTEPS = 16  # FVM steps per particle step at the maximum interval
# Maximum particle step; the coupler shortens it for the output times
MAX_COUPLING_INTERVAL = FVM_SUBSTEPS * FVM_MAX_TIME_STEP  # s
COUPLING_TOLERANCE = 5.0e-5  # residual of the boundary data that ends the coupling iterations
END_TIME = 140.0  # s; the comparison takes its statistics from 60 s

# Output
FORCE_INTERVAL = 0.04  # s, the maximum coupling interval: outputs must not shorten the interval
PROFILE_INTERVAL = 0.2  # s, centreline and off-axis lines
SLICE_INTERVAL = 1.0  # s, mid-plane slices, at the times of the reference slices
SLICE_WINDOW = (-1.8, 12.0, -2.0, 2.0)  # m, x and y bounds of the particle slice
FIELD_INTERVAL = 0.4  # s, FVM and particle fields, a multiple of the coupling interval
BACKUP_INTERVAL = 1.0  # s, coupled restart states; a run writes none when it is stopped
TRANSFER_DIAGNOSTIC_INTERVAL = 2.4  # s
OFFAXIS_Y = 0.75 * CUBE_SIDE  # m
PROFILE_SPACING = 2.0 * CELL_SIZE  # m

FVM_DOMAIN_BOUNDS = (
    *(-BOX_MARGIN, BOX_DOWNSTREAM),
    *(-BOX_MARGIN, BOX_MARGIN),
    *(-BOX_MARGIN, BOX_MARGIN),
)  # m
CUBE_BOUNDS = (-0.5, 0.5, -0.5, 0.5, -0.5, 0.5)  # m
PROFILE_LINES = {"centreline": 0.0, "offaxis_y075": OFFAXIS_Y}  # m, height of each line along x


def initial_velocity(position: np.ndarray) -> np.ndarray:
    """Return the freestream plus the curl of A (1 - r^2/R^2)^4 along the disturbance axis."""
    offset = position - np.asarray(DISTURBANCE_CENTRE)
    support = np.maximum(1.0 - np.sum(offset**2, axis=1) / DISTURBANCE_RADIUS**2, 0.0)
    swirl = 8.0 * DISTURBANCE_AMPLITUDE / DISTURBANCE_RADIUS**2 * support**3
    axis = np.asarray(DISTURBANCE_AXIS) / np.linalg.norm(DISTURBANCE_AXIS)
    return np.asarray(FREESTREAM_VELOCITY) + swirl[:, None] * np.cross(axis, offset)


def cube_mesh() -> msh.CartesianMesher:
    """Return the mesher of the box around the cube."""
    return msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=FVM_DOMAIN_BOUNDS,
            # The whole box is the coupling interface: exact Cartesian faces, edges and corners.
            patches=msh.BoxPatches.coupled("numericalBoundary"),
        ),
        surfaces=(msh.STLSurface(CASE_DIR / "geometry/cube.stl", patch="cube"),),
        max_cell_size=CELL_SIZE,
        cell_size_anchor=WALL_CELL_SIZE,
        patch_refinements=(msh.PatchRefinement("cube", WALL_CELL_SIZE),),
    )


def flow_case(options: argparse.Namespace) -> fvm.FVMCase:
    """Return the FVM case: the cube and its near wake."""
    return fvm.FVMCase(
        name="coupled_cube_flow",
        directory=CASE_DIR,
        numerics=fvm.Numerics(
            time_step_size=FVM_MAX_TIME_STEP,
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=KINEMATIC_VISCOSITY),
            schemes=fvm.DiscretizationConfig(
                convection_scheme="linear_upwind",
                gradient_scheme="gauss",
                time_scheme="backward",
            ),
            linear=fvm.LinearSolverConfig(
                pressure_solver="amg",
                pressure_tolerance=1.0e-7,
                pressure_relative_tolerance=0.005,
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
        run=fvm.RunPlan(end_time=options.end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(FIELD_INTERVAL),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(
            (
                # Force and moment coefficients on the frontal area
                fvm.ForceSampler(
                    patch_names=["cube"],
                    reference_velocity=FREESTREAM_VELOCITY[0],
                    reference_area=CUBE_SIDE**2,
                    reference_length=CUBE_SIDE,
                    moment_centre=[0.0, 0.0, 0.0],
                    schedule=fvm.EveryTime(FORCE_INTERVAL),
                ),
                *(
                    fvm.LineSampler(
                        (FVM_DOMAIN_BOUNDS[0], y, 0.0),
                        (FVM_DOMAIN_BOUNDS[1], y, 0.0),
                        spacing=PROFILE_SPACING,
                        file_name=f"fvm_{name}",
                        schedule=fvm.EveryTime(PROFILE_INTERVAL),
                    )
                    for name, y in PROFILE_LINES.items()
                ),
                fvm.SurfaceSampler(
                    (0.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0),
                    FVM_DOMAIN_BOUNDS[:4],
                    PROFILE_SPACING,
                    body_bounds=CUBE_BOUNDS,
                    file_name="fvm_slice_z0",
                    schedule=fvm.EveryTime(SLICE_INTERVAL),
                ),
            )
        ),
        logging=fvm.LoggingConfig(console=False),
        mesh=cube_mesh(),
        boundaries=(
            # Particles supply the normal velocity and the normal derivative of tangential velocity
            fvm.BoundaryConfig(
                name="numericalBoundary",
                velocity_value=FREESTREAM_VELOCITY,
                pressure_type="fixed_flux_pressure",
            ),
            fvm.BoundaryConfig.wall("cube"),
        ),
        cores=options.cores,
    )


def particle_case(options: argparse.Namespace) -> vpm.VPMCase:
    """Return the particle case: the outer wake."""
    return vpm.VPMCase(
        name="coupled_cube_flow",
        directory=CASE_DIR,
        numerics=vpm.Numerics(
            time_step_size=MAX_COUPLING_INTERVAL,
            compute_device=options.compute_device,
            freestream_velocity=FREESTREAM_VELOCITY,
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=CELL_SIZE,
                padding=5.0,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * CELL_SIZE**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                solenoidal_projection=True,
            ),
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                VPM_DOMAIN,
                outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0),
            ),
            domain_bounds=VPM_DOMAIN,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=options.end_time),
        output=vpm.Output(schedule=vpm.EveryTime(FIELD_INTERVAL)),
        samplers=vpm.Samplers(
            (
                *(
                    vpm.LineSampler(
                        (VPM_DOMAIN[0], y, 0.0),
                        (VPM_DOMAIN[1], y, 0.0),
                        spacing=PROFILE_SPACING,
                        include_derivatives=False,
                        file_name=f"vpm_{name}",
                        schedule=vpm.EveryTime(PROFILE_INTERVAL),
                    )
                    for name, y in PROFILE_LINES.items()
                ),
                # The particle flow over the whole compared wake, on the reference slice lattice
                vpm.SurfaceSampler(
                    (0.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0),
                    SLICE_WINDOW,
                    PROFILE_SPACING,
                    include_derivatives=False,
                    file_name="vpm_slice_z0",
                    schedule=vpm.EveryTime(SLICE_INTERVAL),
                ),
            )
        ),
        logging=vpm.LoggingConfig(console=False),
    )


def coupling_settings() -> coupler.CouplerConfig:
    """Return the tolerances of the coupling iterations, the blending and the backups."""
    return coupler.CouplerConfig(
        band_blending_weight=0.3,  # particles of the outer band follow the FVM wake with weight 0.3
        freestream_velocity=FREESTREAM_VELOCITY,
        normal_velocity_tolerance=COUPLING_TOLERANCE,
        normal_gradient_tolerance=COUPLING_TOLERANCE,
        transfer_diagnostic_interval_steps=round(
            TRANSFER_DIAGNOSTIC_INTERVAL / MAX_COUPLING_INTERVAL
        ),
        backup=coupler.Backup(schedule=coupler.EveryTime(BACKUP_INTERVAL)),
    )


def parse_options(arguments: list[str] | None = None) -> argparse.Namespace:
    """Return the options of the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end time [s]")
    parser.add_argument("--cores", type=int, default=FVM_CORES, help="MPI ranks of the FVM")
    parser.add_argument(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    return parser.parse_args(arguments)


def build_case(
    options: argparse.Namespace | None = None,
) -> tuple[fvm.FVMCase, vpm.VPMCase, coupler.CouplerConfig]:
    """Return the FVM case, the particle case and the coupling settings.

    ``options`` are those of :func:`parse_options`, by default without any argument.
    """
    options = options or parse_options([])
    return flow_case(options), particle_case(options), coupling_settings()


def main() -> None:
    with coupler.CoupledSolver(*build_case(parse_options())) as solver:
        # The startup vortex behind the cube; a restart replaces it with the backup
        solver.fvm_solver.set_initial_velocity(initial_velocity)
        solver.run(start_from="latest")


if __name__ == "__main__":
    main()
