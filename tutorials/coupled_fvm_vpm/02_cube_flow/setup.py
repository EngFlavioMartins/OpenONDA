#!/usr/bin/env python3
"""Coupled LES FVM-VPM flow past a cube at Re = 1000.

The FVM resolves the no-slip cube and its near wake on a body-fitted Cartesian
mesh; vortex particles carry the outer wake. The FVM uses the equilibrium
Smagorinsky model, the particles the spectral eddy viscosity of the Kraichnan cusp. A vortex behind the cube breaks the
symmetry of the impulsively started flow so that the wake sheds.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm

CASE_DIR = Path(__file__).resolve().parent
CASE_NAME = "coupled_cube_flow"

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
BOX_MARGIN = 1.8  # m, clearance around the cube and separated shear layers
BOX_DOWNSTREAM = 5.05  # m, 1.5 formation lengths behind the cube; 3.6 m ended two runs (README)
MAX_COURANT_NUMBER = 0.9  # the FVM step adapts to this Courant number
FVM_MAX_TIME_STEP = 0.02  # s, also the first step
FVM_CORES = 8

# VPM: particles in the outer wake
VPM_DOMAIN = (-4.5, 18.0, -3.0, 3.0, -3.0, 3.0)  # m
OUTFLOW_FRINGE = 6.0  # m, smooth vorticity removal near the downstream boundary
VORTICITY_FLOOR = 0.01  # 1/s, remove weak diffused particles (cylinder study: 1e-3 moved the forces, 1e-2 did not)
CORE_RADIUS_RATIO = 1.05
PARTICLE_LIMIT = 2_000_000

# FVM-VPM transfer and run duration
FVM_SUBSTEPS = 5  # FVM steps per particle step at the maximum interval
END_TIME = 98.0  # s, 68 convective times of statistics after the transient of 30

# Output
FORCE_INTERVAL = 0.1  # s, the maximum coupling interval: outputs must not shorten the interval
PROFILE_INTERVAL = 0.2  # s, centreline and off-axis lines
SLICE_INTERVAL = 1.0  # s, mid-plane slices, at the times of the reference slices
SLICE_WINDOW = (-1.8, 12.0, -2.0, 2.0)  # m, x and y bounds of the particle slice
# FVM and particle frames for the animations: one per coupling interval ceiling, so they do not
# shorten it; 980 frames over the run, 16 s of video at 60 frames per second. About 120 MB per
# pair of frames, 120 GB over the run.
FIELD_INTERVAL = 0.1  # s
BACKUP_INTERVAL = 5.0  # s, coupled restart states, about one per wall-clock hour
TRANSFER_DIAGNOSTIC_INTERVAL = 2.4  # s
OFFAXIS_Y = 0.75 * CUBE_SIDE  # m
PROFILE_SPACING = 2.0 * CELL_SIZE  # m

FVM_DOMAIN_BOUNDS = (-BOX_MARGIN, BOX_DOWNSTREAM, -BOX_MARGIN, BOX_MARGIN, -BOX_MARGIN, BOX_MARGIN)
CUBE_BOUNDS = (-0.5, 0.5, -0.5, 0.5, -0.5, 0.5)
# Maximum particle step; the coupler lowers it with the FVM Courant step and output times
VPM_MAX_COUPLING_INTERVAL = FVM_SUBSTEPS * FVM_MAX_TIME_STEP


def initial_velocity(position):
    """Freestream plus the curl of A (1 - r^2/R^2)^4 along the disturbance axis."""
    offset = position - np.asarray(DISTURBANCE_CENTRE)
    support = np.maximum(1.0 - np.sum(offset**2, axis=1) / DISTURBANCE_RADIUS**2, 0.0)
    swirl = 8.0 * DISTURBANCE_AMPLITUDE / DISTURBANCE_RADIUS**2 * support**3
    axis = np.asarray(DISTURBANCE_AXIS) / np.linalg.norm(DISTURBANCE_AXIS)
    return np.asarray(FREESTREAM_VELOCITY) + swirl[:, None] * np.cross(axis, offset)


FVM_MESH = msh.CartesianMesher(
    domain=msh.BoxDomain(
        bounds=FVM_DOMAIN_BOUNDS,
        # The whole box is the coupling interface: exact Cartesian faces, edges and corners.
        patches=msh.BoxPatches.coupled("numericalBoundary"),
    ),
    surfaces=(msh.STLSurface(CASE_DIR / "geometry/cube.stl", patch="cube"),),
    max_cell_size=CELL_SIZE,
    cell_size_anchor=CELL_SIZE,
)

FVM_CASE = fvm.FVMCase(
    name=CASE_NAME,
    directory=CASE_DIR,
    numerics=fvm.Numerics(
        time_step_size=FVM_MAX_TIME_STEP,
        time_step_control=fvm.MaximumCourantTimeStep(
            maximum=MAX_COURANT_NUMBER,
            maximum_time_step_size=FVM_MAX_TIME_STEP,
        ),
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
        turbulence=fvm.TurbulenceConfig.equilibrium_smagorinsky(),
        execution=fvm.ComputeConfig(operator_backend="numba"),
    ),
    initial_conditions=fvm.InitialFields(velocity=FREESTREAM_VELOCITY),
    run=fvm.RunPlan(end_time=END_TIME),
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
                for name, y in (("centreline", 0.0), ("offaxis_y075", OFFAXIS_Y))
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
    mesh=FVM_MESH,
    boundaries=(
        # Particles supply the normal velocity and the normal derivative of tangential velocity
        fvm.BoundaryConfig(
            name="numericalBoundary",
            velocity_value=FREESTREAM_VELOCITY,
            pressure_type="fixed_flux_pressure",
        ),
        fvm.BoundaryConfig.wall("cube"),
    ),
    cores=FVM_CORES,
)

VPM_CASE = vpm.VPMCase(
    name=CASE_NAME,
    directory=CASE_DIR,
    numerics=vpm.Numerics(
        time_step_size=VPM_MAX_COUPLING_INTERVAL,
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
            # Off, as in the published results of this case; the default is on
            solenoidal_projection=False,
        ),
        turbulence=vpm.TurbulenceConfig.spectral_cusp(),
        stabilization=vpm.StabilizationConfig.bounded_domain(
            VPM_DOMAIN,
            outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0),
        ),
        domain_bounds=VPM_DOMAIN,
        max_n_particles=PARTICLE_LIMIT,
    ),
    run=vpm.RunPlan(end_time=END_TIME),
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
                for name, y in (("centreline", 0.0), ("offaxis_y075", OFFAXIS_Y))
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

COUPLER_CONFIG = coupler.CouplerConfig(
    band_blending_weight=0.3,  # particles of the outer band follow the FVM wake with weight 0.3
    freestream_velocity=FREESTREAM_VELOCITY,
    transfer_diagnostic_interval_steps=round(
        TRANSFER_DIAGNOSTIC_INTERVAL / VPM_MAX_COUPLING_INTERVAL
    ),
    backup=coupler.Backup(schedule=coupler.EveryTime(BACKUP_INTERVAL)),
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end time [s]")
    parser.add_argument("--cores", type=int, default=FVM_CORES, help="MPI ranks of the FVM")
    parser.add_argument(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    arguments = parser.parse_args()
    flow = replace(
        FVM_CASE, cores=arguments.cores, run=replace(FVM_CASE.run, end_time=arguments.end_time)
    )
    particles = replace(
        VPM_CASE,
        numerics=replace(VPM_CASE.numerics, compute_device=arguments.compute_device),
        run=replace(VPM_CASE.run, end_time=arguments.end_time),
    )
    with coupler.CoupledSolver(flow, particles, COUPLER_CONFIG) as solver:
        # The startup vortex behind the cube; a restart replaces it with the backup
        fvm_solver = solver.fvm_solver
        cell_centres = fvm_solver.geo_data["cell_centre"][: fvm_solver.mesh_data["n_cells"]]
        fvm_solver.set_initial_velocity(initial_velocity(cell_centres))
        solver.run(start_from="latest")
