#!/usr/bin/env python3
"""Coupled FVM–VPM flow past a heaving and pitching NACA 0012 airfoil at Re = 1000, in three dimensions.

The motion is case C090 of Moriche, Flores and García-Villalba (2017), J. Fluid Mech. 828,
395-423: heave h(t) = h0 cos(2 pi f t) across the stream and pitch about the quarter chord
theta(t) = theta_m + theta0 cos(2 pi f t + phi), nose up for positive angles, at the reduced
frequency k = 2 pi f c / U = 1.41. A span of one chord lies between free-slip planes. The FVM
box and its body-fitted mesh heave and turn with the airfoil; the vortex particles of the
outer wake are solved in the frame translating with the pivot, and the coupling geometry is
kept in the coordinates of the box. Both solvers are LES: the FVM with the equilibrium
Smagorinsky model, the particles with the spectral eddy viscosity of the Kraichnan cusp.
"""

import argparse
import math
from pathlib import Path

import numpy as np

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm
from assets.naca_surface import write_wing_stl

CASE_DIR = Path(__file__).resolve().parent

# Airfoil, mid-chord at the origin, drawn at the mean pitch angle about the mid-chord
CHORD = 1.0  # m
NACA_CODE = "0012"
N_SECTION_POINTS = 161  # per surface
AIRFOIL_STL = CASE_DIR / "assets/naca0012_long.stl"

# Flow
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s
REYNOLDS_NUMBER = 1000.0
DENSITY = 1.0  # kg/m^3

# Motion of case C090 of Moriche et al. (2017), table 1
REDUCED_FREQUENCY = 1.41  # k = 2 pi f c / U
HEAVE_AMPLITUDE = 1.0  # h0 / c
MEAN_PITCH = 20.0  # theta_m, degrees
PITCH_AMPLITUDE = 30.0  # theta0, degrees
PITCH_PHASE = 90.0  # phi, degrees, pitch ahead of heave
FREQUENCY = REDUCED_FREQUENCY * FREESTREAM_VELOCITY[0] / (2.0 * math.pi * CHORD)  # Hz
PERIOD = 1.0 / FREQUENCY  # s, 4.456 s

# The quarter chord of the airfoil at the mean angle, the pivot of the motion
PITCH_AXIS = (
    -0.25 * CHORD * math.cos(math.radians(MEAN_PITCH)),
    0.25 * CHORD * math.sin(math.radians(MEAN_PITCH)),
    0.0,
)  # m

# Span between the free-slip planes
SPAN = 1.0  # m, 25 cells

# FVM mesh and near wake
CELL_SIZE = 0.04  # m, at the coupling interface and across the span; also the particle spacing
WALL_CELL_SIZE = 0.02  # m, one octree level finer
# FVM box in the frame of the airfoil. The box heaves +-1 c and turns +-30 degrees, so the wake
# shed a distance s earlier lies up to 2 h0 sin(pi s / (U T)) off its axis and sweeps across the
# sides: at points fixed in the box the fluctuation on sides at +-1.4 reaches 1.2 U, six times the
# 0.2 U of the rule for fixed boxes (docs/coupling.md), yet on the planar test of this case the
# particle velocity matched the FVM on those sides to 0.014 U over eight periods, and the mean and
# rms lift to 0.8% of Moriche et al. The replacement region ends 0.94 c behind the trailing edge,
# 2.2 times the distance of the wake's fluctuation peak
FVM_DOMAIN = (-1.6, 2.0, -1.4, 1.4)  # m
SLAB_HALF_CELLS = 7  # half depth of the meshing slab [cells]
FVM_SUBSTEPS = 5  # per particle step
FVM_OUTER_CORRECTORS = 3  # converge the steps of the accelerating mesh
FVM_CORES = 8

# VPM outer wake, relative to the pivot
# x and y bounds; the turning FVM box reaches 2.7 m off the pivot, and the wake, deflected towards
# -y, spread to -5.1 and 2.9 m in this frame by t = 7.7 s
VPM_DOMAIN = (-3.0, 19.0, -7.0, 5.0)  # m
# Smooth vorticity removal near the downstream boundary over two wake wavelengths U T: a shorter
# fringe leaves the tail of the street missing and biases the forces (case 01)
OUTFLOW_FRINGE = 9.0  # m
VORTICITY_FLOOR = 0.01  # 1/s, remove weak diffused particles
CORE_RADIUS_RATIO = 1.05
PARTICLE_LIMIT = 2_000_000

# FVM–VPM transfer and run length, in motion periods
TRANSFER_INSET = 8.75  # cells between the outer FVM boundary and the transfer surface
# Coupling intervals: the trailing edge turns about the pivot at up to 0.55 m/s relative to the
# particles, and may move at most a quarter particle spacing, 0.01 m, per interval
INTERVALS_PER_PERIOD = 300
# The flow repeats every two periods: four periods of start-up, then statistics over the last
# four, two cycles of the flow and twice the averaging window 2T of Moriche et al.
END_PERIODS = 8

# Output, whole multiples of the coupling interval T / 300
FORCE_INTERVALS = 3  # forces and motion, 100 per period
PROFILE_INTERVALS = 6  # transverse wake profiles at x = 2 and 4 m, 50 per period
# FVM and particle fields every eight coupling intervals from the start, 37.5 per period and 300
# over the 8 periods: a video of 10 s at 30 frames per second
FIELD_INTERVALS = 8
BACKUP_INTERVALS = 300  # one period
TRANSFER_DIAGNOSTIC_INTERVALS = 150


def build_case(end_time=None, compute_device="auto"):
    """Return the FVM case, the particle case and the coupling settings."""
    kinematic_viscosity = FREESTREAM_VELOCITY[0] * CHORD / REYNOLDS_NUMBER  # m^2/s
    coupling_time_step_size = PERIOD / INTERVALS_PER_PERIOD
    fvm_time_step = coupling_time_step_size / FVM_SUBSTEPS
    if end_time is None:
        end_time = END_PERIODS * PERIOD
    span = SPAN
    half_span = 0.5 * span
    n_layers = round(SPAN / CELL_SIZE)

    # Transfer region and coupling interval.
    inset = TRANSFER_INSET * CELL_SIZE
    transfer_region = (
        FVM_DOMAIN[0] + inset,
        FVM_DOMAIN[1] - inset,
        FVM_DOMAIN[2] + inset,
        FVM_DOMAIN[3] - inset,
    )
    # Choose enough diffusion stages for the particle spacing and time step.
    fourier_number = kinematic_viscosity * coupling_time_step_size / CELL_SIZE**2
    diffusion_stages = math.floor(12.0 * fourier_number) + 1

    # Mesh a slab that the airfoil crosses, then extrude its section across the span in layers
    # of one interface cell.
    slab = SLAB_HALF_CELLS * CELL_SIZE
    write_wing_stl(AIRFOIL_STL, NACA_CODE, CHORD, 4.0 * slab, N_SECTION_POINTS, 1, MEAN_PITCH)
    patches = msh.BoxPatches(
        xmin="numericalBoundary",
        xmax="numericalBoundary",
        ymin="numericalBoundary",
        ymax="numericalBoundary",
        zmin="zmin",
        zmax="zmax",
        # The x and y faces form the coupling interface, meshed as exact Cartesian planes.
        coupling=("numericalBoundary",),
    )
    source = msh.CartesianMesher(
        domain=msh.BoxDomain(bounds=(*FVM_DOMAIN, -slab, slab), patches=patches),
        surfaces=(msh.STLSurface(AIRFOIL_STL, patch="airfoil"),),
        max_cell_size=CELL_SIZE,
        # The exact lattice is anchored at the finest size; the interface keeps CELL_SIZE cells
        cell_size_anchor=WALL_CELL_SIZE,
        patch_refinements=(msh.PatchRefinement("airfoil", WALL_CELL_SIZE),),
        surface_may_cross_domain_boundary=True,
    )
    mesh = msh.ExtrudedCartesianMesher(
        source=source,
        domain=msh.BoxDomain(
            bounds=(*source.domain.bounds[:4], -half_span, half_span), patches=patches
        ),
        levels=tuple(float(z) for z in np.linspace(-half_span, half_span, n_layers + 1)),
    )

    flow = fvm.FVMCase(
        name="coupled_pitching_airfoil",
        directory=CASE_DIR,
        numerics=fvm.Numerics(
            time_step_size=fvm_time_step,
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=kinematic_viscosity),
            schemes=fvm.DiscretizationConfig(
                convection_scheme="linear_upwind", gradient_scheme="gauss", time_scheme="backward"
            ),
            linear=fvm.LinearSolverConfig(
                pressure_solver="amg", pressure_tolerance=1.0e-7, pressure_relative_tolerance=0.005
            ),
            pimple=fvm.PimpleConfig(
                n_outer_correctors=FVM_OUTER_CORRECTORS,
                velocity_relaxation=0.7,
                pressure_relaxation=0.3,
            ),
            turbulence=fvm.TurbulenceConfig.equilibrium_smagorinsky(),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=FREESTREAM_VELOCITY),
        run=fvm.RunPlan(end_time=end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(FIELD_INTERVALS * coupling_time_step_size),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(
            (
                # Drag, lift and quarter-chord moment coefficients of the span, and the power
                fvm.ForceSampler(
                    patch_names=["airfoil"],
                    reference_velocity=FREESTREAM_VELOCITY[0],
                    reference_area=CHORD * span,
                    reference_length=CHORD,
                    moment_centre=PITCH_AXIS,
                    schedule=fvm.EveryTime(FORCE_INTERVALS * coupling_time_step_size),
                ),
                # Heave, pitch angle and their rates
                fvm.MotionSampler(schedule=fvm.EveryTime(FORCE_INTERVALS * coupling_time_step_size)),
            )
        ),
        logging=fvm.LoggingConfig(console=False),
        mesh=mesh,
        boundaries=(
            # Particles supply the normal velocity and the normal derivative of tangential velocity
            fvm.BoundaryConfig(
                name="numericalBoundary",
                velocity_value=FREESTREAM_VELOCITY,
                pressure_type="fixed_flux_pressure",
            ),
            # The free-slip span planes of the particles
            fvm.BoundaryConfig.slip("zmin"),
            fvm.BoundaryConfig.slip("zmax"),
            # A wall on the moving mesh moves with it
            fvm.BoundaryConfig.wall("airfoil"),
        ),
        # The whole FVM box heaves and turns with the airfoil about its quarter chord: heave
        # h0 sin(w t + 90°) = h0 cos(w t); pitch theta0 sin(w t + phi + 90°) = theta0 cos(w t + phi)
        # about -z, which lifts the nose
        mesh_motion=fvm.MeshMotion(
            fvm.CompositeMotion(
                (
                    fvm.HeavingMotion(
                        HEAVE_AMPLITUDE * CHORD,
                        FREQUENCY,
                        phase=0.5 * math.pi,
                        direction=(0.0, 1.0, 0.0),
                    ),
                    fvm.PitchingMotion(
                        PITCH_AMPLITUDE,
                        FREQUENCY,
                        phase=math.radians(PITCH_PHASE) + 0.5 * math.pi,
                        rotation_axis=(0.0, 0.0, -1.0),
                    ),
                ),
                rotation_centre=PITCH_AXIS,
            )
        ),
        cores=FVM_CORES,
    )

    particles = vpm.VPMCase(
        name="coupled_pitching_airfoil",
        directory=CASE_DIR,
        numerics=vpm.Numerics(
            time_step_size=coupling_time_step_size,
            compute_device=compute_device,
            freestream_velocity=FREESTREAM_VELOCITY,
            integrator=vpm.RK2(),
            # Full 3D induction of the particles and all their images in the span planes
            induction=vpm.SlipSlabInduction(
                vpm.FMMInduction(), z_min=-half_span, z_max=half_span
            ),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=CELL_SIZE,
                padding=max(5.0, diffusion_stages + 1.0),
                kinematic_viscosity=kinematic_viscosity,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * CELL_SIZE**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                # Remeshing leaves a divergent part in the lattice vorticity, which stretching
                # amplifies in the three-dimensional wake: without the projection the
                # divergence error rose from 0.003 to 0.1 and the run stopped near t = 10 T
                solenoidal_projection=True,
            ),
            # Eddy viscosity of the Kraichnan cusp on the diffusion lattice
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                (*VPM_DOMAIN, -half_span, half_span),
                outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0),
            ),
            domain_bounds=(*VPM_DOMAIN, -half_span, half_span),
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=end_time),
        output=vpm.Output(
            schedule=vpm.EveryTime(FIELD_INTERVALS * coupling_time_step_size)
        ),
        # Transverse wake profiles at mid-span, fixed in the inertial frame behind the pivot
        samplers=vpm.Samplers(
            (
                *(
                    vpm.LineSampler(
                        (x, -5.0, 0.0),
                        (x, 5.0, 0.0),
                        spacing=0.1,
                        include_derivatives=True,
                        file_name=f"vpm_transverse_x{x:g}",
                        schedule=vpm.EveryTime(PROFILE_INTERVALS * coupling_time_step_size),
                    )
                    for x in (2.0, 4.0)
                ),
                # Particle invariants at the force cadence
                vpm.FlowIntegralsSampler(
                    schedule=vpm.EveryTime(FORCE_INTERVALS * coupling_time_step_size)
                ),
            )
        ),
        logging=vpm.LoggingConfig(console=False),
    )

    coupling = coupler.CouplerConfig(
        freestream_velocity=FREESTREAM_VELOCITY,
        transfer_region_bounds=(*transfer_region, -half_span, half_span),
        transfer_diagnostic_interval_steps=TRANSFER_DIAGNOSTIC_INTERVALS,
        backup=coupler.Backup(
            schedule=coupler.EveryTime(BACKUP_INTERVALS * coupling_time_step_size)
        ),
    )
    return flow, particles, coupling


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--end-time", type=float, default=None, help="end time [s]; default 14 motion periods"
    )
    parser.add_argument(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    arguments = parser.parse_args()
    flow, particles, coupling = build_case(arguments.end_time, arguments.compute_device)
    with coupler.CoupledSolver(flow, particles, coupling) as solver:
        solver.run(start_from="latest")
