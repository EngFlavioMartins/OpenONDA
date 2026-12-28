#!/usr/bin/env python3
"""Coupled FVM-VPM flow past a bat-like flyer with flapping, folding and twisting wings.

A torso and head carry a pair of wings that flap about shoulder hinges, draw the wing tips
inwards on the upstroke and twist against the plunge velocity. The FVM mesh deforms with the
wings inside a rigid box, and vortex particles carry the wake of the flyer downstream. The
flyer is held in a uniform stream, so the mean forces are those of steady forward flight at
the wing-beat Strouhal number of the reference wing.
"""

import argparse
import functools
import math
from pathlib import Path

import numpy as np

from openonda.core.file_output import write_file_once
import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm

from geometry.bat_body import ROOT_OFFSET, SEMI_SPAN, body_surface

CASE_DIR = Path(__file__).resolve().parent

# Physical parameters, lengths in the root chord
CHORD = 1.0  # m, root chord
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s, from the head to the tail
DENSITY = 1.0  # kg/m^3
REYNOLDS_NUMBER = 1000.0  # U c / nu
KINEMATIC_VISCOSITY = FREESTREAM_VELOCITY[0] * CHORD / REYNOLDS_NUMBER  # m^2/s
STROUHAL_NUMBER = 0.25  # St = f H / U with the peak-to-peak tip excursion H
TIP_EXCURSION = 1.04  # m, H: the peak-to-peak vertical travel of the wing tip
FREQUENCY = STROUHAL_NUMBER * FREESTREAM_VELOCITY[0] / TIP_EXCURSION  # Hz
PERIOD = 1.0 / FREQUENCY  # s, one wing beat
WING_AREA = 2.66  # m^2, the planform area of both free wings, the reference area of the forces

# Wing kinematics
FLAP_AMPLITUDE = math.radians(16.0)  # about the shoulder hinge
FOLD = 0.2  # fraction of the span by which the tip is drawn inwards, largest on the upstroke
FOLD_START = 0.35  # span fraction where the fold begins
TWIST_AMPLITUDE = math.radians(15.0)  # tip twist, leading edge down on the downstroke
TWIST_PHASE = 0.5 * math.pi  # twist follows the plunge velocity
PITCH_AXIS = (0.25, 0.12, 0.0)  # m, x at the root, sweep per span, height of the twist axis
ROOT_WIDTH = 0.5  # m, the flap angle rises to its full value over this distance from the hinge
RAMP_PERIODS = 1.0  # wing-beat periods over which the motion grows from zero

# Mesh
CELL_SIZE = CHORD / 16.0  # m, at the coupling interface; also the particle spacing
NEAR_CELL_SIZE = CHORD / 32.0  # m, around the wings and the near wake
WALL_CELL_SIZE = CHORD / 128.0  # m, on the body
BOX_BOUNDS = (-2.7, 3.3, -4.5, 4.5, -2.4, 2.4)  # m, the FVM box around the flyer
NEAR_BOUNDS = (-0.7, 1.9, -2.5, 2.5, -0.8, 0.8)  # m, the swept wings and their near wake
RIGID_DISTANCE = 0.05  # m, cells this close to the body move with the wall
BLEND_DISTANCE = 1.6  # m, the deformation fades to zero over this distance beyond

# Numerics
CONVECTION_SCHEME = "linear_upwind"  # momentum convection scheme
WALL_COURANT_NUMBER = 0.5  # of the fastest wall point on the wall cell
TRAVEL_FRACTION = 0.25  # of the interface spacing that a wall point may move per interval
FVM_OUTER_CORRECTORS = 3  # converge the steps of the deforming mesh
FVM_CORES = 24

# Particles
VPM_DOMAIN = (-3.5, 32.0, -6.0, 6.0, -4.0, 4.0)  # m
OUTFLOW_FRINGE = 4.0  # m, smooth vorticity removal near the downstream boundary
VORTICITY_FLOOR = 0.01  # 1/s, remove weak diffused particles
CORE_RADIUS_RATIO = 1.05
PARTICLE_LIMIT = 3_000_000

# Output
END_PERIODS = 6  # wing-beat periods; the mean force uses the last four
FORCES_PER_PERIOD = 96
FRAMES_PER_PERIOD = 48
FRAMES_FROM_PERIOD = 2  # frames of the last four wing beats only
BACKUP_PERIODS = 1


def body_mesh() -> msh.CartesianMesher:
    """Return the mesher of the box round the flyer at rest."""
    surface = write_file_once(
        CASE_DIR / "geometry/bat_body.stl", lambda path: body_surface(spacing=0.008).save(path)
    )
    return msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=BOX_BOUNDS, patches=msh.BoxPatches.coupled("numericalBoundary")
        ),
        surfaces=(msh.STLSurface(surface, patch="bat"),),
        max_cell_size=CELL_SIZE,
        # The exact lattice is anchored at the finest size; the interface keeps CELL_SIZE cells
        cell_size_anchor=WALL_CELL_SIZE,
        patch_refinements=(msh.PatchRefinement("bat", WALL_CELL_SIZE),),
        refinements=(msh.BoxRefinement("wings", NEAR_BOUNDS, NEAR_CELL_SIZE),),
    )


def wing_motion() -> fvm.FlappingWingDeformation:
    """Return the prescribed flapping, folding and twisting of the wings."""
    return fvm.FlappingWingDeformation(
        frequency=FREQUENCY,
        flap_amplitude=FLAP_AMPLITUDE,
        hinge_offset=ROOT_OFFSET,
        hinge_height=0.0,
        span=SEMI_SPAN,
        root_width=ROOT_WIDTH,
        ramp_time=RAMP_PERIODS * PERIOD,
        fold=FOLD,
        fold_start=FOLD_START,
        twist_amplitude=TWIST_AMPLITUDE,
        twist_phase=TWIST_PHASE,
        pitch_axis=PITCH_AXIS,
    )


def peak_wall_speed() -> float:
    """Return the largest wall speed in m/s over a wing beat, from a coarse body surface."""
    motion, points = wing_motion(), np.asarray(body_surface(spacing=0.03).points)
    times = (RAMP_PERIODS + np.linspace(0.0, 1.0, 49)) / FREQUENCY
    return max(np.linalg.norm(motion.velocity(points, t), axis=1).max() for t in times)


@functools.cache
def time_steps() -> tuple[int, int]:
    """Return the FVM steps in a coupling interval and the intervals in a wing beat.

    The Courant number of the fastest wall point sets the FVM step, and its travel the interval.
    """
    wall_speed = float(peak_wall_speed())
    fvm_time_step = WALL_COURANT_NUMBER * WALL_CELL_SIZE / (wall_speed + FREESTREAM_VELOCITY[0])
    substeps = max(1, math.floor(TRAVEL_FRACTION * CELL_SIZE / (wall_speed * fvm_time_step)))
    return substeps, math.ceil(PERIOD / (substeps * fvm_time_step))


def output_interval(outputs_per_period: int) -> float:
    """Return the time in s between outputs, a whole number of coupling intervals."""
    _, intervals = time_steps()
    return max(1, round(intervals / outputs_per_period)) * (PERIOD / intervals)


def flow_case(options: argparse.Namespace) -> fvm.FVMCase:
    """Return the FVM case of the flow round the flyer."""
    substeps, intervals = time_steps()
    interval = PERIOD / intervals
    return fvm.FVMCase(
        name="coupled_flapping_bat",
        directory=CASE_DIR,
        numerics=fvm.Numerics(
            time_step_size=interval / substeps,
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=KINEMATIC_VISCOSITY),
            schemes=fvm.DiscretizationConfig(
                convection_scheme=options.convection_scheme,
                gradient_scheme="gauss",
                time_scheme="backward",
            ),
            linear=fvm.LinearSolverConfig(
                pressure_solver="amg", pressure_tolerance=1.0e-7, pressure_relative_tolerance=0.005
            ),
            pimple=fvm.PimpleConfig(
                n_outer_correctors=FVM_OUTER_CORRECTORS,
                n_nonorthogonal_correctors=1,
                velocity_relaxation=0.7,
                pressure_relaxation=0.3,
            ),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=FREESTREAM_VELOCITY),
        run=fvm.RunPlan(end_time=options.end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(output_interval(FRAMES_PER_PERIOD), FRAMES_FROM_PERIOD * PERIOD),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(
            (
                # Force coefficients on rho U^2 A / 2 with the wing area A
                fvm.ForceSampler(
                    patch_names=["bat"],
                    reference_velocity=FREESTREAM_VELOCITY[0],
                    reference_area=WING_AREA,
                    reference_length=CHORD,
                    moment_centre=(0.3, 0.0, 0.0),
                    schedule=fvm.EveryTime(output_interval(FORCES_PER_PERIOD)),
                ),
            )
        ),
        logging=fvm.LoggingConfig(console=False),
        mesh=body_mesh(),
        boundaries=(
            # Particles supply the normal velocity and the normal derivative of tangential velocity
            fvm.BoundaryConfig(
                name="numericalBoundary",
                velocity_value=FREESTREAM_VELOCITY,
                pressure_type="fixed_flux_pressure",
            ),
            fvm.BoundaryConfig.wall("bat"),
        ),
        # The flyer is held in the stream: no rigid motion, only the motion of the wings
        mesh_motion=fvm.MeshMotion(
            fvm.StaticMotion(),
            deformation=fvm.MeshDeformation(
                wing_motion(),
                patches=("bat",),
                rigid_distance=RIGID_DISTANCE,
                blend_distance=BLEND_DISTANCE,
            ),
        ),
        cores=options.cores,
    )


def particle_case(options: argparse.Namespace) -> vpm.VPMCase:
    """Return the particle case of the wake."""
    interval = PERIOD / time_steps()[1]
    fourier_number = KINEMATIC_VISCOSITY * interval / CELL_SIZE**2
    diffusion_stages = math.floor(12.0 * fourier_number) + 1
    return vpm.VPMCase(
        name="coupled_flapping_bat",
        directory=CASE_DIR,
        numerics=vpm.Numerics(
            time_step_size=interval,
            compute_device=options.compute_device,
            freestream_velocity=FREESTREAM_VELOCITY,
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            # Laminar grid-based diffusion on the particle lattice
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=CELL_SIZE,
                padding=max(5.0, diffusion_stages + 1.0),
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * CELL_SIZE**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                # Removes the divergent part that remeshing leaves in the lattice vorticity
                solenoidal_projection=True,
            ),
            turbulence=vpm.TurbulenceConfig.inviscid(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                VPM_DOMAIN,
                outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0),
            ),
            domain_bounds=VPM_DOMAIN,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=options.end_time),
        output=vpm.Output(
            schedule=vpm.EveryTime(output_interval(FRAMES_PER_PERIOD), FRAMES_FROM_PERIOD * PERIOD)
        ),
        samplers=vpm.Samplers(
            (
                # Wake profile across the stream two chords behind the flyer
                vpm.LineSampler(
                    (3.0 * CHORD, -3.0 * CHORD, 0.0),
                    (3.0 * CHORD, 3.0 * CHORD, 0.0),
                    spacing=0.5 * CELL_SIZE,
                    include_derivatives=True,
                    file_name="vpm_transverse_x3c",
                    schedule=vpm.EveryTime(output_interval(FORCES_PER_PERIOD)),
                ),
                # Particle invariants after every coupling interval
                vpm.FlowIntegralsSampler(),
            )
        ),
        logging=vpm.LoggingConfig(console=False),
    )


def coupling_settings() -> coupler.CouplerConfig:
    """Return how the particles and the FVM box exchange vorticity and boundary data."""
    return coupler.CouplerConfig(
        freestream_velocity=FREESTREAM_VELOCITY,
        backup=coupler.Backup(schedule=coupler.EveryTime(BACKUP_PERIODS * PERIOD)),
    )


def parse_options(arguments: list[str] | None = None) -> argparse.Namespace:
    """Return the options of the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--end-time", type=float, default=END_PERIODS * PERIOD, help="end time [s]")
    parser.add_argument(
        "--convection-scheme",
        default=CONVECTION_SCHEME,
        choices=("linear_upwind", "lust", "limited_linear"),
        help="momentum convection scheme",
    )
    parser.add_argument("--cores", type=int, default=FVM_CORES, help="MPI ranks of the FVM")
    parser.add_argument(
        "--skip-motion-check",
        action="store_true",
        help="start without applying the wing motion to the mesh first",
    )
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
    options = parse_options()
    flow, particles, coupling = build_case(options)
    if not options.skip_motion_check:
        travel_limit = TRAVEL_FRACTION * CELL_SIZE / time_steps()[0]
        fvm.check_mesh_motion(flow, travel_limit=travel_limit).raise_if_failed()
    with coupler.CoupledSolver(flow, particles, coupling) as solver:
        solver.run(start_from="latest")


if __name__ == "__main__":
    main()
