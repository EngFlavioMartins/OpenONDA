#!/usr/bin/env python3
"""Coupled FVM-VPM flow past a bat whose membrane wings follow the joints of a real wing beat.

The arm and the finger bones of both wings follow the joint positions of the bat of Kumar, Seo
and Mittal (2025), and the membrane between them follows the bones. The FVM mesh deforms with the
wings inside a rigid box, and vortex particles carry the wake of the bat downstream. The bat is
held in a uniform stream, so the mean forces are those of steady forward flight at the wing-beat
Strouhal number of the reference wing.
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

from geometry.bat_body import body_surface
from geometry.wing_skeleton import SHOULDER_OFFSET, displacement

CASE_DIR = Path(__file__).resolve().parent

# Physical parameters, lengths in the root chord
CHORD = 1.0  # m, root chord, from the shoulder to the ankle
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s, from the head to the tail
DENSITY = 1.0  # kg/m^3
REYNOLDS_NUMBER = 1000.0  # U c / nu
KINEMATIC_VISCOSITY = FREESTREAM_VELOCITY[0] * CHORD / REYNOLDS_NUMBER  # m^2/s
STROUHAL_NUMBER = 0.25  # St = f H / U with the peak-to-peak tip excursion H
TIP_EXCURSION = 0.956  # m, H: the peak-to-peak vertical travel of the wing tip
FREQUENCY = STROUHAL_NUMBER * FREESTREAM_VELOCITY[0] / TIP_EXCURSION  # Hz
PERIOD = 1.0 / FREQUENCY  # s, one wing beat
WING_AREA = 2.49  # m^2, membrane area of both wings in the mean pose, reference of the forces

RAMP_PERIODS = 1.0  # wing-beat periods over which the motion grows from zero

# Mesh
CELL_SIZE = CHORD / 16.0  # m, at the coupling interface; also the particle spacing
NEAR_CELL_SIZE = CHORD / 32.0  # m, around the wings and the near wake
# 9, 12 and 15 cells across the laminar layer at 0.25, 0.5 and 0.9 of the chord at mid-span
WALL_CELL_SIZE = CHORD / 128.0  # m
WALL_LAYER = 0.065  # m, distance from the body that is filled with cells of that size
SURFACE_SPACING = CHORD / 160.0  # m, of the grid on which the body surface is contoured
# The smallest box of whole interface cells in which the deformation fades out before the faces
BOX_BOUNDS = (-2.8125, 3.1875, -4.1875, 4.1875, -2.4375, 2.75)  # m
NEAR_BOUNDS = (
    -0.875,
    1.875,
    -2.4375,
    2.4375,
    -0.625,
    1.125,
)  # m, the swept wings and their near wake
RIGID_DISTANCE = 0.0  # m, cells this close to the body move with the wall
BLEND_DISTANCE = 2.15  # m, the deformation fades to zero over this distance beyond

# Numerics
CONVECTION_SCHEME = "linear_upwind"  # momentum convection scheme
WALL_COURANT_NUMBER = 0.4745  # of the fastest wall point on the wall cell
# Of the interface spacing that a wall point may move per interval: less than half the membrane
TRAVEL_FRACTION = 0.198
FVM_OUTER_CORRECTORS = 3  # converge the steps of the deforming mesh
FVM_CORES = 24

# Particles
VPM_DOMAIN = (-3.5, 40.0, -5.5, 5.5, -5.0, 4.0)  # m
OUTFLOW_FRINGE = 4.0  # m, smooth vorticity removal near the downstream boundary
VORTICITY_FLOOR = 0.01  # 1/s, remove weak diffused particles
CORE_RADIUS_RATIO = 1.05
PARTICLE_LIMIT = 6_000_000
COUPLING_TOLERANCE = 1.0e-5  # residual of the boundary data that ends the coupling iterations
WALL_FALLBACK_LIMIT = 0.001  # share of the strength that may miss a full wall stencil

# Output
END_PERIODS = 9  # wing-beat periods, for a wake of 30 chords; the mean force uses the last four
FORCES_PER_PERIOD = 96
FRAMES_PER_PERIOD = 48
FRAMES_FROM_PERIOD = 5  # frames from the first settled wing beat on
BACKUP_PERIODS = 1


def body_mesh() -> msh.CartesianMesher:
    """Return the mesher of the box round the flyer at rest."""
    surface = write_file_once(
        CASE_DIR / "geometry/bat_body.stl", lambda path: body_surface(SURFACE_SPACING).save(path)
    )
    return msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=BOX_BOUNDS, patches=msh.BoxPatches.coupled("numericalBoundary")
        ),
        surfaces=(msh.STLSurface(surface, patch="bat"),),
        max_cell_size=CELL_SIZE,
        # The exact lattice is anchored at the finest size; the interface keeps CELL_SIZE cells
        cell_size_anchor=WALL_CELL_SIZE,
        patch_refinements=(msh.PatchRefinement("bat", WALL_CELL_SIZE, thickness=WALL_LAYER),),
        refinements=(msh.BoxRefinement("wings", NEAR_BOUNDS, NEAR_CELL_SIZE),),
    )


def wing_displacement(points: np.ndarray, time: float) -> np.ndarray:
    """Return the displacement in m of the wings from their mean pose at a time in s."""
    ramp = math.sin(0.5 * math.pi * min(time / (RAMP_PERIODS * PERIOD), 1.0)) ** 2
    return ramp * CHORD * displacement(points / CHORD, time / PERIOD)


def wing_velocity(points: np.ndarray, time: float) -> np.ndarray:
    """Return the velocity in m/s of the wings, a central difference in time."""
    step = 1.0e-5 * PERIOD
    before, after = max(time - step, 0.0), time + step
    change = wing_displacement(points, after) - wing_displacement(points, before)
    return change / (after - before)


def wing_motion() -> fvm.FunctionDeformation:
    """Return the prescribed motion of both wings."""
    return fvm.FunctionDeformation(wing_displacement, wing_velocity)


def is_on_wing(points: np.ndarray) -> np.ndarray:
    """Return which points in m lie outside the shoulders, on a wing or a leg."""
    return np.abs(points[:, 1]) > SHOULDER_OFFSET * CHORD


def peak_wall_speed() -> float:
    """Return the largest wall speed in m/s over a wing beat, from a coarse body surface."""
    points = np.asarray(body_surface(spacing=0.03).points, dtype=float)
    times = (RAMP_PERIODS + np.linspace(0.0, 1.0, 49)) * PERIOD
    return max(np.linalg.norm(wing_velocity(points, t), axis=1).max() for t in times)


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
    force_settings = {
        "reference_velocity": FREESTREAM_VELOCITY[0],
        "reference_area": WING_AREA,
        "reference_length": CHORD,
        "moment_centre": (0.3, 0.0, 0.0),
        "schedule": fvm.EveryTime(output_interval(FORCES_PER_PERIOD)),
    }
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
                # One pressure solve per corrector: with two the run diverges during the wing beat
                n_nonorthogonal_correctors=0,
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
                fvm.ForceSampler(["bat"], **force_settings),
                # The same with one row for the wings alone, which the reference gives
                fvm.ForceSampler(
                    ["bat"],
                    parts={"wings": is_on_wing},
                    file_name="forces_of_parts",
                    **force_settings,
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
                wall_fallback_limit=WALL_FALLBACK_LIMIT,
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


def coupling_settings(options: argparse.Namespace) -> coupler.CouplerConfig:
    """Return how the particles and the FVM box exchange vorticity and boundary data."""
    return coupler.CouplerConfig(
        freestream_velocity=FREESTREAM_VELOCITY,
        normal_velocity_tolerance=options.coupling_tolerance,
        normal_gradient_tolerance=options.coupling_tolerance,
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
    parser.add_argument(
        "--coupling-tolerance",
        type=float,
        default=COUPLING_TOLERANCE,
        help="residual of the interface data, relative to the stream speed, at which the coupling"
        " iterations stop; may change when a run is continued",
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
    return flow_case(options), particle_case(options), coupling_settings(options)


def main() -> None:
    options = parse_options()
    flow, particles, coupling = build_case(options)
    if not options.skip_motion_check:
        travel_limit = TRAVEL_FRACTION * CELL_SIZE / time_steps()[0]
        # The start-up beat and one full beat: functions of time have no cycle of their own
        fvm.check_mesh_motion(
            flow,
            period=(RAMP_PERIODS + 1.0) * PERIOD,
            samples_per_period=48,
            travel_limit=travel_limit,
        ).raise_if_failed()
    with coupler.CoupledSolver(flow, particles, coupling) as solver:
        solver.run(start_from="latest")


if __name__ == "__main__":
    main()
