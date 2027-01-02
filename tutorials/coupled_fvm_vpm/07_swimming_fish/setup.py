#!/usr/bin/env python3
"""Coupled FVM-VPM flow past a tethered crevalle jack with fins that swims with a travelling wave.

The body has a trunk, a dorsal, an anal and a forked caudal fin. It is held in a uniform stream
while its midline follows the carangiform kinematics of Khalid et al. (2021): a lateral wave
travelling from snout to tail whose amplitude grows along the body. The FVM mesh deforms with the
body inside a rigid box, and vortex particles carry the outer wake. The force on each fin and on
the trunk is recorded separately.
"""

import argparse
import functools
import math
from pathlib import Path

from openonda.core.file_output import write_file_once
import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm

from geometry.fish_body import PARTS, body_surface, is_part

CASE_DIR = Path(__file__).resolve().parent

# Physical parameters
BODY_LENGTH = 1.0  # m
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s, from snout to tail
DENSITY = 1.0  # kg/m^3
REYNOLDS_NUMBER = 3000.0  # U L / nu
KINEMATIC_VISCOSITY = FREESTREAM_VELOCITY[0] * BODY_LENGTH / REYNOLDS_NUMBER  # m^2/s

# Geometry: snout at x = -L/2, tail at x = +L/2
BODY_HEAD = (-0.5, 0.0, 0.0)  # m
FISH_PARTS = {
    name: functools.partial(is_part, part=name, length=BODY_LENGTH, head=BODY_HEAD)
    for name in PARTS
}

# Carangiform kinematics: h(xi, t) = L a(xi) sin(2 pi (xi L / lambda - f t)), xi = (x - x_head) / L
AMPLITUDE_COEFFICIENTS = (0.02, -0.0825, 0.1625)  # a(xi) = a0 + a1 xi + a2 xi^2
TAIL_AMPLITUDE = BODY_LENGTH * sum(AMPLITUDE_COEFFICIENTS)  # m, 0.1 L
WAVELENGTH = 1.05  # m, lambda / L = 1.05
STROUHAL_NUMBER = 0.33  # St = 2 f A_tail / U
RAMP_PERIODS = 1.0  # tail-beat periods over which the wave amplitude grows from zero

# Mesh
CELL_SIZE = 1.0 / 96.0  # m, at the coupling interface; also the particle spacing
WAKE_CELL_SIZE = 1.0 / 192.0  # m, round the tail and in the near wake
# 11, 17 and 18 cells across the laminar layer at 0.1, 0.3 and 0.6 L, 3 across a fin
WALL_CELL_SIZE = 1.0 / 384.0  # m
WALL_LAYER = 0.03  # m, distance from the body that is filled with cells of that size
SURFACE_SPACING = 1.0 / 512.0  # m, of the grid on which the body surface is contoured
# The smallest box of whole interface cells in which the deformation fades out before the faces
BOX_BOUNDS = (-0.78125, 0.78125, -0.34375, 0.34375, -0.4375, 43.0 / 96.0)  # m
# Swept tail and near wake, to the end of the region where the FVM vorticity replaces the particles
WAKE_BOUNDS = (0.3125, 0.625, -0.15625, 0.15625, -0.1875, 0.1875)  # m
RIGID_DISTANCE = 0.0  # m, cells this close to the body move with the wall
BLEND_DISTANCE = 0.27  # m, the deformation fades to zero over this distance beyond

# Numerics
WALL_COURANT_NUMBER = 0.95  # of the fastest wall point on the wall cell
FVM_SUBSTEPS = 2  # per coupling interval: the tail moves up to h/4 per interval
FVM_OUTER_CORRECTORS = 3  # converge the steps of the deforming mesh
FVM_CORES = 8

# Particles
VPM_DOMAIN = (-1.5, 15.0, -1.75, 1.75, -1.75, 1.75)  # m
OUTFLOW_FRINGE = 2.0  # m, smooth vorticity removal near the downstream boundary
VORTICITY_FLOOR = 0.01  # 1/s, remove weak diffused particles
CORE_RADIUS_RATIO = 1.05
PARTICLE_LIMIT = 6_000_000
COUPLING_TOLERANCE = 1.0e-5  # residual of the boundary data that ends the coupling iterations
WALL_FALLBACK_LIMIT = 0.01  # share of the strength that may miss a full wall stencil

# Output
END_PERIODS = 22  # tail-beat periods, for a wake of 12 L; the mean force uses the last six
FORCES_PER_PERIOD = 80
FRAMES_PER_PERIOD = 40  # smooth video at 60 frames/s when a tail beat plays in 2/3 s
FRAMES_FROM_PERIOD = 10  # frames from the first settled tail beat on
BACKUP_PERIODS = 1


def tail_beat_frequency(strouhal_number: float) -> float:
    """Return the tail-beat frequency in Hz at a Strouhal number St = 2 f A_tail / U."""
    return strouhal_number * FREESTREAM_VELOCITY[0] / (2.0 * TAIL_AMPLITUDE)


def tail_beat_period(strouhal_number: float) -> float:
    """Return the tail-beat period in s."""
    return 1.0 / tail_beat_frequency(strouhal_number)


def intervals_per_period(strouhal_number: float) -> int:
    """Return the whole number of coupling intervals in a tail beat.

    The fastest wall point, the tail, sets the FVM step by its Courant number on the wall cell.
    """
    tail_speed = 2.0 * math.pi * tail_beat_frequency(strouhal_number) * TAIL_AMPLITUDE
    fvm_time_step = WALL_COURANT_NUMBER * WALL_CELL_SIZE / (tail_speed + FREESTREAM_VELOCITY[0])
    return math.ceil(tail_beat_period(strouhal_number) / (FVM_SUBSTEPS * fvm_time_step))


def coupling_interval(strouhal_number: float) -> float:
    """Return the length in s of a coupling interval, which is also the particle step."""
    return tail_beat_period(strouhal_number) / intervals_per_period(strouhal_number)


def output_interval(strouhal_number: float, outputs_per_period: int) -> float:
    """Return the time in s between outputs, a whole number of coupling intervals."""
    intervals = max(1, round(intervals_per_period(strouhal_number) / outputs_per_period))
    return intervals * coupling_interval(strouhal_number)


def frame_times(strouhal_number: float) -> tuple[float, float]:
    """Return the time between the saved fields and the time of the first one, in s."""
    return (
        output_interval(strouhal_number, FRAMES_PER_PERIOD),
        FRAMES_FROM_PERIOD * tail_beat_period(strouhal_number),
    )


def run_folder(strouhal_number: float) -> str | None:
    """Return the folder of a run in solution/ and samples/, None for the default run."""
    return None if strouhal_number == STROUHAL_NUMBER else f"st_{strouhal_number:g}"


def fish_mesh() -> msh.CartesianMesher:
    """Return the mesher of the box round the body at rest."""
    surface = write_file_once(
        CASE_DIR / "geometry/fish_body.stl",
        lambda path: body_surface(BODY_LENGTH, BODY_HEAD, SURFACE_SPACING).save(path),
    )
    return msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=BOX_BOUNDS, patches=msh.BoxPatches.coupled("numericalBoundary")
        ),
        surfaces=(msh.STLSurface(surface, patch="fish"),),
        max_cell_size=CELL_SIZE,
        # The exact lattice is anchored at the finest size; the interface keeps CELL_SIZE cells
        cell_size_anchor=WALL_CELL_SIZE,
        patch_refinements=(msh.PatchRefinement("fish", WALL_CELL_SIZE, thickness=WALL_LAYER),),
        refinements=(msh.BoxRefinement("wake", WAKE_BOUNDS, WAKE_CELL_SIZE),),
    )


def travelling_wave(strouhal_number: float) -> fvm.TravellingWaveDeformation:
    """Return the lateral motion of the midline."""
    return fvm.TravellingWaveDeformation(
        BODY_LENGTH,
        AMPLITUDE_COEFFICIENTS,
        WAVELENGTH,
        tail_beat_frequency(strouhal_number),
        ramp_time=RAMP_PERIODS * tail_beat_period(strouhal_number),
        head=BODY_HEAD,
        axis=(1.0, 0.0, 0.0),
        lateral=(0.0, 1.0, 0.0),
    )


def flow_case(options: argparse.Namespace) -> fvm.FVMCase:
    """Return the FVM case of the flow round the swimming body."""
    interval = coupling_interval(options.strouhal)
    force_settings = {
        "reference_velocity": FREESTREAM_VELOCITY[0],
        "reference_area": BODY_LENGTH**2,
        "reference_length": BODY_LENGTH,
        "schedule": fvm.EveryTime(output_interval(options.strouhal, FORCES_PER_PERIOD)),
    }
    return fvm.FVMCase(
        name="coupled_swimming_fish",
        directory=CASE_DIR,
        variant=run_folder(options.strouhal),
        numerics=fvm.Numerics(
            time_step_size=interval / FVM_SUBSTEPS,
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
            schedule=fvm.EveryTime(*frame_times(options.strouhal)),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(
            (
                # Streamwise and lateral force coefficients on rho U^2 L^2 / 2
                fvm.ForceSampler(["fish"], **force_settings),
                # The same with one row for each part, such as fish/caudal_fin
                fvm.ForceSampler(
                    ["fish"],
                    parts=FISH_PARTS,
                    file_name="forces_of_parts",
                    **force_settings,
                ),
            )
        ),
        logging=fvm.LoggingConfig(console=False),
        mesh=fish_mesh(),
        boundaries=(
            # Particles supply the normal velocity and the normal derivative of tangential velocity
            fvm.BoundaryConfig(
                name="numericalBoundary",
                velocity_value=FREESTREAM_VELOCITY,
                pressure_type="fixed_flux_pressure",
            ),
            fvm.BoundaryConfig.wall("fish"),
        ),
        # The body is tethered: no rigid motion, only the travelling wave of its wall
        mesh_motion=fvm.MeshMotion(
            fvm.StaticMotion(),
            deformation=fvm.MeshDeformation(
                travelling_wave(options.strouhal),
                patches=("fish",),
                rigid_distance=RIGID_DISTANCE,
                blend_distance=BLEND_DISTANCE,
            ),
        ),
        cores=options.cores,
    )


def particle_case(options: argparse.Namespace) -> vpm.VPMCase:
    """Return the particle case of the wake."""
    interval = coupling_interval(options.strouhal)
    fourier_number = KINEMATIC_VISCOSITY * interval / CELL_SIZE**2
    diffusion_stages = math.floor(12.0 * fourier_number) + 1
    return vpm.VPMCase(
        name="coupled_swimming_fish",
        directory=CASE_DIR,
        variant=run_folder(options.strouhal),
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
        output=vpm.Output(schedule=vpm.EveryTime(*frame_times(options.strouhal))),
        samplers=vpm.Samplers(
            (
                # Wake profile across the stream one body length behind the tail
                vpm.LineSampler(
                    (1.5 * BODY_LENGTH, -1.0 * BODY_LENGTH, 0.0),
                    (1.5 * BODY_LENGTH, 1.0 * BODY_LENGTH, 0.0),
                    spacing=0.5 * CELL_SIZE,
                    include_derivatives=True,
                    file_name="vpm_transverse_x1.5L",
                    schedule=vpm.EveryTime(output_interval(options.strouhal, FORCES_PER_PERIOD)),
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
        backup=coupler.Backup(
            schedule=coupler.EveryTime(BACKUP_PERIODS * tail_beat_period(options.strouhal))
        ),
    )


def parse_options(arguments: list[str] | None = None) -> argparse.Namespace:
    """Return the options of the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--strouhal",
        type=float,
        default=STROUHAL_NUMBER,
        help="St = 2 f A_tail / U; another value writes to solution/st_<St>/",
    )
    parser.add_argument(
        "--end-time",
        type=float,
        help=f"end time [s]; {END_PERIODS} periods without this option",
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
        help="start without applying the body motion to the mesh first",
    )
    parser.add_argument(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    options = parser.parse_args(arguments)
    if options.end_time is None:
        options.end_time = END_PERIODS * tail_beat_period(options.strouhal)
    return options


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
        # The tail may travel a quarter of the interface spacing per coupling interval
        fvm.check_mesh_motion(flow, travel_limit=0.25 * CELL_SIZE / FVM_SUBSTEPS).raise_if_failed()
    with coupler.CoupledSolver(flow, particles, coupling) as solver:
        solver.run(start_from="latest")


if __name__ == "__main__":
    main()
