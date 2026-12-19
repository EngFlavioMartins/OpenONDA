#!/usr/bin/env python3
"""Coupled FVM-VPM flow past a tethered fish-like body swimming with a carangiform travelling wave.

The body is held in a uniform stream while its midline follows the carangiform kinematics of
Borazjani and Sotiropoulos (2008): a lateral wave travelling from snout to tail whose amplitude
grows quadratically along the body. The FVM mesh deforms with the body inside a rigid box, and
vortex particles carry the outer wake. At the Strouhal number of self-propulsion the mean
streamwise force on the body vanishes.
"""

import argparse
import math
import os
import time
from dataclasses import replace
from pathlib import Path

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm
from geometry.fish_body import surface_triangles, write_stl

CASE_DIR = Path(__file__).resolve().parent

# Physical parameters
BODY_LENGTH = 1.0  # m
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s, from snout to tail
DENSITY = 1.0  # kg/m^3
REYNOLDS_NUMBER = 300.0  # U L / nu

# Geometry: snout at x = -L/2, tail at x = +L/2
BODY_HEAD = (-0.5, 0.0, 0.0)  # m
BODY_WIDTH = 0.12  # m, largest full width, along y
BODY_HEIGHT = 0.20  # m, largest full height, along z

# Carangiform kinematics: h(xi, t) = L a(xi) sin(2 pi (xi L / lambda - f t)), xi = (x - x_head) / L
AMPLITUDE_COEFFICIENTS = (0.02, -0.08, 0.16)  # a(xi) = a0 + a1 xi + a2 xi^2, tail amplitude 0.1 L
WAVELENGTH = 0.95  # m, lambda / L = 0.95
STROUHAL_NUMBER = 1.08  # St = 2 f A_tail / U; self-propulsion at Re 300 in the reference
RAMP_PERIODS = 1.0  # tail-beat periods over which the wave amplitude grows from zero

# Mesh
CELL_SIZE = 1.0 / 48.0  # m, at the coupling interface; also the particle spacing
# Two octree levels finer: 12, 17 and 25 cells across the laminar layer at 0.1, 0.3 and 0.6 L.
WALL_CELL_SIZE = 1.0 / 192.0  # m
BOX_BOUNDS = (-0.95, 1.6, -0.65, 0.65, -0.65, 0.65)  # m, the FVM box around the body
WAKE_CELL_SIZE = 1.0 / 96.0  # m, around the body and its near wake
WAKE_BOUNDS = (-0.6, 1.4, -0.3, 0.3, -0.25, 0.25)  # m, the swept tail and the near wake
RIGID_DISTANCE = 0.03  # m, cells this close to the body move with the wall
BLEND_DISTANCE = 0.3  # m, the deformation fades to zero over this distance beyond

# Numerics
WALL_COURANT_NUMBER = 0.35  # of the fastest wall point on the wall cell
FVM_SUBSTEPS = 3  # per coupling interval: the tail moves up to h/4 per interval
FVM_OUTER_CORRECTORS = 3  # converge the steps of the deforming mesh
FVM_CORES = 8

# Particles
VPM_DOMAIN = (-1.5, 8.5, -2.0, 2.0, -2.0, 2.0)  # m
OUTFLOW_FRINGE = 2.5  # m, smooth vorticity removal near the downstream boundary
VORTICITY_FLOOR = 0.01  # 1/s, remove weak diffused particles
CORE_RADIUS_RATIO = 1.05
PARTICLE_LIMIT = 3_000_000

# Output
END_PERIODS = 12  # tail-beat periods; the mean force uses the last six
FORCES_PER_PERIOD = 80
FRAMES_PER_PERIOD = 40  # smooth video at 60 frames/s when a tail beat plays in 2/3 s
FRAMES_FROM_PERIOD = 6  # frames of the last six tail beats only
BACKUP_PERIODS = 1


def tail_beat_frequency(strouhal_number):
    """Tail-beat frequency in Hz of a Strouhal number based on the tail excursion 2 A_tail."""
    tail_amplitude = BODY_LENGTH * sum(AMPLITUDE_COEFFICIENTS)
    return strouhal_number * FREESTREAM_VELOCITY[0] / (2.0 * tail_amplitude)


def body_surface():
    """Write the body STL once, from the first MPI rank, and return its path."""
    path = CASE_DIR / "geometry/fish_body.stl"
    if int(os.environ.get("PMI_RANK", os.environ.get("OMPI_COMM_WORLD_RANK", "0"))) == 0:
        if not path.exists():
            write_stl(path, surface_triangles(BODY_LENGTH, BODY_WIDTH, BODY_HEIGHT, BODY_HEAD))
    deadline = time.monotonic() + 300.0
    while not path.exists():
        if time.monotonic() > deadline:
            raise RuntimeError(f"{path} was not written by rank 0 within 300 s")
        time.sleep(0.5)
    return path


def build_case(strouhal_number=STROUHAL_NUMBER, end_time=None, compute_device="auto"):
    """Return the FVM case, the particle case and the coupling settings.

    A Strouhal number other than STROUHAL_NUMBER writes to ``st_<St>/``.
    """
    kinematic_viscosity = FREESTREAM_VELOCITY[0] * BODY_LENGTH / REYNOLDS_NUMBER  # m^2/s
    frequency = tail_beat_frequency(strouhal_number)
    period = 1.0 / frequency
    if end_time is None:
        end_time = END_PERIODS * period
    variant = None if strouhal_number == STROUHAL_NUMBER else f"st_{strouhal_number:g}"

    # The fastest wall point, the tail, sets the FVM step.
    tail_speed = 2.0 * math.pi * frequency * BODY_LENGTH * sum(AMPLITUDE_COEFFICIENTS)
    fvm_time_step = WALL_COURANT_NUMBER * WALL_CELL_SIZE / (tail_speed + FREESTREAM_VELOCITY[0])
    # Whole FVM steps per coupling interval and whole intervals per period.
    intervals_per_period = math.ceil(period / (FVM_SUBSTEPS * fvm_time_step))
    coupling_time_step_size = period / intervals_per_period
    fvm_time_step = coupling_time_step_size / FVM_SUBSTEPS
    fourier_number = kinematic_viscosity * coupling_time_step_size / CELL_SIZE**2
    diffusion_stages = math.floor(12.0 * fourier_number) + 1

    def every_period_fraction(count):
        return max(1, round(intervals_per_period / count)) * coupling_time_step_size

    frames_from = FRAMES_FROM_PERIOD * period

    mesh = msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=BOX_BOUNDS, patches=msh.BoxPatches.coupled("numericalBoundary")
        ),
        surfaces=(msh.STLSurface(body_surface(), patch="fish"),),
        max_cell_size=CELL_SIZE,
        # The exact lattice is anchored at the finest size; the interface keeps CELL_SIZE cells
        cell_size_anchor=WALL_CELL_SIZE,
        patch_refinements=(msh.PatchRefinement("fish", WALL_CELL_SIZE),),
        refinements=(msh.BoxRefinement("wake", WAKE_BOUNDS, WAKE_CELL_SIZE),),
    )
    kinematics = fvm.TravellingWaveDeformation(
        BODY_LENGTH,
        AMPLITUDE_COEFFICIENTS,
        WAVELENGTH,
        frequency,
        ramp_time=RAMP_PERIODS * period,
        head=BODY_HEAD,
        axis=(1.0, 0.0, 0.0),
        lateral=(0.0, 1.0, 0.0),
    )

    flow = fvm.FVMCase(
        name="coupled_swimming_fish",
        directory=CASE_DIR,
        variant=variant,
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
                n_nonorthogonal_correctors=1,
                velocity_relaxation=0.7,
                pressure_relaxation=0.3,
            ),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=FREESTREAM_VELOCITY),
        run=fvm.RunPlan(end_time=end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(every_period_fraction(FRAMES_PER_PERIOD), frames_from),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(
            (
                # Streamwise and lateral force coefficients on rho U^2 L^2 / 2
                fvm.ForceSampler(
                    patch_names=["fish"],
                    reference_velocity=FREESTREAM_VELOCITY[0],
                    reference_area=BODY_LENGTH**2,
                    reference_length=BODY_LENGTH,
                    moment_centre=[0.0, 0.0, 0.0],
                    schedule=fvm.EveryTime(every_period_fraction(FORCES_PER_PERIOD)),
                ),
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
            fvm.BoundaryConfig.wall("fish"),
        ),
        # The body is tethered: no rigid motion, only the travelling wave of its wall
        mesh_motion=fvm.MeshMotion(
            fvm.StaticMotion(),
            deformation=fvm.MeshDeformation(
                kinematics,
                patches=("fish",),
                rigid_distance=RIGID_DISTANCE,
                blend_distance=BLEND_DISTANCE,
            ),
        ),
        cores=FVM_CORES,
    )

    particles = vpm.VPMCase(
        name="coupled_swimming_fish",
        directory=CASE_DIR,
        variant=variant,
        numerics=vpm.Numerics(
            time_step_size=coupling_time_step_size,
            compute_device=compute_device,
            freestream_velocity=FREESTREAM_VELOCITY,
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            # Laminar grid-based diffusion on the particle lattice
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=CELL_SIZE,
                padding=max(5.0, diffusion_stages + 1.0),
                kinematic_viscosity=kinematic_viscosity,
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
        run=vpm.RunPlan(end_time=end_time),
        output=vpm.Output(
            schedule=vpm.EveryTime(every_period_fraction(FRAMES_PER_PERIOD), frames_from)
        ),
        samplers=vpm.Samplers(
            (
                # Wake profile across the stream one body length behind the tail
                vpm.LineSampler(
                    (1.5 * BODY_LENGTH, -1.0 * BODY_LENGTH, 0.0),
                    (1.5 * BODY_LENGTH, 1.0 * BODY_LENGTH, 0.0),
                    spacing=0.5 * CELL_SIZE,
                    include_derivatives=True,
                    file_name="vpm_transverse_x1.5L",
                    schedule=vpm.EveryTime(every_period_fraction(FORCES_PER_PERIOD)),
                ),
                # Particle invariants after every coupling interval
                vpm.FlowIntegralsSampler(),
            )
        ),
        logging=vpm.LoggingConfig(console=False),
    )

    coupling = coupler.CouplerConfig(
        freestream_velocity=FREESTREAM_VELOCITY,
        backup=coupler.Backup(schedule=coupler.EveryTime(BACKUP_PERIODS * period)),
    )
    return flow, particles, coupling


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strouhal",
        type=float,
        default=STROUHAL_NUMBER,
        help="St = 2 f A_tail / U; another value writes to solution/st_<St>/",
    )
    parser.add_argument(
        "--end-time", type=float, default=None, help=f"end time [s]; default {END_PERIODS} periods"
    )
    parser.add_argument(
        "--cores", type=int, default=None, help=f"MPI ranks of the FVM; default {FVM_CORES}"
    )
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
    arguments = parser.parse_args()
    flow, particles, coupling = build_case(
        arguments.strouhal, arguments.end_time, arguments.compute_device
    )
    if arguments.cores is not None:
        flow = replace(flow, cores=arguments.cores)
    if not arguments.skip_motion_check:
        # The tail may travel a quarter of the interface spacing per coupling interval.
        fvm.check_mesh_motion(flow, travel_limit=0.25 * CELL_SIZE / FVM_SUBSTEPS).raise_if_failed()
    with coupler.CoupledSolver(flow, particles, coupling) as solver:
        solver.run(start_from="latest")
