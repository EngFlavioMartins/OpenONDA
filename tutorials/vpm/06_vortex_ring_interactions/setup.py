#!/usr/bin/env python3
"""Leapfrogging and colliding vortex rings at Re_Gamma = 2e4, without and with the LES closure.

Examples (from this case directory)::

    python setup.py collision_les_cusp
    python setup.py leapfrog_dns
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from initial_conditions import ToroidalDistribution, VortexRing, WidnallDisturbance
import openonda.vpm as vpm
from postprocessing.ring_diagnostics import AzimuthalModeSampler, RingDiagnosticsSampler

# Rings: R_0 = 1 m and Gamma_0 = 1 m^2/s, so t Gamma_0 / R_0^2 is the time in s
RING_RADIUS = 1.0  # [m]
RING_CIRCULATION = 1.0  # [m^2/s]
REYNOLDS_NUMBER = 2.0e4  # Gamma_0 / nu
KINEMATIC_VISCOSITY = RING_CIRCULATION / REYNOLDS_NUMBER  # [m^2/s]
CORE_RADIUS = 0.1  # [m], Gaussian e-folding radius a_0 of every ring

# Widnall disturbance of each ring centreline, radial and axial, with its own phases. Above
# DISTURBANCE_ROLLOFF_MODE the amplitude falls as (m_r/m)^2, so the centreline bends with a
# radius at least 1.7 a_0; an equal amplitude up to m = 48 folds the cores, which then create energy.
DISTURBANCE_AMPLITUDE = 0.005  # relative to R_0, per mode up to DISTURBANCE_ROLLOFF_MODE
DISTURBANCE_MODES = 48
DISTURBANCE_ROLLOFF_MODE = 8
# Extra amplitude on the modes around the Widnall band, relative to R_0 per mode; 0 keeps the
# spectrum above. 0.0007 keeps the centreline curvature radius above 1.6 a_0, 0.0015 above 1.2 a_0.
DISTURBANCE_BAND_AMPLITUDE = 0.0
DISTURBANCE_BAND_MODES = (18, 26)

# Particles: the particle numerics of the coupled FVM-VPM cases
PARTICLE_SPACING = 0.025  # [m], h = R_0 / 40
CORE_RADIUS_RATIO = 1.05  # sigma / h
VORTICITY_FLOOR = 0.02  # [1/s], regenerated nodes below it are dropped
TOROIDAL_TAIL_FRACTION = 1.0e-3  # initial lattice ends where the Gaussian falls to this
MAX_N_PARTICLES = 1_800_000
DIVERGENCE_LIMIT = 0.5  # |div w| / |grad w|, weighted by |w|: O(1) once vortex lines are lost

# Head-on collision: opposite rings 2.5 R_0 apart meet at x = 0 and stretch radially
COLLISION_SEPARATION = 2.5  # [m]
COLLISION_DOMAIN = (-2.5, 2.5, -7.5, 7.5, -7.5, 7.5)  # [m]; the rings reach r = 4 at t = 8
COLLISION_TIME_STEP = 0.0125  # [s]; stretched cores reach about 3 times their initial vorticity
COLLISION_END_TIME = 15.0  # [s]

# Leapfrogging: equal rings R_0 apart, followed by a frame moving with the pair
LEAPFROG_SEPARATION = 1.0  # [m]
LEAPFROG_FRAME_SPEED = 0.26  # [m/s], mean speed of the pair; the free stream is its opposite
LEAPFROG_DOMAIN = (-4.0, 6.0, -3.5, 3.5, -3.5, 3.5)  # [m]; the front ring is at x = 2.2 at t = 16
LEAPFROG_FRINGE = 1.0  # [m], strengths fade out before the upstream face x = -4 m
LEAPFROG_TIME_STEP = 0.02  # [s]
LEAPFROG_END_TIME = 20.0  # [s]

# Output
SAMPLE_STEPS = 10  # particle steps between ring diagnostics
BACKUP_INTERVAL = 0.5  # [s], also of the flow integrals, which the backups need anyway

TUTORIAL_DIR = Path(__file__).parent
# dns: molecular viscosity only. les_cusp: the spectral eddy viscosity with the Kraichnan cusp
# on the GBD lattice, as in the coupled cases.
CLOSURES = {"dns": vpm.TurbulenceConfig.dns, "les_cusp": vpm.TurbulenceConfig.spectral_cusp}
CASES = tuple(f"{flow}_{closure}" for flow in ("collision", "leapfrog") for closure in CLOSURES)


def vortex_ring(
    x: float, circulation: float, group: int, options: argparse.Namespace
) -> VortexRing:
    """Return a Gaussian ring with its centre at ``(x, 0, 0)`` and its own disturbance."""
    centre = (x, 0.0, 0.0)
    disturbance = WidnallDisturbance(
        DISTURBANCE_AMPLITUDE,
        number_of_modes=DISTURBANCE_MODES,
        rolloff_mode=DISTURBANCE_ROLLOFF_MODE,
        seed=2 * group + 7,
        band_modes=DISTURBANCE_BAND_MODES,
        band_amplitude=options.band_amplitude,
    )
    # The particle cores already hold a part of the Gaussian, so the tube is that much thinner
    particle_core_radius = CORE_RADIUS_RATIO * options.spacing
    tube_radius = np.sqrt(CORE_RADIUS**2 - particle_core_radius**2) * np.sqrt(
        -np.log(TOROIDAL_TAIL_FRACTION)
    )
    return VortexRing(
        centre=centre,
        radius=RING_RADIUS,
        vortex_core_radius=CORE_RADIUS,
        circulation=circulation,
        kinematic_viscosity=KINEMATIC_VISCOSITY,
        disturbance=disturbance,
        distribution=ToroidalDistribution(
            centre=centre,
            ring_radius=RING_RADIUS,
            tube_radius=tube_radius,
            spacing=options.spacing,
            core_radius_ratio=CORE_RADIUS_RATIO,
            disturbance=disturbance,
        ),
        group_id=group,
    )


def parse_options(arguments: list[str] | None = None) -> argparse.Namespace:
    """Return the options of the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("case", nargs="?", default="collision_les_cusp", choices=CASES)
    add("--spacing", type=float, default=PARTICLE_SPACING, help="particle spacing [m]")
    add(
        "--band-amplitude",
        type=float,
        default=DISTURBANCE_BAND_AMPLITUDE,
        help="extra disturbance of the modes 18 to 26 [ring radii]",
    )
    add("--max-particles", type=int, default=MAX_N_PARTICLES, help="particles the run may hold")
    add("--end-time", type=float, help="end time [s]; default 15 (collision) or 20 (leapfrog)")
    add(
        "--integrals-interval",
        type=float,
        default=BACKUP_INTERVAL,
        help="time between flow integrals [s]",
    )
    add("--backup-interval", type=float, default=BACKUP_INTERVAL, help="time between backups [s]")
    add(
        "--no-projection",
        action="store_true",
        help="leave the divergent part of the lattice vorticity in, to show what it does",
    )
    add("--tag", default="", help="suffix of the output folders")
    return parser.parse_args(arguments)


def build_case(options: argparse.Namespace | None = None) -> vpm.VPMCase:
    """Return the case for the options of :func:`parse_options`, by default without arguments."""
    options = options or parse_options([])
    flow, closure = options.case.split("_", 1)
    if flow == "collision":
        # A positive ring moves towards +x: ring 0 comes from the left, ring 1 from the right
        x, second_circulation = 0.5 * COLLISION_SEPARATION, -RING_CIRCULATION
        domain, fringe, freestream_speed = COLLISION_DOMAIN, None, 0.0
        time_step, end_time = COLLISION_TIME_STEP, COLLISION_END_TIME
    else:
        # Ring 0 starts behind ring 1 and passes through it first
        x, second_circulation = 0.5 * LEAPFROG_SEPARATION, RING_CIRCULATION
        domain, freestream_speed = LEAPFROG_DOMAIN, -LEAPFROG_FRAME_SPEED
        fringe = (LEAPFROG_FRINGE, 0.0, 0.0, 0.0, 0.0, 0.0)
        time_step, end_time = LEAPFROG_TIME_STEP, LEAPFROG_END_TIME
    name = options.case + options.tag
    return vpm.VPMCase(
        name=name,
        directory=TUTORIAL_DIR,
        variant=name,
        initial_conditions=(
            vortex_ring(-x, RING_CIRCULATION, 0, options),
            vortex_ring(x, second_circulation, 1, options),
        ),
        numerics=vpm.Numerics(
            time_step_size=time_step,
            freestream_velocity=(freestream_speed, 0.0, 0.0),
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            # GBD regenerates the particles on its lattice every step. Without the projection the
            # lattice keeps a divergent part, which vortex stretching turns into energy.
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=options.spacing,
                padding=5.0,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * options.spacing**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                solenoidal_projection=not options.no_projection,
            ),
            turbulence=CLOSURES[closure](),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                domain, outflow_fringe_depth=fringe
            ),
            domain_bounds=domain,
            max_n_particles=options.max_particles,
            random_seed=42,
            # The run stops when the step is too long for the velocity gradient or when the
            # particles have lost the vortex lines
            state_limits=vpm.ParticleStateLimits(
                lagrangian_cfl=vpm.LagrangianCFLLimit(maximum=1.0),
                divergence=vpm.DivergenceLimit(maximum=DIVERGENCE_LIMIT),
            ),
        ),
        run=vpm.RunPlan(
            end_time=end_time if options.end_time is None else options.end_time,
            state_limit_action="stop",
        ),
        samplers=vpm.Samplers(
            samples=(
                vpm.FlowIntegralsSampler(schedule=vpm.EveryTime(options.integrals_interval)),
                RingDiagnosticsSampler(schedule=vpm.EverySteps(SAMPLE_STEPS)),
                AzimuthalModeSampler(schedule=vpm.EverySteps(SAMPLE_STEPS)),
            ),
        ),
        backup=vpm.Backup(schedule=vpm.EveryTime(options.backup_interval)),
    )


if __name__ == "__main__":
    vpm.VPMSolver(build_case(parse_options())).run()
