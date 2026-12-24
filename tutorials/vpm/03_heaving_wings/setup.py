#!/usr/bin/env python3
"""Two flapping wings in tandem, with lifting surfaces and a particle wake.

Two rectangular wings of aspect ratio 4, one behind the other, heave and pitch with the kinematics
of Lagopoulos, Weymouth and Ganapathisubramani (2023): heave amplitude one chord, pitch about the
quarter chord 90 degrees ahead of the heave, Strouhal number 0.4, effective incidence 20 degrees
at mid-stroke, and a gap of two chords between the wings. The phase between the wings sets whether
the hind wing passes between the vortices of the fore wing or strikes them (Muscutt, Weymouth and
Ganapathisubramani 2017).

Cases, one per run:
    single       the fore wing alone, the reference
    in_phase     no phase between the wings: the largest gain of the hind wing
    anti_phase   the hind wing half a cycle behind: the smallest gain

Usage:
    python setup.py in_phase
    python setup.py single --end-time 0.1 --compute-device cpu
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np

import openonda.vpm as vpm
from openonda.vpm.vlm.geometry import save_surface, trapezoidal_wing

CASE_DIR = Path(__file__).resolve().parent
SURFACE_FILE = CASE_DIR / "geometry" / "wing_surface.json"
CASES = {"single": None, "in_phase": 0.0, "anti_phase": np.pi}  # rad, lag of the hind wing

# Wings: flat, because the lifting surface has no thickness (NACA 0016 in the reference)
CHORD = 0.25  # m
HALF_SPAN = 2.0 * CHORD  # m, aspect ratio 4
CHORDWISE_PANELS = 8
SPANWISE_PANELS = 18  # per half span, clustered towards the tip
GAP = 2.0 * CHORD  # m, trailing edge of the fore wing to leading edge of the hind wing
PITCH_PIVOT = 0.25 * CHORD  # m behind the leading edge

# Flow
FREESTREAM_SPEED = 1.0  # m/s, towards -x
REYNOLDS_NUMBER = 8500.0  # U c / nu
KINEMATIC_VISCOSITY = FREESTREAM_SPEED * CHORD / REYNOLDS_NUMBER  # m^2/s
DENSITY = 1000.0  # kg/m^3, water

# Kinematics: heave h = h0 sin(w t), pitch theta = theta0 sin(w t + 90 deg)
HEAVE_AMPLITUDE = CHORD  # m
STROUHAL_NUMBER = 0.4  # 2 f h0 / U
FREQUENCY = STROUHAL_NUMBER * FREESTREAM_SPEED / (2.0 * HEAVE_AMPLITUDE)  # Hz, 0.8
ANGULAR_FREQUENCY = 2.0 * np.pi * FREQUENCY  # rad/s
EFFECTIVE_INCIDENCE = np.radians(20.0)  # at mid-stroke
HEAVE_INCIDENCE = np.arctan(HEAVE_AMPLITUDE * ANGULAR_FREQUENCY / FREESTREAM_SPEED)  # at mid-stroke
PITCH_AMPLITUDE = HEAVE_INCIDENCE - EFFECTIVE_INCIDENCE  # rad, 31.5 deg

# Time and wake
PARTICLE_SPACING = 0.02  # m, c / 12.5
TIME_STEP_SIZE = 0.0125  # s, 100 per cycle; a wake row stays below one spacing at mid-stroke
CYCLES = 12
END_TIME = CYCLES / FREQUENCY  # s, 15
VORTICITY_FLOOR = 0.01 * FREESTREAM_SPEED / CHORD  # 1/s, weaker diffused particles are removed
PARTICLE_LIMIT = 4_000_000
# 24 chords of wake behind the hind wing, then a fringe of 6 chords that absorbs it
DOMAIN = (-7.5, 1.5, -1.0, 1.0, -0.9, 0.9)  # m
OUTFLOW_FRINGE = 1.5  # m

# Output
FRAME_INTERVAL = 0.025  # s, 50 per cycle, for a smooth video
PLANE_INTERVAL = 0.025  # s
INTEGRALS_INTERVAL = 0.125  # s
BACKUP_INTERVAL = 1.25  # s, one cycle
WAKE_PLANES = (1, 4, 8)  # chords behind the trailing edge of the last wing

Motion = Callable[[float], np.ndarray]


def heave_velocity(phase: float) -> Motion:
    """Return the heave velocity in m/s of a wing with a phase in rad, as a function of time."""
    speed = HEAVE_AMPLITUDE * ANGULAR_FREQUENCY

    def velocity(time: float) -> np.ndarray:
        return np.array([0.0, 0.0, speed * np.cos(ANGULAR_FREQUENCY * time + phase)])

    return velocity


def pitch_velocity(phase: float) -> Motion:
    """Return the pitch velocity in rad/s of a wing with a phase in rad, as a function of time.

    The nose turns down while the wing rises, which takes back part of the incidence that the
    heave gives. The wings are turned by 180 degrees about z, so the pitch axis is -y.
    """
    amplitude = PITCH_AMPLITUDE * ANGULAR_FREQUENCY

    def angular_velocity(time: float) -> np.ndarray:
        return np.array([0.0, amplitude * np.sin(ANGULAR_FREQUENCY * time + phase), 0.0])

    return angular_velocity


def lifting_surface(name: str, position: float, phase: float, group: int) -> vpm.VLMSurface:
    """Return one wing whose leading edge is at x = ``position`` (m) before it is turned.

    ``group`` is the number that the particles of its wake carry.
    """
    return vpm.VLMSurface(
        str(SURFACE_FILE),
        name=name,
        kinematics=vpm.ManeuverMotion(
            velocity_function=heave_velocity(phase),
            angular_velocity_function=pitch_velocity(phase),
            rotation_centre=(position + PITCH_PIVOT, 0.0, 0.0),
        ),
        translation=(position, 0.0, 0.0),
        rotation_degrees=(0.0, 0.0, 180.0),
        rotation_centre=(PITCH_PIVOT, 0.0, 0.0),
        group_id=group,
    )


def wake_planes(trailing_edge: float) -> list[vpm.SurfaceSampler]:
    """Return the sampled planes behind a trailing edge at x = ``trailing_edge`` (m)."""
    return [
        vpm.SurfaceSampler(
            point=[trailing_edge - distance * CHORD, 0.0, 0.0],
            normal=[1, 0, 0],
            bounds=list(DOMAIN[2:]),
            spacing=0.5 * PARTICLE_SPACING,
            file_name=f"wake_{distance}c",
            include_derivatives=True,
            schedule=vpm.EveryTime(PLANE_INTERVAL),
        )
        for distance in WAKE_PLANES
    ]


def build_case(case: str, end_time: float = END_TIME, compute_device: str = "auto") -> vpm.VPMCase:
    """Return one of ``CASES`` up to a time in s."""
    wing = trapezoidal_wing(
        "delta_wing",
        root_chord=CHORD,
        tip_chord=CHORD,
        half_span=HALF_SPAN,
        n_chordwise_panels=CHORDWISE_PANELS,
        n_spanwise_panels=SPANWISE_PANELS,
    )
    save_surface(wing, SURFACE_FILE)

    # The hind wing is at the origin and the fore wing one chord and the gap upstream, at +x
    surfaces = [lifting_surface("fore_wing", CHORD + GAP, 0.0, 0)]
    trailing_edge = 2.0 * PITCH_PIVOT - CHORD + (CHORD + GAP)
    if CASES[case] is not None:
        surfaces.append(lifting_surface("hind_wing", 0.0, -CASES[case], 1))
        trailing_edge = 2.0 * PITCH_PIVOT - CHORD
    flow_integrals = vpm.FlowIntegralsSampler(schedule=vpm.EveryTime(INTEGRALS_INTERVAL))
    return vpm.VPMCase(
        name="heaving_wings",
        directory=CASE_DIR,
        variant=case,
        numerics=vpm.Numerics(
            time_step_size=TIME_STEP_SIZE,
            compute_device=compute_device,
            vlm=vpm.VLMConfig(
                surfaces=tuple(surfaces),
                mesh=vpm.VLMMeshConfig.geometric(ratio=3.0, region="end"),
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                density=DENSITY,
            ),
            freestream_velocity=[-FREESTREAM_SPEED, 0.0, 0.0],
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=PARTICLE_SPACING,
                padding=5.0,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * PARTICLE_SPACING**3,
                solenoidal_projection=True,
            ),
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                DOMAIN, outflow_fringe_depth=(OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0, 0.0)
            ),
            domain_bounds=DOMAIN,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=end_time, state_limit_action="stop"),
        output=vpm.Output(schedule=vpm.EveryTime(FRAME_INTERVAL)),
        samplers=vpm.Samplers(samples=(flow_integrals, *wake_planes(trailing_edge))),
        backup=vpm.Backup(schedule=vpm.EveryTime(BACKUP_INTERVAL)),
    )


def main() -> None:
    """Run one case."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("case", choices=tuple(CASES), nargs="?", default="in_phase")
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end of the run [s]")
    parser.add_argument("--compute-device", default="auto", help="auto, cuda, vulkan, metal or cpu")
    arguments = parser.parse_args()
    vpm.VPMSolver(build_case(arguments.case, arguments.end_time, arguments.compute_device)).run()


if __name__ == "__main__":
    main()
