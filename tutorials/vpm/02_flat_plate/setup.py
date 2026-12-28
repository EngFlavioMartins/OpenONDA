#!/usr/bin/env python3
"""Flat plate at an angle of attack, moving or fixed, with lifting surface and particle wake.

A rectangular plate has chord 1 m and span 10 m. ``--mode moving`` pulls it towards -x through
still air, with a smooth ramp that avoids an impulsive start; ``--mode static`` holds it in a wind
towards +x that is inclined by the angle of attack. The run ``exp_<mode>_aoa<angle>`` writes its
forces, the strength of plate and wake and the flow integrals to ``samples/<run>/``.

``vpm.FMMInduction(stretching_scheme=...)`` takes "direct", "mixed" or "transposed" stretching.

Usage:
    python setup.py --mode moving --angle 8
    python setup.py --mode static --angle 8 --end-time 0.1 --compute-device cpu
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import openonda.vpm as vpm
from openonda.vpm.vlm.geometry import save_surface, trapezoidal_wing

CASE_DIR = Path(__file__).resolve().parent

# Plate and flow
CHORD = 1.0  # m
SPAN = 10.0  # m
CHORDWISE_PANELS = 8
SPANWISE_PANELS = 14  # per half span
SPEED = 10.0  # m/s, of the plate or of the wind
DENSITY = 1.0  # kg/m^3
KINEMATIC_VISCOSITY = 1.0e-2  # m^2/s

# Time and wake
TIME_STEP_SIZE = 0.0125  # s
PARTICLE_SPACING = SPEED * TIME_STEP_SIZE  # m, length of a wake row and spacing of the lattice
TRAVEL = 24.0  # chords
RAMP_LENGTH = 0.6  # chords, travelled while the plate accelerates
VORTICITY_FLOOR = 0.01 * SPEED / CHORD  # 1/s, weaker diffused particles are removed
PARTICLE_LIMIT = 2_000_000

# Output
SAMPLE_INTERVAL = 0.0625  # s
BACKUP_INTERVAL = 0.5  # s, five chords
ANIMATED_CASE = "exp_moving_aoa12"  # shown in the README, with more particle frames
FRAME_INTERVAL = 0.025  # s, a quarter chord


@dataclass(frozen=True)
class PlateFlow:
    """Motion of the plate and the wind in one of the two frames.

    Parameters
    ----------
    motion : vpm.StaticMotion or vpm.SmoothRampMotion
        Motion of the plate.
    plate_angle : float
        Angle in degrees by which the plate is turned nose up.
    freestream : tuple of float
        Velocity of the wind in m/s.
    relative_wind : tuple of float
        Velocity of the air relative to the plate at full speed in m/s, for the coefficients.
    duration : float
        Time in s in which the plate travels ``TRAVEL`` chords relative to the air.
    domain : tuple of float
        Bounds in m of the particles: the plate and its whole wake.
    """

    motion: vpm.StaticMotion | vpm.SmoothRampMotion
    plate_angle: float
    freestream: tuple[float, float, float]
    relative_wind: tuple[float, float, float]
    duration: float
    domain: tuple[float, float, float, float, float, float]


def moving_plate(angle: float) -> PlateFlow:
    """Return the flow of a plate that travels towards -x at an angle of attack in degrees."""
    ramp_time = 2.0 * RAMP_LENGTH * CHORD / SPEED
    return PlateFlow(
        motion=vpm.SmoothRampMotion(final_velocity=(-SPEED, 0.0, 0.0), acceleration_time=ramp_time),
        plate_angle=angle,
        freestream=(0.0, 0.0, 0.0),
        relative_wind=(SPEED, 0.0, 0.0),
        duration=ramp_time + (TRAVEL - RAMP_LENGTH) * CHORD / SPEED,
        domain=(-TRAVEL * CHORD - 1.5, 3.0, -0.65 * SPAN, 0.65 * SPAN, -3.0, 3.0),
    )


def fixed_plate(angle: float) -> PlateFlow:
    """Return the flow of a fixed plate in a wind inclined by an angle in degrees."""
    incidence = math.radians(angle)
    wind = (SPEED * math.cos(incidence), 0.0, SPEED * math.sin(incidence))
    rise = TRAVEL * CHORD * math.sin(incidence)  # m, height of the wake end
    return PlateFlow(
        motion=vpm.StaticMotion(),
        plate_angle=0.0,
        freestream=wind,
        relative_wind=wind,
        duration=TRAVEL * CHORD / SPEED,
        domain=(
            *(-2.0, TRAVEL * CHORD + 2.5),
            *(-0.65 * SPAN, 0.65 * SPAN),
            *(min(rise, 0.0) - 2.5, max(rise, 0.0) + 2.5),
        ),
    )


FLOWS = {"moving": moving_plate, "static": fixed_plate}


def run_name(mode: str, angle: float) -> str:
    """Return the name of a run; ``n`` marks a negative angle."""
    degrees = round(angle)
    return f"exp_{mode}_aoa{'n' if degrees < 0 else ''}{abs(degrees):02d}"


def steps(time: float) -> int:
    """Return the number of time steps in a time in s."""
    return round(time / TIME_STEP_SIZE)


def lifting_surface(name: str, flow: PlateFlow) -> vpm.VLMConfig:
    """Write the surface of the plate and return its vortex-lattice configuration."""
    surface_file = CASE_DIR / "geometry" / "surfaces" / f"{name}.json"
    plate = trapezoidal_wing(
        "flat_plate",
        root_chord=CHORD,
        tip_chord=CHORD,
        half_span=0.5 * SPAN,
        n_chordwise_panels=CHORDWISE_PANELS,
        n_spanwise_panels=SPANWISE_PANELS,
        angle_of_attack_degrees=flow.plate_angle,
    )
    save_surface(plate, surface_file)
    return vpm.VLMConfig(
        surfaces=(vpm.VLMSurface(str(surface_file), kinematics=flow.motion),),
        mesh=vpm.VLMMeshConfig.geometric(ratio=4.0, region="end"),
        density=DENSITY,
        kinematic_viscosity=KINEMATIC_VISCOSITY,
        freestream_velocity=flow.relative_wind,
    )


def build_case(
    mode: str, angle: float, end_time: float | None = None, compute_device: str = "auto"
) -> vpm.VPMCase:
    """Return the case of one mode and angle of attack in degrees, up to a time in s."""
    name = run_name(mode, angle)
    flow = FLOWS[mode](angle)
    n_steps = steps(flow.duration if end_time is None else end_time)
    frame_interval = FRAME_INTERVAL if name == ANIMATED_CASE else BACKUP_INTERVAL
    return vpm.VPMCase(
        name=name,
        directory=CASE_DIR,
        variant=name,
        numerics=vpm.Numerics(
            time_step_size=TIME_STEP_SIZE,
            compute_device=compute_device,
            vlm=lifting_surface(name, flow),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=PARTICLE_SPACING,
                padding=5,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * PARTICLE_SPACING**3,
            ),
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            freestream_velocity=list(flow.freestream),
            induction=vpm.FMMInduction(),
            stabilization=vpm.StabilizationConfig.bounded_domain(flow.domain),
            domain_bounds=flow.domain,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=n_steps * TIME_STEP_SIZE),
        output=vpm.Output(schedule=vpm.EverySteps(steps(frame_interval))),
        samplers=vpm.Samplers(
            samples=(vpm.FlowIntegralsSampler(schedule=vpm.EverySteps(steps(SAMPLE_INTERVAL))),),
        ),
        backup=vpm.Backup(schedule=vpm.EverySteps(steps(BACKUP_INTERVAL))),
    )


def main() -> None:
    """Run one plate."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=tuple(FLOWS), default="moving")
    parser.add_argument("--angle", type=float, default=10.0, help="angle of attack [deg]")
    parser.add_argument("--end-time", type=float, help="end of the run [s], for a short test")
    parser.add_argument("--compute-device", default="auto", help="auto, cuda, vulkan, metal or cpu")
    arguments = parser.parse_args()
    case = build_case(arguments.mode, arguments.angle, arguments.end_time, arguments.compute_device)
    vpm.VPMSolver(case).run()


if __name__ == "__main__":
    main()
