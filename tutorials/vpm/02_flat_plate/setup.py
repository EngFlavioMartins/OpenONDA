#!/usr/bin/env python3
"""Flat-plate angle-of-attack sweep with a moving or fixed plate (VLM--VPM).

A rectangular flat plate has chord 1 and span 10. Two families of cases are run:

  * ``moving``: the plate travels toward negative x through still air, with a smooth
    ramp that avoids the impulsive-start transient.
  * ``static``: the plate is fixed and the wind travels toward positive x,
    inclined at the angle of attack.

Each case is named ``exp_<mode>_aoa<NN>`` and writes its sampled forces, bound and
wake strength and bound-point velocities to ``samples/<case>/``. ``postprocessing/render_flat_plate_animation.py``
renders the animation of the moving plate at 12 degrees.

To change the stretching formulation, set the induction's `stretching_scheme` to
"direct", "mixed" or "transposed".

Usage:
    python setup.py --mode moving --angle 8
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import openonda.vpm as vpm

from geometry.generate_surface import (
    create_flat_plate,
    save_surface,
)


# Plate and flow

CHORD = 1.0  # [m]
SPAN = 10.0  # [m]
CHORDWISE_PANELS = 8
SPANWISE_PANELS = 14
FREESTREAM_SPEED = 10.0  # [m/s]
DENSITY = 1.0  # [kg/m^3]
KINEMATIC_VISCOSITY = 1.0e-2  # [m^2/s]

# Time and wake resolution
TIME_STEP_SIZE = 0.0125  # [s]
PARTICLE_SPACING = FREESTREAM_SPEED * TIME_STEP_SIZE  # [m], the wake row length; also the GBD lattice
RAMP_LENGTH = 0.6
FINAL_TRAVEL = 24.0
SAMPLE_INTERVAL_TIME = 0.0625  # write a snapshot every this many seconds
BACKUP_INTERVAL_TIME = 0.5  # checkpoints every five chord lengths
ANIMATED_CASE = "exp_moving_aoa12"  # its wake is animated in the README
FRAME_INTERVAL_TIME = 0.025  # [s] particle frames of the animated case, every quarter chord


TUTORIAL_DIR = Path(__file__).resolve().parent


def run(mode: str, angle_of_attack: float) -> None:
    """Run one moving plate or the corresponding fixed plate in flowing air."""
    integer_angle = round(angle_of_attack)
    sign = "n" if integer_angle < 0 else ""
    name = f"exp_{mode}_aoa{sign}{abs(integer_angle):02d}"

    if mode == "moving":
        ramp_time = 2.0 * RAMP_LENGTH * CHORD / FREESTREAM_SPEED
        cruise_time = (FINAL_TRAVEL - RAMP_LENGTH) * CHORD / FREESTREAM_SPEED
        n_steps = round((ramp_time + cruise_time) / TIME_STEP_SIZE)
        motion = vpm.SmoothRampMotion(
            final_velocity=(-FREESTREAM_SPEED, 0.0, 0.0),
            acceleration_time=ramp_time,
        )
        freestream_velocity = [0.0, 0.0, 0.0]
        reference_velocity = (FREESTREAM_SPEED, 0.0, 0.0)
        geometry_angle = angle_of_attack
    else:
        n_steps = round(FINAL_TRAVEL * CHORD / FREESTREAM_SPEED / TIME_STEP_SIZE)
        angle = math.radians(angle_of_attack)
        reference_velocity = (
            FREESTREAM_SPEED * math.cos(angle),
            0.0,
            FREESTREAM_SPEED * math.sin(angle),
        )
        freestream_velocity = list(reference_velocity)
        motion = vpm.StaticMotion()
        geometry_angle = 0.0

    # The diffusion lattice covers the plate (chord from x = 0, span across y = 0) and its
    # whole wake: behind the moving plate, or downstream along the inclined wind
    rise = FINAL_TRAVEL * CHORD * math.sin(math.radians(angle_of_attack))
    if mode == "moving":
        domain = (-FINAL_TRAVEL * CHORD - 1.5, 3.0, -0.65 * SPAN, 0.65 * SPAN, -3.0, 3.0)
    else:
        domain = (-2.0, FINAL_TRAVEL * CHORD + 2.5, -0.65 * SPAN, 0.65 * SPAN,
                  min(rise, 0.0) - 2.5, max(rise, 0.0) + 2.5)

    surface_dir = TUTORIAL_DIR / "geometry" / "surfaces"
    surface_file = surface_dir / f"{name}.json"
    save_surface(
        create_flat_plate(
            chord=CHORD,
            span=SPAN,
            angle_of_attack_degrees=geometry_angle,
            n_chordwise_panels=CHORDWISE_PANELS,
            n_spanwise_panels=SPANWISE_PANELS,
        ),
        str(surface_file),
    )

    sample_steps = round(SAMPLE_INTERVAL_TIME / TIME_STEP_SIZE)
    vlm_setup = vpm.VLMConfig(
        surfaces=(vpm.VLMSurface(str(surface_file), kinematics=motion),),
        mesh=vpm.VLMMeshConfig.geometric(ratio=4.0, region="end"),
        density=DENSITY,
        kinematic_viscosity=KINEMATIC_VISCOSITY,
        freestream_velocity=reference_velocity,
    )
    backup_steps = round(BACKUP_INTERVAL_TIME / TIME_STEP_SIZE)
    frame_interval = FRAME_INTERVAL_TIME if name == ANIMATED_CASE else BACKUP_INTERVAL_TIME
    frame_steps = round(frame_interval / TIME_STEP_SIZE)
    case = vpm.VPMCase(
        name=name,
        directory=TUTORIAL_DIR,
        variant=name,
        numerics=vpm.Numerics(
            time_step_size=TIME_STEP_SIZE,
            vlm=vlm_setup,
            # Grid-based diffusion with the spectral-cusp LES on its lattice
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=PARTICLE_SPACING,
                padding=5,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=0.01 * FREESTREAM_SPEED / CHORD * PARTICLE_SPACING**3,
            ),
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            freestream_velocity=freestream_velocity,
            induction=vpm.FMMInduction(),
            stabilization=vpm.StabilizationConfig.bounded_domain(domain),
            domain_bounds=domain,
            max_n_particles=2_000_000,
        ),
        run=vpm.RunPlan(end_time=n_steps * TIME_STEP_SIZE),
        output=vpm.Output(schedule=vpm.EverySteps(frame_steps)),
        samplers=vpm.Samplers(
            samples=(vpm.FlowIntegralsSampler(schedule=vpm.EverySteps(sample_steps)),),
        ),
        backup=vpm.Backup(schedule=vpm.EverySteps(backup_steps)),
    )
    vpm.VPMSolver(case).run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("moving", "static"),
        default="moving",
        help="plate motion: 'moving' travels through still air, 'static' is fixed",
    )
    parser.add_argument("--angle", type=float, default=10.0, help="angle of attack [deg]")
    args = parser.parse_args()

    run(args.mode, args.angle)


if __name__ == "__main__":
    main()
