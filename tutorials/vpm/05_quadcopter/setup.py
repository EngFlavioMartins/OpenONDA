#!/usr/bin/env python3
"""Wakes of a quadcopter in climb, with lifting-surface blades.

Four two-bladed rotors, neighbours turning in opposite senses, climb at constant speed. In the frame
of the vehicle the air flows towards -z. The blade forces, the shaft power and the velocity in
two planes below the rotors are sampled.

``vpm.FMMInduction(stretching_scheme=...)`` takes "direct", "mixed" or "transposed" stretching.

Usage:
    python setup.py                                         the run, or the rest of it from a backup
    python setup.py --end-time 0.002 --compute-device cpu   a short test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import openonda.vpm as vpm
from openonda.vpm.vlm.geometry import save_surface

from geometry.blade import rotor_blade

CASE_DIR = Path(__file__).resolve().parent
CASE_NAME = "quadcopter"

# Rotors
ANGULAR_VELOCITY = 4000.0 * 2.0 * np.pi / 60.0  # rad/s, 4000 revolutions per minute
HUB_RADIUS, TIP_RADIUS = 0.03, 0.15  # m
CHORDS = (0.025, 0.015)  # m, at hub and tip
PITCHES = (28.0, 12.0)  # degrees, at hub and tip
CHORDWISE_PANELS = 4
SPANWISE_PANELS = 12
NUMBER_OF_BLADES = 2
ARM_LENGTH = 0.18  # m, x and y of the rotor centres
# Rotor centre over the arm length and sense of rotation about +z
ROTORS = {
    "rotor_0": ((1.0, 1.0), 1.0),
    "rotor_1": ((-1.0, 1.0), -1.0),
    "rotor_2": ((-1.0, -1.0), 1.0),
    "rotor_3": ((1.0, -1.0), -1.0),
}

# Flow
CLIMB_SPEED = 5.0  # m/s
AIR_DENSITY = 1.225  # kg/m^3
KINEMATIC_VISCOSITY = 1.5e-5  # m^2/s

# Time and wake
STEPS_PER_REVOLUTION = 72  # of 5 degrees
TIME_STEP_SIZE = np.deg2rad(360.0 / STEPS_PER_REVOLUTION) / ANGULAR_VELOCITY  # s
REVOLUTIONS = 20
END_TIME = REVOLUTIONS * STEPS_PER_REVOLUTION * TIME_STEP_SIZE  # s, 0.3
PARTICLE_SPACING = 0.01  # m, 15 per tip radius
VORTICITY_FLOOR = 0.01 * ANGULAR_VELOCITY  # 1/s, weaker diffused particles are removed
PARTICLE_LIMIT = 6_000_000
# The wake leaves through a fringe below the rotors that absorbs it
DOMAIN = (-0.6, 0.6, -0.6, 0.6, -1.6, 0.25)  # m
OUTFLOW_FRINGE = 0.4  # m

# Output, in time steps
FRAME_STEPS = 12  # six frames per revolution
INTEGRAL_STEPS = STEPS_PER_REVOLUTION
BACKUP_STEPS = 2 * STEPS_PER_REVOLUTION
WAKE_PLANES = {"sampled_zplane": -0.35, "sampled_zplane_deep": -0.70}  # m, height
PLANE_HALF_WIDTH = 0.4  # m
PLANE_SPACING = 0.0075  # m


def write_blades() -> dict[float, Path]:
    """Write the two mirrored blades and return their files by the sense of rotation."""
    files = {
        1.0: CASE_DIR / "geometry" / "blade_ccw.json",
        -1.0: CASE_DIR / "geometry" / "blade_cw.json",
    }
    for sense, path in files.items():
        blade = rotor_blade(
            (HUB_RADIUS, TIP_RADIUS),
            CHORDS,
            PITCHES,
            CHORDWISE_PANELS,
            SPANWISE_PANELS,
            clockwise=sense < 0.0,
        )
        save_surface(blade, path)
    return files


def lifting_surfaces() -> vpm.VLMConfig:
    """Return the blades of the four rotors; the wake of rotor ``n`` has the group ``n + 1``."""
    files = write_blades()
    surfaces = []
    for group, (name, (corner, sense)) in enumerate(ROTORS.items(), start=1):
        centre = (ARM_LENGTH * corner[0], ARM_LENGTH * corner[1], 0.0)
        for blade in range(NUMBER_OF_BLADES):
            surfaces.append(
                vpm.VLMSurface(
                    str(files[sense]),
                    name=f"{name}_blade_{blade}",
                    kinematics=vpm.RotatingMotion(
                        angular_speed=ANGULAR_VELOCITY * sense,
                        rotation_axis=(0.0, 0.0, 1.0),
                        rotation_centre=centre,
                    ),
                    translation=centre,
                    rotation_degrees=(0.0, 0.0, 360.0 / NUMBER_OF_BLADES * blade),
                    group_id=group,
                )
            )
    return vpm.VLMConfig(
        surfaces=tuple(surfaces),
        kinematic_viscosity=KINEMATIC_VISCOSITY,
        density=AIR_DENSITY,
        force=vpm.ForceConfig.kutta_joukowski(unsteady=False),
    )


def wake_plane(name: str, height: float) -> vpm.SurfaceSampler:
    """Return a sampled horizontal plane at a height in m."""
    half = PLANE_HALF_WIDTH
    return vpm.SurfaceSampler(
        point=[0.0, 0.0, height],
        normal=[0.0, 0.0, 1.0],
        bounds=[-half, half, -half, half],
        spacing=PLANE_SPACING,
        file_name=name,
        schedule=vpm.EverySteps(FRAME_STEPS),
    )


def build_case(end_time: float = END_TIME, compute_device: str = "auto") -> vpm.VPMCase:
    """Return the case up to a time in s."""
    flow_integrals = vpm.FlowIntegralsSampler(schedule=vpm.EverySteps(INTEGRAL_STEPS))
    planes = (wake_plane(name, height) for name, height in WAKE_PLANES.items())
    return vpm.VPMCase(
        name=CASE_NAME,
        directory=CASE_DIR,
        variant=CASE_NAME,
        numerics=vpm.Numerics(
            time_step_size=TIME_STEP_SIZE,
            compute_device=compute_device,
            vlm=lifting_surfaces(),
            integrator=vpm.RK2(),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=PARTICLE_SPACING,
                padding=5.0,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * PARTICLE_SPACING**3,
                solenoidal_projection=True,
            ),
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            induction=vpm.FMMInduction(),
            freestream_velocity=[0.0, 0.0, -CLIMB_SPEED],
            stabilization=vpm.StabilizationConfig.bounded_domain(
                DOMAIN, outflow_fringe_depth=(0.0, 0.0, 0.0, 0.0, OUTFLOW_FRINGE, 0.0)
            ),
            domain_bounds=DOMAIN,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=end_time, state_limit_action="stop"),
        output=vpm.Output(schedule=vpm.EverySteps(FRAME_STEPS)),
        samplers=vpm.Samplers(samples=(flow_integrals, *planes)),
        backup=vpm.Backup(schedule=vpm.EverySteps(BACKUP_STEPS)),
    )


def main() -> None:
    """Run the quadcopter."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end of the run [s]")
    parser.add_argument("--compute-device", default="auto", help="auto, cuda, vulkan, metal or cpu")
    arguments = parser.parse_args()
    vpm.VPMSolver(build_case(arguments.end_time, arguments.compute_device)).run()


if __name__ == "__main__":
    main()
