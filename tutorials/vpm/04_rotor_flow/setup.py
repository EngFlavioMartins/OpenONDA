#!/usr/bin/env python3
"""The NTNU "Blind Test" model turbine with lifting-surface blades and a particle wake.

The three-bladed rotor runs at its design point in a uniform stream along +x. Its blades are the
lifting surface of ``geometry/blade.py``; there is no nacelle and no tower. The rotor spins up over
three revolutions, and its wake is sampled where the wind-tunnel measurements were taken.

Usage:
    python setup.py                                        the run, or the rest of it from a backup
    python setup.py --end-time 0.01 --compute-device cpu   a short test
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

import openonda.vpm as vpm

CASE_DIR = Path(__file__).resolve().parent
CASE_NAME = "rotor"

# Operating point
FREESTREAM_SPEED = 10.0  # m/s, along +x
TIP_SPEED_RATIO = 6.0
ROTOR_RADIUS = 0.447  # m
DIAMETER = 2.0 * ROTOR_RADIUS
AIR_DENSITY = 1.2  # kg/m^3
KINEMATIC_VISCOSITY = 1.5e-5  # m^2/s
ANGULAR_VELOCITY = TIP_SPEED_RATIO * FREESTREAM_SPEED / ROTOR_RADIUS  # rad/s, 134.2
REVOLUTION = 2.0 * math.pi / ANGULAR_VELOCITY  # s, 0.0468
BLADE_AZIMUTHS = (0.0, 120.0, 240.0)  # degrees about +x; the rotor turns about -x

# Time and wake
PARTICLE_SPACING = 0.012  # m, D / 75
CORE_RADIUS_RATIO = 1.05  # of the particle spacing
VORTICITY_FLOOR = 0.1  # 1/s, about 0.01 U/D; weaker diffused particles are removed
TIME_STEP_SIZE = 2.0e-4  # s, 234 per revolution; the tip sheds a row of one particle spacing
SPIN_UP = 3.0 * REVOLUTION  # s, so that the induction builds with the speed
END_TIME = 1.35  # s, 28.8 revolutions
PARTICLE_LIMIT = 8_000_000
# Wake to 7 D, then a fringe of 1.5 D that absorbs it
DOMAIN = (-0.6, 8.5 * DIAMETER, -1.2, 1.2, -1.2, 1.2)  # m
OUTFLOW_FRINGE = 1.5 * DIAMETER  # m

# Output
STATISTICS_START = 0.95  # s, for the mean loads: revolutions 20 to 28
FIELD_INTERVAL = 2.4e-3  # s, 6.7 degrees of rotation
FIELD_START = END_TIME - 0.35  # s, the last 7.4 revolutions
BACKUP_INTERVAL = 0.024  # s
INTEGRALS_INTERVAL = 9.6e-4  # s
WAKE_SAMPLE_START = 0.9  # s
WAKE_LINE_INTERVAL = 4.8e-4  # s, 98 per revolution
WAKE_PLANE_INTERVAL = 2.0e-3  # s, 23 per revolution
WAKE_STATIONS = (1, 3, 5, 6)  # x / D
TRAVERSES = {
    "horizontal": (0.0, 1.0, 0.0),
    "vertical": (0.0, 0.0, 1.0),
    "diagonal": (0.0, math.sqrt(0.5), math.sqrt(0.5)),
    "antidiagonal": (0.0, math.sqrt(0.5), -math.sqrt(0.5)),
}
TRAVERSE_HALF_LENGTH = DIAMETER  # m
TRAVERSE_SPACING = 0.004  # m
PLANE_HALF_WIDTH = 0.7  # m
PLANE_SPACING = 0.5 * PARTICLE_SPACING  # m
STREAMWISE_RADII = {"tip": 1.0, "mid": 0.5}  # r / R


def wake_line(name: str, start: list[float], end: list[float], spacing: float) -> vpm.LineSampler:
    """Return a sampled line through the wake; its ends and the spacing are in m."""
    return vpm.LineSampler(
        start,
        end,
        spacing=spacing,
        include_derivatives=True,
        file_name=name,
        schedule=vpm.EveryTime(WAKE_LINE_INTERVAL, start_time=WAKE_SAMPLE_START),
    )


def wake_plane(station: int) -> vpm.SurfaceSampler:
    """Return a sampled plane across the wake, ``station`` diameters behind the rotor."""
    half = PLANE_HALF_WIDTH
    return vpm.SurfaceSampler(
        point=[station * DIAMETER, 0.0, 0.0],
        normal=[1, 0, 0],
        bounds=[-half, half, -half, half],
        spacing=PLANE_SPACING,
        file_name=f"wake_plane_x{station}D",
        include_derivatives=True,
        schedule=vpm.EveryTime(WAKE_PLANE_INTERVAL, start_time=WAKE_SAMPLE_START),
    )


def samplers() -> tuple[vpm.FlowIntegralsSampler | vpm.LineSampler | vpm.SurfaceSampler, ...]:
    """Return the flow integrals, the traverses and planes of the wake and its streamwise lines."""
    result = [vpm.FlowIntegralsSampler(schedule=vpm.EveryTime(INTEGRALS_INTERVAL))]
    for station in WAKE_STATIONS:
        x = station * DIAMETER
        for name, direction in TRAVERSES.items():
            _, y, z = TRAVERSE_HALF_LENGTH * np.asarray(direction)
            result.append(
                wake_line(f"wake_x{station}D_{name}", [x, -y, -z], [x, y, z], TRAVERSE_SPACING)
            )
        result.append(wake_plane(station))
    for name, fraction in STREAMWISE_RADII.items():
        y = fraction * ROTOR_RADIUS
        end = [WAKE_STATIONS[-1] * DIAMETER, y, 0.0]
        result.append(wake_line(f"streamwise_{name}", [0.0, y, 0.0], end, 2.0 * TRAVERSE_SPACING))
    return tuple(result)


def lifting_surfaces() -> vpm.VLMConfig:
    """Return the three blades, which turn about -x."""
    rotation = vpm.RotatingMotion(
        angular_speed=-ANGULAR_VELOCITY,
        rotation_axis=(1.0, 0.0, 0.0),
        acceleration_time=SPIN_UP,
    )
    return vpm.VLMConfig(
        surfaces=tuple(
            vpm.VLMSurface(
                str(CASE_DIR / "geometry" / "blade.json"),
                name=f"blade_{index}",
                kinematics=rotation,
                rotation_degrees=(azimuth, 0.0, 0.0),
                group_id=index,
            )
            for index, azimuth in enumerate(BLADE_AZIMUTHS)
        ),
        kinematic_viscosity=KINEMATIC_VISCOSITY,
        density=AIR_DENSITY,
    )


def build_case(end_time: float = END_TIME, compute_device: str = "auto") -> vpm.VPMCase:
    """Return the case up to a time in s."""
    frames = vpm.EveryTime(FIELD_INTERVAL, start_time=min(FIELD_START, end_time))
    return vpm.VPMCase(
        name=CASE_NAME,
        directory=CASE_DIR,
        variant=CASE_NAME,
        numerics=vpm.Numerics(
            time_step_size=TIME_STEP_SIZE,
            compute_device=compute_device,
            vlm=lifting_surfaces(),
            freestream_velocity=(FREESTREAM_SPEED, 0.0, 0.0),
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=PARTICLE_SPACING,
                padding=5.0,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * PARTICLE_SPACING**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                solenoidal_projection=True,
            ),
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                DOMAIN, outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0)
            ),
            domain_bounds=DOMAIN,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=end_time, state_limit_action="stop"),
        output=vpm.Output(schedule=frames),
        samplers=vpm.Samplers(samplers()),
        backup=vpm.Backup(schedule=vpm.EveryTime(BACKUP_INTERVAL)),
    )


def main() -> None:
    """Run the rotor."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end of the run [s]")
    parser.add_argument("--compute-device", default="auto", help="auto, cuda, vulkan, metal or cpu")
    arguments = parser.parse_args()
    vpm.VPMSolver(build_case(arguments.end_time, arguments.compute_device)).run()


if __name__ == "__main__":
    main()
