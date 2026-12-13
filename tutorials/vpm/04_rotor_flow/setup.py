#!/usr/bin/env python3
"""The NTNU "Blind Test" model turbine with lifting-surface blades and a particle wake (VLM--VPM).

The rotor, operating point, wake lattice, closure, spin-up, run length and wake samples are
those of the coupled rotor, ``tutorials/coupled_fvm_vpm/06_rotor_flow``, so the two flows can
be compared directly: here the blades are lifting surfaces (geometry/blade.py) and there they are
resolved by the FVM in a turning box. There is no nacelle here.

Usage:
    python setup.py                      # the run, from t = 0 or its latest backup
    python setup.py --end-time 0.1       # a short test
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

import openonda.vpm as vpm

CASE_DIR = Path(__file__).resolve().parent
CASE_NAME = "rotor"

# Operating point of Blind Test 1, as the coupled rotor
FREESTREAM_SPEED = 10.0  # m/s, along +x
TIP_SPEED_RATIO = 6.0
ROTOR_RADIUS = 0.447  # m, D = 0.894 m
DIAMETER = 2.0 * ROTOR_RADIUS
AIR_DENSITY = 1.2  # kg/m^3
KINEMATIC_VISCOSITY = 1.5e-5  # m^2/s
ANGULAR_VELOCITY = TIP_SPEED_RATIO * FREESTREAM_SPEED / ROTOR_RADIUS  # rad/s, 134.2
REVOLUTION = 2.0 * math.pi / ANGULAR_VELOCITY  # s, 0.0468
BLADE_AZIMUTHS = (0.0, 120.0, 240.0)  # degrees about +x; the rotor turns about -x

# Wake lattice and closure of the coupled rotor: 12 mm particles, grid-based diffusion with the
# spectral-cusp LES, solenoidal projection
PARTICLE_SPACING = 0.012  # m, D / 75
CORE_RADIUS_RATIO = 1.05
VORTICITY_FLOOR = 0.1  # 1/s, about 0.01 U/D: weak diffused particles are removed
# The tip moves 61 m/s: 2e-4 s sheds a wake row of 12 mm there, one particle spacing
TIME_STEP_SIZE = 2.0e-4  # s, 234 steps per revolution
SPIN_UP = 3.0 * REVOLUTION  # s, as the coupled rotor: the induction builds with the speed
END_TIME = 1.35  # s, 28.8 revolutions
STATISTICS_START = 0.95  # s, revolutions 20-28 as the coupled rotor

# Wake to 7 D, then an outflow fringe over 1.5 D, as the coupled rotor
VPM_DOMAIN = (-0.6, 8.5 * DIAMETER, -1.2, 1.2, -1.2, 1.2)  # m
OUTFLOW_FRINGE = 1.5 * DIAMETER  # m
PARTICLE_LIMIT = 8_000_000

# Output, as the coupled rotor where it has a counterpart
FIELD_INTERVAL = 2.4e-3  # s, 12 steps, 6.7 degrees of rotation
FIELD_START = END_TIME - 0.35  # s, the last 7.4 revolutions, 146 frames
WAKE_LINE_INTERVAL = 4.8e-4  # s, traverses at 1, 3, 5 and 6 D, 98 per revolution
WAKE_PLANE_INTERVAL = 2.0e-3  # s, planes at 1, 3, 5 and 6 D, 23 per revolution
WAKE_SAMPLE_START = 0.9  # s
INTEGRALS_INTERVAL = 9.6e-4  # s
BACKUP_INTERVAL = 0.024  # s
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
PLANE_SPACING = 0.006  # m, half the particle spacing
STREAMWISE_RADII = (("tip", 1.0), ("mid", 0.5))


def samplers():
    lines = vpm.EveryTime(WAKE_LINE_INTERVAL, start_time=WAKE_SAMPLE_START)
    planes = vpm.EveryTime(WAKE_PLANE_INTERVAL, start_time=WAKE_SAMPLE_START)
    out = [vpm.FlowIntegralsSampler(schedule=vpm.EveryTime(INTEGRALS_INTERVAL))]
    for station in WAKE_STATIONS:
        x = station * DIAMETER
        for name, direction in TRAVERSES.items():
            offset = TRAVERSE_HALF_LENGTH * np.asarray(direction)
            out.append(vpm.LineSampler(
                [x - offset[0], -offset[1], -offset[2]], [x + offset[0], offset[1], offset[2]],
                spacing=TRAVERSE_SPACING, include_derivatives=True,
                file_name=f"wake_x{station}D_{name}", schedule=lines,
            ))
        out.append(vpm.SurfaceSampler(
            point=[x, 0.0, 0.0], normal=[1, 0, 0],
            bounds=[-PLANE_HALF_WIDTH, PLANE_HALF_WIDTH, -PLANE_HALF_WIDTH, PLANE_HALF_WIDTH],
            spacing=PLANE_SPACING, file_name=f"wake_plane_x{station}D",
            include_derivatives=True, schedule=planes,
        ))
    for name, fraction in STREAMWISE_RADII:
        out.append(vpm.LineSampler(
            [0.0, fraction * ROTOR_RADIUS, 0.0], [6.0 * DIAMETER, fraction * ROTOR_RADIUS, 0.0],
            spacing=2.0 * TRAVERSE_SPACING, include_derivatives=True,
            file_name=f"streamwise_{name}", schedule=lines,
        ))
    return tuple(out)


def build_case(end_time: float = END_TIME, compute_device: str = "auto") -> vpm.VPMCase:
    blade_file = CASE_DIR / "geometry" / "blade.json"
    rotor_motion = vpm.RotatingMotion(
        angular_speed=-ANGULAR_VELOCITY, rotation_axis=(1.0, 0.0, 0.0), acceleration_time=SPIN_UP,
    )
    blades = vpm.VLMConfig(
        surfaces=tuple(
            vpm.VLMSurface(
                str(blade_file), name=f"blade_{index}", kinematics=rotor_motion,
                rotation_degrees=(azimuth, 0.0, 0.0), group_id=index,
            )
            for index, azimuth in enumerate(BLADE_AZIMUTHS)
        ),
        kinematic_viscosity=KINEMATIC_VISCOSITY,
        density=AIR_DENSITY,
    )
    h = PARTICLE_SPACING
    return vpm.VPMCase(
        name=CASE_NAME,
        directory=CASE_DIR,
        variant=CASE_NAME,
        numerics=vpm.Numerics(
            time_step_size=TIME_STEP_SIZE,
            compute_device=compute_device,
            vlm=blades,
            freestream_velocity=(FREESTREAM_SPEED, 0.0, 0.0),
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=h,
                padding=5.0,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * h**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                solenoidal_projection=True,
            ),
            # Eddy viscosity of the Kraichnan cusp on the diffusion lattice
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                VPM_DOMAIN, outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0)
            ),
            domain_bounds=VPM_DOMAIN,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=end_time, state_limit_action="stop"),
        output=vpm.Output(schedule=vpm.EveryTime(FIELD_INTERVAL, start_time=min(FIELD_START, end_time))),
        samplers=vpm.Samplers(samplers()),
        backup=vpm.Backup(schedule=vpm.EveryTime(BACKUP_INTERVAL)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end of the run [s]")
    parser.add_argument("--compute-device", default="auto", help="particle device: auto, cuda, vulkan, metal or cpu")
    arguments = parser.parse_args()
    vpm.VPMSolver(build_case(arguments.end_time, arguments.compute_device)).run()


if __name__ == "__main__":
    main()
