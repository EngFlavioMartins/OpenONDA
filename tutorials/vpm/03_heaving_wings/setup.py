#!/usr/bin/env python3
"""Two flapping wings in tandem: wake recapture by the hind wing (VLM--VPM).

Two rectangular wings of aspect ratio 4, one behind the other, heave and pitch with the
kinematics of Lagopoulos, Weymouth & Ganapathisubramani (2023, Flow 3, E1): heave amplitude one
chord, pitch about the quarter chord 90 degrees ahead of the heave, Strouhal number 0.4 and an
effective incidence of 20 degrees at mid-stroke, 2 chords between the trailing edge of the fore
wing and the leading edge of the hind wing. The phase between the two wings sets how the hind
wing meets the wake of the fore wing: weaving between its vortices or striking them
(Muscutt, Weymouth & Ganapathisubramani 2017, J. Fluid Mech.).

Cases (one per run):
    single       the fore wing alone, the reference
    in_phase     the hind wing in phase with the fore wing (phase 0: the largest gain of the hind wing)
    anti_phase   the hind wing half a cycle behind (phase pi: the smallest)

Usage:
    python setup.py in_phase
    python setup.py single --end-time 2.5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import openonda.vpm as vpm

from geometry.generate_surface import create_delta_wing, save_surface

CASE_DIR = Path(__file__).resolve().parent
CASES = {"single": None, "in_phase": 0.0, "anti_phase": np.pi}

# Wings: rectangular, chord c, span 4 c, flat (the NACA 0016 of the reference is thin-wing here)
CHORD = 0.25  # m
HALF_SPAN = 2.0 * CHORD  # m, aspect ratio 4
CHORDWISE_PANELS = 8
SPANWISE_PANELS = 18  # per half wing, clustered towards the tip
GAP = 2.0 * CHORD  # m, trailing edge of the fore wing to leading edge of the hind wing
PITCH_PIVOT = 0.25 * CHORD  # m behind the leading edge

# Flow: Re_c = U c / nu = 8500, as the reference
FREESTREAM_SPEED = 1.0  # m/s, towards -x
REYNOLDS_NUMBER = 8500.0
KINEMATIC_VISCOSITY = FREESTREAM_SPEED * CHORD / REYNOLDS_NUMBER  # m^2/s
DENSITY = 1000.0  # kg/m^3, water as the reference

# Kinematics of the reference: h = h0 sin(wt), theta = theta0 sin(wt + 90 deg)
HEAVE_AMPLITUDE = CHORD  # m
STROUHAL_NUMBER = 0.4  # 2 f h0 / U
FREQUENCY = STROUHAL_NUMBER * FREESTREAM_SPEED / (2.0 * HEAVE_AMPLITUDE)  # Hz, 0.8
ANGULAR_FREQUENCY = 2.0 * np.pi * FREQUENCY
EFFECTIVE_INCIDENCE = np.radians(20.0)  # at mid-stroke
PITCH_AMPLITUDE = np.arctan(HEAVE_AMPLITUDE * ANGULAR_FREQUENCY / FREESTREAM_SPEED) - EFFECTIVE_INCIDENCE  # 31.5 deg

# Wake: grid-based diffusion with the spectral-cusp LES
PARTICLE_SPACING = 0.02  # m, c / 12.5
TIME_STEP_SIZE = 0.0125  # s, 100 per cycle; the wake row stays below one spacing at peak heave speed
CYCLES = 12
END_TIME = CYCLES / FREQUENCY  # s, 15
STATISTICS_CYCLES = 6  # the last six cycles
PARTICLE_LIMIT = 4_000_000
# Domain: 24 chords of wake behind the hind wing, then an outflow fringe over 6 chords
DOMAIN = (-7.5, 1.5, -1.0, 1.0, -0.9, 0.9)  # m
OUTFLOW_FRINGE = 1.5  # m

FRAME_INTERVAL = 0.025  # s, 50 per cycle, for a smooth video
PLANE_INTERVAL = 0.025  # s
INTEGRALS_INTERVAL = 0.125  # s
BACKUP_INTERVAL = 1.25  # s, every cycle
WAKE_PLANES = (1, 4, 8)  # chords behind the trailing edge of the hind wing


def heave_velocity(phase: float):
    def velocity(time: float) -> np.ndarray:
        return np.array([0.0, 0.0, HEAVE_AMPLITUDE * ANGULAR_FREQUENCY * np.cos(ANGULAR_FREQUENCY * time + phase)])

    return velocity


def pitch_velocity(phase: float):
    # theta = theta0 sin(wt + phase + pi/2) about -y (the wings are turned 180 degrees about z):
    # the nose turns down while the wing rises, so the pitch takes back part of the heave incidence
    def angular_velocity(time: float) -> np.ndarray:
        rate = -PITCH_AMPLITUDE * ANGULAR_FREQUENCY * np.sin(ANGULAR_FREQUENCY * time + phase)
        return np.array([0.0, -rate, 0.0])

    return angular_velocity


def write_surface() -> Path:
    surface_file = CASE_DIR / "geometry" / "wing_surface.json"
    save_surface(
        create_delta_wing(
            root_chord=CHORD, tip_chord=CHORD, half_span=HALF_SPAN, sweep_angle_degrees=0.0,
            angle_of_attack_degrees=0.0, n_chordwise_panels=CHORDWISE_PANELS,
            n_spanwise_panels=SPANWISE_PANELS,
        ),
        str(surface_file),
    )
    return surface_file


def build_case(case: str, end_time: float = END_TIME, compute_device: str = "auto") -> vpm.VPMCase:
    surface_file = write_surface()
    # The hind wing's pivot at x = 0; the fore wing one chord plus the gap upstream (+x)
    wings = [("fore_wing", CHORD + GAP, 0.0)]
    if CASES[case] is not None:
        wings.append(("hind_wing", 0.0, -CASES[case]))
    vlm_setup = vpm.VLMConfig(
        surfaces=tuple(
            vpm.VLMSurface(
                str(surface_file),
                name=name,
                kinematics=vpm.ManeuverMotion(
                    velocity_function=heave_velocity(phase),
                    angular_velocity_function=pitch_velocity(phase),
                    rotation_centre=(x + PITCH_PIVOT, 0.0, 0.0),
                ),
                translation=(x, 0.0, 0.0),
                rotation_degrees=(0.0, 0.0, 180.0),
                rotation_centre=(PITCH_PIVOT, 0.0, 0.0),
                group_id=index,
            )
            for index, (name, x, phase) in enumerate(wings)
        ),
        mesh=vpm.VLMMeshConfig.geometric(ratio=3.0, region="end"),
        kinematic_viscosity=KINEMATIC_VISCOSITY,
        density=DENSITY,
    )
    # Trailing edge of the hind wing (or of the fore wing alone) at rest
    trailing_edge = 2.0 * PITCH_PIVOT - CHORD + (0.0 if len(wings) == 2 else CHORD + GAP)
    planes = tuple(
        vpm.SurfaceSampler(
            point=[trailing_edge - distance * CHORD, 0.0, 0.0],
            normal=[1, 0, 0],
            bounds=[DOMAIN[2], DOMAIN[3], DOMAIN[4], DOMAIN[5]],
            spacing=0.5 * PARTICLE_SPACING,
            file_name=f"wake_{distance}c",
            include_derivatives=True,
            schedule=vpm.EveryTime(PLANE_INTERVAL),
        )
        for distance in WAKE_PLANES
    )
    h = PARTICLE_SPACING
    return vpm.VPMCase(
        name="heaving_wings",
        directory=CASE_DIR,
        variant=case,
        numerics=vpm.Numerics(
            time_step_size=TIME_STEP_SIZE,
            compute_device=compute_device,
            vlm=vlm_setup,
            freestream_velocity=[-FREESTREAM_SPEED, 0.0, 0.0],
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=h,
                padding=5.0,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=0.01 * FREESTREAM_SPEED / CHORD * h**3,
                solenoidal_projection=True,
            ),
            # Eddy viscosity of the Kraichnan cusp on the diffusion lattice
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                DOMAIN, outflow_fringe_depth=(OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0, 0.0)
            ),
            domain_bounds=DOMAIN,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=end_time, state_limit_action="stop"),
        output=vpm.Output(schedule=vpm.EveryTime(FRAME_INTERVAL)),
        samplers=vpm.Samplers(
            samples=(vpm.FlowIntegralsSampler(schedule=vpm.EveryTime(INTEGRALS_INTERVAL)), *planes),
        ),
        backup=vpm.Backup(schedule=vpm.EveryTime(BACKUP_INTERVAL)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", choices=tuple(CASES), nargs="?", default="in_phase")
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end of the run [s]")
    parser.add_argument("--compute-device", default="auto", help="particle device: auto, cuda, vulkan, metal or cpu")
    arguments = parser.parse_args()
    vpm.VPMSolver(build_case(arguments.case, arguments.end_time, arguments.compute_device)).run()


if __name__ == "__main__":
    main()
