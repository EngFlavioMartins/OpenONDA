#!/usr/bin/env python3
"""Coupled FVM-VPM flow past a wing that starts to revolve in still fluid, at Re = 1500.

A flat plate of aspect ratio 3 at an angle of attack of 45 degrees revolves about a vertical axis,
the wing of the simulations and experiments of Chen, Wu and Cheng (2020), Aerosp. Sci. Technol. 97,
105589. Its angular speed grows linearly from rest over a travel of ``--acceleration-distance``
chords at the radius of gyration, then stays constant; the acceleration fades out over a short time
instead of ending in one step. The FVM box and its mesh turn with the wing; the vortex particles
carry the starting vortex, the tip vortex and the wake in the inertial frame.
Both solvers are LES: the FVM with the WALE model, the particles with the spectral eddy viscosity
of the Kraichnan cusp.
"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm

from geometry.wing_surface import wing_corners, write_wing_stl

CASE_DIR = Path(__file__).resolve().parent

# Wing of Chen et al. (2020), in chords
CHORD = 1.0  # m
SPAN = 3.0  # m
ROOT_RADIUS = 0.9  # m, root cut-off from the axis of revolution
THICKNESS = 0.03  # m
ANGLE_OF_ATTACK = 45.0  # degrees
# Radius of gyration, sqrt(integral of r^2 dr / b) = 2.551 c
GYRATION_RADIUS = math.sqrt(((ROOT_RADIUS + SPAN) ** 3 - ROOT_RADIUS**3) / (3.0 * SPAN))  # m

# Flow: the reference speed is that of the radius of gyration at constant revolution
REFERENCE_SPEED = 1.0  # m/s
REYNOLDS_NUMBER = 1500.0  # at the radius of gyration, on the chord
DENSITY = 1.0  # kg/m^3
KINEMATIC_VISCOSITY = REFERENCE_SPEED * CHORD / REYNOLDS_NUMBER  # m^2/s
ANGULAR_SPEED = REFERENCE_SPEED / GYRATION_RADIUS  # rad/s
STILL_FLUID = (0.0, 0.0, 0.0)  # m/s
ACCELERATION_DISTANCE = 1.0  # chords of travel at the radius of gyration until constant speed
# Half the time over which the acceleration fades to zero, centred on the end of the ramp. Fitted to
# the published lift, whose added-mass part fades between 0.9 and 1.1 chords of travel.
RAMP_ROUNDING = 0.1  # s
TRAVEL = 6.0  # chords of travel at the radius of gyration, 135 degrees: the wing stays off its wake

# Resolution: the particle spacing equals the cell size on the coupling faces
CELL_SIZE = 0.06  # m
# Three octree levels finer: four cells across the plate and about eight across the boundary layer
# 5 c / sqrt(Re) (the wall shell grades 2:1).
WING_CELL_SIZE = 0.0075  # m
VORTEX_CELL_SIZE = 0.03  # m, over the leading-edge vortex and the near tip vortex
VORTEX_MARGINS = ((0.24, 0.24), (0.60, 0.18), (0.18, 0.60))  # m, round the wing in x, y and z

# FVM box in the frame of the wing at rest: each face lies the transfer layout (inset and blend)
# plus a clearance outside the wing, the largest behind the trailing edge and above the suction side
TRANSFER_LAYOUT = 14.75  # particle spacings from the outer FVM boundary to the replacement region
CLEARANCE = ((0.42, 0.42), (0.96, 0.36), (0.36, 0.66))  # m, below and above the wing in x, y and z

FVM_TIME_STEP = 0.0025  # s, wall Courant number about 0.5 at the tip speed of 1.53 m/s
# Per particle step: coupling interval 0.0125 s. The tip then moves 0.0135 m normal to the plate,
# less than half its thickness, so a particle that it overtakes stays on its side of the plate.
FVM_SUBSTEPS = 5
COUPLING_TOLERANCE = 3.0e-5  # residual of the boundary data that ends the coupling iterations
FVM_OUTER_CORRECTORS = 3  # converge the steps of the turning mesh
FVM_CORES = 24

# Particles in the inertial frame; the domain holds the turning box at every angle
VPM_DOMAIN = (-6.6, 6.6, -6.6, 6.6, -4.2, 3.0)  # m
VORTICITY_FLOOR = 0.03  # 1/s, remove weak diffused particles
CORE_RADIUS_RATIO = 1.05
PARTICLE_LIMIT = 2_400_000  # a wake that fills the particle domain; GPU memory grows with it

# Output; the forces and the motion are written every coupling interval
FIELD_SUBSTEPS = 2  # coupling intervals between FVM and particle fields, 280 frames in 7 s
BACKUP_INTERVAL = 0.5  # s
INTEGRALS_INTERVAL = 0.1  # s, particle integrals


@dataclass(frozen=True)
class LinearSpinUp(fvm.RotatingMotion):
    """A revolution whose angular speed grows linearly from rest over ``acceleration_time``.

    The acceleration is constant until ``acceleration_time - rounding`` and falls linearly to zero
    at ``acceleration_time + rounding`` (s); zero ends it in one step. The final speed is the same.
    """

    rounding: float = 0.0

    def _phases(self, time: float) -> tuple[float, float, float]:
        """Return the time in s at constant acceleration, in its fade-out and at constant speed."""
        start = self.acceleration_time - self.rounding
        ramp = min(max(time, 0.0), start)
        fade = min(max(time - start, 0.0), 2.0 * self.rounding)
        return ramp, fade, max(time - start - 2.0 * self.rounding, 0.0)

    def get_angular_velocity(self, time: float) -> np.ndarray:
        """Return the angular velocity in rad/s at ``time`` in s."""
        ramp, fade, _ = self._phases(time)
        lost = fade**2 / (4.0 * self.rounding) if fade else 0.0
        speed = self.angular_speed * (ramp + fade - lost) / self.acceleration_time
        return speed * np.asarray(self.rotation_axis, dtype=np.float64)

    def rotation_angle(self, time: float) -> float:
        """Return the angle in rad turned until ``time`` in s."""
        ramp, fade, after = self._phases(time)
        lost = fade**3 / (12.0 * self.rounding) if fade else 0.0
        turned = 0.5 * ramp**2 + ramp * fade + 0.5 * fade**2 - lost
        return self.angular_speed * (turned / self.acceleration_time + after)


def acceleration_time(acceleration_distance: float) -> float:
    """Return the duration in s of the spin-up over a travel in chords."""
    return 2.0 * acceleration_distance * CHORD / REFERENCE_SPEED


def variant_name(
    acceleration_distance: float = ACCELERATION_DISTANCE,
    abrupt_ramp: bool = False,
    fvm_substeps: int = FVM_SUBSTEPS,
) -> str:
    """Return the folder of a run in solution/ and samples/."""
    ramp = "" if abrupt_ramp else "_rounded"
    steps = "" if fvm_substeps == FVM_SUBSTEPS else f"_substeps_{fvm_substeps}"
    return f"acceleration_{acceleration_distance:g}c{ramp}{steps}"


def wing_bounds() -> tuple[np.ndarray, np.ndarray]:
    """Return the lower and upper corner in m of the box round the wing at rest."""
    corners = wing_corners(CHORD, SPAN, ROOT_RADIUS, THICKNESS, ANGLE_OF_ATTACK).reshape(-1, 3)
    return corners.min(axis=0), corners.max(axis=0)


def padded_bounds(
    margins: np.ndarray | tuple[tuple[float, float], ...], cell: float
) -> tuple[float, ...]:
    """Return the box round the wing at rest, widened and put outward on the lattice of ``cell``.

    ``margins`` holds the distances in m below and above the wing in x, y and z.
    """
    lower, upper = wing_bounds()
    margins = np.asarray(margins)
    lower = np.floor((lower - margins[:, 0]) / cell + 1.0e-9) * cell
    upper = np.ceil((upper + margins[:, 1]) / cell - 1.0e-9) * cell
    return tuple(float(value) for pair in zip(lower, upper, strict=True) for value in pair)


def box_bounds() -> tuple[float, ...]:
    """Return the bounds in m of the FVM box in the frame of the wing at rest."""
    return padded_bounds(np.asarray(CLEARANCE) + TRANSFER_LAYOUT * CELL_SIZE, CELL_SIZE)


def wing_mesh() -> msh.CartesianMesher:
    """Return the mesher of the box round the wing."""
    path = write_wing_stl(
        CASE_DIR / "geometry/wing.stl", CHORD, SPAN, ROOT_RADIUS, THICKNESS, ANGLE_OF_ATTACK
    )
    vortex = padded_bounds(VORTEX_MARGINS, VORTEX_CELL_SIZE)
    return msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=box_bounds(), patches=msh.BoxPatches.coupled("numericalBoundary")
        ),
        surfaces=(msh.STLSurface(path, patch="wing"),),
        max_cell_size=CELL_SIZE,
        # The exact lattice is anchored at the finest size; the interface keeps CELL_SIZE cells
        cell_size_anchor=WING_CELL_SIZE,
        refinements=(msh.BoxRefinement("vortex", vortex, VORTEX_CELL_SIZE),),
        patch_refinements=(msh.PatchRefinement("wing", WING_CELL_SIZE),),
    )


def flow_case(options: argparse.Namespace) -> fvm.FVMCase:
    """Return the FVM case of the flow round the wing, on the mesh that turns with it."""
    every_interval = fvm.EveryTime(options.fvm_substeps * FVM_TIME_STEP)
    return fvm.FVMCase(
        name="coupled_revolving_wing",
        directory=CASE_DIR,
        variant=variant_name(
            options.acceleration_distance, options.abrupt_ramp, options.fvm_substeps
        ),
        numerics=fvm.Numerics(
            time_step_size=FVM_TIME_STEP,
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=KINEMATIC_VISCOSITY),
            schemes=fvm.DiscretizationConfig(
                convection_scheme="linear_upwind", gradient_scheme="gauss", time_scheme="backward"
            ),
            linear=fvm.LinearSolverConfig(
                pressure_solver="amg", pressure_tolerance=1.0e-7, pressure_relative_tolerance=0.005
            ),
            pimple=fvm.PimpleConfig(
                n_outer_correctors=FVM_OUTER_CORRECTORS,
                velocity_relaxation=0.7,
                pressure_relaxation=0.3,
            ),
            turbulence=fvm.TurbulenceConfig.wale(),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=STILL_FLUID),
        run=fvm.RunPlan(end_time=options.end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(options.field_interval), compression="lz4", ghost_layers=0
        ),
        samplers=fvm.Samplers(
            (
                # Force on the wing and its moment about the axis of revolution
                fvm.ForceSampler(
                    patch_names=["wing"],
                    reference_velocity=REFERENCE_SPEED,
                    reference_area=CHORD * SPAN,
                    reference_length=CHORD,
                    moment_centre=(0.0, 0.0, 0.0),
                    schedule=every_interval,
                ),
                fvm.MotionSampler(schedule=every_interval),
            )
        ),
        logging=fvm.LoggingConfig(console=False),
        mesh=wing_mesh(),
        boundaries=(
            # Particles supply the normal velocity and the normal derivative of tangential velocity
            fvm.BoundaryConfig(
                name="numericalBoundary",
                velocity_value=STILL_FLUID,
                pressure_type="fixed_flux_pressure",
            ),
            # A wall on the turning mesh turns with it
            fvm.BoundaryConfig.wall("wing"),
        ),
        # About +z: the wing on the +x side moves towards +y, leading edge first
        mesh_motion=fvm.MeshMotion(
            LinearSpinUp(
                angular_speed=ANGULAR_SPEED,
                rotation_axis=(0.0, 0.0, 1.0),
                acceleration_time=acceleration_time(options.acceleration_distance),
                rounding=0.0 if options.abrupt_ramp else RAMP_ROUNDING,
            )
        ),
        cores=options.cores,
    )


def particle_case(options: argparse.Namespace) -> vpm.VPMCase:
    """Return the particle case of the wake, in the inertial frame."""
    return vpm.VPMCase(
        name="coupled_revolving_wing",
        directory=CASE_DIR,
        variant=variant_name(
            options.acceleration_distance, options.abrupt_ramp, options.fvm_substeps
        ),
        numerics=vpm.Numerics(
            time_step_size=options.fvm_substeps * FVM_TIME_STEP,
            compute_device=options.compute_device,
            freestream_velocity=STILL_FLUID,
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=CELL_SIZE,
                padding=5.0,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * CELL_SIZE**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                # Removes the divergent part that remeshing leaves in the lattice vorticity
                solenoidal_projection=True,
            ),
            # Eddy viscosity of the Kraichnan cusp on the diffusion lattice
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(VPM_DOMAIN),
            domain_bounds=VPM_DOMAIN,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=options.end_time),
        output=vpm.Output(schedule=vpm.EveryTime(options.field_interval)),
        samplers=vpm.Samplers(
            (vpm.FlowIntegralsSampler(schedule=vpm.EveryTime(INTEGRALS_INTERVAL)),)
        ),
        logging=vpm.LoggingConfig(console=False),
    )


def coupling_settings() -> coupler.CouplerConfig:
    """Return how the particles and the FVM box exchange vorticity and boundary data."""
    return coupler.CouplerConfig(
        freestream_velocity=STILL_FLUID,
        normal_velocity_tolerance=COUPLING_TOLERANCE,
        normal_gradient_tolerance=COUPLING_TOLERANCE,
        backup=coupler.Backup(schedule=coupler.EveryTime(BACKUP_INTERVAL)),
    )


def parse_options(arguments: list[str] | None = None) -> argparse.Namespace:
    """Return the options of the command line, with the times that depend on others."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--end-time", type=float, default=None, help="end time [s]; default 6 chords of travel"
    )
    parser.add_argument(
        "--acceleration-distance",
        type=float,
        default=ACCELERATION_DISTANCE,
        help="travel at the radius of gyration until constant speed [c]; 0.25, 0.5, 1 or 2 in the"
        " paper",
    )
    parser.add_argument(
        "--abrupt-ramp",
        action="store_true",
        help="end the acceleration in one step, as the paper states it",
    )
    parser.add_argument(
        "--field-interval",
        type=float,
        default=None,
        help="time between FVM and particle fields [s], a multiple of the coupling interval;"
        " default two of them",
    )
    parser.add_argument(
        "--fvm-substeps",
        type=int,
        default=FVM_SUBSTEPS,
        help=f"FVM steps of {FVM_TIME_STEP:g} s in one coupling interval",
    )
    parser.add_argument("--cores", type=int, default=FVM_CORES, help="MPI ranks of the FVM")
    parser.add_argument(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    options = parser.parse_args(arguments)
    if options.end_time is None:
        options.end_time = (TRAVEL + options.acceleration_distance) * CHORD / REFERENCE_SPEED
    if options.field_interval is None:
        options.field_interval = FIELD_SUBSTEPS * options.fvm_substeps * FVM_TIME_STEP
    return options


def build_case(
    options: argparse.Namespace | None = None,
) -> tuple[fvm.FVMCase, vpm.VPMCase, coupler.CouplerConfig]:
    """Return the FVM case, the particle case and the coupling settings.

    ``options`` are those of :func:`parse_options`, by default without any argument.
    """
    options = options or parse_options([])
    return flow_case(options), particle_case(options), coupling_settings()


def main() -> None:
    with coupler.CoupledSolver(*build_case(parse_options())) as solver:
        solver.run(start_from="latest")


if __name__ == "__main__":
    main()
