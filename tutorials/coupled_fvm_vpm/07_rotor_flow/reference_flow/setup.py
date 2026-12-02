#!/usr/bin/env python3
"""Body-fitted FVM reference for the coupled rotor flow.

The three blades of the coupled case, with its blade and trailing-edge cells,
in one FVM mesh that carries the wake two diameters downstream at the coupling
cell size. The whole mesh turns with the rotor. The inlet and the four sides
hold the undisturbed stream, which the turning sides pass through, and the
downstream face is an outlet, as in the unbounded stream the coupled case
models.
"""

import argparse
import importlib.util
import math
from pathlib import Path

import openonda.fvm as fvm
import openonda.fvm.mesher as msh

CASE_DIR = Path(__file__).resolve().parent
COUPLED_DIR = CASE_DIR.parent

# The blades of the coupled case, from its own geometry module and blade file
_blade_spec = importlib.util.spec_from_file_location(
    "rotor_blade_surface", COUPLED_DIR / "assets/blade_surface.py"
)
blade_surface = importlib.util.module_from_spec(_blade_spec)
_blade_spec.loader.exec_module(blade_surface)
BLADE_FILE = COUPLED_DIR / "assets/blade.json"

# Operating point and blades, as the coupled case
FREESTREAM_SPEED = 7.0  # m/s, along +x
TIP_SPEED_RATIO = 7.0
ROTOR_RADIUS = 6.0  # m
KINEMATIC_VISCOSITY = 1.5e-5  # m^2/s
AIR_DENSITY = 1.225  # kg/m^3
ANGULAR_VELOCITY = TIP_SPEED_RATIO * FREESTREAM_SPEED / ROTOR_RADIUS  # rad/s
BLADE_AZIMUTHS = (0.0, 120.0, 240.0)  # degrees about the rotor axis
BLADE_THICKNESS = 0.18  # chord fraction (NACA 0018)
N_SECTION_POINTS = 61  # per surface of a blade section

# Time: the step of the coupled FVM, twelve per coupling interval of 0.006 s
TIME_STEP = 0.0005  # s
END_TIME = 15.0  # s
FORCE_INTERVAL = 0.006  # s, the coupling interval
WAKE_SAMPLE_INTERVAL = 0.018  # s, wake planes and lines, as the coupled case
WAKE_SAMPLE_START = 7.5  # s
FIELD_INTERVAL = 1.5  # s, volume fields
FIELD_START = 7.5  # s
BACKUP_INTERVAL = 0.12  # s, 240 steps
FVM_CORES = 8

# Cells, as the coupled case: CELL_SIZE is its coupling cell size and particle spacing
CELL_SIZE = 0.2  # m
BLADE_CELL_SIZE = 0.0125  # m
TRAILING_EDGE_CELL_SIZE = BLADE_CELL_SIZE / 2  # m, the flat trailing-edge bases
TRAILING_EDGE_REFINEMENT_START = 1.5  # m, radius from which the bases are refined
BACKGROUND_CELL_SIZE = 16 * CELL_SIZE  # m

# Domain, in the frame of the rotor: four diameters upstream and to each side, the rotor area
# 1.2 % of the cross-section, and ten diameters downstream. All bounds lie on background-cell
# planes, so the octree places the blade and wake cells on the lattice of the coupled disk.
DOMAIN = (-48.0, 121.6, -48.0, 48.0, -48.0, 48.0)  # m
# Coupling cells around the rotor and in the wake to past two diameters, where the coupled case
# samples its last wake plane. Momentum theory widens the far wake to sqrt(2) R, 8.5 m, at the
# optimum induction of 1/3; the turning box holds a circle of 9.6 m.
NEAR_WAKE = (-4.0, 25.6, -9.6, 9.6, -9.6, 9.6)  # m, cells of CELL_SIZE
FAR_WAKE = (25.6, 51.2, -12.0, 12.0, -12.0, 12.0)  # m, cells of 2 CELL_SIZE, past the lines' 36 m
OUTER_WAKE = (-9.6, 121.6, -16.0, 16.0, -16.0, 16.0)  # m, cells of 4 CELL_SIZE

# Sampling, as the coupled case
STREAMWISE_STATIONS = (("025", 0.25), ("065", 0.65))
WAKE_PLANE_DIAMETERS = (0, 1, 2)


def build_case(end_time: float = END_TIME) -> fvm.FVMCase:
    """Return the FVM case of the rotor flow."""
    surfaces = tuple(
        msh.STLSurface(
            blade_surface.write_blade_stl(
                CASE_DIR / f"assets/blade_{index}.stl",
                BLADE_FILE,
                BLADE_THICKNESS,
                N_SECTION_POINTS,
                azimuth,
            ),
            patch=f"blade_{index}",
        )
        for index, azimuth in enumerate(BLADE_AZIMUTHS)
    )
    patches = msh.BoxPatches(
        xmin="inlet",
        xmax="outlet",
        ymin="farField",
        ymax="farField",
        zmin="farField",
        zmax="farField",
    )
    trailing_edge_refinements = tuple(
        msh.BoxRefinement(f"blade_{index}_trailing_edge_{piece}", bounds, TRAILING_EDGE_CELL_SIZE)
        for index, azimuth in enumerate(BLADE_AZIMUTHS)
        for piece, bounds in enumerate(
            blade_surface.trailing_edge_boxes(
                BLADE_FILE,
                BLADE_THICKNESS,
                N_SECTION_POINTS,
                azimuth,
                TRAILING_EDGE_CELL_SIZE,
                TRAILING_EDGE_REFINEMENT_START,
            )
        )
    )
    mesh = msh.CartesianMesher(
        domain=msh.BoxDomain(bounds=DOMAIN, patches=patches),
        surfaces=surfaces,
        max_cell_size=BACKGROUND_CELL_SIZE,
        # The lattice of the coupled case: anchored at the finest size, at the origin
        cell_size_anchor=TRAILING_EDGE_CELL_SIZE,
        patch_refinements=tuple(
            msh.PatchRefinement(surface.patch, BLADE_CELL_SIZE) for surface in surfaces
        ),
        refinements=(
            msh.BoxRefinement("nearWake", NEAR_WAKE, CELL_SIZE),
            msh.BoxRefinement("farWake", FAR_WAKE, 2 * CELL_SIZE),
            msh.BoxRefinement("outerWake", OUTER_WAKE, 4 * CELL_SIZE),
            *trailing_edge_refinements,
        ),
    )

    plane_half_width = 0.65 * (2.0 * ROTOR_RADIUS)
    sample_spacing = ROTOR_RADIUS / 36
    wake_schedule = fvm.EveryTime(WAKE_SAMPLE_INTERVAL, start_time=WAKE_SAMPLE_START)
    samplers = (
        # Thrust, torque and power of each blade; coefficients on the disk area
        fvm.ForceSampler(
            patch_names=[surface.patch for surface in surfaces],
            reference_velocity=FREESTREAM_SPEED,
            reference_area=math.pi * ROTOR_RADIUS**2,
            reference_length=ROTOR_RADIUS,
            moment_centre=(0.0, 0.0, 0.0),
            file_name="blade_forces",
            schedule=fvm.EveryTime(FORCE_INTERVAL),
        ),
        # Rotor speed, with the spin-up
        fvm.MotionSampler(schedule=fvm.EveryTime(FORCE_INTERVAL)),
        # Wake planes at the disk and one and two diameters downstream, at fixed inertial positions
        *(
            fvm.SurfaceSampler(
                point=(2.0 * ROTOR_RADIUS * distance, 0.0, 0.0),
                normal=(1.0, 0.0, 0.0),
                bounds=(-plane_half_width, plane_half_width, -plane_half_width, plane_half_width),
                spacing=sample_spacing,
                n_neighbours=12,
                reconstruction="affine",
                file_name=f"wake_{distance}D",
                schedule=wake_schedule,
                initial=False,
            )
            for distance in WAKE_PLANE_DIAMETERS
        ),
        # Streamwise lines at two radial stations
        *(
            fvm.LineSampler(
                (-2.0 * ROTOR_RADIUS, radial_fraction * ROTOR_RADIUS, 0.0),
                (6.0 * ROTOR_RADIUS, radial_fraction * ROTOR_RADIUS, 0.0),
                spacing=sample_spacing,
                n_neighbours=12,
                reconstruction="affine",
                file_name=f"streamwise_r{label}",
                schedule=wake_schedule,
                initial=False,
            )
            for label, radial_fraction in STREAMWISE_STATIONS
        ),
    )
    stream = (FREESTREAM_SPEED, 0.0, 0.0)
    return fvm.FVMCase(
        name="reference_rotor",
        directory=CASE_DIR,
        numerics=fvm.Numerics(
            time_step_size=TIME_STEP,
            transport=fvm.TransportConfig(
                density=AIR_DENSITY, kinematic_viscosity=KINEMATIC_VISCOSITY
            ),
            schemes=fvm.DiscretizationConfig(time_scheme="backward"),
            linear=fvm.LinearSolverConfig(
                pressure_tolerance=1.0e-7, pressure_relative_tolerance=0.005
            ),
            # Three outer passes converge the steps of the turning mesh
            pimple=fvm.PimpleConfig(
                n_outer_correctors=3, velocity_relaxation=0.7, pressure_relaxation=0.3
            ),
            turbulence=fvm.TurbulenceConfig.equilibrium_smagorinsky(),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=stream),
        run=fvm.RunPlan(end_time=end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(FIELD_INTERVAL, start_time=FIELD_START),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(samplers),
        backup=fvm.Backup(schedule=fvm.EveryTime(BACKUP_INTERVAL)),
        logging=fvm.LoggingConfig(detailed_timing=True),  # wall time per step
        mesh=mesh,
        boundaries=(
            fvm.BoundaryConfig.inlet("inlet", stream),
            fvm.BoundaryConfig.outlet("outlet", kinematic_pressure=0.0),
            # Slip walls would push the fluid round as the sides turn through it; the sides hold
            # the inertial-frame stream instead.
            fvm.BoundaryConfig.inlet("farField", stream),
            # Walls on the turning mesh turn with it
            *(fvm.BoundaryConfig.wall(surface.patch) for surface in surfaces),
        ),
        # The whole mesh turns with the rotor, spinning up over one revolution as the coupled case
        mesh_motion=fvm.MeshMotion(
            fvm.RotatingMotion(
                angular_speed=-ANGULAR_VELOCITY,
                rotation_axis=(1.0, 0.0, 0.0),
                acceleration_time=2.0 * math.pi / ANGULAR_VELOCITY,
            )
        ),
        cores=FVM_CORES,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end time [s]")
    arguments = parser.parse_args()
    with fvm.FVMSolver(build_case(arguments.end_time)) as solver:
        solver.run(start_from="latest")
