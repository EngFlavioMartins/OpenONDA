#!/usr/bin/env python3
"""Laminar flow past a NACA 0012 airfoil at Re = 1000 (FVM, one cell across the span).

At zero angle of attack the lift and the upper/lower pressure difference should vanish.

Run with ``python setup.py``.
"""

from __future__ import annotations

import math
from pathlib import Path

import openonda.fvm as fvm
import openonda.fvm.mesher as msh

from geometry.generate_surface import create_airfoil_surface
from postprocessing.surface_pressure import COLUMNS, surface_pressure

# Case definition

CASE_NAME = "naca0012_airfoil"
CHORD = 1.0  # airfoil chord length [m]
CHORD_COUNT = 80  # surface geometry resolution
THICKNESS_RATIO = 0.12
SPAN = 0.1  # depth of the single spanwise cell [m]
STL_DEPTH = 0.6  # the STL airfoil passes through the meshed slab, |z| <= 0.25 m
FREESTREAM_VELOCITY = 1.0  # inflow speed [m/s]
DENSITY = 1.0  # fluid density [kg/m^3]
REYNOLDS_NUMBER = 1000.0
ANGLE_OF_ATTACK_DEGREES = 0.0
FINAL_TIME = 25.0  # [s]

# Time stepping and numerics
TIME_STEP_SIZE = 0.005  # initial time step [s]
MAX_TIME_STEP_SIZE = 4 * TIME_STEP_SIZE  # upper bound on the adapted time step [s]
OUTPUT_INTERVAL_TIME = 5.0  # save a snapshot every this many seconds
ORTHOGONAL_CORRECTORS = 1
DOMAIN = (-5.0, 15.0, -5.0, 5.0, -0.25, 0.25)  # the meshed slab; one cell of SPAN is kept
AIRFOIL_STL = Path(__file__).resolve().parent / "geometry" / "airfoil.stl"


def create_fvm_mesh() -> msh.ExtrudedCartesianMesher:
    """Mesh a slab around the airfoil and keep one cell across the span."""
    create_airfoil_surface(AIRFOIL_STL, CHORD, STL_DEPTH, CHORD_COUNT, THICKNESS_RATIO)
    patches = msh.BoxPatches(
        xmin="inlet",
        xmax="outlet",
        ymin="walls",
        ymax="walls",
        zmin="frontAndBack",
        zmax="frontAndBack",
    )
    source = msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=DOMAIN,
            patches=patches,
        ),
        surfaces=(msh.STLSurface(AIRFOIL_STL, patch="airfoil"),),
        max_cell_size=0.5,
        min_cell_size=0.015625,
        patch_refinements=(msh.PatchRefinement(patch="airfoil", cell_size=0.015625),),
        refinements=(
            msh.BoxRefinement(
                name="near_airfoil",
                bounds=(-1.0, 3.0, -1.0, 1.0, -0.25, 0.25),
                cell_size=0.0625,
            ),
        ),
        surface_may_cross_domain_boundary=True,
    )
    return msh.ExtrudedCartesianMesher(
        source=source,
        domain=msh.BoxDomain(bounds=(*DOMAIN[:4], -0.5 * SPAN, 0.5 * SPAN), patches=patches),
        levels=(-0.5 * SPAN, 0.5 * SPAN),
    )


def create_fvm_case(velocity: tuple[float, float, float]) -> fvm.FVMCase:
    """Build the FVM case of the airfoil section."""
    kinematic_viscosity = FREESTREAM_VELOCITY * CHORD / REYNOLDS_NUMBER
    snapshots = fvm.EveryTime(OUTPUT_INTERVAL_TIME)

    forces = fvm.ForceSampler(
        patch_names=["airfoil"],
        reference_velocity=FREESTREAM_VELOCITY,
        reference_area=CHORD * SPAN,
        reference_length=CHORD,
        moment_centre=[0.0, 0.0, 0.0],  # quarter chord
    )

    return fvm.FVMCase(
        name=CASE_NAME,
        directory=Path(__file__).parent,
        numerics=fvm.Numerics(
            time_step_size=TIME_STEP_SIZE,
            time_step_control=fvm.MaximumCourantTimeStep(maximum_time_step_size=MAX_TIME_STEP_SIZE),
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=kinematic_viscosity),
            schemes=fvm.DiscretizationConfig(time_scheme="euler_implicit"),
            pimple=fvm.PimpleConfig(n_nonorthogonal_correctors=ORTHOGONAL_CORRECTORS),
        ),
        initial_conditions=fvm.InitialFields(velocity=velocity),
        run=fvm.RunPlan(end_time=FINAL_TIME),
        output=fvm.Output(schedule=snapshots),
        samplers=fvm.Samplers((forces,)),
        backup=fvm.Backup(schedule=snapshots),
        mesh=create_fvm_mesh,
        boundaries=(
            fvm.BoundaryConfig.inlet("inlet", velocity),
            fvm.BoundaryConfig.outlet("outlet"),
            fvm.BoundaryConfig.freestream("walls", velocity),
            fvm.BoundaryConfig.wall("airfoil"),
            fvm.BoundaryConfig.empty("frontAndBack"),
        ),
    )


def main() -> None:
    angle = math.radians(ANGLE_OF_ATTACK_DEGREES)
    velocity = (FREESTREAM_VELOCITY * math.cos(angle), FREESTREAM_VELOCITY * math.sin(angle), 0.0)
    case = create_fvm_case(velocity)
    with fvm.FVMSolver(case) as solver:
        solver.run()
        pressure = solver.evaluate(surface_pressure, CHORD, FREESTREAM_VELOCITY)
        solver.write_csv("surface_cp.csv", pressure, columns=COLUMNS)


if __name__ == "__main__":
    main()
