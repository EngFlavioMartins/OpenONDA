#!/usr/bin/env python3
"""Coupled FVM-VPM flow past a circular cylinder at Re = 150.

The flow is planar. The FVM resolves the no-slip wall and the near wake with
one periodic cell across the span. A single layer of three-dimensional vortex
particles carries the outer wake between free-slip planes one particle spacing
apart; with all its images in those planes it induces the planar flow. The span
follows the particle spacing, so the FVM cell and the particle layer share it.
The FVM uses the WALE model, the particles the spectral eddy viscosity of the
Kraichnan cusp; ``--closure dns`` switches both off.
"""

import argparse
import math
from pathlib import Path

import numpy as np

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm

CASE_DIR = Path(__file__).resolve().parent

# Flow
DIAMETER = 1.0  # m
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s
REYNOLDS_NUMBER = 150.0
DENSITY = 1.0  # kg/m^3

# Startup vortex: breaks wake symmetry and starts shedding
DISTURBANCE_AMPLITUDE = 5.0e-2  # m^2/s, streamfunction peak
DISTURBANCE_RADIUS = 0.5  # m
DISTURBANCE_CENTRE = 0.65  # m, downstream of the cylinder axis

# FVM mesh and near wake
CELL_SIZE = 0.04  # m, also the baseline particle spacing
SLAB_HALF_DEPTH_LIMIT = 0.5  # m, inside the cylinder STL, which ends at |z| = 0.6 m
SLAB_HALF_DEPTH_CELLS = {0.056569: 7}  # cell size [m]: slab half-depth [cells] that meshes quickly
BOX_MARGIN = 2.4  # D upstream and sideways; 2 D farther downstream
INFLOW_RAMP_START = 0.3  # fraction of the freestream at t = 0 when the inflow is ramped
FVM_TIME_STEP = 0.008  # s

# VPM: particles in the outer wake
VPM_DOMAIN = (-5.0, 30.0, -5.0, 5.0)  # m, x and y bounds
OUTFLOW_FRINGE = 15.0  # m, smooth vorticity removal near the downstream boundary
VORTICITY_FLOOR = 0.01  # 1/s, remove weak diffused particles
PARTICLE_LIMIT = 1_000_000

# FVM-VPM transfer
TRANSFER_INSET = 8.75  # cells between the outer FVM boundary and the transfer surface
BLEND_START = 2  # cells below the transfer surface
BLEND_END = 6  # cells below the transfer surface
BAND_BLENDING_WEIGHT = 0.0  # blending weight of the outer band; zero leaves it to the particles
BAND_INSET = 3.0  # cells from the outer FVM boundary to the transfer surface with band blending
FVM_SUBSTEPS = 5  # per particle step
COUPLING_ITERATIONS = 6  # maximum FVM solves per particle step
COUPLING_TOLERANCE = 1.0e-5  # boundary velocity and tangential-gradient tolerance
FIRST_ESTIMATE = "linear"  # boundary data at the end of an interval: "linear" or "constant"
TRANSFER_REMOVAL_THRESHOLD = 0.05  # 1/s, removal threshold of the replacement region
MOMENT_CORRECTION_FRACTION = 0.08  # largest moment correction, fraction of transferred strength
# RMS mismatch of one side of the outer FVM boundary that stops a run, in freestream speeds. With a
# face close to the cylinder, the first pass of the start exceeds the default of 0.1.
MISMATCH_LIMIT = 0.1
END_TIME = 60.0  # s, statistics from 30 s

FVM_OUTER_CORRECTORS = 2  # PIMPLE outer correctors per FVM step

# Output
FORCE_INTERVAL = 0.04  # s
PROFILE_INTERVAL = 0.2  # s, transverse wake profiles at x = 2 and 4 m
FIELD_INTERVAL = 0.2  # s, FVM and particle fields
FIELD_START = 30.0  # s, developed shedding
BACKUP_INTERVAL = 1.0  # s
TRANSFER_DIAGNOSTIC_INTERVAL = 2.4  # s


def initial_velocity(position, freestream=FREESTREAM_VELOCITY):
    """Freestream plus the curl of psi = A (1 - r^2/R^2)^4 behind the cylinder.

    The amplitude scales with the freestream, so that a ramped start has the same relative vortex.
    """
    x = position[:, 0] - DISTURBANCE_CENTRE
    y = position[:, 1]
    support = np.maximum(1.0 - (x**2 + y**2) / DISTURBANCE_RADIUS**2, 0.0)
    amplitude = DISTURBANCE_AMPLITUDE * freestream[0] / FREESTREAM_VELOCITY[0]
    swirl = 8.0 * amplitude / DISTURBANCE_RADIUS**2 * support**3

    velocity = np.tile(freestream, (len(position), 1))
    velocity[:, 0] -= swirl * y
    velocity[:, 1] += swirl * x
    return velocity


def build_case(
    box_margin=BOX_MARGIN,
    fvm_substeps=FVM_SUBSTEPS,
    transfer_inset=TRANSFER_INSET,
    end_time=END_TIME,
    fvm_time_step=FVM_TIME_STEP,
    particle_spacing=CELL_SIZE,
    reynolds_number=REYNOLDS_NUMBER,
    cell_size=CELL_SIZE,
    box_downstream=BOX_MARGIN + 2.0,
    interface_cell_size=CELL_SIZE,
    directory=CASE_DIR,
    box_side=None,
    band_blending_weight=BAND_BLENDING_WEIGHT,
    inflow_ramp=0.0,
    compute_device="auto",
    mismatch_limit=MISMATCH_LIMIT,
    closure="wale",
    coupling_iterations=COUPLING_ITERATIONS,
    coupling_tolerance=COUPLING_TOLERANCE,
    wake_end=VPM_DOMAIN[1],
):
    """Return the FVM case, the particle case and the coupling settings, written to ``directory``.

    ``box_side`` sets the side faces apart from the upstream face, which stays at ``box_margin``.
    A positive ``inflow_ramp`` raises the freestream from INFLOW_RAMP_START of its value over that
    time [s], for boxes whose boundary the impulsively started flow would cross too strongly.
    ``closure`` is "wale" (WALE in the FVM, spectral cusp on the particles) or "dns" (no model in either).
    ``wake_end`` is the downstream end of the particle domain [m]; the outflow fringe takes its last
    OUTFLOW_FRINGE.
    """
    kinematic_viscosity = FREESTREAM_VELOCITY[0] * DIAMETER / reynolds_number  # m^2/s

    # One FVM cell and one particle layer across the span make the flow planar.
    span = particle_spacing
    half_span = 0.5 * span
    particle_domain = (VPM_DOMAIN[0], wake_end, *VPM_DOMAIN[2:], -half_span, half_span)

    # FVM domain, transfer region and coupling interval.
    margin = box_margin * DIAMETER
    side = margin if box_side is None else box_side * DIAMETER
    downstream = box_downstream * DIAMETER
    fvm_domain_bounds = (-margin, downstream, -side, side)
    # With band blending the transfer surface moves out to the band inset; the replacement region
    # stays where the transfer inset puts it
    inset = (BAND_INSET if band_blending_weight > 0.0 else transfer_inset) * interface_cell_size
    transfer_region = (-margin + inset, downstream - inset, -side + inset, side - inset)
    coupling_time_step_size = fvm_substeps * fvm_time_step

    # Output times coincide with accepted coupling states.
    def on_coupling_times(interval):
        return max(1, round(interval / coupling_time_step_size)) * coupling_time_step_size

    start_velocity = tuple(INFLOW_RAMP_START * u for u in FREESTREAM_VELOCITY)
    if inflow_ramp <= 0.0:
        start_velocity = FREESTREAM_VELOCITY

    # Choose enough diffusion stages for the particle spacing and time step.
    fourier_number = kinematic_viscosity * coupling_time_step_size / particle_spacing**2
    diffusion_stages = math.floor(12.0 * fourier_number) + 1

    # Mesh a slab through the long cylinder, then keep one periodic cell across the span
    patches = msh.BoxPatches(
        xmin="numericalBoundary",
        xmax="numericalBoundary",
        ymin="numericalBoundary",
        ymax="numericalBoundary",
        zmin="zmin",
        zmax="zmax",
        # The x and y faces form the coupling interface, meshed as exact Cartesian planes.
        coupling=("numericalBoundary",),
    )
    slab_cells = SLAB_HALF_DEPTH_CELLS.get(
        round(cell_size, 6), min(16, math.floor(SLAB_HALF_DEPTH_LIMIT / cell_size))
    )
    slab_half_depth = slab_cells * cell_size
    slab = msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=(*fvm_domain_bounds, -slab_half_depth, slab_half_depth), patches=patches
        ),
        surfaces=(msh.STLSurface(CASE_DIR / "geometry/cylinder_long.stl", patch="cylinder"),),
        max_cell_size=cell_size,
        cell_size_anchor=cell_size,
        patch_refinements=(msh.PatchRefinement("cylinder", cell_size),),
        surface_may_cross_domain_boundary=True,
    )
    mesh = msh.ExtrudedCartesianMesher(
        source=slab,
        domain=msh.BoxDomain(
            bounds=(*slab.domain.bounds[:4], -half_span, half_span), patches=patches
        ),
        levels=(-half_span, half_span),
    )

    # Inner flow: drag and lift on the cylinder, a near-wake profile and volume fields
    samplers = (
        fvm.ForceSampler(
            patch_names=["cylinder"],
            reference_velocity=FREESTREAM_VELOCITY[0],
            reference_area=DIAMETER * span,
            reference_length=DIAMETER,
            schedule=fvm.EveryTime(on_coupling_times(FORCE_INTERVAL)),
        ),
        fvm.LineSampler(
            (2.0, -1.5, 0.0),
            (2.0, 1.5, 0.0),
            n_points=31,
            n_neighbours=12,
            reconstruction="affine",
            file_name="fvm_transverse_x2",
            schedule=fvm.EveryTime(on_coupling_times(PROFILE_INTERVAL)),
        ),
    )
    flow = fvm.FVMCase(
        name="coupled_cylinder_flow",
        directory=directory,
        numerics=fvm.Numerics(
            time_step_size=fvm_time_step,
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=kinematic_viscosity),
            schemes=fvm.DiscretizationConfig(time_scheme="backward"),
            linear=fvm.LinearSolverConfig(
                pressure_tolerance=1.0e-7, pressure_relative_tolerance=0.005
            ),
            pimple=fvm.PimpleConfig(
                n_outer_correctors=FVM_OUTER_CORRECTORS,
                velocity_relaxation=0.7,
                pressure_relaxation=0.3,
            ),
            turbulence=(
                fvm.TurbulenceConfig.wale() if closure == "wale" else fvm.TurbulenceConfig.dns()
            ),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=start_velocity),
        run=fvm.RunPlan(end_time=on_coupling_times(end_time)),
        output=fvm.Output(
            schedule=fvm.EveryTime(
                on_coupling_times(FIELD_INTERVAL), start_time=on_coupling_times(FIELD_START)
            ),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(samplers),
        logging=fvm.LoggingConfig(console=False),
        mesh=mesh,
        boundaries=(
            # Particles supply the normal velocity and the normal derivative of tangential velocity
            fvm.BoundaryConfig(
                name="numericalBoundary",
                velocity_value=start_velocity,
                pressure_type="fixed_flux_pressure",
            ),
            fvm.BoundaryConfig.cyclic("zmin", "zmax"),
            fvm.BoundaryConfig.cyclic("zmax", "zmin"),
            fvm.BoundaryConfig.wall("cylinder"),
        ),
    )

    # Outer wake: one particle layer between slip planes, with transverse wake profiles
    particles = vpm.VPMCase(
        name="coupled_cylinder_flow",
        directory=directory,
        numerics=vpm.Numerics(
            time_step_size=coupling_time_step_size,
            compute_device=compute_device,
            freestream_velocity=FREESTREAM_VELOCITY,
            integrator=vpm.RK2(),
            # Full 3D induction of the particle layer and all its images in the span planes
            induction=vpm.SlipSlabInduction(vpm.FMMInduction(), z_min=-half_span, z_max=half_span),
            # Grid-based diffusion on the particle lattice
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=particle_spacing,
                padding=max(5.0, diffusion_stages + 1.0),
                kinematic_viscosity=kinematic_viscosity,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * particle_spacing**3,
                core_radius_ratio=1.0,
                # Off, as in the published results of this case; the default is on
                solenoidal_projection=False,
            ),
            turbulence=(
                vpm.TurbulenceConfig.spectral_cusp()
                if closure == "wale"
                else vpm.TurbulenceConfig.dns()
            ),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                particle_domain,
                outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0),
            ),
            domain_bounds=particle_domain,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=on_coupling_times(end_time)),
        output=vpm.Output(
            schedule=vpm.EveryTime(
                on_coupling_times(FIELD_INTERVAL), start_time=on_coupling_times(FIELD_START)
            )
        ),
        samplers=vpm.Samplers(
            tuple(
                vpm.LineSampler(
                    (x, -2.0, 0.0),
                    (x, 2.0, 0.0),
                    spacing=0.1,
                    include_derivatives=False,
                    file_name=f"vpm_transverse_x{x:g}",
                    schedule=vpm.EveryTime(on_coupling_times(PROFILE_INTERVAL)),
                )
                for x in (2.0, 4.0)
            )
        ),
        logging=vpm.LoggingConfig(console=False),
    )

    # Coupling: transfer region, coupling iterations and coupled backups with particle fields
    coupling = coupler.CouplerConfig(
        freestream_velocity=FREESTREAM_VELOCITY,
        freestream=(
            coupler.VelocityRamp(
                initial=start_velocity,
                final=FREESTREAM_VELOCITY,
                start_time=0.0,
                end_time=inflow_ramp,
            )
            if inflow_ramp > 0.0
            else None
        ),
        transfer_region_bounds=(*transfer_region, -half_span, half_span),
        transfer_inset_spacings=transfer_inset * interface_cell_size / particle_spacing,
        boundary_mismatch_rms_limit=mismatch_limit,
        band_blending_weight=band_blending_weight,
        band_inset_spacings=BAND_INSET * interface_cell_size / particle_spacing,
        blend_start_depth=BLEND_START * interface_cell_size,
        blend_end_depth=BLEND_END * interface_cell_size,
        max_coupling_iterations=coupling_iterations,
        normal_velocity_tolerance=coupling_tolerance,
        normal_gradient_tolerance=coupling_tolerance,
        boundary_data_extrapolation=FIRST_ESTIMATE,
        transfer_removal_threshold=TRANSFER_REMOVAL_THRESHOLD,
        max_moment_correction_fraction=MOMENT_CORRECTION_FRACTION,
        transfer_diagnostic_interval_steps=round(
            TRANSFER_DIAGNOSTIC_INTERVAL / coupling_time_step_size
        ),
        backup=coupler.Backup(schedule=coupler.EveryTime(on_coupling_times(BACKUP_INTERVAL))),
    )
    return flow, particles, coupling


if __name__ == "__main__":
    # Coupling parameters of the sensitivity study; the defaults are the baseline case
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--box-margin",
        type=float,
        default=BOX_MARGIN,
        help="FVM domain margin upstream and sideways [D]",
    )
    parser.add_argument(
        "--box-side",
        type=float,
        help="side faces of the outer FVM boundary from the cylinder axis [D]; the margin by default",
    )
    parser.add_argument(
        "--box-downstream",
        type=float,
        help="downstream outer FVM boundary from the cylinder axis [D]; the margin + 2 by default",
    )
    parser.add_argument(
        "--fvm-substeps", type=int, default=FVM_SUBSTEPS, help="FVM steps per coupling interval"
    )
    parser.add_argument(
        "--transfer-inset", type=float, default=TRANSFER_INSET, help="transfer-region inset [cells]"
    )
    parser.add_argument(
        "--band-blending",
        type=float,
        default=BAND_BLENDING_WEIGHT,
        help=f"blending weight of the band between {BAND_INSET:g} cells from the outer FVM boundary "
        "and the replacement region, in [0, 1)",
    )
    parser.add_argument(
        "--inflow-ramp",
        type=float,
        default=0.0,
        help=f"time over which the freestream rises from {INFLOW_RAMP_START:g} U to U [s]; 0 starts "
        "the flow impulsively",
    )
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end time [s]")
    parser.add_argument(
        "--cell-size", type=float, default=CELL_SIZE, help="FVM cell size near the wall [m]"
    )
    parser.add_argument(
        "--interface-cell-size",
        type=float,
        help="cell size that sets the transfer inset and blending depths [m]; the cell size by default",
    )
    parser.add_argument(
        "--fvm-time-step",
        type=float,
        help="FVM time step [s]; scales with the cell size by default",
    )
    parser.add_argument(
        "--particle-spacing",
        type=float,
        help="particle spacing and span [m]; the cell size by default",
    )
    parser.add_argument(
        "--reynolds-number", type=float, default=REYNOLDS_NUMBER, help="Reynolds number U D / nu"
    )
    parser.add_argument(
        "--mismatch-limit",
        type=float,
        default=MISMATCH_LIMIT,
        help="rms FVM-particle velocity mismatch on one side that stops the run [U]",
    )
    parser.add_argument(
        "--coupling-iterations",
        type=int,
        default=COUPLING_ITERATIONS,
        help="maximum FVM solves per coupling interval; 1 keeps the boundary data of the particle "
        "prediction",
    )
    parser.add_argument(
        "--coupling-tolerance",
        type=float,
        default=COUPLING_TOLERANCE,
        help="residual of the boundary data that ends the coupling iterations",
    )
    parser.add_argument(
        "--wake-end",
        type=float,
        default=VPM_DOMAIN[1],
        help=f"downstream end of the particle domain [m]; the outflow fringe is its last "
        f"{OUTFLOW_FRINGE:g} m",
    )
    parser.add_argument(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    parser.add_argument(
        "--closure",
        default="wale",
        choices=("wale", "dns"),
        help="wale: WALE in the FVM and the spectral cusp on the particles; dns: no model in either",
    )
    parser.add_argument(
        "--name", help="run of the study: solution/study_2026-12/<name>; this directory by default"
    )
    arguments = parser.parse_args()

    # Unless given, the time step and the particle spacing follow the cell size
    refinement = arguments.cell_size / CELL_SIZE
    fvm_time_step = arguments.fvm_time_step or refinement * FVM_TIME_STEP
    particle_spacing = arguments.particle_spacing or arguments.cell_size
    box_downstream = arguments.box_downstream or arguments.box_margin + 2.0
    interface_cell_size = arguments.interface_cell_size or arguments.cell_size

    flow, particles, coupling = build_case(
        arguments.box_margin,
        arguments.fvm_substeps,
        arguments.transfer_inset,
        arguments.end_time,
        fvm_time_step,
        particle_spacing,
        arguments.reynolds_number,
        arguments.cell_size,
        box_downstream,
        interface_cell_size,
        CASE_DIR / "solution/study_2026-12" / arguments.name if arguments.name else CASE_DIR,
        arguments.box_side,
        arguments.band_blending,
        arguments.inflow_ramp,
        arguments.compute_device,
        arguments.mismatch_limit,
        arguments.closure,
        arguments.coupling_iterations,
        arguments.coupling_tolerance,
        arguments.wake_end,
    )
    with coupler.CoupledSolver(flow, particles, coupling) as solver:
        # The startup vortex behind the cylinder; a restart replaces it with the backup
        fvm_solver = solver.fvm_solver
        cell_centres = fvm_solver.geo_data["cell_centre"][: fvm_solver.mesh_data["n_cells"]]
        fvm_solver.set_initial_velocity(
            initial_velocity(cell_centres, flow.initial_conditions.velocity)
        )
        solver.run(start_from="latest")
