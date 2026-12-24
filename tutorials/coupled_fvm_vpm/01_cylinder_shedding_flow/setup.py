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
BOX_MARGIN = 2.4  # D, upstream and sideways; 2 D farther downstream
INFLOW_RAMP_START = 0.3  # fraction of the freestream at t = 0 when the inflow is ramped
FVM_TIME_STEP = 0.008  # s

# VPM: particles in the outer wake
VPM_DOMAIN = (-5.0, 30.0, -5.0, 5.0)  # m, x and y bounds
OUTFLOW_FRINGE = 15.0  # m, smooth vorticity removal near the downstream boundary
VORTICITY_FLOOR = 0.01  # 1/s, weaker diffused particles are removed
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

# Output
FORCE_INTERVAL = 0.04  # s
PROFILE_INTERVAL = 0.2  # s, transverse wake profiles at x = 2 and 4 m
FIELD_INTERVAL = 0.2  # s, FVM and particle fields
FIELD_START = 30.0  # s, developed shedding
BACKUP_INTERVAL = 1.0  # s
TRANSFER_DIAGNOSTIC_INTERVAL = 2.4  # s


def initial_velocity(position: np.ndarray, freestream: tuple[float, ...]) -> np.ndarray:
    """Return the freestream plus the curl of psi = A (1 - r^2/R^2)^4 behind the cylinder.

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


def parse_options(arguments: list[str] | None = None) -> argparse.Namespace:
    """Return the parameters of the sensitivity study; the defaults are the baseline case."""
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add(
        "--name",
        help="run of the study, written to solution/study/<name>; the case folder by default",
    )
    add(
        "--box-margin",
        type=float,
        default=BOX_MARGIN,
        help="FVM domain margin upstream and sideways [D]",
    )
    add(
        "--box-side",
        type=float,
        help="side faces of the outer FVM boundary from the cylinder axis [D]; the margin by default",
    )
    add(
        "--box-downstream",
        type=float,
        help="downstream outer FVM boundary from the cylinder axis [D]; the margin + 2 by default",
    )
    add("--fvm-substeps", type=int, default=FVM_SUBSTEPS, help="FVM steps per coupling interval")
    add(
        "--transfer-inset", type=float, default=TRANSFER_INSET, help="transfer-region inset [cells]"
    )
    add(
        "--band-blending",
        type=float,
        default=BAND_BLENDING_WEIGHT,
        help=f"blending weight of the band between {BAND_INSET:g} cells from the outer FVM boundary "
        "and the replacement region, in [0, 1)",
    )
    add(
        "--inflow-ramp",
        type=float,
        default=0.0,
        help=f"time over which the freestream rises from {INFLOW_RAMP_START:g} U to U [s], for boxes "
        "whose boundary an impulsive start crosses too strongly; 0 starts impulsively",
    )
    add("--end-time", type=float, default=END_TIME, help="end time [s]")
    add("--cell-size", type=float, default=CELL_SIZE, help="FVM cell size near the wall [m]")
    add(
        "--interface-cell-size",
        type=float,
        help="cell size that sets the transfer inset and blending depths [m]; the cell size by default",
    )
    add(
        "--fvm-time-step",
        type=float,
        help="FVM time step [s]; scales with the cell size by default",
    )
    add(
        "--particle-spacing",
        type=float,
        help="particle spacing and span [m]; the cell size by default",
    )
    add("--reynolds-number", type=float, default=REYNOLDS_NUMBER, help="Reynolds number U D / nu")
    add(
        "--mismatch-limit",
        type=float,
        default=MISMATCH_LIMIT,
        help="rms FVM-particle velocity mismatch on one side that stops the run [U]",
    )
    add(
        "--coupling-iterations",
        type=int,
        default=COUPLING_ITERATIONS,
        help="maximum FVM solves per coupling interval; 1 keeps the boundary data of the particle "
        "prediction",
    )
    add(
        "--coupling-tolerance",
        type=float,
        default=COUPLING_TOLERANCE,
        help="residual of the boundary data that ends the coupling iterations",
    )
    add(
        "--wake-end",
        type=float,
        default=VPM_DOMAIN[1],
        help="downstream end of the particle domain [m]; the outflow fringe is its last "
        f"{OUTFLOW_FRINGE:g} m",
    )
    add(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    add(
        "--closure",
        default="wale",
        choices=("wale", "dns"),
        help="wale: WALE in the FVM and the spectral cusp on the particles; dns: no model in either",
    )
    options = parser.parse_args(arguments)

    # Unless given, the side faces follow the margin, the time step and the widths the cell size.
    if options.box_side is None:
        options.box_side = options.box_margin
    options.box_downstream = options.box_downstream or options.box_margin + 2.0
    options.fvm_time_step = options.fvm_time_step or options.cell_size / CELL_SIZE * FVM_TIME_STEP
    options.particle_spacing = options.particle_spacing or options.cell_size
    options.interface_cell_size = options.interface_cell_size or options.cell_size
    return options


def case_directory(options: argparse.Namespace) -> Path:
    """Return the folder that receives solution/ and samples/ of the run."""
    return CASE_DIR / "solution/study" / options.name if options.name else CASE_DIR


def kinematic_viscosity(options: argparse.Namespace) -> float:
    """Return the viscosity in m^2/s."""
    return FREESTREAM_VELOCITY[0] * DIAMETER / options.reynolds_number


def coupling_interval(options: argparse.Namespace) -> float:
    """Return the particle time step in s."""
    return options.fvm_substeps * options.fvm_time_step


def on_coupling_times(time: float, options: argparse.Namespace) -> float:
    """Return a time in s rounded to a whole number of coupling intervals, at least one."""
    interval = coupling_interval(options)
    return max(1, round(time / interval)) * interval


def every(
    interval: float, options: argparse.Namespace, start: float | None = None
) -> fvm.EveryTime:
    """Return the output schedule of an interval and a start time in s, on coupling times."""
    if start is None:
        return fvm.EveryTime(on_coupling_times(interval, options))
    return fvm.EveryTime(
        on_coupling_times(interval, options), start_time=on_coupling_times(start, options)
    )


def span_planes(options: argparse.Namespace) -> tuple[float, float]:
    """Return the lower and upper end of the span in m: one cell and one particle layer thick."""
    return -0.5 * options.particle_spacing, 0.5 * options.particle_spacing


def start_velocity(options: argparse.Namespace) -> tuple[float, ...]:
    """Return the freestream at t = 0 in m/s."""
    if options.inflow_ramp <= 0.0:
        return FREESTREAM_VELOCITY
    return tuple(INFLOW_RAMP_START * u for u in FREESTREAM_VELOCITY)


def outer_boundary(options: argparse.Namespace) -> tuple[float, float, float, float]:
    """Return the x and y bounds of the FVM domain in m."""
    side = options.box_side * DIAMETER
    return (-options.box_margin * DIAMETER, options.box_downstream * DIAMETER, -side, side)


def cylinder_mesh(options: argparse.Namespace) -> msh.ExtrudedCartesianMesher:
    """Return the mesher of a slab through the long cylinder, cut to one periodic cell."""
    cell_size = options.cell_size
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
    half_depth = slab_cells * cell_size
    slab = msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=(*outer_boundary(options), -half_depth, half_depth), patches=patches
        ),
        surfaces=(msh.STLSurface(CASE_DIR / "geometry/cylinder_long.stl", patch="cylinder"),),
        max_cell_size=cell_size,
        cell_size_anchor=cell_size,
        patch_refinements=(msh.PatchRefinement("cylinder", cell_size),),
        surface_may_cross_domain_boundary=True,
    )
    span = span_planes(options)
    return msh.ExtrudedCartesianMesher(
        source=slab,
        # The slab has moved its x and y faces onto the lattice of its cells.
        domain=msh.BoxDomain(bounds=(*slab.domain.bounds[:4], *span), patches=patches),
        levels=span,
    )


def flow_case(options: argparse.Namespace) -> fvm.FVMCase:
    """Return the FVM case: the cylinder and its near wake."""
    samplers = (
        # Drag and lift coefficients per unit span
        fvm.ForceSampler(
            patch_names=["cylinder"],
            reference_velocity=FREESTREAM_VELOCITY[0],
            reference_area=DIAMETER * options.particle_spacing,
            reference_length=DIAMETER,
            schedule=every(FORCE_INTERVAL, options),
        ),
        # Transverse profile of the near wake
        fvm.LineSampler(
            (2.0, -1.5, 0.0),
            (2.0, 1.5, 0.0),
            n_points=31,
            n_neighbours=12,
            reconstruction="affine",
            file_name="fvm_transverse_x2",
            schedule=every(PROFILE_INTERVAL, options),
        ),
    )
    models = {"wale": fvm.TurbulenceConfig.wale, "dns": fvm.TurbulenceConfig.dns}
    return fvm.FVMCase(
        name="coupled_cylinder_flow",
        directory=case_directory(options),
        numerics=fvm.Numerics(
            time_step_size=options.fvm_time_step,
            transport=fvm.TransportConfig(
                density=DENSITY, kinematic_viscosity=kinematic_viscosity(options)
            ),
            schemes=fvm.DiscretizationConfig(time_scheme="backward"),
            linear=fvm.LinearSolverConfig(
                pressure_tolerance=1.0e-7, pressure_relative_tolerance=0.005
            ),
            pimple=fvm.PimpleConfig(
                n_outer_correctors=2, velocity_relaxation=0.7, pressure_relaxation=0.3
            ),
            turbulence=models[options.closure](),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=start_velocity(options)),
        run=fvm.RunPlan(end_time=on_coupling_times(options.end_time, options)),
        output=fvm.Output(
            schedule=every(FIELD_INTERVAL, options, start=FIELD_START),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(samplers),
        logging=fvm.LoggingConfig(console=False),
        mesh=cylinder_mesh(options),
        boundaries=(
            # Particles supply the normal velocity and the normal derivative of tangential velocity.
            fvm.BoundaryConfig(
                name="numericalBoundary",
                velocity_value=start_velocity(options),
                pressure_type="fixed_flux_pressure",
            ),
            fvm.BoundaryConfig.cyclic("zmin", "zmax"),
            fvm.BoundaryConfig.cyclic("zmax", "zmin"),
            fvm.BoundaryConfig.wall("cylinder"),
        ),
    )


def particle_case(options: argparse.Namespace) -> vpm.VPMCase:
    """Return the particle case: the outer wake as one particle layer between slip planes."""
    spacing = options.particle_spacing
    viscosity = kinematic_viscosity(options)
    z_min, z_max = span_planes(options)
    domain = (VPM_DOMAIN[0], options.wake_end, *VPM_DOMAIN[2:], z_min, z_max)
    # The reach of the diffusion in one step, in particle spacings
    diffusion_stages = math.floor(12.0 * viscosity * coupling_interval(options) / spacing**2) + 1
    models = {"wale": vpm.TurbulenceConfig.spectral_cusp, "dns": vpm.TurbulenceConfig.dns}
    return vpm.VPMCase(
        name="coupled_cylinder_flow",
        directory=case_directory(options),
        numerics=vpm.Numerics(
            time_step_size=coupling_interval(options),
            compute_device=options.compute_device,
            freestream_velocity=FREESTREAM_VELOCITY,
            integrator=vpm.RK2(),
            # Full 3D induction of the particle layer and all its images in the span planes
            induction=vpm.SlipSlabInduction(vpm.FMMInduction(), z_min=z_min, z_max=z_max),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=spacing,
                padding=max(5.0, diffusion_stages + 1.0),
                kinematic_viscosity=viscosity,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * spacing**3,
                core_radius_ratio=1.0,
                # Off, as in the published results of this case; the default is on
                solenoidal_projection=False,
            ),
            turbulence=models[options.closure](),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                domain, outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0)
            ),
            domain_bounds=domain,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=on_coupling_times(options.end_time, options)),
        output=vpm.Output(schedule=every(FIELD_INTERVAL, options, start=FIELD_START)),
        samplers=vpm.Samplers(
            tuple(
                vpm.LineSampler(
                    (x, -2.0, 0.0),
                    (x, 2.0, 0.0),
                    spacing=0.1,
                    include_derivatives=False,
                    file_name=f"vpm_transverse_x{x:g}",
                    schedule=every(PROFILE_INTERVAL, options),
                )
                for x in (2.0, 4.0)
            )
        ),
        logging=vpm.LoggingConfig(console=False),
    )


def coupling_settings(options: argparse.Namespace) -> coupler.CouplerConfig:
    """Return the transfer region, the iterations, the inflow ramp and the backups."""
    cell_size = options.interface_cell_size
    blended = options.band_blending > 0.0
    # With band blending the transfer surface moves out to the band inset; the replacement region
    # stays where the transfer inset puts it.
    inset = (BAND_INSET if blended else options.transfer_inset) * cell_size
    x_min, x_max, y_min, y_max = outer_boundary(options)
    ramp = None
    if options.inflow_ramp > 0.0:
        ramp = coupler.VelocityRamp(
            initial=start_velocity(options),
            final=FREESTREAM_VELOCITY,
            start_time=0.0,
            end_time=options.inflow_ramp,
        )
    return coupler.CouplerConfig(
        freestream_velocity=FREESTREAM_VELOCITY,
        freestream=ramp,
        transfer_region_bounds=(
            x_min + inset,
            x_max - inset,
            y_min + inset,
            y_max - inset,
            *span_planes(options),
        ),
        transfer_inset_spacings=options.transfer_inset * cell_size / options.particle_spacing,
        boundary_mismatch_rms_limit=options.mismatch_limit,
        band_blending_weight=options.band_blending,
        band_inset_spacings=BAND_INSET * cell_size / options.particle_spacing,
        blend_start_depth=BLEND_START * cell_size,
        blend_end_depth=BLEND_END * cell_size,
        max_coupling_iterations=options.coupling_iterations,
        normal_velocity_tolerance=options.coupling_tolerance,
        normal_gradient_tolerance=options.coupling_tolerance,
        boundary_data_extrapolation=FIRST_ESTIMATE,
        transfer_removal_threshold=TRANSFER_REMOVAL_THRESHOLD,
        max_moment_correction_fraction=MOMENT_CORRECTION_FRACTION,
        transfer_diagnostic_interval_steps=round(
            TRANSFER_DIAGNOSTIC_INTERVAL / coupling_interval(options)
        ),
        backup=coupler.Backup(schedule=every(BACKUP_INTERVAL, options)),
    )


def build_case(
    options: argparse.Namespace | None = None,
) -> tuple[fvm.FVMCase, vpm.VPMCase, coupler.CouplerConfig]:
    """Return the FVM case, the particle case and the coupling settings.

    ``options`` are those of :func:`parse_options`, by default without any argument.
    """
    options = options or parse_options([])
    return flow_case(options), particle_case(options), coupling_settings(options)


def main() -> None:
    options = parse_options()
    freestream = start_velocity(options)
    with coupler.CoupledSolver(*build_case(options)) as solver:
        # The startup vortex behind the cylinder; a restart replaces it with the backup
        solver.fvm_solver.set_initial_velocity(
            lambda centres: initial_velocity(centres, freestream)
        )
        solver.run(start_from="latest")


if __name__ == "__main__":
    main()
