#!/usr/bin/env python3
"""Coupled LES FVM-VPM flow past a finite NACA 4412 wing at 10 degrees and Re = 1000.

The FVM resolves the no-slip wing, its tips and its near wake on a body-fitted
Cartesian mesh; vortex particles carry the trailing vortices and the outer
wake. The FVM uses the WALE model, the particles the spectral eddy viscosity
of the Kraichnan cusp. The freestream runs along x and the wing is pitched
nose-up about its mid-chord, so the stream crosses the outer FVM faces normally
or not at all.
"""

import argparse
import math
from pathlib import Path

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm

from geometry.naca_surface import write_wing_stl
from geometry.wing_mesh import edge_refinements, on_lattice

CASE_DIR = Path(__file__).resolve().parent

# Wing geometry
NACA_CODE = "4412"
CHORD = 1.0  # m
SPAN = 5.0  # m
N_SECTION_POINTS = 161  # per surface
WING_STL = CASE_DIR / "geometry/naca4412_wing.stl"

# Flow
ANGLE_OF_ATTACK = 10.0  # degrees
FREESTREAM_SPEED = 1.0  # m/s
REYNOLDS_NUMBER = 1000.0
DENSITY = 1.0  # kg/m^3
KINEMATIC_VISCOSITY = FREESTREAM_SPEED * CHORD / REYNOLDS_NUMBER  # m^2/s
ALPHA = math.radians(ANGLE_OF_ATTACK)
FREESTREAM_VELOCITY = (FREESTREAM_SPEED, 0.0, 0.0)

# FVM mesh and particle spacing
CELL_SIZE = 0.03  # m, 33 cells per chord; --cell-size 0.04 is the 25-cell grid
# Wing, tips and near wake. The box is moved outward onto the lattice of the cell size, so its cells
# lie on those of the reference mesh of the same cell size.
FVM_DOMAIN_BOUNDS = (-1.6, 2.56, -1.32, 1.24, -3.6, 3.6)  # m
# Just below the Courant step of the trailing-edge corner cells
FVM_INITIAL_TIME_STEP = 0.0035  # s, at a cell size of 0.04 m
FVM_MAX_TIME_STEP = 0.04  # s, the FVM step adapts to a Courant number of 0.9
# At most 23 FVM steps per particle step, so the output times or the particle strain set the
# interval and not the Courant number of the FVM
VPM_MAX_COUPLING_INTERVAL = 0.08  # s
FVM_CORES = 8

# VPM: particles in the outer wake
VPM_DOMAIN = (-3.2, 24.0, -4.0, 3.2, -4.8, 4.8)  # m, moved outward onto the lattice
OUTFLOW_FRINGE = 12.0  # m, smooth vorticity removal near the downstream boundary
VORTICITY_FLOOR = 0.01  # 1/s, weaker diffused particles are removed
CORE_RADIUS_RATIO = 1.05  # core radius over particle spacing
# Largest strength fraction per step deposited without its first moments: next to the 20 mm
# trailing edge, thinner than the lattice, a particle can lack a bounded wall stencil that keeps them.
WALL_FALLBACK_LIMIT = 0.01
PARTICLE_LIMIT = 4_000_000  # at a spacing of 0.04 m, 1.8 times the expected peak

# FVM-VPM transfer and run duration
COUPLING_TOLERANCE = 5.0e-5  # residual of the boundary data that ends the coupling iterations
SLICE_START = 12.0  # s, first slice output
END_TIME = 48.0  # s; the comparison takes its statistics from 36 s

# Output
# The profiles and slices keep the sample times of the reference flow, so the coupling intervals are
# 0.08 and 0.04 s, 0.067 s on average
FORCE_INTERVAL = 0.08  # s, the longest coupling interval
PROFILE_INTERVAL = 0.2  # s, wake profiles over the whole run
SLICE_INTERVAL = 0.2  # s, planar slices over the statistics window
# FVM fields and particles at the longest coupling interval, so they do not shorten it. A pair of
# frames takes about 200 MB with 2.4 million particles, a whole run 120 GB.
FIELD_INTERVAL = 0.08  # s
FIELD_START = 0.0  # s
BACKUP_INTERVAL = 0.8  # s, coupled restart states; a run writes none when it is stopped
WAKE_STATIONS = (2.0, 5.0)  # m, inside the replacement region and in the particle wake
PROFILE_SPACING = 2.0  # cells
TRANSFER_DIAGNOSTIC_INTERVAL_STEPS = 36  # accepted shared steps, 2.4 s at 0.067 s

# Trailing-edge height and the centre of the force moment
WAKE_HEIGHT = -0.5 * CHORD * math.sin(ALPHA)  # m
QUARTER_CHORD = (-0.25 * CHORD * math.cos(ALPHA), 0.25 * CHORD * math.sin(ALPHA), 0.0)  # m
VPM_SLICE_Z0 = (-1.6, 8.0, -2.4, 2.4)  # m, x and y bounds of the mid-span plane
VPM_SLICE_CROSS = (-2.4, 2.4, -4.0, 4.0)  # m, y and z bounds of the cross-flow planes
STARTING_VORTEX_PLANES = (4.0, 8.0)  # m, cross-flow planes of the starting-vortex passage
STARTING_VORTEX_SPACING = 0.04  # m


def wing_mesh(cell_size: float) -> msh.CartesianMesher:
    """Return the mesher of the box around the wing."""
    write_wing_stl(WING_STL, NACA_CODE, CHORD, SPAN, N_SECTION_POINTS, ANGLE_OF_ATTACK)
    return msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=on_lattice(FVM_DOMAIN_BOUNDS, cell_size),
            # The whole box is the coupling interface: exact Cartesian faces, edges and corners.
            patches=msh.BoxPatches.coupled("numericalBoundary"),
        ),
        surfaces=(msh.STLSurface(WING_STL, patch="wing"),),
        max_cell_size=cell_size,
        cell_size_anchor=0.25 * cell_size,
        patch_refinements=(msh.PatchRefinement("wing", 0.5 * cell_size),),
        refinements=edge_refinements(cell_size, SPAN),
    )


def flow_samplers(
    cell_size: float,
) -> tuple[fvm.ForceSampler | fvm.LineSampler | fvm.SurfaceSampler, ...]:
    """Return the samplers of the loads, the wake profiles and the slices in the FVM box."""
    box = on_lattice(FVM_DOMAIN_BOUNDS, cell_size)
    x = WAKE_STATIONS[0]

    def line(
        start: tuple[float, float, float], end: tuple[float, float, float], name: str
    ) -> fvm.LineSampler:
        return fvm.LineSampler(
            start,
            end,
            spacing=PROFILE_SPACING * cell_size,
            n_neighbours=12,
            reconstruction="affine",
            file_name=name,
            schedule=fvm.EveryTime(PROFILE_INTERVAL),
        )

    def plane(
        point: tuple[float, float, float],
        normal: tuple[float, float, float],
        bounds: tuple[float, float, float, float],
        name: str,
    ) -> fvm.SurfaceSampler:
        return fvm.SurfaceSampler(
            point,
            normal,
            bounds,
            PROFILE_SPACING * cell_size,
            n_neighbours=12,
            reconstruction="affine",
            file_name=name,
            schedule=fvm.EveryTime(SLICE_INTERVAL, start_time=SLICE_START),
            initial=False,
        )

    return (
        # Drag and lift coefficients on the planform area; the moment about the quarter chord
        fvm.ForceSampler(
            patch_names=["wing"],
            reference_velocity=FREESTREAM_SPEED,
            reference_area=CHORD * SPAN,
            reference_length=CHORD,
            moment_centre=QUARTER_CHORD,
            schedule=fvm.EveryTime(FORCE_INTERVAL),
        ),
        # Across the mid-span wake and along the span through both tip vortices
        line((x, box[2], 0.0), (x, box[3], 0.0), f"fvm_transverse_x{x:g}"),
        line((x, WAKE_HEIGHT, box[4]), (x, WAKE_HEIGHT, box[5]), f"fvm_spanwise_x{x:g}"),
        # Mid-span plane and cross-flow plane over the box
        plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), box[:4], "fvm_slice_z0"),
        plane((x, 0.0, 0.0), (1.0, 0.0, 0.0), box[2:], f"fvm_slice_x{x:g}"),
    )


def flow_case(options: argparse.Namespace) -> fvm.FVMCase:
    """Return the FVM case: the wing, its tips and the near wake."""
    return fvm.FVMCase(
        name="coupled_naca4412_flow",
        directory=CASE_DIR,
        numerics=fvm.Numerics(
            time_step_size=FVM_INITIAL_TIME_STEP * options.cell_size / 0.04,
            time_step_control=fvm.MaximumCourantTimeStep(
                maximum=0.9, maximum_time_step_size=FVM_MAX_TIME_STEP
            ),
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=KINEMATIC_VISCOSITY),
            schemes=fvm.DiscretizationConfig(
                convection_scheme="linear_upwind", gradient_scheme="gauss", time_scheme="backward"
            ),
            linear=fvm.LinearSolverConfig(
                pressure_solver="amg", pressure_tolerance=1.0e-7, pressure_relative_tolerance=0.005
            ),
            pimple=fvm.PimpleConfig(
                n_outer_correctors=2,
                n_nonorthogonal_correctors=1,
                velocity_relaxation=0.7,
                pressure_relaxation=0.3,
            ),
            turbulence=fvm.TurbulenceConfig.wale(),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=FREESTREAM_VELOCITY),
        run=fvm.RunPlan(end_time=options.end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(FIELD_INTERVAL, start_time=FIELD_START),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(flow_samplers(options.cell_size)),
        logging=fvm.LoggingConfig(console=False),
        mesh=wing_mesh(options.cell_size),
        boundaries=(
            # Particles supply the normal velocity and the normal derivative of tangential velocity.
            fvm.BoundaryConfig(
                name="numericalBoundary",
                velocity_value=FREESTREAM_VELOCITY,
                pressure_type="fixed_flux_pressure",
            ),
            fvm.BoundaryConfig.wall("wing"),
        ),
        cores=options.cores,
    )


def particle_samplers(cell_size: float) -> tuple[vpm.LineSampler | vpm.SurfaceSampler, ...]:
    """Return the samplers of the wake profiles and the slices in the particle domain."""
    y_min, y_max, z_min, z_max = VPM_SLICE_CROSS

    def line(
        start: tuple[float, float, float], end: tuple[float, float, float], name: str
    ) -> vpm.LineSampler:
        return vpm.LineSampler(
            start,
            end,
            spacing=PROFILE_SPACING * cell_size,
            include_derivatives=False,
            file_name=name,
            schedule=vpm.EveryTime(PROFILE_INTERVAL),
        )

    def plane(
        point: tuple[float, float, float],
        normal: tuple[float, float, float],
        bounds: tuple[float, float, float, float],
        name: str,
        spacing: float,
        start_time: float,
    ) -> vpm.SurfaceSampler:
        return vpm.SurfaceSampler(
            point,
            normal,
            bounds,
            spacing,
            include_derivatives=False,
            file_name=name,
            schedule=vpm.EveryTime(SLICE_INTERVAL, start_time=start_time),
            initial=start_time == 0.0,
        )

    def cross_plane(x: float, spacing: float, start_time: float) -> vpm.SurfaceSampler:
        name = f"vpm_slice_x{x:g}"
        point, normal = (x, 0.0, 0.0), (1.0, 0.0, 0.0)
        return plane(point, normal, VPM_SLICE_CROSS, name, spacing, start_time)

    spacing = PROFILE_SPACING * cell_size
    return (
        *(line((x, y_min, 0.0), (x, y_max, 0.0), f"vpm_transverse_x{x:g}") for x in WAKE_STATIONS),
        *(
            line((x, WAKE_HEIGHT, z_min), (x, WAKE_HEIGHT, z_max), f"vpm_spanwise_x{x:g}")
            for x in WAKE_STATIONS
        ),
        plane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), VPM_SLICE_Z0, "vpm_slice_z0", spacing, SLICE_START),
        *(cross_plane(x, spacing, SLICE_START) for x in WAKE_STATIONS),
        # The planes that the starting vortex crosses, from t = 0
        *(cross_plane(x, STARTING_VORTEX_SPACING, 0.0) for x in STARTING_VORTEX_PLANES),
    )


def particle_case(options: argparse.Namespace) -> vpm.VPMCase:
    """Return the particle case: the trailing vortices and the outer wake."""
    spacing = options.cell_size
    domain = on_lattice(VPM_DOMAIN, spacing)
    return vpm.VPMCase(
        name="coupled_naca4412_flow",
        directory=CASE_DIR,
        numerics=vpm.Numerics(
            time_step_size=VPM_MAX_COUPLING_INTERVAL,
            compute_device=options.compute_device,
            freestream_velocity=FREESTREAM_VELOCITY,
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=spacing,
                padding=5.0,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * spacing**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                solenoidal_projection=True,
                wall_fallback_limit=WALL_FALLBACK_LIMIT,
            ),
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                domain, outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0)
            ),
            domain_bounds=domain,
            max_n_particles=round(PARTICLE_LIMIT * (0.04 / spacing) ** 3),
        ),
        run=vpm.RunPlan(end_time=options.end_time),
        output=vpm.Output(schedule=vpm.EveryTime(FIELD_INTERVAL, start_time=FIELD_START)),
        samplers=vpm.Samplers(particle_samplers(spacing)),
        logging=vpm.LoggingConfig(console=False),
    )


def coupling_settings() -> coupler.CouplerConfig:
    """Return the tolerances of the coupling iterations and the backups."""
    return coupler.CouplerConfig(
        freestream_velocity=FREESTREAM_VELOCITY,
        normal_velocity_tolerance=COUPLING_TOLERANCE,
        normal_gradient_tolerance=COUPLING_TOLERANCE,
        transfer_diagnostic_interval_steps=TRANSFER_DIAGNOSTIC_INTERVAL_STEPS,
        backup=coupler.Backup(schedule=coupler.EveryTime(BACKUP_INTERVAL)),
    )


def parse_options(arguments: list[str] | None = None) -> argparse.Namespace:
    """Return the options of the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end time [s]")
    parser.add_argument(
        "--cell-size",
        type=float,
        default=CELL_SIZE,
        help="FVM cell size at the wing and particle spacing [m]; 0.03 (default) or 0.04",
    )
    parser.add_argument("--cores", type=int, default=FVM_CORES, help="MPI ranks of the FVM")
    parser.add_argument(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    return parser.parse_args(arguments)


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
