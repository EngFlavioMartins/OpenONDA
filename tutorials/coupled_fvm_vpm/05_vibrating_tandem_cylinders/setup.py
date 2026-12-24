#!/usr/bin/env python3
"""Coupled FVM-VPM flow past a cylinder vibrating in the wake of a fixed one, in three dimensions.

Two cylinders of diameter D have their centres 5 D apart along the stream at Re = 300. The
upstream cylinder is fixed; the downstream one rides on a spring across the stream, with the mass
ratio 2, the damping ratio 0.007 and the reduced velocity 6 of the three-dimensional simulations
of Carmo et al. (2011), J. Fluids Struct. 27, 503-522. A span of 2.04 D lies between free-slip
planes; ``--span 12`` runs the 12 D of the paper, between free-slip planes in place of its
periodic ends, and writes to ``span_12D/``. Each cylinder carries its own FVM domain; the two
domains do not touch: the particles alone carry the wake of the upstream cylinder across the gap.
The fluid force on the downstream wall drives its motion, and its box and mesh ride with it. Both
solvers are LES: the FVM with the WALE model, the particles with the spectral eddy viscosity of
the Kraichnan cusp.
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
REYNOLDS_NUMBER = 300.0
DENSITY = 1.0  # kg/m^3
# The stream ramps from 0.3 U to U over one natural period, so the light cylinder is not kicked
START_VELOCITY = (0.3, 0.0, 0.0)  # m/s
RAMP_TIME = 6.0  # s

# Cylinders: centres along the stream
CENTRE_SPACING = 5.0  # D
CYLINDERS = (("upstream", (0.0, 0.0)), ("downstream", (CENTRE_SPACING * DIAMETER, 0.0)))  # m

# Structure of the downstream cylinder, Carmo et al. (2011): a spring across the stream, reduced
# velocity U_r = U / (f_n D) with the natural frequency in vacuum
MASS_RATIO = 2.0  # 4 m / (rho pi D^2 L)
DAMPING_RATIO = 0.007  # b / (2 sqrt(k m))
REDUCED_VELOCITY = 6.0  # U_r, at the largest amplitude of their three-dimensional results

# Span between the free-slip planes
SPAN = 2.04  # m, 34 cells
FULL_SPAN = 12.0  # m, 200 cells: the span of Carmo et al. (2011), periodic there

# Start-up vortex behind each cylinder: it breaks the wake symmetry, and its spanwise modulation
# seeds the three-dimensional instability (modes A and B where the span holds them).
DISTURBANCE_AMPLITUDE = 5.0e-2  # m^2/s, streamfunction peak
DISTURBANCE_RADIUS = 0.5  # m
DISTURBANCE_CENTRE = 0.65  # m, downstream of the cylinder axis
SPANWISE_MODULATION = (0.2, 0.1)  # amplitudes of the two modes
MODE_WAVELENGTHS = (4.0, 1.0)  # D, of mode A and mode B behind a cylinder

# FVM mesh and near wake of each cylinder
CELL_SIZE = 0.06  # m, at the coupling interface and across the span; also the particle spacing
# Two octree levels finer: the wall shell holds 4 cells across the boundary layer at the stagnation
# point and 6 to 7 along the sides, where it is 0.07 to 0.18 D thick.
WALL_CELL_SIZE = 0.015  # m
SLAB_HALF_DEPTH_CELLS = 6  # half depth of the meshing slab [cells]
# FVM box of each cylinder, ahead of and behind its centre. Each replacement region ends about one
# recirculation length behind its cylinder (docs/user_guide/coupling.md, rule 3); the particles
# alone cross the gap of about 0.8 D between the boxes.
BOX_REACH = {"upstream": (1.6, 2.56), "downstream": (1.6, 3.04)}  # D
# The box of the vibrating cylinder sweeps its own wake and that of the upstream one across its sides
BOX_SIDE = {"upstream": 2.4, "downstream": 3.36}  # D, to each side
FVM_TIME_STEP = 0.006  # s, wall Courant number about 0.7 at the speed of the moving cylinder
# The particles are solved in the inertial frame, where the vibrating wall moves by at most
# 0.9 U times the coupling interval: 0.016 m, a quarter of the particle spacing
FVM_SUBSTEPS = 3  # per particle step
COUPLING_INTERVAL = FVM_SUBSTEPS * FVM_TIME_STEP  # s, 0.018
FVM_OUTER_CORRECTORS = 3  # converge the steps of the accelerating mesh
FVM_CORES = 4  # per domain
FULL_SPAN_FVM_CORES = 16  # per domain; the domains are solved one after the other

# VPM: particles in the outer wake; the fringe starts 7 D behind the downstream cylinder
VPM_DOMAIN = (-4.0, 22.0, -6.0, 6.0)  # m, x and y bounds
# Memory for the field of the images: 4 GiB leaves room for a second case on a 32 GB GPU
IMAGE_FIELD_MEMORY = vpm.GaussianSlabSettings(
    max_scratch_bytes=4 * 1024**3, max_plan_bytes=1024**3, max_total_bytes=5 * 1024**3
)
# Larger for the full span: its 2.6 million particles then fit one FFT block instead of four
FULL_SPAN_IMAGE_FIELD_MEMORY = vpm.GaussianSlabSettings(
    max_scratch_bytes=14 * 1024**3, max_plan_bytes=2 * 1024**3, max_total_bytes=15 * 1024**3
)
# Vorticity removal over two wake wavelengths (0.85 U times the natural period of 6 s)
OUTFLOW_FRINGE = 10.0  # m
CORE_RADIUS_RATIO = 1.05
VORTICITY_FLOOR = 0.03  # 1/s, remove weak diffused particles
PARTICLE_LIMIT = 2_000_000
FULL_SPAN_PARTICLE_LIMIT = 8_000_000  # above the 6.9 M of a wake that fills the particle domain

# FVM-VPM transfer of each cylinder
TRANSFER_INSET = 8.75  # cells between the outer FVM boundary and the transfer surface
BLEND_START = 2  # cells below the transfer surface
BLEND_END = 6  # cells below the transfer surface
COUPLING_ITERATIONS = 6  # maximum FVM solves per particle step
COUPLING_TOLERANCE = 1.0e-5  # boundary velocity and tangential-gradient tolerance
FIRST_ESTIMATE = "linear"  # boundary data at the end of an interval
TRANSFER_REMOVAL_THRESHOLD = 0.05  # 1/s, removal threshold of the replacement region
MOMENT_CORRECTION_FRACTION = 0.08  # largest moment correction, fraction of transferred strength
END_PERIODS = 20  # natural periods of 6 s; statistics after the first 8

# Output, whole multiples of the 0.018 s coupling interval
FORCE_INTERVAL = 0.036  # s, forces and cylinder motion, 167 per natural period
PROFILE_INTERVAL = 0.144  # s, transverse lines 2 and 4 D behind each cylinder
SLICE_INTERVAL = 0.468  # s, mid-span FVM slices for the contour plots
FIELD_INTERVAL = 0.198  # s, FVM and particle fields, 30 frames per natural period
FULL_SPAN_FIELD_INTERVAL = 0.108  # s, 56 frames per natural period
FULL_SPAN_FIELD_START = 108.0  # s, fields of the full span over the last two periods only
BACKUP_INTERVAL = 0.54  # s, coupled restart states; a run writes none when it is stopped
TRANSFER_DIAGNOSTIC_INTERVAL = 2.34  # s
FULL_SPAN_INTEGRALS_INTERVAL = 0.468  # s, particle integrals

CYLINDER_STL = CASE_DIR / "geometry/cylinder_long.stl"  # axis along z through the origin
CYLINDER_HALF_LENGTH = 1.5  # m, of CYLINDER_STL
KINEMATIC_VISCOSITY = FREESTREAM_VELOCITY[0] * DIAMETER / REYNOLDS_NUMBER  # m^2/s
DISPLACED_MASS = DENSITY * math.pi * DIAMETER**2 / 4.0  # kg per m of span


def layer_count(span: float) -> int:
    """Return the number of cells across ``span``, which has to be a whole number of them."""
    n_layers = round(span / CELL_SIZE)
    if n_layers < 1 or abs(n_layers * CELL_SIZE - span) > 1.0e-9 * span:
        raise ValueError(f"the span {span:g} m is not a whole number of {CELL_SIZE:g} m cells")
    return n_layers


def spanwise_modes(span: float) -> tuple[int, ...]:
    """Return the mode numbers m of the seeds cos(pi m s), s = (z - z_min) / span.

    Their wavelength is 2 span / m, and every m keeps zero slope at both slip planes.
    """
    if span < MODE_WAVELENGTHS[0] * DIAMETER:
        return (2, 4)  # one and two wavelengths across the span
    return tuple(max(1, round(2.0 * span / (length * DIAMETER))) for length in MODE_WAVELENGTHS)


def initial_velocity(position: np.ndarray, centre: tuple[float, float], span: float) -> np.ndarray:
    """Return the starting stream plus the curl of psi = A g(z) (1 - r^2/R^2)^4.

    The vortex lies behind the cylinder at ``centre``. g(z) = 1 + a1 cos(pi m1 s) + a2 cos(pi m2 s),
    s = (z - z_min) / span, has zero slope at both slip planes; the in-plane field stays
    divergence-free at every z.
    """
    x = position[:, 0] - centre[0] - DISTURBANCE_CENTRE
    y = position[:, 1] - centre[1]
    s = (position[:, 2] + 0.5 * span) / span
    modulation = 1.0 + sum(
        amplitude * np.cos(math.pi * mode * s)
        for amplitude, mode in zip(SPANWISE_MODULATION, spanwise_modes(span), strict=True)
    )
    support = np.maximum(1.0 - (x**2 + y**2) / DISTURBANCE_RADIUS**2, 0.0)
    swirl = 8.0 * DISTURBANCE_AMPLITUDE / DISTURBANCE_RADIUS**2 * support**3 * modulation

    velocity = np.tile(START_VELOCITY, (len(position), 1))
    velocity[:, 0] -= swirl * y
    velocity[:, 1] += swirl * x
    return velocity


def run_folder(options: argparse.Namespace) -> str:
    """Return the folder of the run below solution/, named after its span, wall layer and U_r."""
    parts = [f"span_{options.span / DIAMETER:g}D"] if options.span != SPAN else []
    if options.wall_layer:
        parts.append(f"layer_{options.wall_layer:g}D")
    return "/".join([*parts, f"ur_{options.reduced_velocity:g}"])


def mesh_name(name: str, options: argparse.Namespace) -> str | None:
    """Return the name of the stored mesh of a cylinder, or None for that of the test span."""
    parts = [f"span{options.span / DIAMETER:g}D"] if options.span != SPAN else []
    if options.wall_layer:
        parts.append(f"layer{options.wall_layer:g}D")
    return "_".join([name, *parts]) if parts else None


def cylinder_surface(name: str, centre: tuple[float, float], span: float) -> Path:
    """Return the STL file of the cylinder at ``centre``, past both span planes.

    The stored cylinder is moved, and stretched along its axis where the span needs it: every
    wall vertex of the extruded mesh lies on it.
    """
    half_length, label = CYLINDER_HALF_LENGTH, name
    if 0.5 * span >= CYLINDER_HALF_LENGTH:
        half_length = 0.5 * span + 0.5 * DIAMETER
        label = f"{name}_span{span / DIAMETER:g}D"
    elif centre == (0.0, 0.0):
        return CYLINDER_STL
    return msh.write_moved_stl(
        CYLINDER_STL,
        CASE_DIR / f"geometry/cylinder_{label}.stl",
        scale=(1.0, 1.0, half_length / CYLINDER_HALF_LENGTH),
        shift=(*centre, 0.0),
    )


def fvm_box(name: str, centre: tuple[float, float]) -> tuple[float, float, float, float]:
    """Return the x and y bounds in m of the FVM box around a cylinder at rest."""
    return (
        centre[0] - BOX_REACH[name][0] * DIAMETER,
        centre[0] + BOX_REACH[name][1] * DIAMETER,
        centre[1] - BOX_SIDE[name] * DIAMETER,
        centre[1] + BOX_SIDE[name] * DIAMETER,
    )


def cylinder_mesh(
    name: str, centre: tuple[float, float], span: float, wall_layer: float
) -> msh.ExtrudedCartesianMesher:
    """Return the mesher: an octree slab around a cylinder, its section extruded over the span.

    ``wall_layer`` in D is the distance over which the wall cells are kept; 0 leaves a shell of
    about three.
    """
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
    slab_depth = (-SLAB_HALF_DEPTH_CELLS * CELL_SIZE, SLAB_HALF_DEPTH_CELLS * CELL_SIZE)
    slab = msh.CartesianMesher(
        domain=msh.BoxDomain(bounds=(*fvm_box(name, centre), *slab_depth), patches=patches),
        surfaces=(msh.STLSurface(cylinder_surface(name, centre, span), patch="cylinder"),),
        max_cell_size=CELL_SIZE,
        # The exact lattice is anchored at the finest size; the interface keeps its own size
        cell_size_anchor=WALL_CELL_SIZE,
        patch_refinements=(
            msh.PatchRefinement("cylinder", WALL_CELL_SIZE, thickness=wall_layer * DIAMETER),
        ),
        surface_may_cross_domain_boundary=True,
    )
    levels = np.linspace(-0.5 * span, 0.5 * span, layer_count(span) + 1)
    return msh.ExtrudedCartesianMesher(
        source=slab,
        domain=msh.BoxDomain(
            bounds=(*slab.domain.bounds[:4], -0.5 * span, 0.5 * span), patches=patches
        ),
        levels=tuple(float(z) for z in levels),
    )


def elastic_mount(options: argparse.Namespace) -> fvm.MeshMotion:
    """Return the spring that carries the downstream cylinder with its box, across the stream."""
    mass = MASS_RATIO * DISPLACED_MASS * options.span  # kg
    natural_frequency = FREESTREAM_VELOCITY[0] / (options.reduced_velocity * DIAMETER)  # Hz
    stiffness = (2.0 * math.pi * natural_frequency) ** 2 * mass  # N/m
    return fvm.MeshMotion(
        fvm.ElasticMount(
            mass=mass,
            stiffness=stiffness,
            damping=2.0 * DAMPING_RATIO * math.sqrt(stiffness * mass),
            directions=((0.0, 1.0, 0.0),),
            patch_names=("cylinder",),
            # The ideal added mass: the staggered fluid force of a body this light diverges
            # without it
            added_mass=DISPLACED_MASS * options.span,
        )
    )


def field_schedule(options: argparse.Namespace, every_time: type[fvm.EveryTime]) -> fvm.EveryTime:
    """Return when the fields are saved, as an ``EveryTime`` of either solver."""
    if options.span == SPAN:
        return every_time(FIELD_INTERVAL)
    return every_time(FULL_SPAN_FIELD_INTERVAL, start_time=FULL_SPAN_FIELD_START)


def flow_samplers(
    name: str, centre: tuple[float, float], options: argparse.Namespace
) -> tuple[fvm.ForceSampler | fvm.SurfaceSampler | fvm.MotionSampler, ...]:
    """Return the forces, the mid-span slice and, of the moving cylinder, the motion."""
    samplers = (
        # Pressure and viscous forces and moments on the cylinder span
        fvm.ForceSampler(
            patch_names=["cylinder"],
            reference_velocity=FREESTREAM_VELOCITY[0],
            reference_area=DIAMETER * options.span,
            reference_length=DIAMETER,
            moment_centre=(*centre, 0.0),
            schedule=fvm.EveryTime(FORCE_INTERVAL),
        ),
        # Mid-span section for the contour plots
        fvm.SurfaceSampler(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            fvm_box(name, centre),
            0.5 * CELL_SIZE,
            file_name="fvm_slice_z0",
            schedule=fvm.EveryTime(SLICE_INTERVAL),
        ),
    )
    if name == "upstream":
        return samplers
    return (*samplers, fvm.MotionSampler(schedule=fvm.EveryTime(FORCE_INTERVAL)))


def flow_case(name: str, centre: tuple[float, float], options: argparse.Namespace) -> fvm.FVMCase:
    """Return the FVM case of the cylinder ``name`` with its axis at ``centre``, x and y in m."""
    return fvm.FVMCase(
        name=name,
        directory=CASE_DIR,
        variant=f"{run_folder(options)}/{name}",
        mesh_name=mesh_name(name, options),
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
        initial_conditions=fvm.InitialFields(velocity=START_VELOCITY),
        run=fvm.RunPlan(end_time=options.end_time),
        output=fvm.Output(
            schedule=field_schedule(options, fvm.EveryTime), compression="lz4", ghost_layers=0
        ),
        samplers=fvm.Samplers(flow_samplers(name, centre, options)),
        logging=fvm.LoggingConfig(console=False),
        mesh=cylinder_mesh(name, centre, options.span, options.wall_layer),
        boundaries=(
            # Particles supply the normal velocity and the normal derivative of tangential velocity
            fvm.BoundaryConfig(
                name="numericalBoundary",
                velocity_value=START_VELOCITY,
                pressure_type="fixed_flux_pressure",
            ),
            # The free-slip span planes of the particles
            fvm.BoundaryConfig.slip("zmin"),
            fvm.BoundaryConfig.slip("zmax"),
            fvm.BoundaryConfig.wall("cylinder"),
        ),
        mesh_motion=elastic_mount(options) if name == "downstream" else None,
        cores=options.cores,
    )


def coupling_settings(name: str, centre: tuple[float, float], span: float) -> coupler.CouplerConfig:
    """Return how the particles and the FVM box of one cylinder exchange vorticity."""
    xmin, xmax, ymin, ymax = fvm_box(name, centre)
    inset = TRANSFER_INSET * CELL_SIZE
    return coupler.CouplerConfig(
        freestream_velocity=FREESTREAM_VELOCITY,
        freestream=coupler.VelocityRamp(
            initial=START_VELOCITY, final=FREESTREAM_VELOCITY, start_time=0.0, end_time=RAMP_TIME
        ),
        # A wake vortex crossing the uncorrected outer strip raises the mismatch for a short time
        boundary_mismatch_limit=2.5,
        boundary_mismatch_rms_limit=0.2,
        transfer_region_bounds=(
            xmin + inset,
            xmax - inset,
            ymin + inset,
            ymax - inset,
            -0.5 * span,
            0.5 * span,
        ),
        blend_start_depth=BLEND_START * CELL_SIZE,
        blend_end_depth=BLEND_END * CELL_SIZE,
        max_coupling_iterations=COUPLING_ITERATIONS,
        normal_velocity_tolerance=COUPLING_TOLERANCE,
        normal_gradient_tolerance=COUPLING_TOLERANCE,
        boundary_data_extrapolation=FIRST_ESTIMATE,
        transfer_removal_threshold=TRANSFER_REMOVAL_THRESHOLD,
        max_moment_correction_fraction=MOMENT_CORRECTION_FRACTION,
        transfer_diagnostic_interval_steps=round(TRANSFER_DIAGNOSTIC_INTERVAL / COUPLING_INTERVAL),
        backup=coupler.Backup(schedule=coupler.EveryTime(BACKUP_INTERVAL)),
    )


def wake_samplers(span: float) -> tuple[vpm.LineSampler | vpm.FlowIntegralsSampler, ...]:
    """Return the integrals over the particles and the lines 2 and 4 D behind each cylinder."""
    profiles = vpm.EveryTime(PROFILE_INTERVAL)
    places = [
        (f"{name}_{{}}_x{distance:g}D", centre[0] + distance, centre[1])
        for name, centre in CYLINDERS
        for distance in (2.0, 4.0)
    ]
    samplers = [
        vpm.FlowIntegralsSampler(
            schedule=vpm.EveryTime(
                COUPLING_INTERVAL if span == SPAN else FULL_SPAN_INTEGRALS_INTERVAL
            )
        )
    ]
    samplers += [
        vpm.LineSampler(
            (x, y - 4.0, 0.0),
            (x, y + 4.0, 0.0),
            spacing=0.1,
            include_derivatives=True,
            file_name=file_name.format("transverse"),
            schedule=profiles,
        )
        for file_name, x, y in places
    ]
    if span >= MODE_WAVELENGTHS[0] * DIAMETER:
        samplers += [
            vpm.LineSampler(
                (x, y, -0.5 * span),
                (x, y, 0.5 * span),
                spacing=0.5 * CELL_SIZE,
                include_derivatives=True,
                file_name=file_name.format("spanwise"),
                schedule=profiles,
            )
            for file_name, x, y in places
        ]
    return tuple(samplers)


def particle_case(options: argparse.Namespace) -> vpm.VPMCase:
    """Return the particle case of the outer wake of both cylinders."""
    full = options.span != SPAN
    span_planes = (-0.5 * options.span, 0.5 * options.span)
    # Diffusion stages for the particle spacing and time step
    fourier_number = KINEMATIC_VISCOSITY * COUPLING_INTERVAL / CELL_SIZE**2
    diffusion_stages = math.floor(12.0 * fourier_number) + 1
    return vpm.VPMCase(
        name="coupled_vibrating_tandem_cylinders",
        directory=CASE_DIR,
        variant=run_folder(options),
        numerics=vpm.Numerics(
            time_step_size=COUPLING_INTERVAL,
            compute_device=options.compute_device,
            freestream_velocity=FREESTREAM_VELOCITY,
            integrator=vpm.RK2(),
            # Full 3D induction of the particles and all their images in the span planes
            induction=vpm.SlipSlabInduction(
                vpm.FMMInduction(),
                z_min=span_planes[0],
                z_max=span_planes[1],
                gaussian_mesh_settings=(
                    FULL_SPAN_IMAGE_FIELD_MEMORY if full else IMAGE_FIELD_MEMORY
                ),
            ),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=CELL_SIZE,
                padding=max(5.0, diffusion_stages + 1.0),
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * CELL_SIZE**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                # Removes the divergent part that remeshing leaves in the lattice vorticity,
                # which stretching amplifies in the three-dimensional wake
                solenoidal_projection=True,
            ),
            # Eddy viscosity of the Kraichnan cusp on the diffusion lattice
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                (*VPM_DOMAIN, *span_planes),
                outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0),
            ),
            domain_bounds=(*VPM_DOMAIN, *span_planes),
            max_n_particles=FULL_SPAN_PARTICLE_LIMIT if full else PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=options.end_time),
        output=vpm.Output(schedule=field_schedule(options, vpm.EveryTime)),
        samplers=vpm.Samplers(wake_samplers(options.span)),
        logging=vpm.LoggingConfig(console=False),
    )


def parse_options(arguments: list[str] | None = None) -> argparse.Namespace:
    """Return the options of the command line, with the defaults that depend on the span."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--end-time", type=float, default=None, help="end time [s]; default 20 natural periods"
    )
    parser.add_argument(
        "--reduced-velocity",
        type=float,
        default=REDUCED_VELOCITY,
        help="U_r = U / (f_n D) of the downstream cylinder, f_n in vacuum",
    )
    parser.add_argument(
        "--span",
        type=float,
        default=FULL_SPAN / DIAMETER,
        help=f"span between the slip planes [D], a whole number of cells; {FULL_SPAN:g} is the"
        " span of Carmo et al.",
    )
    parser.add_argument(
        "--wall-layer",
        type=float,
        default=0.0,
        help="thickness [D] over which the wall cell size is kept; 0 keeps the default shell of"
        " about three cells, so the stored mesh and a restart stay as they are",
    )
    parser.add_argument(
        "--cores",
        type=int,
        default=None,
        help=f"MPI ranks of the FVM; default {FVM_CORES}, {FULL_SPAN_FVM_CORES} on the full span",
    )
    parser.add_argument(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    options = parser.parse_args(arguments)
    options.span *= DIAMETER  # m
    if options.end_time is None:  # a whole number of coupling intervals
        natural_period = options.reduced_velocity * DIAMETER / FREESTREAM_VELOCITY[0]  # s
        options.end_time = (
            round(END_PERIODS * natural_period / COUPLING_INTERVAL) * COUPLING_INTERVAL
        )
    if options.cores is None:
        options.cores = FVM_CORES if options.span == SPAN else FULL_SPAN_FVM_CORES
    return options


def build_case(
    options: argparse.Namespace | None = None,
) -> tuple[tuple[fvm.FVMCase, ...], vpm.VPMCase, tuple[coupler.CouplerConfig, ...]]:
    """Return the FVM cases of both cylinders, the particle case and the coupling settings.

    ``options`` are those of :func:`parse_options`, by default without any argument.
    """
    options = options or parse_options([])
    return (
        tuple(flow_case(name, centre, options) for name, centre in CYLINDERS),
        particle_case(options),
        tuple(coupling_settings(name, centre, options.span) for name, centre in CYLINDERS),
    )


def main() -> None:
    options = parse_options()
    with coupler.CoupledSolver(*build_case(options)) as solver:
        # The startup vortex behind each cylinder; a restart replaces it with the backup
        for domain, (_, centre) in zip(solver.domains, CYLINDERS, strict=True):
            domain.fvm_solver.set_initial_velocity(
                lambda position, centre=centre: initial_velocity(position, centre, options.span)
            )
        solver.run(start_from="latest")


if __name__ == "__main__":
    main()
