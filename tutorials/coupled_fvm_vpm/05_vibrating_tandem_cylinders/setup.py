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
from dataclasses import replace
import math
from pathlib import Path

import numpy as np

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm

from geometry.cylinder_surface import CYLINDER_HALF_LENGTH, CYLINDER_STL, write_cylinder_stl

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
WALL_CELL_SIZE = (
    0.015  # m, two octree levels finer: the wall shell holds 4 cells across the boundary layer at
    #      the stagnation point and 6 to 7 along the sides (thickness 0.07 to 0.18 D)
)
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
FVM_SUBSTEPS = 3  # per particle step: coupling interval 0.018 s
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


def layer_count(span):
    """Number of interface cells across ``span``, which has to be a whole number of them."""
    n_layers = round(span / CELL_SIZE)
    if n_layers < 1 or abs(n_layers * CELL_SIZE - span) > 1.0e-9 * span:
        raise ValueError(f"the span {span:g} m is not a whole number of {CELL_SIZE:g} m cells")
    return n_layers


def structure(span, reduced_velocity=REDUCED_VELOCITY):
    """Mass, stiffness and damping in kg, N/m and N s/m of the modelled span."""
    mass = MASS_RATIO * DENSITY * math.pi * DIAMETER**2 / 4.0 * span
    natural_frequency = FREESTREAM_VELOCITY[0] / (reduced_velocity * DIAMETER)  # Hz
    stiffness = (2.0 * math.pi * natural_frequency) ** 2 * mass
    damping = 2.0 * DAMPING_RATIO * math.sqrt(stiffness * mass)
    return mass, stiffness, damping


def default_end_time(reduced_velocity=REDUCED_VELOCITY):
    """END_PERIODS natural periods, as a whole number of coupling intervals [s]."""
    interval = FVM_SUBSTEPS * FVM_TIME_STEP
    return (
        round(END_PERIODS * reduced_velocity * DIAMETER / FREESTREAM_VELOCITY[0] / interval)
        * interval
    )


def spanwise_modes(span):
    """Mode numbers m of the seeds cos(pi m s), s = (z - z_min) / span, of wavelength 2 span / m.

    Every m keeps zero slope at both slip planes.
    """
    if span < MODE_WAVELENGTHS[0] * DIAMETER:
        return (2, 4)  # one and two wavelengths across the span
    return tuple(max(1, round(2.0 * span / (length * DIAMETER))) for length in MODE_WAVELENGTHS)


def run_variant(span, reduced_velocity, wall_layer=0.0):
    """Output folder of a run: the reduced velocity, below the span folder of a span other than SPAN.

    A wall layer adds ``layer_<thickness>D`` between the two.
    """
    prefix = "" if span == SPAN else f"span_{span / DIAMETER:g}D/"
    layer = f"layer_{wall_layer:g}D/" if wall_layer else ""
    return f"{prefix}{layer}ur_{reduced_velocity:g}"


def mesh_name(name, span, wall_layer):
    """Stored mesh of a cylinder; None selects the default one."""
    parts = []
    if span != SPAN:
        parts.append(f"span{span / DIAMETER:g}D")
    if wall_layer:
        parts.append(f"layer{wall_layer:g}D")
    return "_".join([name, *parts]) if parts else None


def initial_velocity(position, centre, span=SPAN):
    """The starting stream plus the curl of psi = A g(z) (1 - r^2/R^2)^4 behind the cylinder at ``centre``.

    g(z) = 1 + a1 cos(pi m1 s) + a2 cos(pi m2 s), s = (z - z_min) / span, has zero slope at
    both slip planes; the in-plane field stays divergence-free at every z.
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


def build_cylinder(
    name,
    centre,
    run_name,
    end_time,
    reduced_velocity=REDUCED_VELOCITY,
    directory=CASE_DIR,
    span=SPAN,
    wall_layer=0.0,
):
    """Return the FVM case and the coupling settings of the cylinder at ``centre`` (x, y) in m.

    ``wall_layer`` [D] keeps the wall cell size over that distance from the wall; 0 leaves the
    default shell of about three cells.
    """
    cell_size = CELL_SIZE
    coupling_time_step = FVM_SUBSTEPS * FVM_TIME_STEP
    kinematic_viscosity = FREESTREAM_VELOCITY[0] * DIAMETER / REYNOLDS_NUMBER  # m^2/s
    half_span = 0.5 * span
    field_interval = FIELD_INTERVAL if span == SPAN else FULL_SPAN_FIELD_INTERVAL
    field_start = 0.0 if span == SPAN else FULL_SPAN_FIELD_START
    n_layers = layer_count(span)

    # FVM domain and transfer region, centred on this cylinder
    centre_x, centre_y = centre
    bounds = (
        centre_x - BOX_REACH[name][0] * DIAMETER,
        centre_x + BOX_REACH[name][1] * DIAMETER,
        centre_y - BOX_SIDE[name] * DIAMETER,
        centre_y + BOX_SIDE[name] * DIAMETER,
    )
    inset = TRANSFER_INSET * cell_size
    transfer_region = (bounds[0] + inset, bounds[1] - inset, bounds[2] + inset, bounds[3] - inset)

    # Mesh a slab through the long cylinder, then extrude its section across the span in
    # layers of one interface cell. Every wall vertex of the extruded mesh has to lie on the
    # surface, so the cylinder reaches past both span planes
    if half_span < CYLINDER_HALF_LENGTH:
        surface = (
            CYLINDER_STL
            if centre == (0.0, 0.0)
            else write_cylinder_stl(Path(directory) / f"geometry/cylinder_{name}.stl", centre)
        )
    else:
        surface = write_cylinder_stl(
            Path(directory) / f"geometry/cylinder_{name}_span{span / DIAMETER:g}D.stl",
            centre,
            half_span + 0.5 * DIAMETER,
        )
    patches = msh.BoxPatches(
        xmin="numericalBoundary",
        xmax="numericalBoundary",
        ymin="numericalBoundary",
        ymax="numericalBoundary",
        zmin="zmin",
        zmax="zmax",
        coupling=("numericalBoundary",),
    )
    slab_half_depth = SLAB_HALF_DEPTH_CELLS * cell_size
    slab = msh.CartesianMesher(
        domain=msh.BoxDomain(bounds=(*bounds, -slab_half_depth, slab_half_depth), patches=patches),
        surfaces=(msh.STLSurface(surface, patch="cylinder"),),
        max_cell_size=cell_size,
        # The exact lattice is anchored at the finest size; the interface keeps cell_size cells
        cell_size_anchor=WALL_CELL_SIZE,
        patch_refinements=(
            msh.PatchRefinement("cylinder", WALL_CELL_SIZE, thickness=wall_layer * DIAMETER),
        ),
        surface_may_cross_domain_boundary=True,
    )
    mesh = msh.ExtrudedCartesianMesher(
        source=slab,
        domain=msh.BoxDomain(
            bounds=(*slab.domain.bounds[:4], -half_span, half_span), patches=patches
        ),
        levels=tuple(float(z) for z in np.linspace(-half_span, half_span, n_layers + 1)),
    )

    samplers = [
        # Pressure and viscous forces and moments on the cylinder span
        fvm.ForceSampler(
            patch_names=["cylinder"],
            reference_velocity=FREESTREAM_VELOCITY[0],
            reference_area=DIAMETER * span,
            reference_length=DIAMETER,
            moment_centre=(centre_x, centre_y, 0.0),
            schedule=fvm.EveryTime(FORCE_INTERVAL),
        ),
        # Mid-span section for the contour plots
        fvm.SurfaceSampler(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            bounds,
            0.5 * cell_size,
            file_name="fvm_slice_z0",
            schedule=fvm.EveryTime(SLICE_INTERVAL),
        ),
    ]
    motion = None
    if name == "downstream":
        mass, stiffness, damping = structure(span, reduced_velocity)
        motion = fvm.MeshMotion(
            fvm.ElasticMount(
                mass=mass,
                stiffness=stiffness,
                damping=damping,
                directions=((0.0, 1.0, 0.0),),
                patch_names=("cylinder",),
                # The ideal added mass: the staggered fluid force of a body this light diverges
                # without it
                added_mass=DENSITY * math.pi * DIAMETER**2 / 4.0 * span,
            )
        )
        samplers.append(fvm.MotionSampler(schedule=fvm.EveryTime(FORCE_INTERVAL)))
    flow = fvm.FVMCase(
        name=name,
        directory=directory,
        variant=f"{run_name}/{name}",
        # A longer span or a wall layer meshes differently: its own stored mesh
        mesh_name=mesh_name(name, span, wall_layer),
        numerics=fvm.Numerics(
            time_step_size=FVM_TIME_STEP,
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=kinematic_viscosity),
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
        run=fvm.RunPlan(end_time=end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(field_interval, start_time=field_start),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(tuple(samplers)),
        logging=fvm.LoggingConfig(console=False),
        mesh=mesh,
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
        mesh_motion=motion,
        cores=FVM_CORES if span == SPAN else FULL_SPAN_FVM_CORES,
    )
    coupling = coupler.CouplerConfig(
        freestream_velocity=FREESTREAM_VELOCITY,
        freestream=coupler.VelocityRamp(
            initial=START_VELOCITY, final=FREESTREAM_VELOCITY, start_time=0.0, end_time=RAMP_TIME
        ),
        # A wake vortex crossing the uncorrected outer strip raises the mismatch for a short time
        boundary_mismatch_limit=2.5,
        boundary_mismatch_rms_limit=0.2,
        transfer_region_bounds=(*transfer_region, -half_span, half_span),
        blend_start_depth=BLEND_START * cell_size,
        blend_end_depth=BLEND_END * cell_size,
        max_coupling_iterations=COUPLING_ITERATIONS,
        normal_velocity_tolerance=COUPLING_TOLERANCE,
        normal_gradient_tolerance=COUPLING_TOLERANCE,
        boundary_data_extrapolation=FIRST_ESTIMATE,
        transfer_removal_threshold=TRANSFER_REMOVAL_THRESHOLD,
        max_moment_correction_fraction=MOMENT_CORRECTION_FRACTION,
        transfer_diagnostic_interval_steps=round(TRANSFER_DIAGNOSTIC_INTERVAL / coupling_time_step),
        backup=coupler.Backup(schedule=coupler.EveryTime(BACKUP_INTERVAL)),
    )
    return flow, coupling


def build_particles(run_name, end_time, compute_device="auto", directory=CASE_DIR, span=SPAN):
    """Return the particle case of the outer wake of both cylinders."""
    kinematic_viscosity = FREESTREAM_VELOCITY[0] * DIAMETER / REYNOLDS_NUMBER  # m^2/s
    cell_size = CELL_SIZE
    coupling_time_step = FVM_SUBSTEPS * FVM_TIME_STEP
    half_span = 0.5 * span
    field_interval = FIELD_INTERVAL if span == SPAN else FULL_SPAN_FIELD_INTERVAL
    field_start = 0.0 if span == SPAN else FULL_SPAN_FIELD_START
    layer_count(span)

    # Diffusion stages for the particle spacing and time step
    fourier_number = kinematic_viscosity * coupling_time_step / cell_size**2
    diffusion_stages = math.floor(12.0 * fourier_number) + 1
    profiles = vpm.EveryTime(PROFILE_INTERVAL)
    spanwise_lines = ()
    if span >= MODE_WAVELENGTHS[0] * DIAMETER:
        spanwise_lines = tuple(
            vpm.LineSampler(
                (centre[0] + distance, centre[1], -half_span),
                (centre[0] + distance, centre[1], half_span),
                spacing=0.5 * cell_size,
                include_derivatives=True,
                file_name=f"{name}_spanwise_x{distance:g}D",
                schedule=profiles,
            )
            for name, centre in CYLINDERS
            for distance in (2.0, 4.0)
        )
    return vpm.VPMCase(
        name="coupled_vibrating_tandem_cylinders",
        directory=directory,
        variant=run_name,
        numerics=vpm.Numerics(
            time_step_size=coupling_time_step,
            compute_device=compute_device,
            freestream_velocity=FREESTREAM_VELOCITY,
            integrator=vpm.RK2(),
            # Full 3D induction of the particles and all their images in the span planes
            induction=vpm.SlipSlabInduction(
                vpm.FMMInduction(),
                z_min=-half_span,
                z_max=half_span,
                gaussian_mesh_settings=(
                    IMAGE_FIELD_MEMORY if span == SPAN else FULL_SPAN_IMAGE_FIELD_MEMORY
                ),
            ),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=cell_size,
                padding=max(5.0, diffusion_stages + 1.0),
                kinematic_viscosity=kinematic_viscosity,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * cell_size**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                # Removes the divergent part that remeshing leaves in the lattice vorticity,
                # which stretching amplifies in the three-dimensional wake
                solenoidal_projection=True,
            ),
            # Eddy viscosity of the Kraichnan cusp on the diffusion lattice
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                (*VPM_DOMAIN, -half_span, half_span),
                outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0),
            ),
            domain_bounds=(*VPM_DOMAIN, -half_span, half_span),
            max_n_particles=PARTICLE_LIMIT if span == SPAN else FULL_SPAN_PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=end_time),
        output=vpm.Output(schedule=vpm.EveryTime(field_interval, start_time=field_start)),
        samplers=vpm.Samplers(
            (
                # Total strength, impulse, count and fringe removal every interval
                vpm.FlowIntegralsSampler(
                    schedule=vpm.EveryTime(
                        coupling_time_step if span == SPAN else FULL_SPAN_INTEGRALS_INTERVAL
                    )
                ),
                # Transverse lines 2 and 4 D behind each cylinder, at mid-span
                *(
                    vpm.LineSampler(
                        (centre[0] + distance, centre[1] - 4.0, 0.0),
                        (centre[0] + distance, centre[1] + 4.0, 0.0),
                        spacing=0.1,
                        include_derivatives=True,
                        file_name=f"{name}_transverse_x{distance:g}D",
                        schedule=profiles,
                    )
                    for name, centre in CYLINDERS
                    for distance in (2.0, 4.0)
                ),
                *spanwise_lines,
            )
        ),
        logging=vpm.LoggingConfig(console=False),
    )


def build_case(
    end_time=None,
    compute_device="auto",
    reduced_velocity=REDUCED_VELOCITY,
    span=SPAN,
    wall_layer=0.0,
):
    """Return the FVM cases and coupling settings of both cylinders and the particle case.

    The output goes to ``ur_<U_r>``, below ``span_<span>D/`` for a span other than SPAN and
    ``layer_<wall_layer>D/`` for a wall layer.
    """
    if end_time is None:
        end_time = default_end_time(reduced_velocity)
    run_name = run_variant(span, reduced_velocity, wall_layer)
    domains = [
        build_cylinder(
            name, centre, run_name, end_time, reduced_velocity, span=span, wall_layer=wall_layer
        )
        for name, centre in CYLINDERS
    ]
    flows, couplings = zip(*domains, strict=True)
    particles = build_particles(run_name, end_time, compute_device=compute_device, span=span)
    return flows, particles, couplings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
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
    arguments = parser.parse_args()
    span = arguments.span * DIAMETER
    flows, particles, couplings = build_case(
        arguments.end_time,
        arguments.compute_device,
        arguments.reduced_velocity,
        span,
        arguments.wall_layer,
    )
    if arguments.cores is not None:
        flows = tuple(replace(flow, cores=arguments.cores) for flow in flows)
    with coupler.CoupledSolver(flows, particles, couplings) as solver:
        # The startup vortex behind each cylinder; a restart replaces it with the backup
        for domain, (_, centre) in zip(solver.domains, CYLINDERS, strict=True):
            fvm_solver = domain.fvm_solver
            cell_centres = fvm_solver.geo_data["cell_centre"][: fvm_solver.mesh_data["n_cells"]]
            fvm_solver.set_initial_velocity(initial_velocity(cell_centres, centre, span))
        solver.run(start_from="latest")
