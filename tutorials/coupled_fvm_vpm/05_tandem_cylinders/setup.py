#!/usr/bin/env python3
"""Coupled FVM–VPM flow past two cylinders in tandem at Re = 500, in three dimensions.

Two cylinders of diameter D have their centres 5 D apart along the stream, the spacing and
Reynolds number of the three-dimensional simulations of Papaioannou et al. (2006), J. Fluid
Mech. 558, 387-413, table 2. A span of 2.08 D lies between free-slip planes; ``--span 9.42``
runs the span of the paper, 3 pi D to 0.05 %, between free-slip planes in place of its periodic
ends, and writes to ``span_9.42D/``. Each cylinder
carries its own FVM domain; the two domains do not touch: the particles alone carry the
wake of the upstream cylinder across the gap to the downstream one, whose outer boundary
takes its data from the same particle field. Both solvers are LES: the FVM with the
equilibrium Smagorinsky model, the particles with the spectral eddy viscosity of the
Kraichnan cusp. With ``--heave-frequency`` the downstream cylinder heaves across the
stream, y = 0.2 D sin(2 pi f t), on its own moving mesh.
"""

import argparse
import math
from pathlib import Path

import numpy as np

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm

from assets.cylinder_surface import CYLINDER_HALF_LENGTH, CYLINDER_STL, write_cylinder_stl

CASE_DIR = Path(__file__).resolve().parent

# Flow
DIAMETER = 1.0  # m
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s
REYNOLDS_NUMBER = 500.0
DENSITY = 1.0  # kg/m^3

# Cylinders: centres along the stream
CENTRE_SPACING = 5.0  # D
CYLINDERS = (("upstream", (0.0, 0.0)), ("downstream", (CENTRE_SPACING * DIAMETER, 0.0)))  # m
HEAVE_AMPLITUDE = 0.2  # D, of the downstream cylinder with --heave-frequency

# Span between the free-slip planes
SPAN = 2.08  # m, 26 cells
# The span of Papaioannou et al. is 3 pi D, periodic. The slip-slab induction needs its planes on
# lattice nodes, so the full span is 157 cells of 0.06 m: 9.42 D, 3 pi D to 0.05 %. It holds every
# spanwise wavelength 3 pi D / n of their box, but mirror-symmetric at the planes
FULL_SPAN = 9.42  # m, 157 cells

# Startup vortex behind each cylinder: breaks the wake symmetry and starts shedding; its
# spanwise modulation starts the three-dimensional instability, which a planar start between
# slip planes would never reach. A short span takes the modes of one and two wavelengths across
# it; a span that holds mode A takes the slip-plane modes nearest mode A and mode B
DISTURBANCE_AMPLITUDE = 5.0e-2  # m^2/s, streamfunction peak
DISTURBANCE_RADIUS = 0.5  # m
DISTURBANCE_CENTRE = 0.65  # m, downstream of the cylinder axis
SPANWISE_MODULATION = (0.2, 0.1)  # amplitudes of the two modes
MODE_WAVELENGTHS = (4.0, 1.0)  # D, of mode A and mode B behind a cylinder

# FVM mesh and near wake of each cylinder
CELL_SIZE = 0.08  # m, at the coupling interface and across the span; also the particle spacing
WALL_CELL_SIZE = 0.02  # m, two octree levels finer, about six cells across the separating layer
SLAB_HALF_DEPTH_CELLS = 6  # half depth of the meshing slab [cells]
# FVM box of each cylinder, ahead of and behind its centre in D, the same for both. On the full
# span (0.06 m spacing) both come out 4.2 D long, [-1.62, 2.58] and [-1.64, 2.56] D about their
# centres: the mesher moves each face out to one lattice shared by both domains, of 0.03 m, on
# which the 5 D between the centres is not a whole number of nodes. The boxes leave a gap of 0.78 D
# that the particles alone cross. Each holds the recirculation behind its cylinder (1.68 D behind
# the upstream one, measured on a 9.44 D span over t = 6-15 s); its replacement region, 14.75
# spacings (0.885 D) inside the box, ends at about 1.68 D = 1.0 L_r (the placement study's X2:
# lift amplitude -0.6 percentage points against its converged box). The full placement rule,
# x_fr >= 1.14 L_r, would end the upstream box at 2.8 D and leave 0.6 D. The boxes start 1.6 D
# ahead of their cylinders, the shortest inflow of the study.
BOX_REACH = {"upstream": (1.6, 2.56), "downstream": (1.6, 2.56)}  # D
BOX_SIDE = 2.4  # D, to each side: the wake fluctuation on the side faces stays below 0.2 U
FVM_TIME_STEP = 0.008  # s, wall Courant number about 0.6
FVM_SUBSTEPS = 6  # per particle step: coupling interval 0.048 s
# The full span on a GPU of 32 GB or more (DelftBlue): particles and interface cells of 0.06 m, a
# 0.015 m wall cell (about eight cells across the separating layer) and the FVM step of the short
# span, six per coupling interval of 0.048 s: a wall Courant number of about 0.8, as case 04's
FULL_SPAN_CELL_SIZE = 0.06  # m
FULL_SPAN_WALL_CELL_SIZE = 0.015  # m
FULL_SPAN_FVM_TIME_STEP = 0.008  # s
FULL_SPAN_FVM_SUBSTEPS = 6
FVM_OUTER_CORRECTORS = 2
FVM_CORES = 4  # per domain
FULL_SPAN_FVM_CORES = 48  # per domain; the domains are solved one after the other

# VPM: particles in the outer wake; the fringe starts 10 D behind the downstream cylinder
VPM_DOMAIN = (-4.0, 25.0, -5.0, 5.0)  # m, x and y bounds
# Smooth vorticity removal near the downstream boundary over two wake wavelengths, 0.85 U times the
# shedding period of 5.2 s: a shorter fringe leaves the tail of the street missing and biases the
# lift (case 01)
OUTFLOW_FRINGE = 10.0  # m
CORE_RADIUS_RATIO = 1.05
VORTICITY_FLOOR = 0.01  # 1/s, remove weak diffused particles
PARTICLE_LIMIT = 2_000_000  # for SPAN; a longer span scales it with its length

# FVM–VPM transfer of each cylinder: the baseline of case 01
TRANSFER_INSET = 8.75  # cells between the outer FVM boundary and the transfer surface
BLEND_START = 2  # cells below the transfer surface
BLEND_END = 6  # cells below the transfer surface
COUPLING_ITERATIONS = 6  # maximum FVM solves per particle step
COUPLING_TOLERANCE = 1.0e-5  # boundary velocity and tangential-gradient tolerance
FIRST_ESTIMATE = "linear"  # boundary data at the end of an interval
TRANSFER_REMOVAL_THRESHOLD = 0.05  # 1/s, removal threshold of the replacement region
MOMENT_CORRECTION_FRACTION = 0.08  # largest moment correction, fraction of transferred strength
END_TIME = 110.4  # s, 21 shedding periods of 5.2 s; statistics over the last 12

# Output, whole multiples of the 0.048 s coupling interval: forces every interval and wake lines
# every third (108 and 36 per shedding period of 5.2 s), particle integrals every interval
FORCE_INTERVAL = 0.048  # s
PROFILE_INTERVAL = 0.144  # s, transverse lines 2 and 4 D behind each cylinder
SLICE_INTERVAL = 0.48  # s, mid-span FVM slices for the contour plots
# FVM and particle fields every four coupling intervals from the start, 575 frames over 110.4 s:
# a video of 19 s at 30 frames per second
FIELD_INTERVAL = 0.192  # s
# The full span, for the presentation videos: fields every second coupling interval, 1,150 frames over 110.4 s,
# 54 per shedding period: the cadence of the cube-flow video, 0.1 D/U per frame
FULL_SPAN_FIELD_INTERVAL = 0.096  # s
BACKUP_INTERVAL = 1.92  # s, every tenth frame
TRANSFER_DIAGNOSTIC_INTERVAL = 2.4  # s
# Particle integrals of the full span every ten coupling intervals: their Fourier box spans the
# whole wake, and evaluating it every interval took a fifth of the run
FULL_SPAN_INTEGRALS_INTERVAL = 0.48  # s
# Spanwise lines 2 and 4 D behind each cylinder, in a span that holds mode A: its wavelength and
# that of mode B, and the spanwise correlation


def grid(span):
    """Interface and particle spacing, wall cell, FVM step and FVM steps per interval of ``span``."""
    if span == SPAN:
        return CELL_SIZE, WALL_CELL_SIZE, FVM_TIME_STEP, FVM_SUBSTEPS
    return (
        FULL_SPAN_CELL_SIZE,
        FULL_SPAN_WALL_CELL_SIZE,
        FULL_SPAN_FVM_TIME_STEP,
        FULL_SPAN_FVM_SUBSTEPS,
    )


def layer_count(span):
    """Number of interface cells across ``span``, which has to be a whole number of them."""
    cell_size = grid(span)[0]
    n_layers = round(span / cell_size)
    if n_layers < 1 or abs(n_layers * cell_size - span) > 1.0e-9 * span:
        raise ValueError(f"the span {span:g} m is not a whole number of {cell_size:g} m cells")
    return n_layers


def spanwise_modes(span):
    """Mode numbers m of the seeds cos(pi m s), s = (z - z_min) / span, of wavelength 2 span / m.

    Every m keeps zero slope at both slip planes.
    """
    if span < MODE_WAVELENGTHS[0] * DIAMETER:
        return (2, 4)  # one and two wavelengths across the span
    return tuple(max(1, round(2.0 * span / (length * DIAMETER))) for length in MODE_WAVELENGTHS)


def run_prefix(span):
    """Output sub-folder of a span other than SPAN, '' for SPAN."""
    return "" if span == SPAN else f"span_{span / DIAMETER:g}D/"


def initial_velocity(position, centre, span=SPAN):
    """Freestream plus the curl of psi = A g(z) (1 - r^2/R^2)^4 behind the cylinder at ``centre``.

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

    velocity = np.tile(FREESTREAM_VELOCITY, (len(position), 1))
    velocity[:, 0] -= swirl * y
    velocity[:, 1] += swirl * x
    return velocity


def build_cylinder(
    name,
    centre,
    run_name,
    end_time=END_TIME,
    heave_frequency=None,
    directory=CASE_DIR,
    span=SPAN,
):
    """Return the FVM case and the coupling settings of the cylinder at ``centre`` (x, y) in m."""
    cell_size, wall_cell_size, fvm_time_step, fvm_substeps = grid(span)
    coupling_time_step = fvm_substeps * fvm_time_step
    kinematic_viscosity = FREESTREAM_VELOCITY[0] * DIAMETER / REYNOLDS_NUMBER  # m^2/s
    half_span = 0.5 * span
    field_interval = FIELD_INTERVAL if span == SPAN else FULL_SPAN_FIELD_INTERVAL
    n_layers = layer_count(span)

    # FVM domain and transfer region, centred on this cylinder
    centre_x, centre_y = centre
    bounds = (
        centre_x - BOX_REACH[name][0] * DIAMETER,
        centre_x + BOX_REACH[name][1] * DIAMETER,
        centre_y - BOX_SIDE * DIAMETER,
        centre_y + BOX_SIDE * DIAMETER,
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
            else write_cylinder_stl(Path(directory) / f"assets/cylinder_{name}.stl", centre)
        )
    else:
        surface = write_cylinder_stl(
            Path(directory) / f"assets/cylinder_{name}_span{span / DIAMETER:g}D.stl",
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
        cell_size_anchor=wall_cell_size,
        patch_refinements=(msh.PatchRefinement("cylinder", wall_cell_size),),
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
    if heave_frequency is not None:
        motion = fvm.MeshMotion(
            fvm.HeavingMotion(
                amplitude=HEAVE_AMPLITUDE * DIAMETER,
                frequency=heave_frequency,
                direction=(0.0, 1.0, 0.0),
            )
        )
        samplers.append(fvm.MotionSampler(schedule=fvm.EveryTime(FORCE_INTERVAL)))
    flow = fvm.FVMCase(
        name=name,
        directory=directory,
        variant=f"{run_name}/{name}",
        # A longer span meshes differently: its own stored mesh
        mesh_name=None if span == SPAN else f"{name}_span{span / DIAMETER:g}D",
        numerics=fvm.Numerics(
            time_step_size=fvm_time_step,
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
            turbulence=fvm.TurbulenceConfig.equilibrium_smagorinsky(),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=FREESTREAM_VELOCITY),
        run=fvm.RunPlan(end_time=end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(field_interval),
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
                velocity_value=FREESTREAM_VELOCITY,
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


def build_particles(
    run_name, end_time=END_TIME, compute_device="auto", directory=CASE_DIR, span=SPAN
):
    """Return the particle case of the outer wake of both cylinders."""
    kinematic_viscosity = FREESTREAM_VELOCITY[0] * DIAMETER / REYNOLDS_NUMBER  # m^2/s
    cell_size, _, fvm_time_step, fvm_substeps = grid(span)
    coupling_time_step = fvm_substeps * fvm_time_step
    half_span = 0.5 * span
    field_interval = FIELD_INTERVAL if span == SPAN else FULL_SPAN_FIELD_INTERVAL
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
        name="coupled_tandem_cylinders",
        directory=directory,
        variant=run_name,
        numerics=vpm.Numerics(
            time_step_size=coupling_time_step,
            compute_device=compute_device,
            freestream_velocity=FREESTREAM_VELOCITY,
            integrator=vpm.RK2(),
            # Full 3D induction of the particles and all their images in the span planes
            induction=vpm.SlipSlabInduction(
                vpm.FMMInduction(), z_min=-half_span, z_max=half_span
            ),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=cell_size,
                padding=max(5.0, diffusion_stages + 1.0),
                kinematic_viscosity=kinematic_viscosity,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * cell_size**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                # Remeshing leaves a divergent part in the lattice vorticity, which stretching
                # amplifies in the three-dimensional wake: without the projection the
                # divergence error rose from 0.003 to 0.1 and the run stopped near t = 10 T
                solenoidal_projection=True,
            ),
            # Eddy viscosity of the Kraichnan cusp on the diffusion lattice
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                (*VPM_DOMAIN, -half_span, half_span),
                outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0),
            ),
            domain_bounds=(*VPM_DOMAIN, -half_span, half_span),
            max_n_particles=round(PARTICLE_LIMIT * max(1.0, span / SPAN)),
        ),
        run=vpm.RunPlan(end_time=end_time),
        output=vpm.Output(schedule=vpm.EveryTime(field_interval)),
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


def build_case(end_time=END_TIME, heave_frequency=None, compute_device="auto", span=SPAN):
    """Return the FVM cases and coupling settings of both cylinders and the particle case.

    The output goes to ``fixed``, or ``heaving`` with ``--heave-frequency``; a span other than
    SPAN puts them in ``span_<span>D/``.
    """
    run_name = run_prefix(span) + ("fixed" if heave_frequency is None else "heaving")
    domains = [
        build_cylinder(
            name,
            centre,
            run_name,
            end_time,
            heave_frequency if name == "downstream" else None,
            span=span,
        )
        for name, centre in CYLINDERS
    ]
    flows, couplings = zip(*domains, strict=True)
    particles = build_particles(run_name, end_time, compute_device=compute_device, span=span)
    return flows, particles, couplings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-time", type=float, default=END_TIME, help="end time [s]")
    parser.add_argument(
        "--heave-frequency",
        type=float,
        help="heave frequency of the downstream cylinder [Hz]; fixed cylinders without it",
    )
    parser.add_argument(
        "--span",
        type=float,
        default=SPAN / DIAMETER,
        help=f"span between the slip planes [D], a whole number of cells; {FULL_SPAN:g} is the"
        " span of Papaioannou et al.",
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
        arguments.end_time, arguments.heave_frequency, arguments.compute_device, span
    )
    with coupler.CoupledSolver(flows, particles, couplings) as solver:
        # The startup vortex behind each cylinder; a restart replaces it with the backup
        for domain, (_, centre) in zip(solver.domains, CYLINDERS, strict=True):
            fvm_solver = domain.fvm_solver
            cell_centres = fvm_solver.geo_data["cell_centre"][: fvm_solver.mesh_data["n_cells"]]
            fvm_solver.set_initial_velocity(initial_velocity(cell_centres, centre, span))
        solver.run(start_from="latest")
