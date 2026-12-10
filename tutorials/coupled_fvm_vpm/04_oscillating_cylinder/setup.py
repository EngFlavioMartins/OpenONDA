#!/usr/bin/env python3
"""Coupled FVM–VPM flow past an elastically mounted circular cylinder with two degrees of freedom.

The cylinder of the three-dimensional simulations of Verma and De (2022) rides on equal
springs in the streamwise and cross-flow directions, without damping, at Re = 1000: a
span of the long cylinder between two free-slip planes, as their free-slip spanwise ends.
The fluid force on the wall drives the motion. The FVM box and its body-fitted mesh
translate with the cylinder; the vortex particles of the outer wake are solved in the
frame translating with the box, where the stream is U - V(t). Both solvers are LES: the
FVM with the equilibrium Smagorinsky model, the particles with the spectral eddy
viscosity of the Kraichnan cusp. The default span is 2.04 D; ``--span 9.6`` runs the 9.6 D
span of Verma and De and writes to ``span_9.6D/``.
"""

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm
from openonda.core.file_output import write_text_atomic

CASE_DIR = Path(__file__).resolve().parent

# Flow
DIAMETER = 1.0  # m
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s
DENSITY = 1.0  # kg/m^3
REYNOLDS_NUMBER = 1000.0
# The stream starts at 0.3 U and reaches U over one natural period: an impulsive start at U would
# kick the light cylinder to about U / m* in one step, and a start from rest leaves the coupling no
# velocity scale at its boundary
START_VELOCITY = (0.3, 0.0, 0.0)  # m/s
RAMP_TIME = 6.0  # s

# Structure of Verma and De (2022), Phys. Fluids 34, 103616: equal springs in x and y, no
# damping, reduced velocity U_r = U / (f_n D) with the natural frequency in vacuum
MASS_RATIO = 2.0  # 4 m / (rho pi D^2 L), their table II
DAMPING_RATIO = 0.0  # b / (2 sqrt(k m))
REDUCED_VELOCITY = 6.0  # U_r

# Span between the free-slip planes
SPAN = 2.04  # m, 34 cells
FULL_SPAN = 9.6  # m, 160 cells: the span of Verma and De (2022), also between free-slip planes

# Startup vortex behind the cylinder: breaks the wake symmetry, and its spanwise modulation
# starts the three-dimensional instability; without it a planar start stays planar between the
# slip planes. A short span takes the modes of one and two wavelengths across it; a span that
# holds mode A takes the slip-plane modes nearest mode A and mode B
DISTURBANCE_AMPLITUDE = 5.0e-2  # m^2/s, streamfunction peak
DISTURBANCE_RADIUS = 0.5  # m
DISTURBANCE_CENTRE = 0.65  # m, downstream of the cylinder axis
SPANWISE_MODULATION = (0.2, 0.1)  # amplitudes of the two modes
MODE_WAVELENGTHS = (4.0, 1.0)  # D, of mode A and mode B behind a cylinder

# FVM mesh and near wake
CELL_SIZE = 0.06  # m, at the coupling interface and across the span; also the particle spacing
WALL_CELL_SIZE = 0.015  # m, two octree levels finer, about seven cells across the separating layer
# The interface-placement rule of case 01 (Paper 1, docs/coupling.md): the box starts 1.6 D ahead
# of the axis, the shortest inflow of the placement study, and the replacement region, 14.75
# spacings (0.885 D) inside the box, ends 2.3 D behind the axis, past 1.14 recirculation lengths
# for recirculations up to 2 D (that of the fixed cylinder at Re 1000 is about 1.5 D, and the
# cross-flow motion shortens it). The lateral faces lie where the fluctuation of the wake, at
# points fixed in the moving box, is at most 0.2 U. The box rides the cross-flow motion, so its own
# wake sweeps across its sides: a box of +-2 D had 0.45 U on one side and stopped the coupling at
# t = 20 s; +-3 D keeps it below 0.2 U.
BOX_UPSTREAM = 1.6  # D
BOX_SIDE = 3.0  # D, to each side
BOX_DOWNSTREAM = 3.2  # D
SLAB_HALF_CELLS = 6  # half depth of the meshing slab [cells]
FVM_TIME_STEP = 0.005  # s, wall Courant number about 0.5
FVM_OUTER_CORRECTORS = 3  # converge the steps of the accelerating mesh
FVM_CORES = 8
FULL_SPAN_FVM_CORES = 24  # a DelftBlue GPU node's share
# The full span keeps the grid of the short span: particles and interface cells of 0.06 m, a
# 0.015 m wall cell and the 0.005 s FVM step. It carries about 3.3 M particles and 1.7 M FVM cells,
# about 14 GB on the GPU: a 32 or 80 GB card (DelftBlue), not the Workstation's 12 GB
FULL_SPAN_CELL_SIZE = 0.06  # m
FULL_SPAN_WALL_CELL_SIZE = 0.015  # m
FULL_SPAN_FVM_TIME_STEP = 0.005  # s
FULL_SPAN_FVM_SUBSTEPS = 10  # coupling interval 0.05 s, as the short span

# VPM outer wake, relative to the moving box
VPM_DOMAIN = (-4.0, 22.0, -6.0, 6.0)  # m, x and y bounds
# Smooth vorticity removal near the downstream boundary over two wake wavelengths of U T_n = 6 D:
# a shorter fringe leaves the tail of the street missing and biases the lift (case 01)
OUTFLOW_FRINGE = 12.0  # m
VORTICITY_FLOOR = 0.01  # 1/s, remove weak diffused particles
CORE_RADIUS_RATIO = 1.05
PARTICLE_LIMIT = 2_000_000  # for SPAN; a longer span scales it with its length

# FVM–VPM transfer
TRANSFER_INSET = 8.75  # cells between the outer FVM boundary and the transfer surface
FVM_SUBSTEPS = 10  # per particle step: coupling interval 0.05 s
END_PERIODS = 20  # natural periods; the response grows over the first eight

# Output, whole multiples of the 0.05 s coupling interval
FORCE_INTERVAL = 0.05  # s, forces and cylinder motion, 120 per natural period
PROFILE_INTERVAL = 0.15  # s, transverse wake profiles 2 D and 4 D behind the cylinder axis
# FVM and particle fields every four coupling intervals from the start, 600 frames over 120 s:
# a video of 20 s at 30 frames per second
FIELD_INTERVAL = 0.2  # s
# The full span, for the presentation videos: fields every second coupling interval, 1,200 frames over 120 s,
# 60 per natural period: the cadence of the cube-flow video, 0.1 D/U per frame
FULL_SPAN_FIELD_INTERVAL = 0.1  # s
BACKUP_INTERVAL = 2.0  # s, every tenth frame
TRANSFER_DIAGNOSTIC_INTERVAL = 2.4  # s
# Particle integrals of the full span every ten coupling intervals: their Fourier box spans the
# whole wake, and evaluating it every interval took a fifth of the run
FULL_SPAN_INTEGRALS_INTERVAL = 0.5  # s
# Spanwise lines 2 and 4 D behind the rest position of the axis, in a span that holds mode A: its
# wavelength and that of mode B, and the spanwise correlation
SPANWISE_LINE_SPACING = 0.03  # m, half the particle spacing

CYLINDER_STL = CASE_DIR / "assets/cylinder_long.stl"
CYLINDER_HALF_LENGTH = 1.5  # m, of CYLINDER_STL


def layer_count(span, cell_size=CELL_SIZE):
    """Number of interface cells across ``span``, which has to be a whole number of them."""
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


def cylinder_surface(span):
    """The long cylinder, stretched along its axis to reach past both span planes when needed.

    Every wall vertex of the extruded mesh has to lie on the surface.
    """
    half_length = 0.5 * span + 0.5 * DIAMETER
    if half_length - 0.5 * DIAMETER < CYLINDER_HALF_LENGTH:
        return CYLINDER_STL
    stretch = half_length / CYLINDER_HALF_LENGTH
    lines = []
    for line in CYLINDER_STL.read_text().splitlines():
        words = line.split()
        if words and words[0] == "vertex":
            x, y, z = (float(value) for value in words[1:])
            line = f"      vertex {x:.12e} {y:.12e} {z * stretch:.12e}"
        lines.append(line)
    path = CASE_DIR / f"assets/cylinder_span{span / DIAMETER:g}D.stl"
    return write_shared_text(path, "\n".join(lines) + "\n")


def structure(span, reduced_velocity=REDUCED_VELOCITY, mass_ratio=MASS_RATIO):
    """Mass, stiffness and damping in kg, N/m and N s/m of the modelled span.

    The natural frequency of ``reduced_velocity`` is that in vacuum, sqrt(k/m) / (2 pi).
    """
    mass = mass_ratio * DENSITY * math.pi * DIAMETER**2 / 4.0 * span
    natural_frequency = FREESTREAM_VELOCITY[0] / (reduced_velocity * DIAMETER)  # Hz
    stiffness = (2.0 * math.pi * natural_frequency) ** 2 * mass
    damping = 2.0 * DAMPING_RATIO * math.sqrt(stiffness * mass)
    return mass, stiffness, damping


def write_shared_text(path, text):
    """Write ``text`` to ``path`` from the first MPI rank only, and only when it differs.

    Every MPI rank of a run executes setup.py. Replacing the same file from all ranks raced on a
    parallel file system (a rank read the STL mid-replace), so only the first rank writes; the
    others wait for the file to hold the same text.
    """
    path = Path(path)
    if _read_text(path) == text:
        return path
    if _mpi_rank() == 0:
        write_text_atomic(path, text)
        return path
    deadline = time.monotonic() + 300.0
    while time.monotonic() < deadline:
        if _read_text(path) == text:
            return path
        time.sleep(0.5)
    raise RuntimeError(f"{path} was not written by rank 0 within 300 s")


def _read_text(path):
    try:
        return path.read_text()
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        return None


def _mpi_rank():
    """Rank of this process from the launcher's environment (Open MPI, MPICH/PMI, Slurm), 0 if none."""
    for name in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID"):
        value = os.environ.get(name)
        if value is not None and value.strip().isdigit():
            return int(value)
    return 0


def initial_velocity(position, span=SPAN):
    """The starting stream plus the curl of psi = A g(z) (1 - r^2/R^2)^4 behind the cylinder.

    g(z) = 1 + a1 cos(pi m1 s) + a2 cos(pi m2 s), s = (z - z_min) / span, has zero slope at
    both slip planes; the in-plane field stays divergence-free at every z.
    """
    x = position[:, 0] - DISTURBANCE_CENTRE
    y = position[:, 1]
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


def build_case(
    end_time=None, compute_device="auto", reduced_velocity=REDUCED_VELOCITY, span=SPAN
):
    """Return the FVM case, the particle case and the coupling settings.

    A span other than SPAN writes to ``span_<span>D/``, a reduced velocity other than
    REDUCED_VELOCITY to ``ur_<U_r>/`` (below the span folder when both).
    """
    kinematic_viscosity = FREESTREAM_VELOCITY[0] * DIAMETER / REYNOLDS_NUMBER  # m^2/s
    natural_period = reduced_velocity * DIAMETER / FREESTREAM_VELOCITY[0]  # s
    if end_time is None:
        end_time = END_PERIODS * natural_period
    parts = []
    if span != SPAN:
        parts.append(f"span_{span / DIAMETER:g}D")
    if reduced_velocity != REDUCED_VELOCITY:
        parts.append(f"ur_{reduced_velocity:g}")
    variant = "/".join(parts) or None

    half_span = 0.5 * span
    full = span != SPAN
    field_interval = FULL_SPAN_FIELD_INTERVAL if full else FIELD_INTERVAL
    cell_size = FULL_SPAN_CELL_SIZE if full else CELL_SIZE
    wall_cell_size = FULL_SPAN_WALL_CELL_SIZE if full else WALL_CELL_SIZE
    fvm_time_step = FULL_SPAN_FVM_TIME_STEP if full else FVM_TIME_STEP
    fvm_substeps = FULL_SPAN_FVM_SUBSTEPS if full else FVM_SUBSTEPS
    n_layers = layer_count(span, cell_size)
    mass, stiffness, damping = structure(span, reduced_velocity)

    # FVM domain, transfer region and coupling interval.
    fvm_domain_bounds = (
        -BOX_UPSTREAM * DIAMETER,
        BOX_DOWNSTREAM * DIAMETER,
        -BOX_SIDE * DIAMETER,
        BOX_SIDE * DIAMETER,
    )
    inset = TRANSFER_INSET * cell_size
    transfer_region = (
        fvm_domain_bounds[0] + inset,
        fvm_domain_bounds[1] - inset,
        fvm_domain_bounds[2] + inset,
        fvm_domain_bounds[3] - inset,
    )
    coupling_time_step_size = fvm_substeps * fvm_time_step
    # Choose enough diffusion stages for the particle spacing and time step.
    fourier_number = kinematic_viscosity * coupling_time_step_size / cell_size**2
    diffusion_stages = math.floor(12.0 * fourier_number) + 1

    # Mesh a slab through the long cylinder, then extrude its section across the span in
    # layers of one interface cell.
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
    slab = msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=(*fvm_domain_bounds, -SLAB_HALF_CELLS * cell_size, SLAB_HALF_CELLS * cell_size),
            patches=patches,
        ),
        surfaces=(msh.STLSurface(cylinder_surface(span), patch="cylinder"),),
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

    flow = fvm.FVMCase(
        name="coupled_elastic_cylinder",
        directory=CASE_DIR,
        variant=variant,
        # A longer span meshes differently: its own stored mesh
        mesh_name=None if span == SPAN else f"coupled_elastic_cylinder_span{span / DIAMETER:g}D",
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
        initial_conditions=fvm.InitialFields(velocity=START_VELOCITY),
        run=fvm.RunPlan(end_time=end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(field_interval),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(
            (
                # Drag and lift coefficients of the span, and the power of the fluid on the body
                fvm.ForceSampler(
                    patch_names=["cylinder"],
                    reference_velocity=FREESTREAM_VELOCITY[0],
                    reference_area=DIAMETER * span,
                    reference_length=DIAMETER,
                    schedule=fvm.EveryTime(FORCE_INTERVAL),
                ),
                # Position and velocity of the cylinder axis
                fvm.MotionSampler(schedule=fvm.EveryTime(FORCE_INTERVAL)),
            )
        ),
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
            # A wall on the moving mesh moves with it
            fvm.BoundaryConfig.wall("cylinder"),
        ),
        # The whole FVM box rides on the springs of the cylinder
        mesh_motion=fvm.MeshMotion(
            fvm.ElasticMount(
                mass=mass,
                stiffness=stiffness,
                damping=damping,
                directions=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                patch_names=("cylinder",),
                # The ideal added mass: the staggered fluid force of a body this light
                # diverges without it
                added_mass=DENSITY * math.pi * DIAMETER**2 / 4.0 * span,
            )
        ),
        cores=FVM_CORES if span == SPAN else FULL_SPAN_FVM_CORES,
    )

    particles = vpm.VPMCase(
        name="coupled_elastic_cylinder",
        directory=CASE_DIR,
        variant=variant,
        numerics=vpm.Numerics(
            time_step_size=coupling_time_step_size,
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
                # Transverse wake profiles at mid-span, fixed in the inertial frame behind the rest
                # position of the axis
                *(
                    vpm.LineSampler(
                        (distance * DIAMETER, -5.0 * DIAMETER, 0.0),
                        (distance * DIAMETER, 5.0 * DIAMETER, 0.0),
                        spacing=0.1 * DIAMETER,
                        include_derivatives=True,
                        file_name=f"vpm_transverse_x{distance:g}D",
                        schedule=vpm.EveryTime(PROFILE_INTERVAL),
                    )
                    for distance in (2.0, 4.0)
                ),
                # Spanwise lines through the wake, in a span that holds mode A
                *(
                    vpm.LineSampler(
                        (distance * DIAMETER, 0.0, -half_span),
                        (distance * DIAMETER, 0.0, half_span),
                        spacing=SPANWISE_LINE_SPACING,
                        include_derivatives=True,
                        file_name=f"vpm_spanwise_x{distance:g}D",
                        schedule=vpm.EveryTime(PROFILE_INTERVAL),
                    )
                    for distance in ((2.0, 4.0) if span >= MODE_WAVELENGTHS[0] * DIAMETER else ())
                ),
                # Particle invariants after every coupling interval
                vpm.FlowIntegralsSampler(
                    **({} if span == SPAN else {"schedule": vpm.EveryTime(FULL_SPAN_INTEGRALS_INTERVAL)})
                ),
            )
        ),
        logging=vpm.LoggingConfig(console=False),
    )

    coupling = coupler.CouplerConfig(
        freestream_velocity=FREESTREAM_VELOCITY,
        freestream=coupler.VelocityRamp(
            initial=START_VELOCITY, final=FREESTREAM_VELOCITY, start_time=0.0, end_time=RAMP_TIME
        ),
        transfer_region_bounds=(*transfer_region, -half_span, half_span),
        transfer_diagnostic_interval_steps=round(
            TRANSFER_DIAGNOSTIC_INTERVAL / coupling_time_step_size
        ),
        backup=coupler.Backup(schedule=coupler.EveryTime(BACKUP_INTERVAL)),
    )
    return flow, particles, coupling


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--end-time", type=float, default=None, help="end time [s]; default 20 natural periods"
    )
    parser.add_argument(
        "--reduced-velocity",
        type=float,
        default=REDUCED_VELOCITY,
        help="U_r = U / (f_n D), f_n in vacuum",
    )
    parser.add_argument(
        "--span",
        type=float,
        default=SPAN / DIAMETER,
        help=f"span between the slip planes [D], a whole number of cells; {FULL_SPAN:g} is the"
        " span of Verma and De",
    )
    parser.add_argument(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    arguments = parser.parse_args()
    span = arguments.span * DIAMETER
    flow, particles, coupling = build_case(
        arguments.end_time, arguments.compute_device, arguments.reduced_velocity, span
    )
    with coupler.CoupledSolver(flow, particles, coupling) as solver:
        # The startup vortex behind the cylinder; a restart replaces it with the backup
        fvm_solver = solver.fvm_solver
        cell_centres = fvm_solver.geo_data["cell_centre"][: fvm_solver.mesh_data["n_cells"]]
        fvm_solver.set_initial_velocity(initial_velocity(cell_centres, span))
        solver.run(start_from="latest")
