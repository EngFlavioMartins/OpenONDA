#!/usr/bin/env python3
"""Coupled FVM-VPM flow past an elastically mounted circular cylinder free across the stream.

The cylinder of the three-dimensional simulations of Zhao et al. (2014) rides on a spring
across the stream, without damping, at Re = 1000: a span of the long cylinder between two
free-slip planes, as their spanwise ends. The fluid force on the wall drives the motion.
The FVM box and its body-fitted mesh translate with the cylinder; the vortex particles of
the outer wake are solved in the frame translating with the box, where the stream is
U - V(t). Both solvers are LES: the FVM with the WALE model, the particles with the
spectral eddy viscosity of the Kraichnan cusp. The default run has the 9.6 D span of Zhao et
al. and writes to ``span_9.6D/``; ``--span 2.04`` runs a coarser, shorter span for tests.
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
from openonda.core.file_output import write_text_once

CASE_DIR = Path(__file__).resolve().parent

# Flow
DIAMETER = 1.0  # m
FREESTREAM_VELOCITY = (1.0, 0.0, 0.0)  # m/s
DENSITY = 1.0  # kg/m^3
REYNOLDS_NUMBER = 1000.0
# The stream ramps from 0.3 U to U over one natural period, so the light cylinder is not kicked
START_VELOCITY = (0.3, 0.0, 0.0)  # m/s
RAMP_TIME = 6.0  # s

# Structure of Zhao et al. (2014), J. Fluids Struct. 50, 292-311: a spring across the stream, no
# damping, reduced velocity U_r = U / (f_n D) with the natural frequency in vacuum
MASS_RATIO = 2.0  # 4 m / (rho pi D^2 L)
DAMPING_RATIO = 0.0  # b / (2 sqrt(k m))
REDUCED_VELOCITY = 7.0  # U_r, in the middle of the lower branch

# Span between the free-slip planes
SPAN = 2.04  # m, 34 cells, for short tests
FULL_SPAN = 9.6  # m, 160 cells: the span of Zhao et al. (2014), also between free-slip planes

# Start-up vortex behind the cylinder: it breaks the wake symmetry, and its spanwise modulation
# seeds the three-dimensional instability (modes A and B where the span holds them).
DISTURBANCE_AMPLITUDE = 5.0e-2  # m^2/s, streamfunction peak
DISTURBANCE_RADIUS = 0.5  # m
DISTURBANCE_CENTRE = 0.65  # m, downstream of the cylinder axis
SPANWISE_MODULATION = (0.2, 0.1)  # amplitudes of the two modes
MODE_WAVELENGTHS = (4.0, 1.0)  # D, of mode A and mode B behind a cylinder

# FVM mesh and near wake
CELL_SIZE = 0.06  # m, at the coupling interface and across the span; also the particle spacing
# Two octree levels finer; the wall shell holds about five cells across the separating layer.
WALL_CELL_SIZE = 0.015  # m
# FVM box placement (docs/user_guide/coupling.md, rule 3): the replacement region ends 3.8 D behind
# the axis, past the recirculation region; the lateral faces lie where the wake fluctuation in the
# moving box stays below 0.2 U.
BOX_UPSTREAM = 1.6  # D
BOX_SIDE = 3.0  # D, to each side
BOX_DOWNSTREAM = 4.64  # D; the mesher puts the faces at -1.65 and 4.71 m
SLAB_HALF_CELLS = 6  # half depth of the meshing slab [cells]
# Where the separated shear layers roll up, x and y bounds about the axis: they lean by up to 33
# degrees on the moving cylinder and form vortices within 2.4 D.
NEAR_WAKE = (-0.75, 2.4, -1.2, 1.2)  # D
# Damps the waves of the shear layers a quarter as much as linear_upwind
CONVECTION_SCHEME = "lust"
FVM_TIME_STEP = 0.005  # s, wall Courant number about 0.5, or 1.6 on the full span
FVM_OUTER_CORRECTORS = 3  # converge the steps of the accelerating mesh
FVM_CORES = 8
FULL_SPAN_FVM_CORES = 24
# The full span keeps the cell and particle spacing of the short span and halves its wall cells.
FULL_SPAN_CELL_SIZE = 0.06  # m
FULL_SPAN_WALL_CELL_SIZE = 0.0075  # m, three octree levels finer
# The wall cells reach over the laminar boundary layer: 5, 13 and 19 cells across it at 0, 90 and
# 135 degrees from the stagnation point.
FULL_SPAN_WALL_LAYER = 0.15  # D
FULL_SPAN_NEAR_WAKE_CELL = 0.03  # D, over NEAR_WAKE: about 4 cells across the shear layers

# VPM outer wake, relative to the moving box
VPM_DOMAIN = (-4.0, 22.0, -6.0, 6.0)  # m, x and y bounds
# Memory for the field of the images; a restart may change it
IMAGE_FIELD_MEMORY = vpm.GaussianSlabSettings(
    max_scratch_bytes=4 * 1024**3, max_plan_bytes=1024**3, max_total_bytes=5 * 1024**3
)
# Larger for the 9.6 m span, so that the grown wake needs fewer FFT blocks
FULL_SPAN_IMAGE_FIELD_MEMORY = vpm.GaussianSlabSettings(
    max_scratch_bytes=14 * 1024**3, max_plan_bytes=2 * 1024**3, max_total_bytes=15 * 1024**3
)
# Vorticity removal over 1.7 wake wavelengths (U T_n = 7 D) before the downstream boundary
OUTFLOW_FRINGE = 12.0  # m
VORTICITY_FLOOR = 0.03  # 1/s, remove weak diffused particles
CORE_RADIUS_RATIO = 1.05
PARTICLE_LIMIT = 2_000_000
FULL_SPAN_PARTICLE_LIMIT = 5_000_000  # the GPU memory of the particles is reserved at the start

# FVM-VPM transfer
TRANSFER_INSET = 8.75  # cells between the outer FVM boundary and the transfer surface
FVM_SUBSTEPS = 10  # per particle step: coupling interval 0.05 s
COUPLING_TOLERANCE = 3.0e-5  # residual of the boundary data that ends the coupling iterations
END_PERIODS = 16  # natural periods; the response grows over the first eight

# Output, whole multiples of the 0.05 s coupling interval
FORCE_INTERVAL = 0.05  # s, forces and cylinder motion, 140 per natural period
PROFILE_INTERVAL = 0.15  # s, transverse wake profiles 2 D and 4 D behind the cylinder axis
FIELD_INTERVAL = 0.2  # s, FVM and particle fields, 560 frames over 112 s
FULL_SPAN_FIELD_INTERVAL = 0.1  # s, 0.1 D/U, 70 frames per natural period
FULL_SPAN_FIELD_START = 56.0  # s, fields of the full span over periods 8 to 16 only
BACKUP_INTERVAL = 2.0  # s, every tenth frame
FULL_SPAN_BACKUP_INTERVAL = 1.0  # s, every tenth frame
TRANSFER_DIAGNOSTIC_INTERVAL = 2.4  # s
FULL_SPAN_INTEGRALS_INTERVAL = 0.5  # s, particle integrals every ten coupling intervals
# Spanwise lines 2 and 4 D behind the rest position of the axis, in a span that holds mode A: its
# wavelength and that of mode B, and the spanwise correlation
SPANWISE_LINE_SPACING = 0.03  # m, half the particle spacing

CYLINDER_STL = CASE_DIR / "geometry/cylinder_long.stl"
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
    path = CASE_DIR / f"geometry/cylinder_span{span / DIAMETER:g}D.stl"
    return write_text_once(path, "\n".join(lines) + "\n")


def structure(span, reduced_velocity=REDUCED_VELOCITY, mass_ratio=MASS_RATIO):
    """Mass, stiffness and damping in kg, N/m and N s/m of the modelled span.

    The natural frequency of ``reduced_velocity`` is that in vacuum, sqrt(k/m) / (2 pi).
    """
    mass = mass_ratio * DENSITY * math.pi * DIAMETER**2 / 4.0 * span
    natural_frequency = FREESTREAM_VELOCITY[0] / (reduced_velocity * DIAMETER)  # Hz
    stiffness = (2.0 * math.pi * natural_frequency) ** 2 * mass
    damping = 2.0 * DAMPING_RATIO * math.sqrt(stiffness * mass)
    return mass, stiffness, damping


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


def wall_resolution(span):
    """Default wall layer and near-wake cell size of ``span`` [D]."""
    if span == SPAN:
        return 0.0, CELL_SIZE / DIAMETER
    return FULL_SPAN_WALL_LAYER, FULL_SPAN_NEAR_WAKE_CELL


def mesh_parts(span, wall_layer, near_wake_cell):
    """What sets the mesh apart from that of the test span, for the names of folders and meshes."""
    default_layer, default_cell = wall_resolution(span)
    parts = [f"span_{span / DIAMETER:g}D"] if span != SPAN else []
    if wall_layer != default_layer:
        parts.append(f"layer_{wall_layer:g}D")
    if near_wake_cell != default_cell:
        parts.append(f"near_{near_wake_cell:g}D")
    return parts


def build_case(
    end_time=None,
    compute_device="auto",
    reduced_velocity=REDUCED_VELOCITY,
    span=SPAN,
    damping_schedule=(),
    wall_layer=None,
    convection_scheme=CONVECTION_SCHEME,
    near_wake_cell=None,
    fvm_substeps=FVM_SUBSTEPS,
    mesh_file=None,
):
    """Return the FVM case, the particle case and the coupling settings.

    A span other than SPAN writes to ``span_<span>D/``. Below it, each setting other than the
    default of the span adds a folder: ``layer_<wall_layer>D/``, ``near_<near_wake_cell>D/``,
    ``scheme_<convection_scheme>/``, ``substeps_<fvm_substeps>/`` and ``ur_<reduced_velocity>/``.

    ``wall_layer`` [D] keeps the wall cell size over that distance from the wall; 0 leaves a shell
    of about three cells. ``near_wake_cell`` [D] is the cell size over NEAR_WAKE; the interface
    cell size leaves it unrefined. ``fvm_substeps`` divides the coupling interval into that many
    FVM steps. ``damping_schedule`` holds ``(start, end, damping ratio)`` windows in s of extra
    damping on the mount; it may change when a run is continued. ``mesh_file``, a native mesh of
    the same domain and patches, replaces the mesher.
    """
    kinematic_viscosity = FREESTREAM_VELOCITY[0] * DIAMETER / REYNOLDS_NUMBER  # m^2/s
    natural_period = reduced_velocity * DIAMETER / FREESTREAM_VELOCITY[0]  # s
    if end_time is None:
        end_time = END_PERIODS * natural_period
    default_layer, default_cell = wall_resolution(span)
    wall_layer = default_layer if wall_layer is None else wall_layer
    near_wake_cell = default_cell if near_wake_cell is None else near_wake_cell
    parts = mesh_parts(span, wall_layer, near_wake_cell)
    mesh_name = "_".join(["coupled_elastic_cylinder", *parts]) if parts else None
    if convection_scheme != CONVECTION_SCHEME:
        parts.append(f"scheme_{convection_scheme}")
    if fvm_substeps != FVM_SUBSTEPS:
        parts.append(f"substeps_{fvm_substeps}")
    if reduced_velocity != REDUCED_VELOCITY:
        parts.append(f"ur_{reduced_velocity:g}")
    variant = "/".join(parts) or None

    half_span = 0.5 * span
    full = span != SPAN
    field_interval = FULL_SPAN_FIELD_INTERVAL if full else FIELD_INTERVAL
    field_start = FULL_SPAN_FIELD_START if full else 0.0
    cell_size = FULL_SPAN_CELL_SIZE if full else CELL_SIZE
    wall_cell_size = FULL_SPAN_WALL_CELL_SIZE if full else WALL_CELL_SIZE
    coupling_time_step_size = FVM_SUBSTEPS * FVM_TIME_STEP
    fvm_time_step = coupling_time_step_size / fvm_substeps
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
    slab_half_depth = SLAB_HALF_CELLS * cell_size
    slab = msh.CartesianMesher(
        domain=msh.BoxDomain(
            bounds=(*fvm_domain_bounds, -slab_half_depth, slab_half_depth),
            patches=patches,
        ),
        surfaces=(msh.STLSurface(cylinder_surface(span), patch="cylinder"),),
        max_cell_size=cell_size,
        # The exact lattice is anchored at the finest size; the interface keeps cell_size cells
        cell_size_anchor=wall_cell_size,
        refinements=(
            (
                msh.BoxRefinement(
                    "nearWake",
                    (*(DIAMETER * x for x in NEAR_WAKE), -slab_half_depth, slab_half_depth),
                    near_wake_cell * DIAMETER,
                ),
            )
            if near_wake_cell * DIAMETER < cell_size
            else ()
        ),
        patch_refinements=(
            msh.PatchRefinement("cylinder", wall_cell_size, thickness=wall_layer * DIAMETER),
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

    flow = fvm.FVMCase(
        name="coupled_elastic_cylinder",
        directory=CASE_DIR,
        variant=variant,
        mesh_name=Path(mesh_file).stem.removesuffix("_mesh") if mesh_file else mesh_name,
        numerics=fvm.Numerics(
            time_step_size=fvm_time_step,
            transport=fvm.TransportConfig(density=DENSITY, kinematic_viscosity=kinematic_viscosity),
            schemes=fvm.DiscretizationConfig(
                convection_scheme=convection_scheme, gradient_scheme="gauss", time_scheme="backward"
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
        mesh=mesh_file or mesh,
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
        # The whole FVM box rides on the spring of the cylinder, across the stream only
        mesh_motion=fvm.MeshMotion(
            fvm.ElasticMount(
                mass=mass,
                stiffness=stiffness,
                damping=damping,
                directions=((0.0, 1.0, 0.0),),
                patch_names=("cylinder",),
                # The ideal added mass: the staggered fluid force of a body this light
                # diverges without it
                added_mass=DENSITY * math.pi * DIAMETER**2 / 4.0 * span,
                damping_schedule=damping_schedule,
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
                    **({"schedule": vpm.EveryTime(FULL_SPAN_INTEGRALS_INTERVAL)} if full else {})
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
        # A wake vortex crossing the uncorrected outer strip raises the mismatch for about half a
        # second and leaves; the default limits (1 U and 0.1 U rms) would stop the run there
        boundary_mismatch_limit=2.5,
        boundary_mismatch_rms_limit=0.2,
        normal_velocity_tolerance=COUPLING_TOLERANCE,
        normal_gradient_tolerance=COUPLING_TOLERANCE,
        transfer_diagnostic_interval_steps=round(
            TRANSFER_DIAGNOSTIC_INTERVAL / coupling_time_step_size
        ),
        backup=coupler.Backup(
            schedule=coupler.EveryTime(FULL_SPAN_BACKUP_INTERVAL if full else BACKUP_INTERVAL)
        ),
    )
    return flow, particles, coupling


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--end-time", type=float, default=None, help="end time [s]; default 16 natural periods"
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
        default=FULL_SPAN / DIAMETER,
        help=f"span between the slip planes [D], a whole number of cells; {FULL_SPAN:g} is the"
        " span of Zhao et al.",
    )
    parser.add_argument(
        "--extra-damping",
        type=float,
        nargs=3,
        action="append",
        default=[],
        metavar=("START", "END", "RATIO"),
        help="extra damping ratio b / (2 sqrt(k m)) of the mount from START to END [s]; repeat"
        " for more windows; may change when a run is continued",
    )
    parser.add_argument(
        "--wall-layer",
        type=float,
        default=None,
        help="thickness [D] over which the wall cell size is kept, 0 for a shell of about three"
        f" cells; default {FULL_SPAN_WALL_LAYER:g} on the 9.6 D span, 0 on the test span",
    )
    parser.add_argument(
        "--near-wake-cell",
        type=float,
        default=None,
        help=f"cell size [D] where the shear layers roll up, {CELL_SIZE / DIAMETER:g} divided by a"
        f" power of two; default {FULL_SPAN_NEAR_WAKE_CELL:g} on the 9.6 D span,"
        f" {CELL_SIZE / DIAMETER:g} on the test span",
    )
    parser.add_argument(
        "--fvm-substeps",
        type=int,
        default=FVM_SUBSTEPS,
        help="FVM steps in one coupling interval of 0.05 s",
    )
    parser.add_argument(
        "--mesh-file",
        default=None,
        help="native mesh, relative to this folder, used instead of building one; it must have the"
        " domain and the patches of the case",
    )
    parser.add_argument(
        "--coupling-tolerance",
        type=float,
        default=COUPLING_TOLERANCE,
        help="residual of the interface data, relative to the stream speed, at which the coupling"
        " iterations stop; may change when a run is continued",
    )
    parser.add_argument(
        "--convection-scheme",
        default=CONVECTION_SCHEME,
        choices=("linear_upwind", "lust", "limited_linear"),
        help="convection scheme of the momentum equation; another scheme writes to its own folder",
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
    flow, particles, coupling = build_case(
        arguments.end_time,
        arguments.compute_device,
        arguments.reduced_velocity,
        span,
        tuple(tuple(window) for window in arguments.extra_damping),
        arguments.wall_layer,
        arguments.convection_scheme,
        arguments.near_wake_cell,
        arguments.fvm_substeps,
        arguments.mesh_file,
    )
    if arguments.cores is not None:
        flow = replace(flow, cores=arguments.cores)
    coupling = replace(
        coupling,
        normal_velocity_tolerance=arguments.coupling_tolerance,
        normal_gradient_tolerance=arguments.coupling_tolerance,
    )
    with coupler.CoupledSolver(flow, particles, coupling) as solver:
        # The startup vortex behind the cylinder; a restart replaces it with the backup
        fvm_solver = solver.fvm_solver
        cell_centres = fvm_solver.geo_data["cell_centre"][: fvm_solver.mesh_data["n_cells"]]
        fvm_solver.set_initial_velocity(initial_velocity(cell_centres, span))
        solver.run(start_from="latest")
