#!/usr/bin/env python3
"""Coupled FVM–VPM flow through the NTNU "Blind Test" model wind turbine at its design point.

Three blades of the NREL S826 airfoil, D = 0.894 m, in a uniform stream of 10 m/s at the
tip-speed ratio 6, the operating point of Blind Test 1 (Krogstad and Sætran, NTNU 2011): the
power and thrust coefficients measured on this rotor in that inflow (Bartl et al. 2018, Table 2)
are the reference, and the wake is sampled on the Blind Test 1 traverses 1, 3 and 5 diameters
downstream. The
blades are meshed in one box that turns with the rotor; the vortex particles carry the wake in
the inertial frame to 6 D, with an outflow fringe beyond. Both solvers are LES: the FVM with the
equilibrium Smagorinsky model, the particles with the spectral eddy viscosity of the Kraichnan
cusp on the diffusion lattice.

``--end-time`` shortens the run; ``--pre-run`` runs the ten-interval test into ``pre_run/``;
``--check`` builds and checks the configuration without meshing or running; ``--coarse N``
coarsens every length of the mesh and the particles by 2^N, and thickens the blades by 2^N so
that they stay over two cells thick, into its own output and mesh: a check of the set-up on a
small machine, not a flow to compare.
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np

import openonda.coupler as coupler
import openonda.fvm as fvm
import openonda.fvm.mesher as msh
import openonda.vpm as vpm

from assets.blade_geometry import (
    HUB_RADIUS,
    NACELLE_NOSE,
    NACELLE_REAR,
    NACELLE_ROOT_RADIUS,
    TIP_RADIUS,
    blade_triangles,
    check_closed,
    section_outline,
    station_radii,
    write_blade_stl,
    nacelle_triangles,
    write_nacelle_stl,
)

CASE_DIR = Path(__file__).resolve().parent

# Operating point of Blind Test 1
FREESTREAM_SPEED = 10.0  # m/s, along +x
TIP_SPEED_RATIO = 6.0
ROTOR_RADIUS = TIP_RADIUS  # m, D = 0.894 m
DIAMETER = 2.0 * ROTOR_RADIUS
AIR_DENSITY = 1.2  # kg/m^3
KINEMATIC_VISCOSITY = 1.5e-5  # m^2/s
ANGULAR_VELOCITY = TIP_SPEED_RATIO * FREESTREAM_SPEED / ROTOR_RADIUS  # rad/s, 134.2
REVOLUTION = 2.0 * math.pi / ANGULAR_VELOCITY  # s, 0.0468
BLADE_AZIMUTHS = (0.0, 120.0, 240.0)  # degrees about +x; the rotor turns about -x

# Resolution. The particle spacing equals the cells on the coupling faces; the whole surface of
# each blade takes cells four octree levels finer. The flat trailing-edge base, 0.9 mm on the
# outer blade, is 1.2 blade cells wide: the wall projection inverts the wall layer over a base
# narrower than its cells. Refinement boxes over the leading and trailing edges only, with
# coarser cells between, are not usable on the turned blades: an axis-aligned box face crosses
# a blade at 120 or 240 degrees obliquely, and the change of cell size along that line left
# irregular wall edges (README, mesh).
CELL_SIZE = 0.012  # m, D / 75
BLADE_CELL_SIZE = CELL_SIZE / 16  # m, 0.75 mm: 35 cells along the tip chord, 108 at the root

# The FVM box, in the coordinates of the rotor at t = 0 (it turns with the rotor). Each face lies
# the transfer layout, an inset of 5 h and the blending ramp to 6 h (11 h = 0.132 m), plus a
# clearance from the blades: 0.045 m past the tips in every direction of the turning box, 0.048 m
# upstream of the leading edges and 0.07 m (0.9 root chords) downstream of the trailing edges.
# The blades span x = -0.0124 to 0.0375 m. Faces on the 12 mm lattice.
TRANSFER_INSET = 5.0  # particle spacings from the outer FVM boundary to the transfer surface
# Tip-vortex path. With 12 mm cells behind the blades the tip vortices spread to cores of 26-38 mm
# within 0.1 m and about 50 mm (4 h) at the downstream face (spin-up test of 10 Dec, t = 0.09 s).
# Cells of h/2 = 6 mm over the annulus the tips sweep and the near wake expands into keep them
# narrower up to the transfer region. The annulus is a ring of axis-aligned boxes, one per
# sector, so it is the same at every rotor angle; the blade surfaces keep their 0.75 mm cells
# inside it. It stops 7 h before the downstream face, so the transfer region keeps h cells
TIP_PATH_CELL_SIZE = CELL_SIZE / 2  # m, 6 mm
TIP_PATH_RADII = (0.40, 0.52)  # m, 0.89-1.16 R
TIP_PATH_X = (-0.03, 0.672)  # m, from ahead of the tips to 7 h inside the downstream face
TIP_PATH_SECTORS = 24
# Spinner and nacelle (Flavio, 11 Dec: closer to the measured turbine; no tower, which a turning box
# cannot hold): the box encloses them with the clearances above, 0.048 m ahead of the nose and
# 0.05 m (0.56 nacelle diameters) behind the rounded rear, plus the transfer layout. Without the
# nacelle the box was (-0.192, 0.240) in x. The nacelle turns with the mesh: its wall spins with the
# rotor (the real nacelle behind the hub does not), which adds swirl next to it only
NACELLE_CELL_SIZE = CELL_SIZE / 8  # m, 1.5 mm on the nacelle surface (blade_geometry.py, root gap)
# ROTOR_JUNCTION_BOXES=1 (mesher test only) adds boxes of blade cells round each blade root
BOX_BOUNDS = (-0.288, 0.756, -0.624, 0.624, -0.624, 0.624)  # m

# Time. A blade wall may move at most a quarter particle spacing per coupling interval relative to
# the particles next to it, or the particle wall projection stops the run (coupler/geometry.py):
# a particle that the moving blade covers is moved to its nearest surface, by up to the smaller
# of the blade travel and its half thickness. The half thickness exceeds h/4 = 3 mm inboard of
# r = 0.26 m, where the blade moves at 35 m/s: the interval is at most 8.6e-5 s (--check computes
# the largest correction along the span, 2.94 mm at r = 0.27 m for 8e-5 s). The coupling interval
# holds two FVM steps of 4e-5 s: the transfer of every interval costs about as much as one FVM
# step (pre-run of 9 Dec), so two steps per interval save about a tenth of the run against one
# step of 5e-5 s. The tip meets the air at 61 m/s: 4e-5 s gives a Courant number of 3.3 in the
# 0.75 mm blade cells there, and about 13 in the partial wall cells at the corners of the outer
# trailing-edge base, where the flow turns round the corner (README, FVM step).
FVM_TIME_STEP = 4.0e-5  # s, 1,170 per revolution
FVM_SUBSTEPS = 2
COUPLING_TIME_STEP = FVM_SUBSTEPS * FVM_TIME_STEP  # s, 8e-5 s, 585 per revolution
SPIN_UP = 3.0 * REVOLUTION  # s, sin^2 spin-up over three revolutions, 0.14 s
# A spin-up shorter than the wake build-up (about D/U = 0.09 s) brings the blades to full speed
# with little induction: over one revolution the first runs of 10 Dec had a = 0.07-0.10 at the
# disc at full speed, against about 0.3 at the operating point, so the blades met the flow
# several degrees steeper and stalled. Three revolutions let the induction build with the speed;
# ``--spin-up-revolutions`` changes it
# End time: the start-up vortex reaches 6 D, the station of the open wake data (Bartl et al.
# 2018, x/D = 6), at about 0.86 s (the longer spin-up plus a wake speed of 0.75 U); the statistics
# window runs from 0.95 s to 1.35 s, 8.5 revolutions or 4.5 D/U (the analysis takes the whole
# revolutions 20-28, 0.936-1.311 s). 28.8 revolutions in all: 16,875 coupling intervals of
# 33,750 FVM steps (README, cost)
END_TIME = 1.35  # s
STATISTICS_START = 0.95  # s
PRE_RUN_INTERVALS = 10
# FVM subgrid closure. The Smagorinsky models have no wall damping: in the 0.75 mm blade cells
# (C_s Delta)^2 |S| reaches about 100-170 nu in the wall cells at full speed, which thickens the blade
# boundary layer; ``--fvm-closure dns`` switches the FVM closure off for comparison. WALE
# (Nicoud and Ducros 1999, C_w = 0.325) vanishes in pure shear, so its eddy viscosity falls as the
# cube of the wall distance without damping: ``--fvm-closure wale``
FVM_CLOSURES = {
    "equilibrium_smagorinsky": fvm.TurbulenceConfig.equilibrium_smagorinsky,
    "wale": fvm.TurbulenceConfig.wale,
    "smagorinsky": fvm.TurbulenceConfig.smagorinsky,
    "dns": fvm.TurbulenceConfig.dns,
}
# WALE is the default: in the spin-up tests of 10 Dec it held C_T 0.61 and 58 W at t = 0.07 s,
# against 0.55 and -12 W with equilibrium Smagorinsky, and its wall eddy viscosity is about zero
FVM_CLOSURE = "wale"
OUTER_CORRECTORS = 3  # PIMPLE passes per FVM step; --outer-correctors 2 if the pre-run is too slow

# Output, whole multiples of the coupling interval
FORCE_INTERVAL = COUPLING_TIME_STEP  # blade forces, torque and power every interval
MOTION_INTERVAL = 6 * COUPLING_TIME_STEP
# Fields every six intervals (4.8e-4 s, 3.7 degrees of rotation) over the last 720 frames, the
# last 0.35 s or 7.4 revolutions, for a video of 12 s at 60 frames per second (16 s at 45)
FIELD_INTERVAL = 6 * COUPLING_TIME_STEP  # s
FIELD_FRAMES = 720
WAKE_LINE_INTERVAL = 6 * COUPLING_TIME_STEP  # s, traverses at 1, 3, 5 and 6 D, 98 per revolution
WAKE_PLANE_INTERVAL = 25 * COUPLING_TIME_STEP  # s, planes at 1, 3, 5 and 6 D, 23 per revolution
WAKE_SAMPLE_START = 0.9  # s, interval 11,250
INTEGRALS_INTERVAL = 12 * COUPLING_TIME_STEP  # s, particle invariants
BACKUP_INTERVAL = 0.024  # s, every 300 intervals; the coupler keeps every backup
TRANSFER_DIAGNOSTIC_INTERVALS = 125  # 0.01 s
FVM_CORES = 8

# Particles
# Inertial frame. The turning box reaches r = 0.88 m at its corners; the wake to 7 D, one
# diameter past the last measured station, then an outflow fringe over 1.5 D
VPM_DOMAIN = (-0.6, 8.5 * DIAMETER, -1.2, 1.2, -1.2, 1.2)  # m
OUTFLOW_FRINGE = 1.5 * DIAMETER  # m
VORTICITY_FLOOR = 0.1  # 1/s, about 0.01 U/D: weak diffused particles are removed
TRANSFER_REMOVAL_THRESHOLD = 0.5  # 1/s, about 0.05 U/D, the default of the U = D = 1 cases
CORE_RADIUS_RATIO = 1.05
# FMM workspace 1.2 GiB per million of capacity, plus about 1 GiB of pool. The spin-up test of
# 10 Dec held about 240 k particles per metre of wake at a third of the full thrust, so the loaded
# wake over 7.6 m needs about 3-4 million: 8 million (about 11 GB, a third of a 32 GB V100S) keeps
# twice that margin. The run stops cleanly when the lattice needs more; a restart may raise it
PARTICLE_LIMIT = 8_000_000

# Coupling iterations converge when the boundary data change by less than 2e-4 U (normal velocity)
# and 2e-4 U/h (normal gradient of the tangential velocity). The default 1e-5 took a second
# iteration in every interval once the start-up wake crossed the downstream face (spin-up test of
# 10 Dec, residual 7-10 times the tolerance there, 0.3-1.5 elsewhere), and that iteration changed
# the normal velocity by about 3e-5 U, a thousandth of the FVM-particle mismatch on that face
# (0.04-0.05 U rms): a fifth of the run cost for no visible change
COUPLING_TOLERANCE = 2.0e-4

# Wake sampling at the Blind Test traverses: horizontal and vertical lines through the axis and
# the two diagonals, 1, 3 and 5 D downstream (Blind Test 1), and 6 D (open data of Bartl et al.
# 2018, Zenodo 1193656), over +-1 D
WAKE_STATIONS = (1, 3, 5, 6)  # x / D
TRAVERSES = {"horizontal": (0.0, 1.0, 0.0), "vertical": (0.0, 0.0, 1.0)}
TRAVERSES["diagonal"] = (0.0, math.sqrt(0.5), math.sqrt(0.5))
TRAVERSES["antidiagonal"] = (0.0, math.sqrt(0.5), -math.sqrt(0.5))
TRAVERSE_HALF_LENGTH = DIAMETER  # m
TRAVERSE_SPACING = 0.004  # m
PLANE_HALF_WIDTH = 0.7  # m
PLANE_SPACING = 0.006  # m, half the particle spacing
# Streamwise lines through the tip path and the mid blade, from the rotor to 6 D
STREAMWISE_RADII = (("tip", 1.0), ("mid", 0.5))


def resolution(coarse=0):
    """Particle spacing and blade cells, each coarsened by 2^coarse."""
    scale = 2.0**coarse
    return CELL_SIZE * scale, BLADE_CELL_SIZE * scale


def blade_root_radius(coarse=0):
    """Blade root radius: the gap to the nacelle, 6 mm at full resolution, scales with the cells."""
    return HUB_RADIUS + (NACELLE_ROOT_RADIUS - HUB_RADIUS) * 2.0**coarse


def junction_refinements(coarse=0):
    """Boxes of blade cells round each blade root and the nacelle under it (mesher test only)."""
    if os.environ.get("ROTOR_JUNCTION_BOXES", "").strip() in ("", "0"):
        return ()
    cell = BLADE_CELL_SIZE * 2.0**coarse
    corners = np.array([[x, y, z] for x in (-0.025, 0.035) for y in (0.040, 0.062) for z in (-0.022, 0.032)])
    boxes = []
    for index, azimuth in enumerate(BLADE_AZIMUTHS):
        angle = math.radians(azimuth)
        rotation = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(angle), -math.sin(angle)],
                             [0.0, math.sin(angle), math.cos(angle)]])
        points = corners @ rotation.T
        lower, upper = points.min(axis=0), points.max(axis=0)
        boxes.append(msh.BoxRefinement(f"root_{index}", tuple(float(v) for pair in zip(lower, upper) for v in pair), cell))
    return tuple(boxes)


def tip_path_refinements(coarse=0):
    """The ring of boxes over the tip-vortex path, with cells of TIP_PATH_CELL_SIZE."""
    scale = 2.0**coarse
    cell = TIP_PATH_CELL_SIZE * scale
    inner, outer = TIP_PATH_RADII
    refinements = []
    for sector in range(TIP_PATH_SECTORS):
        angles = np.linspace(2.0 * math.pi * sector / TIP_PATH_SECTORS,
                             2.0 * math.pi * (sector + 1) / TIP_PATH_SECTORS, 17)
        y = np.concatenate((inner * np.cos(angles), outer * np.cos(angles)))
        z = np.concatenate((inner * np.sin(angles), outer * np.sin(angles)))
        bounds = (TIP_PATH_X[0], TIP_PATH_X[1],
                  math.floor(y.min() / cell) * cell, math.ceil(y.max() / cell) * cell,
                  math.floor(z.min() / cell) * cell, math.ceil(z.max() / cell) * cell)
        refinements.append(msh.BoxRefinement(f"tip_path_{sector:02d}", bounds, cell))
    return tuple(refinements)


def box_bounds(coarse=0):
    """The FVM box: the blades, the clearances and the transfer layout of the spacing."""
    h = resolution(coarse)[0]
    layout = (TRANSFER_INSET + 6.0) * h
    extra = layout - (TRANSFER_INSET + 6.0) * CELL_SIZE
    lower = np.array(BOX_BOUNDS[::2]) - extra
    upper = np.array(BOX_BOUNDS[1::2]) + extra
    # Faces on the lattice of the spacing
    lower = np.floor(lower / h + 1e-9) * h
    upper = np.ceil(upper / h - 1e-9) * h
    return tuple(float(value) for pair in zip(lower, upper) for value in pair)


def time_steps(coarse=0):
    """FVM step and coupling interval, both scaled with the cells."""
    scale = 2.0**coarse
    return FVM_TIME_STEP * scale, COUPLING_TIME_STEP * scale


def build_case(
    end_time=END_TIME,
    compute_device="auto",
    coarse=0,
    projection=True,
    pre_run=False,
    cores=FVM_CORES,
    outer_correctors=OUTER_CORRECTORS,
    fvm_closure=FVM_CLOSURE,
    tag=None,
    spin_up=SPIN_UP,
):
    """Return the FVM case, the particle case and the coupling settings.

    The run writes to solution/ and samples/; a coarse run to their ``coarse<N>/``, a pre-run
    test to their ``pre_run/`` (or ``coarse<N>_pre_run/``), so that it never blocks ./allrun.sh.
    """
    h, blade_cell = resolution(coarse)
    fvm_step, interval = time_steps(coarse)
    variant = None if coarse == 0 else f"coarse{coarse}"
    if pre_run:
        variant = "pre_run" if variant is None else f"{variant}_pre_run"
    if tag:
        variant = tag if variant is None else f"{variant}_{tag}"
    mesh_name = None if coarse == 0 else f"coupled_rotor_coarse{coarse}"
    bounds = box_bounds(coarse)
    field_interval = FIELD_INTERVAL * 2.0**coarse
    field_start = max(0.0, end_time - FIELD_FRAMES * field_interval)

    # The three blades, closed STL surfaces at their azimuths
    surfaces = tuple(
        msh.STLSurface(
            write_blade_stl(
                CASE_DIR / f"assets/blade_{index}{'' if coarse == 0 else f'_coarse{coarse}'}.stl",
                azimuth,
                2.0**coarse,
                2.0**coarse,
                blade_root_radius(coarse),
            ),
            patch=f"blade_{index}",
        )
        for index, azimuth in enumerate(BLADE_AZIMUTHS)
    )
    nacelle = msh.STLSurface(write_nacelle_stl(CASE_DIR / "assets/nacelle.stl"), patch="nacelle")
    mesh = msh.CartesianMesher(
        domain=msh.BoxDomain(bounds=bounds, patches=msh.BoxPatches.coupled("numericalBoundary")),
        surfaces=(*surfaces, nacelle),
        max_cell_size=h,
        # The exact lattice is anchored at the finest size; the interface keeps h cells
        cell_size_anchor=blade_cell,
        refinements=(*tip_path_refinements(coarse), *junction_refinements(coarse)),
        patch_refinements=(
            *(msh.PatchRefinement(s.patch, blade_cell) for s in surfaces),
            msh.PatchRefinement(nacelle.patch, NACELLE_CELL_SIZE * 2.0**coarse),
        ),
    )
    rotor_motion = fvm.RotatingMotion(
        angular_speed=-ANGULAR_VELOCITY, rotation_axis=(1.0, 0.0, 0.0), acceleration_time=spin_up
    )

    flow = fvm.FVMCase(
        name="coupled_rotor",
        directory=CASE_DIR,
        variant=variant,
        mesh_name=mesh_name,
        numerics=fvm.Numerics(
            time_step_size=fvm_step,
            transport=fvm.TransportConfig(density=AIR_DENSITY, kinematic_viscosity=KINEMATIC_VISCOSITY),
            schemes=fvm.DiscretizationConfig(
                convection_scheme="linear_upwind", gradient_scheme="gauss", time_scheme="backward"
            ),
            linear=fvm.LinearSolverConfig(
                pressure_solver="amg", pressure_tolerance=1.0e-7, pressure_relative_tolerance=0.005
            ),
            # Three outer passes converge the steps of the turning mesh at tip Courant numbers of 2
            pimple=fvm.PimpleConfig(n_outer_correctors=outer_correctors, velocity_relaxation=0.7, pressure_relaxation=0.3),
            turbulence=FVM_CLOSURES[fvm_closure](),
            execution=fvm.ComputeConfig(operator_backend="numba"),
        ),
        initial_conditions=fvm.InitialFields(velocity=(FREESTREAM_SPEED, 0.0, 0.0)),
        run=fvm.RunPlan(end_time=end_time),
        output=fvm.Output(
            schedule=fvm.EveryTime(field_interval, start_time=field_start),
            compression="lz4",
            ghost_layers=0,
        ),
        samplers=fvm.Samplers(
            (
                # Force, moment about the rotor centre and shaft power of each blade
                fvm.ForceSampler(
                    patch_names=[surface.patch for surface in surfaces],
                    reference_velocity=FREESTREAM_SPEED,
                    reference_area=math.pi * ROTOR_RADIUS**2,
                    reference_length=ROTOR_RADIUS,
                    moment_centre=(0.0, 0.0, 0.0),
                    file_name="blade_forces",
                    schedule=fvm.EveryTime(interval),
                ),
                # Drag of the spinner and nacelle
                fvm.ForceSampler(
                    patch_names=[nacelle.patch],
                    reference_velocity=FREESTREAM_SPEED,
                    reference_area=math.pi * ROTOR_RADIUS**2,
                    reference_length=ROTOR_RADIUS,
                    moment_centre=(0.0, 0.0, 0.0),
                    file_name="nacelle_forces",
                    schedule=fvm.EveryTime(interval),
                ),
                # Rotor speed and angle, with the spin-up
                fvm.MotionSampler(schedule=fvm.EveryTime(MOTION_INTERVAL * 2.0**coarse)),
            )
        ),
        logging=fvm.LoggingConfig(console=False),
        mesh=mesh,
        boundaries=(
            # Particles supply the normal velocity and the normal derivative of tangential velocity
            fvm.BoundaryConfig(
                name="numericalBoundary",
                velocity_value=(FREESTREAM_SPEED, 0.0, 0.0),
                pressure_type="fixed_flux_pressure",
            ),
            # Walls on the turning mesh turn with it
            *(fvm.BoundaryConfig.wall(surface.patch) for surface in (*surfaces, nacelle)),
        ),
        mesh_motion=fvm.MeshMotion(rotor_motion),
        cores=cores,
    )

    lines = vpm.EveryTime(WAKE_LINE_INTERVAL * 2.0**coarse, start_time=WAKE_SAMPLE_START)
    planes = vpm.EveryTime(WAKE_PLANE_INTERVAL * 2.0**coarse, start_time=WAKE_SAMPLE_START)
    samplers = [
        # Particle invariants and the strength the fringe removed
        vpm.FlowIntegralsSampler(schedule=vpm.EveryTime(INTEGRALS_INTERVAL * 2.0**coarse)),
    ]
    for station in WAKE_STATIONS:
        x = station * DIAMETER
        for name, direction in TRAVERSES.items():
            offset = TRAVERSE_HALF_LENGTH * np.asarray(direction)
            samplers.append(
                vpm.LineSampler(
                    [x - offset[0], -offset[1], -offset[2]],
                    [x + offset[0], offset[1], offset[2]],
                    spacing=TRAVERSE_SPACING,
                    include_derivatives=True,
                    file_name=f"wake_x{station}D_{name}",
                    schedule=lines,
                )
            )
        samplers.append(
            vpm.SurfaceSampler(
                point=[x, 0.0, 0.0],
                normal=[1, 0, 0],
                bounds=[-PLANE_HALF_WIDTH, PLANE_HALF_WIDTH, -PLANE_HALF_WIDTH, PLANE_HALF_WIDTH],
                spacing=PLANE_SPACING * 2.0**coarse,
                file_name=f"wake_plane_x{station}D",
                include_derivatives=True,
                schedule=planes,
            )
        )
    for name, fraction in STREAMWISE_RADII:
        samplers.append(
            vpm.LineSampler(
                [0.0, fraction * ROTOR_RADIUS, 0.0],
                [6.0 * DIAMETER, fraction * ROTOR_RADIUS, 0.0],
                spacing=TRAVERSE_SPACING * 2.0,
                include_derivatives=True,
                file_name=f"streamwise_{name}",
                schedule=lines,
            )
        )

    # The particle domain holds the turning box at every angle
    reach = math.ceil((math.hypot(max(bounds[2:4], key=abs), max(bounds[4:], key=abs)) + 4.0 * h) / 0.1) * 0.1
    domain = (VPM_DOMAIN[0], VPM_DOMAIN[1], *(sign * max(VPM_DOMAIN[3], reach) for sign in (-1, 1, -1, 1)))
    particles = vpm.VPMCase(
        name="coupled_rotor",
        directory=CASE_DIR,
        variant=variant,
        numerics=vpm.Numerics(
            time_step_size=interval,
            compute_device=compute_device,
            freestream_velocity=(FREESTREAM_SPEED, 0.0, 0.0),
            integrator=vpm.RK2(),
            induction=vpm.FMMInduction(),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=h,
                padding=5.0,
                kinematic_viscosity=KINEMATIC_VISCOSITY,
                threshold_mode="absolute",
                threshold=VORTICITY_FLOOR * h**3,
                core_radius_ratio=CORE_RADIUS_RATIO,
                # On: without it the 3-revolution spin-up test of 10 Dec ran away at the lattice
                # scale behind the FVM box from t = 0.06 s (README, solenoidal projection);
                # --no-solenoidal-projection turns it off
                solenoidal_projection=projection,
            ),
            # Eddy viscosity of the Kraichnan cusp on the diffusion lattice
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
            stabilization=vpm.StabilizationConfig.bounded_domain(
                domain, outflow_fringe_depth=(0.0, OUTFLOW_FRINGE, 0.0, 0.0, 0.0, 0.0)
            ),
            domain_bounds=domain,
            max_n_particles=PARTICLE_LIMIT,
        ),
        run=vpm.RunPlan(end_time=end_time, state_limit_action="stop"),
        output=vpm.Output(schedule=vpm.EveryTime(field_interval, start_time=field_start)),
        samplers=vpm.Samplers(tuple(samplers)),
        logging=vpm.LoggingConfig(console=False),
    )

    coupling = coupler.CouplerConfig(
        freestream_velocity=(FREESTREAM_SPEED, 0.0, 0.0),
        transfer_inset_spacings=TRANSFER_INSET,
        transfer_removal_threshold=TRANSFER_REMOVAL_THRESHOLD,
        transfer_diagnostic_interval_steps=TRANSFER_DIAGNOSTIC_INTERVALS,
        normal_velocity_tolerance=COUPLING_TOLERANCE,
        normal_gradient_tolerance=COUPLING_TOLERANCE,
        backup=coupler.Backup(schedule=coupler.EveryTime(BACKUP_INTERVAL)),
    )
    return flow, particles, coupling


def check(coarse=0):
    """Check the configuration without meshing or running, and print the layout figures."""
    h, blade_cell = resolution(coarse)
    fvm_step, interval = time_steps(coarse)
    bounds = np.asarray(box_bounds(coarse))
    flow, particles, coupling = build_case(END_TIME, "cpu", coarse)
    print(f"particle spacing {h * 1e3:g} mm, blade cells {blade_cell * 1e3:g} mm")
    print("FVM box", bounds.round(4).tolist(), f"volume {np.prod(bounds[1::2] - bounds[::2]):.3f} m^3, "
          f"{np.prod(bounds[1::2] - bounds[::2]) / h**3:,.0f} background cells")
    # Blades: closed surfaces, inside the replacement region with the clearances
    points = []
    for azimuth in BLADE_AZIMUTHS:
        faces = blade_triangles(azimuth, 2.0**coarse, 2.0**coarse, blade_root_radius(coarse))
        volume, _ = check_closed(faces)
        points.append(faces.reshape(-1, 3))
        print(f"blade at {azimuth:5.1f} deg: {len(faces)} triangles, closed and outward, {volume * 1e6:.2f} cm^3")
    faces = nacelle_triangles()
    volume, _ = check_closed(faces)
    print(f"nacelle x = {NACELLE_NOSE} to {NACELLE_REAR} m: {len(faces)} triangles, closed and outward, "
          f"{volume * 1e6:.0f} cm^3")
    points.append(faces.reshape(-1, 3))
    points = np.vstack(points)
    lower, upper = points.min(axis=0), points.max(axis=0)
    coupling.validate_transfer_region(bounds, h, False)
    inner = np.asarray(coupling.transfer_region(bounds, h, False))
    start, end = coupling.blend_depths(h)
    replacement = inner + np.repeat([1.0], 6) * np.tile([end, -end], 3)
    print("transfer region", inner.round(4).tolist(), f"replacement region from {end / h:g} h below it")
    gaps = np.concatenate((lower - replacement[::2], replacement[1::2] - upper))
    print("clearance of the blades inside the replacement region (x-, y-, z-, x+, y+, z+) [m]:",
          gaps.round(4).tolist())
    # Every pose: the tips sweep the circle r = R about the axis
    radial = min(-bounds[2], bounds[3], -bounds[4], bounds[5]) - (TRANSFER_INSET + 6.0) * h - ROTOR_RADIUS
    print(f"tip clearance inside the replacement region in every direction: {radial:.4f} m")
    face_gap = min(np.min(lower - bounds[::2]), np.min(bounds[1::2] - upper))
    print(f"blades {face_gap / h:.1f} background cells from the nearest coupling face (at least 8)")
    if face_gap < 8 * h or np.any(gaps <= 0.0) or radial <= 0.0:
        raise SystemExit("the blades leave the replacement region or come too near a coupling face")
    # Wall motion per interval against a quarter particle spacing
    print(f"coupling interval {interval:.3e} s, FVM step {fvm_step:.3e} s; "
          f"tip moves {ANGULAR_VELOCITY * ROTOR_RADIUS * interval * 1e3:.2f} mm per interval, "
          f"quarter spacing {0.25 * h * 1e3:.2f} mm")
    # The particle wall correction of an interval: at most the smaller of the blade travel and its
    # half thickness, at every radius; the coupler stops the run above a quarter spacing
    radii = station_radii()
    half_thickness = []
    for radius in radii:
        outline = section_outline(radius, 2.0**coarse, 2.0**coarse)
        n_chord = (len(outline) + 1) // 2
        lower = outline[:n_chord]
        upper = np.vstack((outline[:1], outline[-1 : n_chord - 1 : -1]))
        half_thickness.append(0.5 * np.max(np.linalg.norm(upper - lower, axis=1)))
    correction = np.minimum(ANGULAR_VELOCITY * radii * interval, half_thickness)
    worst = int(np.argmax(correction))
    print(f"largest particle wall correction per interval {correction[worst] * 1e3:.2f} mm at "
          f"r = {radii[worst]:.3f} m, limit {0.25 * h * 1e3:.2f} mm")
    if correction[worst] > 0.25 * h:
        if coarse == 0:
            raise SystemExit("the coupling interval lets the blades move particles by over a quarter spacing")
        # The thickened coarse blades exceed it by a few per cent near r = 0.28 m: the coupler stops
        # a coarse check there only if a particle lies where the blade sweeps
        print("warning: over the quarter spacing in this coarse check")
    # Output cadences on whole coupling intervals
    for name in ("END_TIME", "STATISTICS_START", "WAKE_SAMPLE_START", "BACKUP_INTERVAL", "FIELD_INTERVAL",
                 "WAKE_LINE_INTERVAL", "WAKE_PLANE_INTERVAL", "INTEGRALS_INTERVAL", "MOTION_INTERVAL"):
        count = globals()[name] / COUPLING_TIME_STEP
        if abs(count - round(count)) > 1e-6:
            raise SystemExit(f"{name} is not a whole number of coupling intervals ({count:.4f})")
    tip_speed = math.hypot(ANGULAR_VELOCITY * ROTOR_RADIUS, FREESTREAM_SPEED)
    print(f"tip Courant number {tip_speed * fvm_step / blade_cell:.2f} in the blade cells")
    corner = np.hypot(bounds[3], bounds[5])
    print(f"box corners reach r = {corner:.3f} m; particle domain {VPM_DOMAIN}")
    print(f"{END_TIME / interval:,.0f} coupling intervals to {END_TIME:g} s, {END_TIME / REVOLUTION:.1f} revolutions")
    print(f"FVM case {flow.name!r}: {len(flow.boundaries)} patches; blades from r = "
          f"{NACELLE_ROOT_RADIUS} m off the nacelle (r = {HUB_RADIUS} m); particle case {particles.name!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--end-time", type=float, default=None,
                        help=f"end time [s], default {END_TIME:g}")
    parser.add_argument(
        "--pre-run",
        action="store_true",
        help=f"the pre-run test: {PRE_RUN_INTERVALS} coupling intervals into solution/pre_run/",
    )
    parser.add_argument(
        "--compute-device",
        default="auto",
        choices=("auto", "cpu", "cuda", "vulkan"),
        help="particle solver device; auto takes the GPU when there is one",
    )
    parser.add_argument("--coarse", type=int, default=0,
                        help="coarsen cells, particles and steps by 2^N, into solution/coarseN/")
    parser.add_argument("--solenoidal-projection", action=argparse.BooleanOptionalAction, default=True,
                        help="project the diffusion lattice onto its divergence-free part every interval")
    parser.add_argument("--cores", type=int, default=FVM_CORES, help="MPI ranks of the FVM")
    parser.add_argument("--outer-correctors", type=int, default=OUTER_CORRECTORS,
                        help=f"PIMPLE outer passes per FVM step, default {OUTER_CORRECTORS}")
    parser.add_argument("--fvm-closure", default=FVM_CLOSURE, choices=sorted(FVM_CLOSURES),
                        help=f"FVM subgrid closure, default {FVM_CLOSURE}")
    parser.add_argument("--spin-up-revolutions", type=float, default=SPIN_UP / REVOLUTION,
                        help=f"sin^2 spin-up length in revolutions, default {SPIN_UP / REVOLUTION:g}")
    parser.add_argument("--tag", default=None,
                        help="write into solution/<tag>/ and samples/<tag>/, for test variants")
    parser.add_argument("--check", action="store_true",
                        help="check the configuration and print the layout; no meshing, no run")
    parser.add_argument("--mesh-only", action="store_true",
                        help="build and store the FVM mesh, then stop")
    arguments = parser.parse_args()
    end_time = END_TIME if arguments.end_time is None else arguments.end_time
    if arguments.pre_run:
        end_time = PRE_RUN_INTERVALS * time_steps(arguments.coarse)[1]
    if arguments.check:
        check(arguments.coarse)
        raise SystemExit(0)
    flow, particles, coupling = build_case(
        end_time,
        arguments.compute_device,
        arguments.coarse,
        arguments.solenoidal_projection,
        arguments.pre_run,
        arguments.cores,
        arguments.outer_correctors,
        arguments.fvm_closure,
        arguments.tag,
        arguments.spin_up_revolutions * REVOLUTION,
    )
    if arguments.mesh_only:
        from assets.premesh import build_and_store

        build_and_store(flow)
        raise SystemExit(0)
    with coupler.CoupledSolver(flow, particles, coupling) as solver:
        solver.run(start_from="latest")
