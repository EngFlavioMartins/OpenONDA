"""Gaussian blob diffusion (GBD) with particle regeneration (Cottet & Koumoutsakos 2000).

The vortex strength is remeshed onto the lattice, advanced by stable explicit stages of the
7-point Laplacian and thresholded, and the retained nodes become the new particles. The
removal of weak nodes keeps the moments of the diffused field (``moment_correction.py``). A
solid body holds no strength and cuts the Laplacian links across its wall (``wall.py``); slip
planes add their image fields.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import taichi as ti

from openonda.core.errors import NonFiniteSolutionError
from openonda.core.slip_slab_images import even_slab_field, slab_image_lattice

from ...runtime.backend import dispatch_size
from .kernels import add_slab_images, diffuse_uniform, diffuse_variable, scatter_strength
from .moment_correction import empty_gbd_moment_correction, remove_weak_nodes
from .regeneration import (
    DiffusionSources,
    NearestNodeMapping,
    regeneration_threshold,
    select_regenerated_nodes,
)
from .wall import empty_gbd_wall_transfer

if TYPE_CHECKING:
    from openonda.core.lattice_box import LatticeBox

    from ...particles.container import Particles
    from ...turbulence.spectral_cusp import SpectralCuspClosure
    from .lattice import DiffusionLattice
    from .solenoidal_projection import SolenoidalLatticeProjection

# Particles per scatter dispatch where a driver watchdog bounds its duration: a particle
# makes 64 deposits with the M4' kernel and 216 with the six-point one
_SCATTER_BATCH_SIZES = {"m4_prime": 4096, "lagrange6": 1024}

# Largest eigenvalue of the 7-point Laplacian with unit spacing. A stage whose diffusion number
# stays below its inverse damps every mode of the grid without changing its sign
_LAPLACIAN_EIGENVALUE = 12.0


def gbd_diffusion(
    lattice: DiffusionLattice,
    particles: Particles,
    time_step_size: float,
    particle_spacing: float,
    kinematic_viscosity: float,
    domain_padding: float = 3.0,
    regen_threshold: float = 0.01,
    regen_threshold_mode: str = "budget",
    effective_viscosity: np.ndarray | None = None,
    remeshing_kernel: str = "m4_prime",
    wall_fallback_limit: float = 0.0,
    spectral_closure: SpectralCuspClosure | None = None,
    solenoidal_projection: SolenoidalLatticeProjection | None = None,
    spectral_excluded_bounds: tuple[tuple[float, ...], ...] | None = None,
) -> dict[str, np.ndarray] | None:
    """Diffuse the particle strengths on the lattice and return the new particles.

    A time step above the stability limit of the explicit scheme is split into stages of the
    Laplacian; the particles are remeshed and regenerated once.

    Parameters
    ----------
    lattice : DiffusionLattice
        Device grids; the records of the step are written to its attributes.
    particles : Particles
        Particles to diffuse. They are not changed.
    time_step_size : float
        Diffusion interval in s.
    particle_spacing : float
        Node spacing in m.
    kinematic_viscosity : float
        Molecular viscosity in m^2/s, given to every new particle.
    domain_padding : float, default=3.0
        Margin of the active box around the particles, in spacings.
    regen_threshold, regen_threshold_mode
        Removal of weak nodes, see
        :func:`~openonda.vpm.physics.diffusion.regeneration.regeneration_threshold`.
    effective_viscosity : numpy.ndarray or None, default=None
        Molecular plus eddy viscosity in m^2/s of every particle. With it each vorticity
        component follows ``div(nu grad(omega))``, which is not the curl of the divergence of
        ``2 nu S`` where the viscosity varies. Without it the molecular viscosity is used.
    remeshing_kernel : {"m4_prime", "lagrange6"}, default="m4_prime"
        Interpolation from the particles to the lattice.
    wall_fallback_limit : float, default=0.0
        Largest fraction of the strength on particles next to a wall that lose their moments,
        see :meth:`~openonda.vpm.physics.diffusion.wall.BodyWall.compute_m4_wall_corrections`.
    spectral_closure : SpectralCuspClosure or None, default=None
        Eddy viscosity in wavenumber space, applied to the diffused lattice.
    solenoidal_projection : SolenoidalLatticeProjection or None, default=None
        Removal of the divergent part of the lattice field, after the closure.
    spectral_excluded_bounds : tuple of tuple of float or None, default=None
        Boxes in m whose nodes the closure leaves out of its energy at the cut-off.

    Returns
    -------
    dict of numpy.ndarray or None
        Fields of the new particles by name, or None to keep the present ones.
    """
    slab = lattice.slip_slab_bounds
    lattice.last_gbd_diffusion_substeps = 1
    lattice.last_gbd_moment_correction = empty_gbd_moment_correction()
    lattice.last_gbd_wall_transfer = empty_gbd_wall_transfer()
    _check_remeshing_kernel(lattice, remeshing_kernel, domain_padding)
    if len(particles) == 0:
        return None

    sources = DiffusionSources.read(particles, slab, "GBD")
    _reject_particles_in_solid(lattice, sources)
    max_viscosity = (
        kinematic_viscosity if effective_viscosity is None else float(effective_viscosity.max())
    )
    stages = gbd_diffusion_substep_count(max_viscosity, time_step_size, particle_spacing)
    z_range = None
    if slab is not None:
        # The nodes of the slab see the halo nodes that the explicit stages reach
        halo = max(3, stages + 1) * particle_spacing
        z_range = slab[0] - halo, slab[1] + halo
    box = lattice.fit_box(sources.position, particle_spacing, domain_padding, z_range=z_range)
    mapping = sources.nearest_nodes(box)

    _scatter(lattice, particles, box, remeshing_kernel)
    if lattice.wall.active:
        with lattice.profiler.section("GBD wall correction"):
            nodes, values, lattice.last_gbd_wall_transfer = (
                lattice.wall.compute_m4_wall_corrections(
                    sources.position, sources.vortex_strength, box, wall_fallback_limit
                )
            )
            lattice.add_to_current(nodes, values, box)
    if slab is not None:
        # The remeshing kernel, the solid nodes and the wall corrections are symmetric about
        # the slip planes, so the deposits of the particles give those of their images
        lower, period = slab_image_lattice(float(box.origin[2]), box.spacing, slab)
        add_slab_images(lattice.current_grid, lattice.other_grid, *box.shape, lower, period)
        lattice.swap_grids()

    viscosity_grid = None
    if effective_viscosity is not None:
        viscosity_grid = _node_viscosity(lattice, effective_viscosity, mapping, box, stages)
        max_viscosity = float(viscosity_grid.max())
    with lattice.profiler.section("GBD diffusion"):
        lattice.last_gbd_diffusion_substeps = _diffuse(
            lattice, box, time_step_size, max_viscosity, viscosity_grid
        )
    with lattice.profiler.section("GBD grid download"):
        strength = lattice.download(lattice.current_grid, box)

    if spectral_closure is not None:
        _apply_closure(
            lattice, spectral_closure, strength, box, time_step_size, spectral_excluded_bounds
        )
    if solenoidal_projection is not None:
        _project(
            lattice, solenoidal_projection, strength, box, regen_threshold, regen_threshold_mode
        )
    regenerated = select_regenerated_nodes(
        sources,
        mapping,
        strength,
        box,
        slab,
        scheme="GBD",
        threshold=regen_threshold,
        threshold_mode=regen_threshold_mode,
        capacity=particles.capacity,
        logger=lattice.logger,
    )
    if regenerated is None:
        return None
    with lattice.profiler.section("GBD moment redistribution"):
        regenerated.nodes, lattice.last_gbd_moment_correction = remove_weak_nodes(
            regenerated.strength,
            regenerated.magnitude,
            regenerated.nodes,
            box,
            regenerated.group_id,
            lattice.wall,
            threshold=regenerated.threshold,
            capacity=particles.capacity,
            logger=lattice.logger,
        )
    return regenerated.particle_fields(
        kinematic_viscosity, lattice.core_radius_ratio * particle_spacing
    )


def _check_remeshing_kernel(
    lattice: DiffusionLattice, remeshing_kernel: str, domain_padding: float
) -> None:
    """Reject a remeshing kernel that the lattice cannot use."""
    if remeshing_kernel not in _SCATTER_BATCH_SIZES:
        raise ValueError("unsupported GBD remeshing kernel")
    if remeshing_kernel == "m4_prime":
        return
    if domain_padding < 4:
        raise ValueError("remeshing_kernel='lagrange6' needs at least four grid cells of padding")
    if lattice.slip_slab_bounds is not None:
        raise ValueError("slip-slab GBD requires remeshing_kernel='m4_prime'")
    if lattice.wall.active:
        raise ValueError("solid-wall GBD redistribution requires remeshing_kernel='m4_prime'")


def _reject_particles_in_solid(lattice: DiffusionLattice, sources: DiffusionSources) -> None:
    """Raise when a particle lies inside the solid, where its strength would be erased."""
    inside = lattice.wall.contains(sources.position)
    if np.any(inside):
        strength = np.linalg.norm(sources.vortex_strength[inside], axis=1).sum()
        raise RuntimeError(
            "GBD received particles strictly inside the solid before scatter: "
            f"count={np.count_nonzero(inside)}, vortex_strength_l1={strength:.6e}"
        )


def gbd_diffusion_substep_count(max_viscosity: float, time_step_size: float, spacing: float) -> int:
    """Return the number of explicit stages that keeps the diffusion of a time step stable.

    ``max_viscosity`` is the largest viscosity in m^2/s, ``time_step_size`` is in s and the
    node ``spacing`` in m.
    """
    diffusion_number = max_viscosity * time_step_size / spacing**2
    if not np.isfinite(diffusion_number):
        raise NonFiniteSolutionError("GBD diffusion produced a non-finite diffusion number.")
    if max_viscosity < 0.0 or time_step_size < 0.0:
        raise ValueError("GBD diffusion requires a non-negative viscosity and time step.")
    if diffusion_number == 0.0:
        return 1
    stages = math.floor(_LAPLACIAN_EIGENVALUE * diffusion_number) + 1
    # The kernels work in f32, which can round a number just below the limit onto it
    spacing_squared = np.float32(spacing) * np.float32(spacing)
    while (
        max(
            np.float32(max_viscosity) * np.float32(time_step_size / stages) / spacing_squared,
            np.float32(diffusion_number / stages),
        )
        >= 1.0 / _LAPLACIAN_EIGENVALUE
    ):
        stages += 1
    return stages


def _scatter(
    lattice: DiffusionLattice, particles: Particles, box: LatticeBox, remeshing_kernel: str
) -> None:
    """Remesh the particle strengths onto the current grid."""
    count = len(particles)
    batch_size = dispatch_size(_SCATTER_BATCH_SIZES[remeshing_kernel])
    origin = ti.Vector(box.origin.tolist(), dt=ti.f32)
    with lattice.profiler.section("GBD remeshing"):
        lattice.wall.prepare(box)
        lattice.reset_grids()
        lattice.clear(lattice.current_grid, box)
        for start in range(0, count, batch_size):
            scatter_strength(
                particles.position,
                particles.vortex_strength,
                lattice.current_grid,
                origin,
                box.spacing,
                *box.shape,
                start,
                min(batch_size, count - start),
                remeshing_kernel == "lagrange6",
            )
            ti.sync()


def _node_viscosity(
    lattice: DiffusionLattice,
    effective_viscosity: np.ndarray,
    mapping: NearestNodeMapping,
    box: LatticeBox,
    stages: int,
) -> np.ndarray:
    """Return the effective viscosity in m^2/s of every node."""
    slab = lattice.slip_slab_bounds
    if slab is not None:
        # Viscosity is even under every image; a halo node takes that of its physical node
        viscosity = mapping.mean(effective_viscosity)
        return even_slab_field(viscosity, float(box.origin[2]), box.spacing, slab).astype(
            np.float32
        )
    if lattice.wall.active:
        return mapping.mean(effective_viscosity)
    # Vorticity reaches two nodes past the nearest node of a particle with the M4' kernel, or
    # three with the six-point one, and one more in each stage. The next node is on a flux face
    return mapping.mean(effective_viscosity, mapping.nodes_near_particles(stages + 4))


def _diffuse(
    lattice: DiffusionLattice,
    box: LatticeBox,
    time_step_size: float,
    max_viscosity: float,
    viscosity: np.ndarray | None,
) -> int:
    """Advance the current grid by the explicit stages of one time step; return their number.

    ``viscosity`` is that of the nodes, or None where ``max_viscosity`` holds everywhere.
    """
    spacing = box.spacing
    stages = gbd_diffusion_substep_count(max_viscosity, time_step_size, spacing)
    stage_size = time_step_size / stages
    if stages > 1:
        diffusion_number = max_viscosity * time_step_size / spacing**2
        lattice.logger.section(
            "gaussian blob diffusion substepping",
            ("substeps", f"{stages:,}"),
            ("diffusion number, max", f"{diffusion_number:.6f}"),
            ("diffusion number, max per substep", f"{diffusion_number / stages:.6f}"),
            ("substep size", f"{stage_size:.6e}", "s"),
        )
    if viscosity is not None:
        lattice.upload(lattice.viscosity_grid, viscosity)
    walls = lattice.body_mask_grid, lattice.body_link_grid
    lattice.clear_solid(box)
    for _ in range(stages):
        grids = lattice.current_grid, lattice.other_grid
        if viscosity is None:
            diffusion_number = max_viscosity * stage_size / spacing**2
            diffuse_uniform(*grids, *walls, diffusion_number, *box.shape)
        else:
            diffuse_variable(
                *grids, lattice.viscosity_grid, *walls, stage_size, spacing, *box.shape
            )
        lattice.swap_grids()
    return stages


def _apply_closure(
    lattice: DiffusionLattice,
    closure: SpectralCuspClosure,
    strength: np.ndarray,
    box: LatticeBox,
    time_step_size: float,
    excluded_bounds: tuple[tuple[float, ...], ...] | None,
) -> None:
    """Damp the diffused strength with the spectral closure, in place."""
    with lattice.profiler.section("Spectral closure"):
        result = closure.apply(
            strength,
            box.spacing,
            time_step_size,
            core_radius=lattice.core_radius_ratio * box.spacing,
            origin=box.origin.astype(np.float64),
            slab_bounds=lattice.slip_slab_bounds,
            solid=lattice.wall.solid_nodes,
            excluded_bounds=excluded_bounds,
        )
    lattice.logger.section(
        "spectral eddy viscosity",
        ("cut-off wavenumber", f"{result.cutoff_wavenumber:.4e}", "rad/m"),
        ("E(k_c)", f"{result.cutoff_energy_spectrum:.4e}", "m^3/s^2"),
        ("eddy viscosity, plateau", f"{result.plateau_eddy_viscosity:.4e}", "m^2/s"),
        ("eddy viscosity, cut-off", f"{result.cutoff_eddy_viscosity:.4e}", "m^2/s"),
        ("kinetic energy removed", f"{result.subgrid_kinetic_energy_rate:.4e}", "m^5/s^3"),
    )


def _project(
    lattice: DiffusionLattice,
    projection: SolenoidalLatticeProjection,
    strength: np.ndarray,
    box: LatticeBox,
    threshold: float,
    threshold_mode: str,
) -> None:
    """Remove the divergent part of the diffused strength, in place."""
    with lattice.profiler.section("Solenoidal projection"):
        # The correction of a weak node could lift it above the regeneration threshold
        magnitude = np.linalg.norm(strength, axis=-1)
        result = projection.apply(
            strength,
            box.spacing,
            origin_z=float(box.origin[2]),
            slab_bounds=lattice.slip_slab_bounds,
            support=magnitude >= regeneration_threshold(magnitude, threshold, threshold_mode),
        )
    lattice.logger.section(
        "solenoidal projection",
        ("longitudinal share removed", f"{result.longitudinal_fraction:.4e}"),
    )
