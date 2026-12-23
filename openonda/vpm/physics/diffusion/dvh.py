"""Discrete vortex heat (DVH) diffusion with particle regeneration (Durante et al. 2024).

The strength of each particle is spread to the lattice nodes within a diffusive radius with
the Gaussian of the heat equation, normalized so that every particle keeps its strength; the
nodes that carry enough strength become the new particles. The scatter runs on the host in
f64.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from openonda.core._numba import cacheable_njit as njit
from openonda.core.slip_slab_images import add_slab_images

from ...config.constants import DVH_BETA
from .regeneration import DiffusionSources, select_regenerated_nodes

if TYPE_CHECKING:
    from openonda.core.lattice_box import LatticeBox

    from ...particles.container import Particles
    from .lattice import DiffusionLattice

# Least support radius in square roots of 4 nu dt: the Gaussian has dropped to 2e-6 there
_HEAT_RADIUS = 3.6
_FLOAT32_EPS = float(np.finfo(np.float32).eps)


def dvh_diffusion(
    lattice: DiffusionLattice,
    particles: Particles,
    time_step_size: float,
    particle_spacing: float,
    kinematic_viscosity: float,
    domain_padding: float = 3.0,
    regen_threshold: float = 0.01,
    regen_threshold_mode: str = "budget",
    rd_ratio: float = 4.0,
    effective_viscosity: np.ndarray | None = None,
) -> dict[str, np.ndarray] | None:
    """Diffuse the particle strengths with the heat kernel and return the new particles.

    The new particles keep the core radius of the old ones, so the remeshing does not count
    as diffusion.

    Parameters
    ----------
    lattice : DiffusionLattice
        Device grids of the solver.
    particles : Particles
        Particles to diffuse, all with the same core radius. They are not changed.
    time_step_size : float
        Diffusion interval in s. It has to be long enough for the lattice to resolve the heat
        kernel; the solver adds up shorter steps.
    particle_spacing : float
        Node spacing in m.
    kinematic_viscosity : float
        Molecular viscosity in m^2/s, given to every new particle.
    domain_padding : float, default=3.0
        Least margin of the active box around the particles, in spacings.
    regen_threshold, regen_threshold_mode
        Removal of weak nodes, see
        :func:`~openonda.vpm.physics.diffusion.regeneration.regeneration_threshold`.
    rd_ratio : float, default=4.0
        Least diffusive radius, in spacings.
    effective_viscosity : numpy.ndarray or None, default=None
        Molecular plus eddy viscosity in m^2/s of every particle, the same for all. Without it
        the molecular viscosity is used.

    Returns
    -------
    dict of numpy.ndarray or None
        Fields of the new particles by name, or None to keep the present ones.
    """
    if len(particles) == 0 or time_step_size == 0.0:
        return None
    viscosity = kinematic_viscosity
    if effective_viscosity is not None:
        viscosity = _uniform_value(effective_viscosity, "effective viscosity")
    if not np.isfinite(viscosity) or viscosity < 0.0:
        raise ValueError("DVH effective viscosity must be finite and non-negative")
    if viscosity == 0.0:
        return None
    core_radius = _uniform_value(particles.core_radius_cpu(), "incoming core radius")
    if not np.isfinite(core_radius) or core_radius <= 0.0:
        raise ValueError("DVH requires finite, positive incoming core radii")
    radius = rd_ratio * particle_spacing
    kernel_width = 4.0 * viscosity * time_step_size
    if kernel_width * (1.0 + 64.0 * _FLOAT32_EPS) < DVH_BETA * radius**2:
        raise ValueError(
            "DVH diffusion interval is unresolved on the configured lattice; "
            "accumulate accepted steps or increase time_step_size/viscosity"
        )
    radius = max(radius, _HEAT_RADIUS * math.sqrt(kernel_width))

    slab = lattice.slip_slab_bounds
    sources = DiffusionSources.read(particles, slab, "DVH")
    box = lattice.fit_box(
        sources.position,
        particle_spacing,
        max(domain_padding, radius / particle_spacing + 1.0),
        include_halo=True,
    )
    _require_support(sources.position, radius, box, slab)

    strength = np.zeros((*box.shape, 3))
    _scatter_heat_kernel(
        sources.position.astype(np.float64),
        sources.vortex_strength.astype(np.float64),
        kernel_width,
        radius,
        box.origin.astype(np.float64),
        box.spacing,
        strength,
    )
    if slab is not None:
        # The heat kernel is symmetric about the slip planes, so the deposits of the particles
        # give those of their images
        strength = add_slab_images(strength, float(box.origin[2]), box.spacing, slab)
    strength = strength.astype(np.float32)
    if lattice.wall.active:
        lattice.wall.prepare(box)
        strength[lattice.wall.solid_nodes] = 0.0

    regenerated = select_regenerated_nodes(
        sources,
        sources.nearest_nodes(box),
        strength,
        box,
        slab,
        scheme="DVH",
        threshold=regen_threshold,
        threshold_mode=regen_threshold_mode,
        capacity=particles.capacity,
        logger=lattice.logger,
    )
    return (
        None
        if regenerated is None
        else regenerated.particle_fields(kinematic_viscosity, core_radius)
    )


def _uniform_value(values: np.ndarray, name: str) -> float:
    """Return the one value of a particle field; raise when it varies by more than round-off."""
    values = np.asarray(values, dtype=np.float64)
    if np.ptp(values) > 8.0 * _FLOAT32_EPS * np.abs(values).max():
        raise ValueError(
            f"DVH requires a spatially uniform {name}; use GBD for a cloud where it varies"
        )
    return float(values.mean())


def _require_support(
    position: np.ndarray, radius: float, box: LatticeBox, slab: tuple[float, float] | None
) -> None:
    """Raise when the heat kernel of a particle, of the given radius in m, leaves the box."""
    last = box.positions(np.array(box.shape) - 1)
    if np.any(position.min(axis=0) - radius < box.origin) or np.any(
        position.max(axis=0) + radius > last
    ):
        raise RuntimeError(
            "DVH heat support exceeds the allocated diffusion grid; "
            "increase domain padding/bounds or reduce the diffusion interval"
            + (
                ""
                if slab is None
                else " (slip-slab images need the complete support beyond both planes)"
            )
        )


@njit(cache=True)
def _scatter_heat_kernel(  # pragma: no cover - compiled
    position, strength, width, radius, origin, spacing, grid
):
    """Add the strength of every particle to the nodes within ``radius`` of it.

    A node at the distance r takes a share proportional to ``exp(-r^2 / width)``, and the
    shares of a particle add up to one (Durante et al. 2024, Eqs. 17-19).
    """
    first = np.empty(3, dtype=np.int64)
    count = np.empty(3, dtype=np.int64)
    longest = int(np.ceil(2.0 * radius / spacing)) + 3
    squared = np.empty((3, longest))
    decay = np.empty((3, longest))
    for p in range(position.shape[0]):
        for axis in range(3):
            place = (position[p, axis] - origin[axis]) / spacing
            low = max(0, int(np.floor(place - radius / spacing)))
            high = min(grid.shape[axis] - 1, int(np.ceil(place + radius / spacing)))
            first[axis] = low
            count[axis] = max(high - low + 1, 0)
            for n in range(count[axis]):
                distance = origin[axis] + (low + n) * spacing - position[p, axis]
                squared[axis, n] = distance * distance
                decay[axis, n] = np.exp(-distance * distance / width)
        total = 0.0
        for i in range(count[0]):
            for j in range(count[1]):
                for k in range(count[2]):
                    if squared[0, i] + squared[1, j] + squared[2, k] <= radius * radius:
                        total += decay[0, i] * decay[1, j] * decay[2, k]
        if total == 0.0:
            continue
        for i in range(count[0]):
            for j in range(count[1]):
                for k in range(count[2]):
                    if squared[0, i] + squared[1, j] + squared[2, k] <= radius * radius:
                        share = decay[0, i] * decay[1, j] * decay[2, k] / total
                        for c in range(3):
                            grid[first[0] + i, first[1] + j, first[2] + k, c] += (
                                share * strength[p, c]
                            )
