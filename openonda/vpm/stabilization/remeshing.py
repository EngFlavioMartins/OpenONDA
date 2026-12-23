"""Remap of Gaussian particles onto a lattice of particles with one smaller core radius.

A Gaussian blob of radius sigma is a blob of radius s convolved with one of radius
sqrt(sigma^2 - s^2). The strengths are deposited with the M4' kernel, convolved with the missing
Gaussian, and the strongest nodes become particles with the core radius s. This changes the
representation of the field and not the field: it is no viscous step. Interpolation in sigma^2
between ``core_bins`` convolutions covers particles of different core radii. The deposit changes
the impulses by a small amount, which the caller corrects.

Between free-slip planes the lattice spans one image period in z and holds every particle image;
only the nodes of the slab become particles.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from openonda.core.slip_slab_images import physical_slab_share

from ..numerics.fourier_integrals import (
    CartesianGrid,
    _grid_for_particles,
    _scatter_vortex_strength_m4,
)
from ..numerics.helmholtz import helmholtz_project, projection_padding

# Inherited from the nearest particle
_LABELS = ("kinematic_viscosity", "eddy_viscosity", "group_id", "zone_id")


def label_masks(group_id: np.ndarray, zone_id: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return every pair of group and zone label that occurs, with the mask of its particles."""
    labels = np.column_stack((group_id, zone_id))
    return [(label, np.all(labels == label, axis=1)) for label in np.unique(labels, axis=0)]


def _interpolation_weights(variance: np.ndarray, bins: int) -> list[tuple[float, np.ndarray]]:
    """Return the variances in m^2 to convolve with, and the share of every particle in each."""
    lowest, highest = float(variance.min()), float(variance.max())
    if highest <= lowest + 1e-14:
        return [(lowest, np.ones(len(variance)))]
    coordinate = (variance - lowest) / (highest - lowest) * (bins - 1)
    lower = np.minimum(np.floor(coordinate).astype(int), bins - 2)
    fraction = coordinate - lower
    return [
        (
            float(width),
            np.where(lower == index, 1.0 - fraction, 0.0)
            + np.where(lower + 1 == index, fraction, 0.0),
        )
        for index, width in enumerate(np.linspace(lowest, highest, bins))
    ]


def _narrowed_field(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    variance: np.ndarray,
    spacing: float,
    core_bins: int,
    slip_slab: tuple[float, float] | None,
) -> tuple[np.ndarray, CartesianGrid]:
    """Return the node strengths in m^3/s that represent the particles with narrower cores."""
    padding = 3 + int(np.ceil(4.0 * np.sqrt(variance.max()) / spacing))
    lattice = _grid_for_particles(position, spacing, padding=padding, slip_slab=slip_slab)
    mode = ["constant", "constant", "constant" if slip_slab is None else "grid-wrap"]
    field = np.zeros((*lattice.shape, 3))
    for width, share in _interpolation_weights(variance, core_bins):
        used = share > 0.0
        if not np.any(used):
            continue
        deposit = _scatter_vortex_strength_m4(
            position[used], vortex_strength[used] * share[used, None], lattice
        )
        # Standard deviation in cells; the blob exp(-r^2/sigma^2) has sigma/sqrt(2)
        deviation = np.sqrt(width / 2.0) / spacing
        if deviation > 1e-12:
            for axis in range(3):
                deposit[..., axis] = gaussian_filter(
                    deposit[..., axis], deviation, mode=mode, truncate=5.0
                )
        field += deposit
    return field, lattice


def _divergence_free(field: np.ndarray, lattice: CartesianGrid) -> tuple[np.ndarray, CartesianGrid]:
    """Return the divergence-free part of a node field on the lattice padded for the projection."""
    padding = projection_padding(lattice.shape, periodic_z=lattice.slip_slab is not None)
    projected = helmholtz_project(np.pad(field, (*padding, (0, 0))), lattice.spacing)
    before = np.array([low for low, _ in padding])
    return projected, replace(
        lattice, origin=lattice.origin - lattice.spacing * before, shape=projected.shape[:3]
    )


def _strongest(magnitude: np.ndarray, tail_budget: float, max_particles: int) -> np.ndarray:
    """Return the fewest nodes whose magnitudes sum to all but ``tail_budget`` of the total."""
    order = np.flatnonzero(magnitude > 0.0)
    if len(order) == 0:
        raise ValueError("remeshing produced an empty field")
    order = order[np.argsort(magnitude[order])[::-1]]
    cumulative = np.cumsum(magnitude[order])
    count = int(np.searchsorted(cumulative, (1.0 - tail_budget) * cumulative[-1])) + 1
    if count > max_particles:
        raise ValueError(
            f"remeshing requires {count} particles for a tail budget of {tail_budget:g}; "
            f"the capacity is {max_particles}"
        )
    return np.sort(order[:count])


def _remesh_all(
    particles: dict[str, np.ndarray],
    spacing: float,
    core_radius: float,
    tail_budget: float,
    max_particles: int,
    core_bins: int,
    solenoidal: bool,
    slip_slab: tuple[float, float] | None,
) -> dict[str, np.ndarray]:
    """Remap all the particles together."""
    position = particles["position"].astype(np.float64)
    source_core_radius = particles["core_radius"].astype(np.float64)
    variance = source_core_radius**2 - core_radius**2
    round_off = 8 * np.finfo(particles["core_radius"].dtype).eps
    if np.any(variance < -round_off * max(float(np.max(source_core_radius**2)), core_radius**2)):
        raise ValueError("remeshing cannot give a particle a larger core radius than it has")
    field, lattice = _narrowed_field(
        position,
        particles["vortex_strength"].astype(np.float64),
        np.maximum(variance, 0.0),
        spacing,
        core_bins,
        slip_slab,
    )
    if solenoidal:
        field, lattice = _divergence_free(field, lattice)
    volume_share = np.ones(lattice.shape[2])
    if slip_slab is not None:
        # Nodes beyond the planes hold images. A node on a plane is its own image, which the
        # induction adds again.
        volume_share = physical_slab_share(lattice.shape[2], lattice.origin[2], spacing, slip_slab)
        field = field * volume_share[None, None, :, None]

    strength = field.reshape(-1, 3)
    kept = _strongest(np.linalg.norm(strength, axis=1), tail_budget, max_particles)
    node = np.column_stack(np.unravel_index(kept, lattice.shape))
    new_position = lattice.origin + spacing * node
    nearest = cKDTree(position, compact_nodes=False).query(new_position)[1]
    return {
        "position": new_position,
        "vortex_strength": strength[kept],
        "core_radius": np.full(len(kept), core_radius),
        "particle_volume": spacing**3 * volume_share[node[:, 2]],
        **{name: particles[name][nearest] for name in _LABELS},
    }


def gaussian_core_remesh(
    particles: dict[str, np.ndarray],
    *,
    spacing: float,
    core_radius: float,
    tail_budget: float,
    max_particles: int,
    core_bins: int = 16,
    solenoidal: bool = False,
    preserve_groups: bool = False,
    slip_slab: tuple[float, float] | None = None,
) -> dict[str, np.ndarray]:
    """Return the particles remapped onto a lattice.

    Parameters
    ----------
    particles : dict[str, ndarray]
        ``position`` in m, ``vortex_strength`` in m^3/s, ``core_radius`` in m,
        ``kinematic_viscosity`` and ``eddy_viscosity`` in m^2/s, ``group_id`` and ``zone_id``.
    spacing : float
        Lattice spacing in m.
    core_radius : float
        Core radius of the new particles in m, no larger than that of any given particle.
    tail_budget : float
        Fraction in (0, 1) of the summed strength magnitude that may be dropped with weak nodes.
    max_particles : int
        Particle capacity. A remap that needs more raises instead of dropping more.
    core_bins : int, default=16
        Number of convolutions between which the core radii are interpolated.
    solenoidal : bool, default=False
        Remove the divergence of the lattice field before the nodes become particles.
    preserve_groups : bool, default=False
        Remap the particles of every pair of group and zone label by themselves. Particles of
        different groups then share the same place where the groups overlap.
    slip_slab : tuple[float, float] or None
        Free-slip planes ``(z_min, z_max)`` in m.

    Returns
    -------
    dict[str, ndarray]
        The given fields and ``particle_volume`` in m^3 of the new particles. Viscosities and
        labels are those of the nearest given particle.
    """
    options = (core_bins, solenoidal, slip_slab)
    if not preserve_groups:
        return _remesh_all(particles, spacing, core_radius, tail_budget, max_particles, *options)
    remapped = []
    capacity = max_particles
    for _, mask in label_masks(particles["group_id"], particles["zone_id"]):
        group = {name: values[mask] for name, values in particles.items()}
        if np.any(group["vortex_strength"]):
            remapped.append(
                _remesh_all(group, spacing, core_radius, tail_budget, capacity, *options)
            )
            capacity -= len(remapped[-1]["position"])
    if not remapped:
        raise ValueError("remeshing produced an empty field")
    return {name: np.concatenate([group[name] for group in remapped]) for name in remapped[0]}
