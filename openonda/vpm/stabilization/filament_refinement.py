"""Bisection of stretched particles.

The strength of a particle is a material line element: stretching lengthens both by the same
factor. A particle that has grown beyond its limit is replaced by two on the same line, each with
half the strength and half the volume and with the core radius of the parent. A displacement along
the strength keeps the total strength, the sum of magnitudes and both impulses exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openonda.core.slip_slab_images import fold_into_slab

from ..config.filament_refinement import FilamentRefinementConfig
from ..numerics.moments import ParticleMoments, impulse_scales, particle_moments


class FilamentRefinementError(RuntimeError):
    """A refinement that does not fit the particle capacity or has lost its reference state."""


@dataclass(frozen=True)
class FilamentRefinementResult:
    """Particles after a refinement: the unchanged ones first, then the pairs of children.

    Attributes
    ----------
    position, vortex_strength : ndarray, shape (M, 3)
        Particle centres in m and strengths in m^3/s.
    core_radius, particle_volume : ndarray, shape (M,)
        Core radii in m and volumes in m^3.
    reference_vortex_strength, reference_length : ndarray, shape (M,)
        Strength magnitude in m^3/s and line length in m from which the stretching is measured.
    source_index : ndarray, shape (M,)
        Index of the particle before the refinement from which each particle comes.
    refined_particles : int
        Number of bisected particles.
    max_stretch_ratio : float
        Largest ratio of strength to reference strength before the refinement.
    """

    position: np.ndarray
    vortex_strength: np.ndarray
    core_radius: np.ndarray
    particle_volume: np.ndarray
    reference_vortex_strength: np.ndarray
    reference_length: np.ndarray
    source_index: np.ndarray
    refined_particles: int
    max_stretch_ratio: float


def _check_moments(
    before: ParticleMoments, after: ParticleMoments, impulse_scale: float, angular_scale: float
) -> None:
    """Raise if the bisection changed a moment by more than round-off."""
    for name, field, scale in (
        ("the total strength", "vortex_strength", before.magnitude_sum),
        ("the sum of strength magnitudes", "magnitude_sum", before.magnitude_sum),
        ("the linear impulse", "linear_impulse", impulse_scale),
        ("the angular impulse", "angular_impulse", angular_scale),
    ):
        error = float(np.linalg.norm(getattr(after, field) - getattr(before, field)))
        allowance = 512.0 * np.finfo(float).eps * max(scale, np.finfo(float).tiny)
        if error > allowance:
            raise FilamentRefinementError(
                f"filament refinement changed {name} by {error:.3e}, beyond its round-off "
                f"allowance {allowance:.3e}"
            )


def split_stretched_filaments(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    core_radius: np.ndarray,
    particle_volume: np.ndarray,
    reference_vortex_strength: np.ndarray,
    reference_length: np.ndarray,
    config: FilamentRefinementConfig,
    *,
    max_n_particles: int,
    slip_slab: tuple[float, float] | None = None,
) -> FilamentRefinementResult | None:
    """Bisect the particles that stretching has made too strong, once each.

    Parameters
    ----------
    position, vortex_strength : ndarray, shape (N, 3)
        Particle centres in m and strengths in m^3/s.
    core_radius, particle_volume : ndarray, shape (N,)
        Core radii in m and volumes in m^3.
    reference_vortex_strength, reference_length : ndarray, shape (N,)
        Strength magnitude in m^3/s and line length in m when the particle was created or last
        bisected. The present line length is the reference length times the growth of the strength.
    config : FilamentRefinementConfig
        Limits of the strength and offset of the children along the line.
    max_n_particles : int
        Particle capacity; a refinement that needs more raises.
    slip_slab : tuple[float, float] or None
        Free-slip planes ``(z_min, z_max)`` in m. A child beyond a plane is replaced by its image
        inside, which has the same field.

    Returns
    -------
    FilamentRefinementResult or None
        None when no particle exceeds a limit.
    """
    position = np.asarray(position, dtype=np.float64)
    vortex_strength = np.asarray(vortex_strength, dtype=np.float64)
    core_radius = np.asarray(core_radius, dtype=np.float64)
    particle_volume = np.asarray(particle_volume, dtype=np.float64)
    reference_vortex_strength = np.asarray(reference_vortex_strength, dtype=np.float64)
    reference_length = np.asarray(reference_length, dtype=np.float64)

    magnitude = np.linalg.norm(vortex_strength, axis=1)
    stretch_ratio = magnitude / reference_vortex_strength
    excess = stretch_ratio / config.max_vortex_strength_factor
    if config.max_absolute_vortex_strength is not None:
        excess = np.maximum(excess, magnitude / config.max_absolute_vortex_strength)
    split = np.flatnonzero(excess >= 1.0)
    if len(split) == 0:
        return None
    required = len(position) + len(split)
    if required > max_n_particles:
        raise FilamentRefinementError(
            f"filament refinement requires {required} particles; the capacity is {max_n_particles}"
        )
    kept = np.flatnonzero(~(excess >= 1.0))

    line_length = reference_length[split] * stretch_ratio[split]
    direction = vortex_strength[split] / magnitude[split, None]
    offset = (config.offset_fraction * line_length)[:, None] * direction

    def with_children(values: np.ndarray, child: np.ndarray) -> np.ndarray:
        return np.concatenate((values[kept], child, child))

    new_position = np.concatenate(
        (position[kept], position[split] + offset, position[split] - offset)
    )
    new_vortex_strength = with_children(vortex_strength, 0.5 * vortex_strength[split])
    new_core_radius = with_children(core_radius, core_radius[split])
    _check_moments(
        particle_moments(position, vortex_strength, core_radius),
        particle_moments(new_position, new_vortex_strength, new_core_radius),
        *impulse_scales(position, vortex_strength, core_radius),
    )
    if slip_slab is not None:
        new_position, new_vortex_strength = fold_into_slab(
            new_position, new_vortex_strength, slip_slab
        )
    return FilamentRefinementResult(
        position=new_position,
        vortex_strength=new_vortex_strength,
        core_radius=new_core_radius,
        particle_volume=with_children(particle_volume, 0.5 * particle_volume[split]),
        reference_vortex_strength=with_children(reference_vortex_strength, 0.5 * magnitude[split]),
        reference_length=with_children(reference_length, 0.5 * line_length),
        source_index=np.concatenate((kept, split, split)),
        refined_particles=len(split),
        max_stretch_ratio=float(stretch_ratio.max()),
    )
