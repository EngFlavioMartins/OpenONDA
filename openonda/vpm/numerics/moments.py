"""Moments of a vortex-particle cloud, and the smallest strength change that restores them.

The total strength, the linear impulse and the angular impulse of a compact vorticity field are
invariants of inviscid flow. Every stabilization mechanism has to keep them or report the change.

Between free-slip planes z = const the images reverse the in-plane strength, so that only the
spanwise strength and its in-plane moments are invariant: with ``slip_slab`` the functions here use
alpha_z, I_x, I_y and A_z and leave the other components at zero.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# Angular impulse of a Gaussian blob about its own centre: -sigma^2 alpha / 3.
GAUSSIAN_ANGULAR_COEFFICIENT = 1.0 / 3.0
_TINY = np.finfo(float).tiny


class ParticleMoments(NamedTuple):
    """Invariants of a particle cloud, per unit density.

    Attributes
    ----------
    vortex_strength : ndarray, shape (3,)
        Sum of the particle strengths in m^3/s.
    magnitude_sum : float
        Sum of the strength magnitudes in m^3/s.
    linear_impulse : ndarray, shape (3,)
        ``0.5 sum(x cross alpha)`` in m^4/s.
    angular_impulse : ndarray, shape (3,)
        ``sum(x cross (x cross alpha)) / 3`` with the contribution of the cores, in m^5/s.
    """

    vortex_strength: np.ndarray
    magnitude_sum: float
    linear_impulse: np.ndarray
    angular_impulse: np.ndarray

    @property
    def invariants(self) -> np.ndarray:
        """Total strength, linear impulse and angular impulse one after another, shape (9,)."""
        return np.concatenate((self.vortex_strength, self.linear_impulse, self.angular_impulse))


def particle_moments(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    core_radius: np.ndarray,
    *,
    angular_core_coefficient: float = GAUSSIAN_ANGULAR_COEFFICIENT,
    slip_slab: bool = False,
) -> ParticleMoments:
    """Return the moments of a cloud of vortex blobs.

    Parameters
    ----------
    position, vortex_strength : ndarray, shape (N, 3)
        Particle centres in m and strengths in m^3/s.
    core_radius : ndarray, shape (N,)
        Core radii in m.
    angular_core_coefficient : float
        Factor c of the angular impulse ``-c sigma^2 alpha`` of a blob about its own centre.
    slip_slab : bool, default=False
        Return the invariants of the flow between slip planes. The sum of the magnitudes stays that
        of the whole strength.
    """
    position = np.asarray(position, dtype=np.float64)
    vortex_strength = np.asarray(vortex_strength, dtype=np.float64)
    core_radius = np.asarray(core_radius, dtype=np.float64)
    if position.shape != vortex_strength.shape or position.ndim != 2 or position.shape[1] != 3:
        raise ValueError("position and vortex strength must both have shape (N, 3)")
    if core_radius.shape != (len(position),):
        raise ValueError("core_radius must have shape (N,)")

    magnitude_sum = float(np.linalg.norm(vortex_strength, axis=1).sum(dtype=np.float64))
    if slip_slab:
        vortex_strength = vortex_strength * np.array([0.0, 0.0, 1.0])
    first_moment = np.cross(position, vortex_strength)
    core_term = (core_radius[:, None] ** 2 * vortex_strength).sum(axis=0, dtype=np.float64)
    angular_impulse = np.cross(position, first_moment).sum(axis=0, dtype=np.float64) / 3.0
    angular_impulse -= angular_core_coefficient * core_term
    if slip_slab:
        # A_x and A_y weight the spanwise strength by z, which the planes do not preserve.
        angular_impulse[:2] = 0.0
    return ParticleMoments(
        vortex_strength=vortex_strength.sum(axis=0, dtype=np.float64),
        magnitude_sum=magnitude_sum,
        linear_impulse=0.5 * first_moment.sum(axis=0, dtype=np.float64),
        angular_impulse=angular_impulse,
    )


def impulse_scales(
    position: np.ndarray, vortex_strength: np.ndarray, core_radius: np.ndarray
) -> tuple[float, float]:
    """Return the sums of the magnitudes of the particle terms of both impulses.

    The impulses themselves may cancel to zero; the round-off of their sums scales with these.
    """
    first_moment = np.cross(position, vortex_strength)
    angular_terms = (
        np.cross(position, first_moment) / 3.0 - core_radius[:, None] ** 2 * vortex_strength / 3.0
    )
    return (
        max(0.5 * float(np.linalg.norm(first_moment, axis=1).sum(dtype=np.float64)), _TINY),
        max(float(np.linalg.norm(angular_terms, axis=1).sum(dtype=np.float64)), _TINY),
    )


def invariant_rows(
    position: np.ndarray,
    core_radius: np.ndarray,
    *,
    angular_core_coefficient: float = GAUSSIAN_ANGULAR_COEFFICIENT,
    slip_slab: bool = False,
) -> np.ndarray:
    """Return the matrix of :attr:`ParticleMoments.invariants`, shape (9, N, 3).

    ``einsum("mpa,pa->m", rows, vortex_strength)`` gives the nine invariants. Between slip planes
    the rows of the components that are not invariant are zero.
    """
    position = np.asarray(position, dtype=np.float64)
    core_radius = np.asarray(core_radius, dtype=np.float64)
    n = len(position)
    rows = np.zeros((9, n, 3), dtype=np.float64)
    identity = np.eye(3)
    rows[0:3] = identity[:, None, :]

    skew = np.zeros((n, 3, 3), dtype=np.float64)
    skew[:, 0, 1], skew[:, 0, 2] = -position[:, 2], position[:, 1]
    skew[:, 1, 0], skew[:, 1, 2] = position[:, 2], -position[:, 0]
    skew[:, 2, 0], skew[:, 2, 1] = -position[:, 1], position[:, 0]
    rows[3:6] = 0.5 * np.transpose(skew, (1, 0, 2))

    skew_squared = (
        np.einsum("pa,pb->pab", position, position)
        - np.einsum("pa,pa->p", position, position)[:, None, None] * identity
    )
    angular = skew_squared / 3.0 - (
        angular_core_coefficient * core_radius[:, None, None] ** 2 * identity
    )
    rows[6:9] = np.transpose(angular, (1, 0, 2))
    if slip_slab:
        rows[..., :2] = 0.0
        rows[6:8] = 0.0
    return rows


class MomentConstraint:
    """Split strength changes into a part that changes the invariants and one that does not.

    The norm of a change is weighted with the inverse particle volume, ``sum |d alpha|^2 / V``, so
    that the smallest change is the smallest change of vorticity. "Scaled" values are divided by
    ``sqrt(V)``.

    Parameters
    ----------
    rows : ndarray, shape (9, N, 3)
        Result of :func:`invariant_rows`.
    particle_volume : ndarray, shape (N,)
        Particle volumes in m^3.
    """

    def __init__(self, rows: np.ndarray, particle_volume: np.ndarray) -> None:
        self.rows = rows
        self.sqrt_volume = np.sqrt(np.asarray(particle_volume, dtype=np.float64))[:, None]
        self._scaled_rows = rows * self.sqrt_volume[None]
        gram = np.einsum("mpa,npa->mn", self._scaled_rows, self._scaled_rows)
        self._gram_inverse = np.linalg.pinv(gram, rcond=1e-12)

    def without_moments(self, scaled: np.ndarray) -> np.ndarray:
        """Return the part of a scaled change that leaves the invariants as they are."""
        multipliers = self._gram_inverse @ np.einsum("mpa,pa->m", self._scaled_rows, scaled)
        return scaled - np.einsum("m,mpa->pa", multipliers, self._scaled_rows)

    def neutral_change(self, scaled: np.ndarray) -> np.ndarray:
        """Return the strength change in m^3/s of :meth:`without_moments`."""
        return self.sqrt_volume * self.without_moments(scaled)

    def smallest_change(self, change: np.ndarray) -> np.ndarray:
        """Return the smallest strength change in m^3/s that changes the invariants by ``change``."""
        multipliers = self._gram_inverse @ change
        return self.sqrt_volume * np.einsum("m,mpa->pa", multipliers, self._scaled_rows)


def restore_moments(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    core_radius: np.ndarray,
    particle_volume: np.ndarray,
    target: ParticleMoments,
    *,
    angular_core_coefficient: float = GAUSSIAN_ANGULAR_COEFFICIENT,
    slip_slab: bool = False,
) -> np.ndarray:
    """Return the smallest strength change in m^3/s that gives the cloud the ``target`` moments."""
    kernel = {"angular_core_coefficient": angular_core_coefficient, "slip_slab": slip_slab}
    current = particle_moments(position, vortex_strength, core_radius, **kernel)
    constraint = MomentConstraint(invariant_rows(position, core_radius, **kernel), particle_volume)
    return constraint.smallest_change(target.invariants - current.invariants)
