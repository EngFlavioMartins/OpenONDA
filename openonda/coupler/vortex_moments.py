"""Moments of a set of vortex strengths, and the smallest change of them that restores two."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Largest condition number of the six-by-six matrix of the moment correction. Beyond it the
# particles cannot carry a correction of the total strength and the linear impulse.
_CONDITION_LIMIT = 1.0e12
# Refinements of the correction, which remove the round-off of spreading it over many particles.
_REFINEMENTS = 3


@dataclass(frozen=True)
class VortexMoments:
    """Moments of point vortex strengths, per unit density, about the origin.

    Attributes
    ----------
    total_vortex_strength : numpy.ndarray
        Sum of the strengths in m^3/s.
    linear_impulse : numpy.ndarray
        ``sum(x cross Gamma) / 2`` in m^4/s.
    angular_impulse : numpy.ndarray
        ``sum(x cross (x cross Gamma)) / 3`` in m^5/s.
    """

    total_vortex_strength: np.ndarray
    linear_impulse: np.ndarray
    angular_impulse: np.ndarray

    @classmethod
    def zero(cls) -> VortexMoments:
        """Return the moments of an empty set."""
        return cls(np.zeros(3), np.zeros(3), np.zeros(3))

    def __add__(self, other: VortexMoments) -> VortexMoments:
        return VortexMoments(
            self.total_vortex_strength + other.total_vortex_strength,
            self.linear_impulse + other.linear_impulse,
            self.angular_impulse + other.angular_impulse,
        )

    def __sub__(self, other: VortexMoments) -> VortexMoments:
        return VortexMoments(
            self.total_vortex_strength - other.total_vortex_strength,
            self.linear_impulse - other.linear_impulse,
            self.angular_impulse - other.angular_impulse,
        )

    def norms(self) -> tuple[float, float, float]:
        """Return the norms of the total strength, linear impulse and angular impulse."""
        return (
            float(np.linalg.norm(self.total_vortex_strength)),
            float(np.linalg.norm(self.linear_impulse)),
            float(np.linalg.norm(self.angular_impulse)),
        )


def strength_l1(vortex_strength: np.ndarray) -> float:
    """Return the sum of the magnitudes in m^3/s of strengths of shape ``(N, 3)``."""
    return float(np.linalg.norm(vortex_strength, axis=1).sum())


def cross(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the cross product along the last axis, with broadcasting.

    The components are written out, which gives the values of ``numpy.cross`` at a
    third of its cost on arrays of vectors.
    """
    shape = np.broadcast_shapes(first.shape, second.shape)
    result = np.empty(shape, dtype=np.result_type(first, second))
    result[..., 0] = first[..., 1] * second[..., 2] - first[..., 2] * second[..., 1]
    result[..., 1] = first[..., 2] * second[..., 0] - first[..., 0] * second[..., 2]
    result[..., 2] = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    return result


def vortex_moments(position: np.ndarray, vortex_strength: np.ndarray) -> VortexMoments:
    """Return the moments of float64 strengths in m^3/s at positions in m, shapes ``(N, 3)``."""
    first_moment = cross(position, vortex_strength)
    return VortexMoments(
        total_vortex_strength=vortex_strength.sum(axis=0),
        linear_impulse=0.5 * first_moment.sum(axis=0),
        angular_impulse=(1.0 / 3.0) * cross(position, first_moment).sum(axis=0),
    )


def correct_vortex_moments(
    position: np.ndarray, vortex_strength: np.ndarray, target: VortexMoments, volume: np.ndarray
) -> np.ndarray:
    """Return strengths with the total strength and the linear impulse of ``target``.

    The change is the smallest one in the norm weighted by the inverse particle volumes.
    The angular impulse is not constrained.

    Parameters
    ----------
    position, vortex_strength : numpy.ndarray
        Particle positions in m and strengths in m^3/s, float64 of shape ``(N, 3)``.
    target : VortexMoments
        Moments to restore.
    volume : numpy.ndarray
        Particle volumes in m^3, shape ``(N,)``.

    Raises
    ------
    ValueError
        If there are fewer than two particles.
    numpy.linalg.LinAlgError
        If the particles cannot carry the correction, as those on one line.
    """
    if len(position) < 2:
        raise ValueError("the moment correction needs at least two particles")
    reference = np.average(position, weights=volume, axis=0)
    relative = position - reference
    target_strength = target.total_vortex_strength
    target_impulse = target.linear_impulse - 0.5 * cross(reference, target_strength)

    def residual_of(strength: np.ndarray) -> np.ndarray:
        impulse = 0.5 * cross(relative, strength).sum(axis=0)
        return np.concatenate((target_strength - strength.sum(axis=0), target_impulse - impulse))

    strength_scale = max(strength_l1(vortex_strength), float(np.linalg.norm(target_strength)))
    length_scale = max(float(np.linalg.norm(relative, axis=1).max()), np.finfo(float).tiny)
    # The tolerances scale with the strengths: a fixed one would lose small, resolved moments.
    round_off = 4.0 * np.finfo(np.float64).eps * strength_scale

    def is_round_off(residual: np.ndarray) -> bool:
        return bool(
            np.linalg.norm(residual[:3]) <= round_off
            and np.linalg.norm(residual[3:]) <= round_off * length_scale
        )

    residual = residual_of(vortex_strength)
    if is_round_off(residual):
        return vortex_strength

    def change_by(multiplier: np.ndarray) -> np.ndarray:
        return volume[:, None] * (multiplier[:3] + 0.5 * cross(relative, multiplier[3:]))

    matrix = np.empty((6, 6))
    for column, unit in enumerate(np.eye(6)):
        change = change_by(unit)
        matrix[:3, column] = change.sum(axis=0)
        matrix[3:, column] = 0.5 * cross(relative, change).sum(axis=0)
    condition = float(np.linalg.cond(matrix))
    if not condition <= _CONDITION_LIMIT:
        raise np.linalg.LinAlgError(
            f"moment-correction matrix is ill-conditioned ({condition:.3e})"
        )
    corrected = vortex_strength.copy()
    for _ in range(_REFINEMENTS):
        corrected += change_by(np.linalg.solve(matrix, residual))
        residual = residual_of(corrected)
        if is_round_off(residual):
            break
    return corrected


__all__ = [
    "VortexMoments",
    "correct_vortex_moments",
    "cross",
    "strength_l1",
    "vortex_moments",
]
