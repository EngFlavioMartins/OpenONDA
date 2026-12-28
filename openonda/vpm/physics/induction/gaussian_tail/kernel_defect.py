"""Bounds on how far a kernel that is not Gaussian deviates from Biot-Savart.

The kernel definition gives envelopes E_T and E_J of the deviation of the velocity and
gradient factors, in x = r/s with s the width of the Gaussian partner. They decrease for x
above ``minimum_ratio``. One source of strength Gamma at distance r then changes the velocity
by at most |Gamma| E_T / r^2 and the gradient, in the Frobenius norm, by at most
sqrt(2) |Gamma| (E_T + E_J) / r^3. The largest width bounds every source.

Omitted rows lie at g, g + P, g + 2P and so on. Their sum is at most the first row times
1 + g / ((m - 1) P), with m = 6 for the velocity and 7 for the gradient, when x^4 E does not
increase with x.
"""

import math

import numpy as np

from ....kernels.definition import AlgebraicDefectEnvelope, GaussianDefectEnvelope
from .float_bounds import exponential_upper, upper_bound

_SQRT_TWO_UPPER = 99.0 / 70.0


class KernelCoreSeparationError(ValueError):
    """The envelope was asked for closer to the core than it is valid."""


def defect_upper(
    envelope: "AlgebraicDefectEnvelope | GaussianDefectEnvelope", ratio_lower: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the bounds E_T and E_J at distances of at least ``ratio_lower`` partner widths."""
    x = np.asarray(ratio_lower, dtype=np.float64)
    if np.any(x < envelope.minimum_ratio):
        raise KernelCoreSeparationError(
            "kernel defect envelope used inside its minimum partner ratio"
        )
    if isinstance(envelope, AlgebraicDefectEnvelope):
        denominator = 4.0 * math.pi * x**envelope.power
        return envelope.velocity / denominator, envelope.gradient / denominator
    if not isinstance(envelope, GaussianDefectEnvelope):
        raise TypeError("unsupported kernel defect envelope")
    weight = exponential_upper(x * x) / 5.0

    def polynomial(terms: tuple[tuple[int, float], ...]) -> np.ndarray:
        """Return exp(-x^2) times a polynomial envelope, bounded from above."""
        total = np.zeros_like(x)
        for power, coefficient in terms:
            total = total + coefficient * x**power
        return weight * total

    return polynomial(envelope.velocity), polynomial(envelope.gradient)


def source_defect_upper(
    envelope: "AlgebraicDefectEnvelope | GaussianDefectEnvelope",
    distance_lower: float | np.ndarray,
    core_upper: float,
    strength_upper: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the velocity and gradient bounds of sources at ``distance_lower`` or beyond."""
    distance = np.asarray(distance_lower, dtype=np.float64)
    velocity, gradient = defect_upper(envelope, distance / core_upper)
    r2 = distance * distance
    return (
        strength_upper * velocity / r2,
        _SQRT_TWO_UPPER * strength_upper * (velocity + gradient) / (r2 * distance),
    )


def row_defect_upper(
    envelope: "AlgebraicDefectEnvelope | GaussianDefectEnvelope",
    *,
    gap_lower: float,
    core_upper: float,
    period_lower: float,
    strength_upper: float,
) -> tuple[float, float]:
    """Return the bounds of the omitted rows of one family, on both sides, from ``gap_lower``."""
    velocity, gradient = source_defect_upper(envelope, gap_lower, core_upper, strength_upper)
    rows = gap_lower / period_lower
    velocity = velocity * (1.0 + rows / 5.0)
    gradient = gradient * (1.0 + rows / 6.0)
    return float(upper_bound(2.0 * velocity)), float(upper_bound(2.0 * gradient))
