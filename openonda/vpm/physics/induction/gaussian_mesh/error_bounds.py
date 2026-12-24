"""Bound on the part of the core correction beyond its cutoff.

The correction replaces the broadened Gaussian of the mesh, of width ``tau``, by the particle
kernel within the cutoff ``r_c``. Beyond it the difference is left out; for one source of
strength ``Gamma`` it is at most

  |du| <= |Gamma| T(r_c) / r_c^2,
  ||dJ||_F <= sqrt(2) |Gamma| (2 T(r_c) / r_c^3 + Z(r_c)),

with Z the broadened Gaussian and T its tail integral divided by 4 pi. A kernel that is not
Gaussian adds the bound of ``gaussian_tail.kernel_defect``. docs/theory/vpm.md gives the
derivation. The errors of the mesh, the FFT and the GPU arithmetic are not part of it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..gaussian_tail.error_bounds import FieldBound
from ..gaussian_tail.float_bounds import (
    COORDINATE_SLACK,
    exponential_upper,
    positive_sum,
    upper_bound,
)
from ..gaussian_tail.kernel_defect import source_defect_upper

if TYPE_CHECKING:
    from ....kernels.definition import AlgebraicDefectEnvelope, GaussianDefectEnvelope
    from ..gaussian_tail.error_bounds import PreparedTailSource


def _vector_correction_envelopes(
    distance: np.ndarray, tau: float, strength_upper: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the velocity and gradient bounds of every image from its distance.

    The Gaussian tail is replaced by exp(-q^2) with rational constants above the exact ones.
    """
    rho = distance / tau
    exponential = exponential_upper(rho * rho)
    r2 = distance * distance
    r3, r4 = r2 * distance, r2 * r2
    tau3 = tau * (tau * tau)
    u_factor = (tau / r3 + 2.0 / (tau * distance)) / 20.0
    j_factor = 3.0 * (tau / r4 + 2.0 / (tau * r2)) / 20.0 + 3.0 / (10.0 * tau3)
    common = strength_upper * exponential
    return common * u_factor, common * j_factor


def omitted_distance_lower(
    snapshot: PreparedTailSource,
    query_lower: np.ndarray,
    query_upper: np.ndarray,
    *,
    cutoff: float,
    images: Sequence[tuple[int, bool]],
) -> float:
    """Return a lower bound in m on the distance of every pair the correction leaves out.

    The correction finds its pairs with float64 cell indices, so rounding can leave out a
    pair slightly closer than ``cutoff``. The bound is ``cutoff - 1032 eps G``, with G at
    least 1 and at least every coordinate, image shift and the cutoff; docs/theory/vpm.md
    lists the rounding errors it covers. It holds for the images, sources and targets
    given here and for the cell search of ``correction.py``.

    Raises
    ------
    ValueError
        If the cutoff cannot be resolved at this coordinate scale.
    """
    z_min, z_max = snapshot.slab
    corners = np.vstack(
        (
            np.asarray(query_lower, np.float64),
            np.asarray(query_upper, np.float64),
            snapshot.origin,
            snapshot.boxes.reshape(-1, 3) + snapshot.origin,
        )
    )
    largest_index = max((abs(k) for k, _ in images), default=0)
    scale = max(
        1.0,
        cutoff,
        abs(z_min),
        abs(z_max),
        snapshot.period,
        float(np.max(np.abs(corners))),
        largest_index * snapshot.period + 2.0 * abs(z_min),
    )
    loss = 1032.0 * float(np.finfo(np.float64).eps) * scale
    if loss >= cutoff / 8.0:
        raise ValueError("cutoff is unresolved at this coordinate/image-shift scale")
    return cutoff - loss


def finite_image_correction_bound(
    snapshot: PreparedTailSource,
    query_lower: np.ndarray,
    query_upper: np.ndarray,
    *,
    images: Sequence[tuple[int, bool]],
    tau: float,
    omitted_distance: float,
    kernel_defect: AlgebraicDefectEnvelope | GaussianDefectEnvelope | None = None,
) -> FieldBound:
    """Bound the omitted core correction summed over ``images``.

    Every image is charged its bound at the distance between the boxes of its sources and the
    targets, or at ``omitted_distance`` when that is larger.

    Parameters
    ----------
    snapshot : PreparedTailSource
        Sources of the field.
    query_lower, query_upper : numpy.ndarray
        Corners of a box around the targets in m.
    images : sequence of (int, bool)
        Image rows of the field: a shift by ``k`` periods, after a reflection about ``z_min``
        when the flag is set.
    tau : float
        Broadened Gaussian width in m.
    omitted_distance : float
        Lower bound in m on the distance of the omitted pairs.
    kernel_defect : optional
        Defect envelope of a kernel that is not Gaussian; the snapshot then holds the
        widths of its Gaussian partner.
    """
    strength = snapshot.absolute_strength
    if strength == 0.0 or not images:
        return FieldBound(0.0, 0.0)
    target_lower = np.asarray(query_lower, np.float64) - snapshot.origin
    target_upper = np.asarray(query_upper, np.float64) - snapshot.origin
    index, reflected = (np.array(column) for column in zip(*images, strict=True))
    shift = index * snapshot.period
    corners = snapshot.boxes[reflected.astype(int)]
    corners[:, :, 2] += shift[:, None]
    separation = np.maximum(
        0.0, np.maximum(corners[:, 0] - target_upper, target_lower - corners[:, 1])
    ).max(axis=1)
    coordinates = max(
        float(np.max(np.abs(box))) for box in (target_lower, target_upper, snapshot.boxes)
    )
    lost = COORDINATE_SLACK * (np.abs(shift) + coordinates)
    distance = np.maximum(omitted_distance, np.maximum(0.0, separation - lost))
    velocity, gradient = _vector_correction_envelopes(distance, tau, strength)
    if kernel_defect is not None:
        kernel_velocity, kernel_gradient = source_defect_upper(
            kernel_defect, distance, snapshot.core_max, strength
        )
        velocity, gradient = velocity + kernel_velocity, gradient + kernel_gradient
    return FieldBound(
        float(upper_bound(positive_sum(velocity))), float(upper_bound(positive_sum(gradient)))
    )
