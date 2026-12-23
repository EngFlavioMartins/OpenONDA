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

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice
import math
from numbers import Integral
import struct
from typing import TYPE_CHECKING

import numpy as np

from ..gaussian_tail.error_bounds import PreparedTailSource
from ..gaussian_tail.float_bounds import (
    COORDINATE_SLACK,
    exponential_upper,
    positive_sum,
    upper_bound,
)
from ..gaussian_tail.kernel_defect import source_defect_upper

if TYPE_CHECKING:
    from ....kernels.definition import AlgebraicDefectEnvelope, GaussianDefectEnvelope


@dataclass(frozen=True)
class FiniteCorrectionTailBound:
    """Upper bounds on the omitted correction of all images together."""

    velocity_upper: float
    gradient_upper: float
    absolute_strength_upper: float
    descriptors: tuple
    source_sha256: str


def _vector_correction_envelopes(
    distance: np.ndarray, tau: float, strength_upper: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the velocity and gradient bounds of every image from its distance.

    The Gaussian tail is replaced by exp(-q^2) with rational constants above the exact ones.
    """
    rho = distance / tau
    squared = rho * rho
    if np.any(np.minimum(squared, 64.0) <= 0):
        raise ValueError("positive representable separation ratio required")
    exponential = exponential_upper(squared)
    r2 = distance * distance
    r3, r4 = r2 * distance, r2 * r2
    tau3 = tau * (tau * tau)
    u_factor = (tau / r3 + 2.0 / (tau * distance)) / 20.0
    j_factor = 3.0 * (tau / r4 + 2.0 / (tau * r2)) / 20.0 + 3.0 / (10.0 * tau3)
    common = strength_upper * exponential
    return common * u_factor, common * j_factor


def omitted_distance_lower(
    snapshot: "PreparedTailSource",
    query_lower: np.ndarray,
    query_upper: np.ndarray,
    *,
    cutoff: float,
    images: Sequence[tuple[int, bool]],
) -> float:
    """Return a lower bound on the distance of every pair the correction leaves out.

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
    zmin, zmax = struct.unpack("!dd", snapshot.source_data.slab_bytes)
    origin = np.asarray(snapshot.origin, np.float64)
    families = [
        (
            np.asarray(item.source_box.lower, np.float64),
            np.asarray(item.source_box.upper, np.float64),
        )
        for item in snapshot.families
    ]
    corners = np.concatenate(
        (
            np.asarray(query_lower, np.float64),
            np.asarray(query_upper, np.float64),
            origin,
            *(box + origin for family in families for box in family),
        )
    )
    largest_index = max((abs(k) for k, _ in images), default=0)
    scale = max(
        1.0,
        cutoff,
        abs(zmin),
        abs(zmax),
        snapshot.period,
        float(np.max(np.abs(corners))),
        largest_index * snapshot.period + 2.0 * abs(zmin),
    )
    if not math.isfinite(scale) or scale > 2.0**250:
        raise ValueError("coordinate scale outside proven binary64 classification range")
    loss = 1032.0 * np.finfo(np.float64).eps * scale
    if loss >= cutoff / 8.0:
        raise ValueError("cutoff is unresolved at this coordinate/image-shift scale")
    radius = cutoff - loss
    box_lower, box_upper = families[0]
    extent = upper_bound((box_upper - box_lower) / cutoff)
    if not np.isfinite(extent).all() or np.any(extent > np.iinfo(np.int32).max - 2):
        raise ValueError("source grid extent outside proven index range")
    shape_upper = np.floor(np.maximum(0.0, extent)).astype(np.int64) + 1
    if math.prod(shape_upper.tolist()) > np.iinfo(np.int32).max:
        raise ValueError("source cell-count outside proven int32 range")
    return float(radius)


def finite_image_correction_bound(
    snapshot: "PreparedTailSource",
    query_lower: np.ndarray,
    query_upper: np.ndarray,
    *,
    images: Sequence[tuple[int, bool]],
    tau: float,
    omitted_distance_lower: float,
    max_images: int = 4096,
    kernel_defect: "AlgebraicDefectEnvelope | GaussianDefectEnvelope | None" = None,
) -> "FiniteCorrectionTailBound":
    """Bound the omitted core correction summed over ``images``.

    Each ``(k, odd)`` is a shift by ``k`` periods, after a reflection about ``z_min`` when
    ``odd``. Every image is charged its bound at the distance between the boxes of its
    sources and the targets, or at ``omitted_distance_lower`` when that is larger.

    Parameters
    ----------
    snapshot : PreparedTailSource
        Sources with their strength, boxes and largest core. The caller checks that they
        are still the current particles.
    query_lower, query_upper : numpy.ndarray
        Corners of a box around the targets in m.
    images : sequence of (int, bool)
        Image rows of the field.
    tau : float
        Broadened Gaussian width in m.
    omitted_distance_lower : float
        Lower bound in m on the distance of the omitted pairs.
    max_images : int, default=4096
        Largest accepted number of images.
    kernel_defect : optional
        Defect envelope of a kernel that is not Gaussian; the snapshot then holds the
        widths of its Gaussian partner.
    """
    if type(snapshot) is not PreparedTailSource:
        raise TypeError("prepared immutable source snapshot required")
    if (
        isinstance(max_images, bool)
        or not isinstance(max_images, Integral)
        or not 1 <= max_images <= 1_000_000
    ):
        raise ValueError("bounded positive image cap required")
    if not all(
        isinstance(v, (float, np.float32, np.float64)) and math.isfinite(v) and v > 0
        for v in (tau, omitted_distance_lower)
    ):
        raise ValueError(
            "positive finite binary32/binary64 broadening and omitted-distance bound required"
        )
    if not math.isfinite(snapshot.core_max) or snapshot.core_max < 0 or snapshot.core_max > tau:
        raise ValueError("broadening must cover every actual source-only core")
    bounds = [np.asarray(value) for value in (query_lower, query_upper)]
    if any(
        value.shape != (3,)
        or value.dtype.kind != "f"
        or value.dtype.itemsize not in (4, 8)
        or not np.isfinite(value).all()
        for value in bounds
    ):
        raise ValueError("finite binary32/binary64 query AABB required")
    lower, upper = (np.array(value, dtype=np.float64, copy=True) for value in bounds)
    if np.any(lower > upper):
        raise ValueError("ordered query AABB required")
    descriptors = tuple(islice(iter(images), int(max_images) + 1))
    if len(descriptors) > max_images:
        raise ValueError("finite image list exceeds cap")
    saved = []
    for descriptor in descriptors:
        if not isinstance(descriptor, (tuple, list)) or len(descriptor) != 2:
            raise ValueError("integer index and boolean reflection descriptors required")
        k, odd = descriptor
        if (
            isinstance(k, bool)
            or not isinstance(k, Integral)
            or abs(int(k)) > 2**30
            or type(odd) not in (bool, np.bool_)
        ):
            raise ValueError("bounded integer index and boolean reflection required")
        saved.append((int(k), bool(odd)))
    descriptors = tuple(saved)
    strength_upper = snapshot.absolute_strength
    if strength_upper < 0:
        raise ValueError("nonnegative validated strength required")
    if not descriptors:
        return FiniteCorrectionTailBound(0.0, 0.0, strength_upper, (), snapshot.source_sha256)
    period = snapshot.period
    if period <= 0:
        raise ValueError("positive enclosed slab period required")
    origin = np.asarray(snapshot.origin, np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("finite immutable source origin required")
    target_lower, target_upper = lower - origin, upper - origin
    if len(snapshot.families) != 2:
        raise ValueError("both validated source families required")
    boxes = [
        (
            np.asarray(item.source_box.lower, np.float64),
            np.asarray(item.source_box.upper, np.float64),
        )
        for item in snapshot.families
    ]
    if any(
        low.shape != (3,)
        or high.shape != (3,)
        or not np.isfinite(low).all()
        or not np.isfinite(high).all()
        or np.any(low > high)
        for low, high in boxes
    ):
        raise ValueError("invalid immutable validated source interval")
    odd = np.asarray([value[1] for value in descriptors], dtype=np.int32)
    index = np.asarray([value[0] for value in descriptors], dtype=np.float64)
    source_lower = np.stack([low for low, _ in boxes])[odd].copy()
    source_upper = np.stack([high for _, high in boxes])[odd].copy()
    shift = index * period
    source_lower[:, 2] += shift
    source_upper[:, 2] += shift
    separation = np.maximum(
        0.0, np.maximum(source_lower - target_upper, target_lower - source_upper)
    ).max(axis=1)
    coordinates = max(
        float(np.max(np.abs(target_lower))),
        float(np.max(np.abs(target_upper))),
        *(float(np.max(np.abs(box))) for pair in boxes for box in pair),
    )
    distance_lower = np.maximum(0.0, separation - COORDINATE_SLACK * (np.abs(shift) + coordinates))
    distance = np.maximum(float(omitted_distance_lower), distance_lower)
    if snapshot.identically_zero or not snapshot.source_count:
        return FiniteCorrectionTailBound(
            0.0, 0.0, strength_upper, descriptors, snapshot.source_sha256
        )
    u, j = _vector_correction_envelopes(distance, float(tau), strength_upper)
    if kernel_defect is not None:
        kernel_u, kernel_j = source_defect_upper(
            kernel_defect, distance, snapshot.core_max, strength_upper
        )
        u, j = u + kernel_u, j + kernel_j
    return FiniteCorrectionTailBound(
        float(upper_bound(positive_sum(u))),
        float(upper_bound(positive_sum(j))),
        strength_upper,
        descriptors,
        snapshot.source_sha256,
    )
