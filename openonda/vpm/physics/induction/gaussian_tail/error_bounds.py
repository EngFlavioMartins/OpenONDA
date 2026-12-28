"""Stored sources of an image field and the bound on its omitted image rows.

The field sums the image shells |k| <= K one by one and replaces every row beyond them by its
integral and the first Euler-Maclaurin end correction. ``query_tail_bound`` bounds the error of
that replacement over a box of targets, at a cost that does not depend on the number of
particles. docs/theory/vpm.md gives the derivation. The errors of the mesh, the FFT and the GPU
are not part of the bound.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .float_bounds import COORDINATE_SLACK, positive_sum, upper_bound
from .kernel_defect import row_defect_upper

if TYPE_CHECKING:
    from ....kernels.definition import AlgebraicDefectEnvelope, GaussianDefectEnvelope


class FieldBound(NamedTuple):
    """Upper bounds on a part of the velocity in m/s and of its gradient in 1/s."""

    velocity: float
    gradient: float


class ImageTailSeparationError(ValueError):
    """The summed shells do not reach far enough beyond the target box."""


def axis_bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the lowest and highest coordinate per axis of nonempty points (N, 3).

    Reducing one column at a time is several times faster than a reduction over the short
    axis. A NaN carries over to both bounds.
    """
    columns = [points[:, axis] for axis in range(3)]
    return np.array([c.min() for c in columns]), np.array([c.max() for c in columns])


@dataclass(frozen=True, eq=False)
class PreparedTailSource:
    """Read-only copy of the sources of an image field, with what its bounds need of them.

    Attributes
    ----------
    position, vortex_strength : numpy.ndarray, shape (N, 3)
        Positions in m and strengths in m^3/s, in the precision they were given in.
    core_radius : numpy.ndarray, shape (N,)
        Core widths in m.
    slab : tuple[float, float]
        Slip planes ``(z_min, z_max)`` in m.
    origin : numpy.ndarray, shape (3,)
        Middle of the sources in x and y, and ``z_min``, in m.
    boxes : numpy.ndarray, shape (2, 2, 3)
        Lower and upper corner in m, relative to ``origin``, of the sources and of their
        reflection about ``z_min``.
    absolute_strength : float
        Sum of the absolute strength components in m^3/s; zero without sources.
    core_max : float
        Largest core width in m.
    """

    position: np.ndarray
    vortex_strength: np.ndarray
    core_radius: np.ndarray
    slab: tuple[float, float]
    origin: np.ndarray
    boxes: np.ndarray
    absolute_strength: float
    core_max: float

    @property
    def period(self) -> float:
        """Distance in m between two rows of images of one family."""
        return 2.0 * (self.slab[1] - self.slab[0])

    def holds(self, position: np.ndarray, strength: np.ndarray, core_radius: np.ndarray) -> bool:
        """Tell whether these sources have the stored values and precision."""
        return all(
            given.dtype == stored.dtype and np.array_equal(given, stored)
            for given, stored in (
                (position, self.position),
                (strength, self.vortex_strength),
                (core_radius, self.core_radius),
            )
        )


def prepare_tail_source(
    position: np.ndarray,
    strength: np.ndarray,
    radius: np.ndarray,
    *,
    z_min: float,
    z_max: float,
    max_sources: int = 400_000,
) -> PreparedTailSource:
    """Copy the sources and compute their total strength, boxes and largest core.

    The arrays must hold float32 or float64 values, positions between the planes and positive
    cores.
    """
    arrays = tuple(np.array(values, order="C") for values in (position, strength, radius))
    x, gamma, sigma = arrays
    count = len(x)
    if x.shape != (count, 3) or gamma.shape != x.shape or sigma.shape != (count,):
        raise ValueError("sources need positions and strengths (N, 3) and cores (N,)")
    if count > max_sources:
        raise ValueError(f"{count} sources exceed the limit of {max_sources}")
    if not all(values.dtype in (np.float32, np.float64) for values in arrays):
        raise ValueError("sources must be float32 or float64")
    for values in arrays:
        values.flags.writeable = False
    slab = (z_min, z_max)
    if not count:
        origin = np.array([0.0, 0.0, z_min])
        return PreparedTailSource(*arrays, slab, origin, np.zeros((2, 2, 3)), 0.0, 0.0)
    lower, upper = (corner.astype(np.float64) for corner in axis_bounds(x))
    if (
        not all(np.isfinite(values).all() for values in (lower, upper, gamma, sigma))
        or sigma.min() <= 0
        or lower[2] < z_min
        or upper[2] > z_max
    ):
        raise ValueError("sources must be finite, between the slip planes and have positive cores")
    origin = 0.5 * lower + 0.5 * upper
    origin[2] = z_min
    box = np.array([lower - origin, upper - origin])
    # Reflected images are mirrored about z_min, the origin of the local z axis.
    reflected = box.copy()
    reflected[:, 2] = -box[::-1, 2]
    return PreparedTailSource(
        *arrays,
        slab,
        origin,
        np.stack((box, reflected)),
        positive_sum(np.abs(gamma)),
        float(sigma.max()),
    )


def gaussian_defect_upper(gap: float, sigma: float, period: float, strength: float) -> FieldBound:
    """Bound the effect of Gaussian cores in the omitted rows of one family, on both sides.

    The rows start at the distance ``gap`` and repeat every ``period``, both in m; ``sigma`` is
    the largest core in m and ``strength`` the sum of the absolute strength components in
    m^3/s. The gap must be at least ``sqrt(1.5) sigma``.
    """
    q = (gap / sigma) ** 2
    # exp(-q) <= order!/q^order for every order. The largest order up to 96 is the sharpest.
    exponential = 1.0
    for k in range(1, min(96, math.floor(q)) + 1):
        exponential *= k / q
    gap2, sigma2 = gap * gap, sigma * sigma
    gap3, sigma3 = gap2 * gap, sigma2 * sigma
    gap4 = gap2 * gap2
    # 1/20 and 1/5 are above the exact constants, because pi^1.5 > 5 and sqrt(5) < 3.
    cu = (sigma / gap3 + 2.0 / (sigma * gap)) / 20.0
    cj = 3.0 * (sigma / gap4 + 2.0 / (sigma * gap2)) / 20.0 + 1.0 / (5.0 * sigma3)
    common = strength * (sigma2 * min(1.0, exponential)) / (period * gap)
    return FieldBound(float(upper_bound(common * cu)), float(upper_bound(common * cj)))


def query_tail_bound(
    snapshot: PreparedTailSource,
    query_lower: np.ndarray,
    query_upper: np.ndarray,
    *,
    shells: int,
    minimum_separation: float = 0.0,
    kernel_defect: AlgebraicDefectEnvelope | GaussianDefectEnvelope | None = None,
) -> FieldBound:
    """Bound what the closed-form image rows leave out over a box of targets.

    With P the period, S the total strength and Z the distance from the targets to the
    midpoint between the last summed and the first omitted row, each side of each family
    leaves at most

      |du| <= S P^3 / (64 pi Z^5),   ||dJ||_F <= 5 sqrt(2) S P^3 / (64 pi Z^6),

    plus the effect of the particle cores in the omitted rows. docs/theory/vpm.md gives the
    derivation.

    Parameters
    ----------
    snapshot : PreparedTailSource
        Sources of the field.
    query_lower, query_upper : numpy.ndarray
        Corners of the target box in m.
    shells : int
        Number K of image shells summed on each side.
    minimum_separation : float, default=0.0
        Smallest accepted Z in m; the closed form is smooth on the auxiliary mesh only
        beyond a few broadened cores.
    kernel_defect : optional
        Defect envelope of a kernel that is not Gaussian; the snapshot then holds the
        widths of its Gaussian partner.

    Raises
    ------
    ImageTailSeparationError
        If the first omitted row is too close to the targets for the bound to hold.
    """
    strength, period = snapshot.absolute_strength, snapshot.period
    if strength == 0.0:
        return FieldBound(0.0, 0.0)
    target_lower = float(query_lower[2]) - snapshot.origin[2]
    target_upper = float(query_upper[2]) - snapshot.origin[2]
    retained = period * (shells + 0.5)
    # Both sides of one family. 99/70 is above sqrt(2).
    velocity_coefficient = 2.0 * (strength * (period * period * period)) / (64.0 * math.pi)
    gradient_coefficient = (495.0 / 70.0) * velocity_coefficient
    rows_u = rows_j = cores_u = cores_j = 0.0
    for source_lower, source_upper in snapshot.boxes[:, :, 2].tolist():
        reach = max(source_upper - target_lower, target_upper - source_lower)
        z_scale = max(map(abs, (source_lower, source_upper, target_lower, target_upper)))
        lost = COORDINATE_SLACK * (retained + z_scale)
        boundary = retained - reach - lost
        if boundary <= max(0.0, minimum_separation):
            raise ImageTailSeparationError(
                "retained shells must separate the omitted image rows from the query box"
            )
        # The nearest omitted image is half a period farther than the midpoint.
        gap = retained - reach - 0.5 * period - lost
        ratio = max(gap, 0.0) / snapshot.core_max
        fifth = (boundary * boundary) * (boundary * boundary) * boundary
        rows_u += velocity_coefficient / fifth
        rows_j += gradient_coefficient / (fifth * boundary)
        if kernel_defect is None:
            if ratio * ratio < 1.5:
                raise ImageTailSeparationError("omitted images must lie beyond the Gaussian cores")
            core_u, core_j = gaussian_defect_upper(gap, snapshot.core_max, period, strength)
        else:
            if gap <= 0 or ratio < kernel_defect.minimum_ratio:
                raise ImageTailSeparationError("omitted images must lie beyond the kernel cores")
            core_u, core_j = row_defect_upper(
                kernel_defect,
                gap_lower=gap,
                core_upper=snapshot.core_max,
                period_lower=period,
                strength_upper=strength,
            )
        cores_u += core_u
        cores_j += core_j
    return FieldBound(float(upper_bound(rows_u + cores_u)), float(upper_bound(rows_j + cores_j)))
