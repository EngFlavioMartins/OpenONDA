"""Stored sources of an image field and the bound on its omitted image rows.

The field sums the image shells |k| <= K one by one and replaces every row beyond them by its
integral and the first Euler-Maclaurin end correction. ``query_tail_bound`` bounds the error of
that replacement over a box of targets, at a cost that does not depend on the number of
particles. The sources are stored by value, so a later call can tell whether they changed.
docs/theory/vpm.md gives the derivation. The errors of the mesh, the FFT and the GPU are not
part of the bound.
"""

from dataclasses import dataclass, field
import hashlib
import math
from numbers import Integral
import struct
from typing import TYPE_CHECKING, NotRequired, TypedDict

import numpy as np

from .float_bounds import COORDINATE_SLACK, positive_sum, upper_bound
from .kernel_defect import row_defect_upper

if TYPE_CHECKING:
    from ....kernels.definition import AlgebraicDefectEnvelope, GaussianDefectEnvelope


class CoreDefectBound(TypedDict):
    """Bounds on what the cores of one source family change in the omitted rows."""

    velocity_upper: float
    gradient_frobenius_upper: float
    exponential_upper: NotRequired[float]
    order: NotRequired[int]
    q_lower: NotRequired[float]
    scope: NotRequired[str]


@dataclass(frozen=True)
class SourceBox:
    """Lower and upper corner of an axis-aligned box in m."""

    lower: tuple
    upper: tuple


def axis_bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the lowest and highest coordinate per axis of nonempty points (N, 3).

    Reducing one column at a time is several times faster than a reduction over the short
    axis. A NaN carries over to both bounds.
    """
    columns = [points[:, axis] for axis in range(3)]
    return np.array([c.min() for c in columns]), np.array([c.max() for c in columns])


def gaussian_defect_upper(
    *, gap_lower: float, sigma_upper: float, period_lower: float, absolute_strength_upper: float
) -> CoreDefectBound:
    """Bound the effect of Gaussian cores in the omitted rows of one family, on both sides.

    The rows start at a distance ``gap_lower`` and repeat every ``period_lower``;
    ``absolute_strength_upper`` is the sum of the absolute strength components.
    """
    values = (gap_lower, sigma_upper, period_lower, absolute_strength_upper)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("positive finite scalar one-sided inputs required")
    gap, sigma, period, strength = values
    q = (gap / sigma) ** 2
    if q < 1.5:
        raise ValueError("uniform-core Gaussian density monotonicity not checked")
    # exp(-q) <= order!/q^order for every order. The largest order up to 96 is the sharpest.
    order = min(96, math.floor(q))
    exponential = 1.0
    for k in range(1, order + 1):
        exponential *= k / q
    exponential_bound = min(1.0, exponential)
    gap2, sigma2 = gap * gap, sigma * sigma
    gap3, sigma3 = gap2 * gap, sigma2 * sigma
    gap4 = gap2 * gap2
    # 1/20 and 1/5 are above the exact constants, because pi^1.5 > 5 and sqrt(5) < 3.
    cu = (sigma / gap3 + 2.0 / (sigma * gap)) / 20.0
    cj = 3.0 * (sigma / gap4 + 2.0 / (sigma * gap2)) / 20.0 + 1.0 / (5.0 * sigma3)
    common = strength * (sigma2 * exponential_bound) / (period * gap)
    return {
        "velocity_upper": float(upper_bound(common * cu)),
        "gradient_frobenius_upper": float(upper_bound(common * cj)),
        "exponential_upper": float(upper_bound(exponential_bound)),
        "order": order,
        "q_lower": q,
        "scope": "one source family, complete +/- omitted shells",
    }


@dataclass(frozen=True)
class SourceFamily:
    """Bounding box of the original or the reflected sources, relative to the snapshot origin."""

    source_box: SourceBox


@dataclass(frozen=True)
class SourceArrayData:
    """Type, shape and bytes of one source array."""

    dtype: str
    shape: tuple
    data_bytes: bytes = field(repr=False)


@dataclass(frozen=True)
class GaussianSourceData:
    """Bytes of the source arrays and of the slip-plane positions."""

    arrays: tuple[SourceArrayData, SourceArrayData, SourceArrayData]
    slab_bytes: bytes


class SourceValueMismatchError(ValueError):
    """The given sources differ from those of the snapshot."""


def _capture_source_data(
    position: np.ndarray,
    strength: np.ndarray,
    radius: np.ndarray,
    z_min: float,
    z_max: float,
    max_sources: int,
) -> "GaussianSourceData":
    """Copy the source arrays into immutable bytes after checking shapes and precision."""
    x, gamma, sigma = (np.asarray(v) for v in (position, strength, radius))
    if (
        x.ndim != 2
        or x.shape[1:] != (3,)
        or gamma.shape != x.shape
        or sigma.shape != (len(x),)
        or len(x) > max_sources
    ):
        raise ValueError("bounded source/strength/core shapes required")
    if not all(v.dtype.kind == "f" and v.dtype.itemsize in (4, 8) for v in (x, gamma, sigma)):
        raise ValueError("binary32 or binary64 source arrays required")
    if not math.isfinite(z_min) or not math.isfinite(z_max) or z_max <= z_min:
        raise ValueError("finite ordered physical slab required")
    x_data, gamma_data, sigma_data = (
        SourceArrayData(v.dtype.str, tuple(v.shape), np.ascontiguousarray(v).tobytes(order="C"))
        for v in (x, gamma, sigma)
    )
    return GaussianSourceData((x_data, gamma_data, sigma_data), struct.pack("!dd", z_min, z_max))


def _source_data_hash(source_data: "GaussianSourceData") -> str:
    """Return the SHA-256 of the slip planes and source arrays, for the run report."""
    digest = hashlib.sha256(b"gaussian-tail-source-v1")
    digest.update(source_data.slab_bytes)
    for item in source_data.arrays:
        digest.update(item.dtype.encode("ascii") + b"\0")
        digest.update(struct.pack("!Q", len(item.shape)))
        for extent in item.shape:
            digest.update(struct.pack("!Q", extent))
        digest.update(item.data_bytes)
    return digest.hexdigest()


def validate_source_values(
    snapshot: "PreparedTailSource",
    position: np.ndarray,
    strength: np.ndarray,
    radius: np.ndarray,
    *,
    z_min: float,
    z_max: float,
) -> None:
    """Raise unless the given sources equal the stored ones bit for bit.

    The stored bytes are compared, not the hash. A mismatch leaves the snapshot unchanged;
    the caller prepares a new one.
    """
    if type(snapshot) is not PreparedTailSource:
        raise TypeError("prepared immutable source snapshot required")
    actual = _capture_source_data(position, strength, radius, z_min, z_max, snapshot.source_count)
    if actual != snapshot.source_data:
        raise SourceValueMismatchError("Gaussian tail source values or slab configuration changed")


@dataclass(frozen=True)
class PreparedTailSource:
    """Sources of an image field with their total strength, boxes and largest core.

    ``period`` is 2 (z_max - z_min) and ``absolute_strength`` the sum of the absolute
    strength components. The boxes are relative to ``origin``.
    """

    source_count: int
    source_sha256: str
    source_data: GaussianSourceData = field(repr=False)
    origin: tuple
    period: float
    absolute_strength: float
    families: tuple[SourceFamily, SourceFamily]
    core_max: float
    identically_zero: bool


def prepare_tail_source(
    position: np.ndarray,
    strength: np.ndarray,
    radius: np.ndarray,
    *,
    z_min: float,
    z_max: float,
    max_sources: int = 400_000,
) -> "PreparedTailSource":
    """Copy the sources and compute their total strength, boxes and largest core.

    The arrays must hold float32 or float64 values.
    """
    if (
        isinstance(max_sources, bool)
        or not isinstance(max_sources, Integral)
        or not 1 <= max_sources <= 2**30
    ):
        raise ValueError("bounded positive source cap required")
    source_data = _capture_source_data(position, strength, radius, z_min, z_max, max_sources)
    x, gamma, sigma = (
        np.frombuffer(item.data_bytes, dtype=np.dtype(item.dtype))
        .reshape(item.shape)
        .astype(np.float64, copy=True)
        for item in source_data.arrays
    )
    if (
        not all(np.isfinite(v).all() for v in (x, gamma, sigma))
        or np.any(sigma <= 0)
        or np.any(x[:, 2] < z_min)
        or np.any(x[:, 2] > z_max)
    ):
        raise ValueError("finite sources inside physical slab and positive cores required")
    digest = _source_data_hash(source_data)
    period = 2.0 * (z_max - z_min)
    if not period > 0:
        raise ValueError("positive enclosed period required")
    if not len(x):
        zero = SourceBox((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        family = SourceFamily(zero)
        return PreparedTailSource(
            0, digest, source_data, (0.0, 0.0, z_min), period, 0.0, (family, family), 0.0, True
        )
    lower, upper = axis_bounds(x)
    origin = 0.5 * lower + 0.5 * upper
    origin[2] = z_min
    box_lower, box_upper = lower - origin, upper - origin
    # Reflected images are mirrored about z_min, the origin of the local z axis.
    reflected_lower, reflected_upper = box_lower.copy(), box_upper.copy()
    reflected_lower[2], reflected_upper[2] = -box_upper[2], -box_lower[2]
    return PreparedTailSource(
        len(x),
        digest,
        source_data,
        tuple(origin.tolist()),
        period,
        positive_sum(np.abs(gamma)),
        (
            SourceFamily(SourceBox(tuple(box_lower.tolist()), tuple(box_upper.tolist()))),
            SourceFamily(
                SourceBox(tuple(reflected_lower.tolist()), tuple(reflected_upper.tolist()))
            ),
        ),
        float(sigma.max()),
        not np.any(gamma),
    )


@dataclass(frozen=True)
class QueryTailBound:
    """Velocity and gradient bounds of the omitted rows over a target box."""

    velocity_upper: float
    gradient_upper: float
    diagnostics: dict


class ImageTailSeparationError(ValueError):
    """The summed shells do not reach far enough beyond the target box."""


def query_tail_bound(
    snapshot: "PreparedTailSource",
    query_lower: np.ndarray,
    query_upper: np.ndarray,
    *,
    shells: int,
    minimum_separation: float = 0.0,
    kernel_defect: "AlgebraicDefectEnvelope | GaussianDefectEnvelope | None" = None,
) -> "QueryTailBound":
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
    """
    if type(snapshot) is not PreparedTailSource:
        raise TypeError("prepared immutable source snapshot required")
    lower, upper = (
        np.asarray(query_lower, dtype=np.float64),
        np.asarray(query_upper, dtype=np.float64),
    )
    if (
        lower.shape != (3,)
        or upper.shape != (3,)
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or np.any(lower > upper)
    ):
        raise ValueError("finite ordered query AABB required")
    if isinstance(shells, bool) or not isinstance(shells, Integral) or not 1 <= shells <= 1 << 30:
        raise ValueError("shells must be a positive integer")
    if not math.isfinite(minimum_separation) or minimum_separation < 0:
        raise ValueError("finite nonnegative minimum separation required")
    diagnostics = {
        "shells": int(shells),
        "source_count": snapshot.source_count,
        "source_sha256": snapshot.source_sha256,
        "query_lower": lower.tolist(),
        "query_upper": upper.tolist(),
        "families": [],
        "scope": "omitted image rows after their closed-form midpoint completion",
    }
    if snapshot.identically_zero:
        return QueryTailBound(0.0, 0.0, diagnostics)
    origin = np.asarray(snapshot.origin)
    target_z_lower, target_z_upper = float(lower[2] - origin[2]), float(upper[2] - origin[2])
    period, strength = snapshot.period, snapshot.absolute_strength
    retained = period * (shells + 0.5)
    # Both sides of one family. 99/70 is above sqrt(2).
    velocity_coefficient = 2.0 * (strength * (period * period * period)) / (64.0 * math.pi)
    gradient_coefficient = (495.0 / 70.0) * velocity_coefficient
    ru = rj = gu = gj = 0.0
    for family in snapshot.families:
        source_z_lower, source_z_upper = family.source_box.lower[2], family.source_box.upper[2]
        reach = max(source_z_upper - target_z_lower, target_z_upper - source_z_lower)
        z_scale = max(
            abs(source_z_lower), abs(source_z_upper), abs(target_z_lower), abs(target_z_upper)
        )
        lost = COORDINATE_SLACK * (retained + z_scale)
        boundary = retained - reach - lost
        if boundary <= 0 or boundary <= minimum_separation:
            raise ImageTailSeparationError(
                "retained shells must separate the omitted image rows from the query box"
            )
        # The nearest omitted image is half a period farther than the midpoint.
        gap = retained - reach - 0.5 * period - lost
        ratio = max(gap, 0.0) / snapshot.core_max
        if kernel_defect is None:
            if gap <= 0 or ratio * ratio < 1.5:
                raise ImageTailSeparationError("omitted images must lie beyond the Gaussian cores")
        elif gap <= 0 or ratio < kernel_defect.minimum_ratio:
            raise ImageTailSeparationError("omitted images must lie beyond the kernel cores")
        fifth = (boundary * boundary) * (boundary * boundary) * boundary
        ur = velocity_coefficient / fifth
        jr = gradient_coefficient / (fifth * boundary)
        core: CoreDefectBound
        if kernel_defect is None:
            core = gaussian_defect_upper(
                gap_lower=gap,
                sigma_upper=snapshot.core_max,
                period_lower=period,
                absolute_strength_upper=strength,
            )
        else:
            velocity, gradient = row_defect_upper(
                kernel_defect,
                gap_lower=gap,
                core_upper=snapshot.core_max,
                period_lower=period,
                strength_upper=strength,
            )
            core = {"velocity_upper": velocity, "gradient_frobenius_upper": gradient}
        ru, rj = ru + ur, rj + jr
        gu, gj = gu + core["velocity_upper"], gj + core["gradient_frobenius_upper"]
        diagnostics["families"].append(
            {"completion_distance": boundary, "minimum_gap": gap, "core_defect": core}
        )
    total_u = float(upper_bound(ru + gu))
    total_j = float(upper_bound(rj + gj))
    return QueryTailBound(total_u, total_j, diagnostics)
