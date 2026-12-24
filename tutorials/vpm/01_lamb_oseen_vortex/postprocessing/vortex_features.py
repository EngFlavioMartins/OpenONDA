"""Centres, separation, core radii and orientation of the two vortices in a sampled plane.

* Centre: middle of the connected area above 80 % of the peak vorticity, as in
  Cerretelli and Williamson (2003).
* Core radius: radius at which the tangential velocity, averaged around the centre, is largest.
  While there are two vortices, only the half plane away from the other one counts.
* Orientation: direction of the line through the centres; after the merger, the long axis of the
  merged vortex.
"""

from itertools import combinations
import math

import numpy as np
from scipy import ndimage

from postprocessing.run_records import Field
from setup import (
    BETA_RMAX,
    CIRCULATION_REYNOLDS_NUMBER,
    FIELD_SPACING,
    GAUSSIAN_CORE_RADIUS,
    SEPARATION,
    TOTAL_TIME,
)

COLUMNS = (
    "time",
    "step",
    "vortex_centre_0_x",
    "vortex_centre_0_y",
    "vortex_centre_1_x",
    "vortex_centre_1_y",
    "vortex_separation",
    "core_radius_0",
    "core_radius_1",
    "mean_core_radius",
    "angle_radians",
    "is_pair_unresolved",
    "is_core_radius_0_boundary_limited",
    "is_core_radius_1_boundary_limited",
    "peak_saddle_contrast",
    "peak_saddle_contrast_standard_error",
    "peak_saddle_signal_to_noise",
    "orientation_anisotropy",
    "is_peak_coalesced",
)
# Values that need two vortices with a known identity
PAIR_COLUMNS = (
    "vortex_separation",
    "core_radius_0",
    "core_radius_1",
    "mean_core_radius",
    "angle_radians",
)

Index = tuple[int, int]
NOWHERE = np.array([math.nan, math.nan])
EIGHT_NEIGHBOURS = np.ones((3, 3), dtype=np.int8)
TINY = np.finfo(float).tiny

# The largest swirl of the merged vortex at the end of the run lies well inside this radius
SEARCH_RADIUS = (
    2.0
    * BETA_RMAX
    * math.sqrt(GAUSSIAN_CORE_RADIUS**2 + 4.0 / CIRCULATION_REYNOLDS_NUMBER * TOTAL_TIME)
)


def _sampling_spacing(field: Field) -> float:
    """Return the distance in m between neighbouring sample points."""
    return float(np.median(np.concatenate((np.diff(field["x"][:, 0]), np.diff(field["y"][0])))))


def _peaks(values: np.ndarray, minimum: float) -> list[Index]:
    """Return the inner local maxima above ``minimum`` times the largest, strongest first."""
    largest = float(np.nanmax(values))
    if not largest > 0.0:
        return []
    is_peak = values == ndimage.maximum_filter(values, size=3, mode="nearest")
    is_peak &= values >= minimum * largest
    is_peak[[0, -1], :] = is_peak[:, [0, -1]] = False
    return sorted(
        (tuple(index) for index in np.argwhere(is_peak)),
        key=lambda index: float(values[index]),
        reverse=True,
    )


def _peak_between_points(field: Field, vorticity: np.ndarray, peak: Index) -> np.ndarray:
    """Return the top of the parabolas through a peak and its neighbours along x and y."""
    i, j = peak
    centre = np.array([field["x"][peak], field["y"][peak]])
    top = vorticity[peak]
    for axis, (coordinate, before, after) in enumerate(
        ((field["x"], (i - 1, j), (i + 1, j)), (field["y"], (i, j - 1), (i, j + 1)))
    ):
        curvature = vorticity[before] - 2.0 * top + vorticity[after]
        if curvature < -np.finfo(float).eps:
            offset = np.clip(0.5 * (vorticity[before] - vorticity[after]) / curvature, -0.75, 0.75)
            centre[axis] += offset * (coordinate[after] - coordinate[peak])
    return centre


def _centre(field: Field, vorticity: np.ndarray, peak: Index) -> np.ndarray:
    """Return the middle of the connected area above 80 % of a peak."""
    areas, _ = ndimage.label(vorticity >= 0.8 * vorticity[peak], structure=EIGHT_NEIGHBOURS)
    area = areas == areas[peak]
    if np.count_nonzero(area) < 3:
        return _peak_between_points(field, vorticity, peak)
    return np.array([np.mean(field["x"][area]), np.mean(field["y"][area])])


def _strongest(field: Field, vorticity: np.ndarray) -> tuple[np.ndarray, Index | None]:
    """Return the centre and the peak of the strongest positive vortex."""
    peaks = _peaks(vorticity, 0.2)
    return (_centre(field, vorticity, peaks[0]), peaks[0]) if peaks else (NOWHERE, None)


def _squared_distance(first: list[np.ndarray], second: list[np.ndarray]) -> float:
    """Return the sum of the squared distances in m^2 between matching centres."""
    return sum(np.linalg.norm(a - b) ** 2 for a, b in zip(first, second, strict=True))


def _merging_peaks(field: Field, previous: list[np.ndarray] | None) -> list[Index]:
    """Return the peaks of the two merging vortices, or fewer when they have become one.

    The pair closest to the previous centres wins, at first the one closest to the initial
    positions; the peak values decide between pairs that are equally close.
    """
    x, y, vorticity = field["x"], field["y"], field["vorticity_z"]
    peaks = _peaks(vorticity, 0.05)
    central = [peak for peak in peaks if np.hypot(x[peak], y[peak]) <= 0.75 * SEPARATION][:12]
    largest = max(float(np.nanmax(vorticity)), TINY)
    pairs = []
    for first, second in combinations(central, 2):
        points = [np.array([x[peak], y[peak]]) for peak in (first, second)]
        distance = float(np.linalg.norm(points[0] - points[1]))
        if distance < 1.5 * FIELD_SPACING:
            continue
        if previous is None:
            middle = 0.5 * (points[0] + points[1])
            misfit = np.linalg.norm(middle) ** 2 + 0.15 * (distance - SEPARATION) ** 2
        else:
            misfit = min(
                _squared_distance(points, previous), _squared_distance(points[::-1], previous)
            )
        strength = float(vorticity[first] + vorticity[second]) / largest
        pairs.append((misfit - 0.02 * strength, first, second))
    if not pairs:
        return central[:1]
    _, first, second = min(pairs, key=lambda pair: pair[0])
    return [first, second]


def _saddle_contrast(
    field: Field, peaks: list[Index], centres: list[np.ndarray]
) -> tuple[bool, float, float, float]:
    """Test whether the vorticity between two peaks falls clearly below the weaker one.

    Returns the verdict, the fall in 1/s, its standard error and their ratio. The fall must exceed
    1 % of the peak, or in an ensemble mean the confidence interval of its Monte Carlo error.
    """
    unresolved = (False, math.nan, math.nan, math.nan)
    if np.linalg.norm(centres[0] - centres[1]) < 2.0 * _sampling_spacing(field):
        return unresolved
    first, second = peaks
    vorticity = field["vorticity_z"]
    points = max(16, math.ceil(np.linalg.norm(np.subtract(first, second))) * 4 + 1)
    line = [np.linspace(first[axis], second[axis], points) for axis in (0, 1)]
    profile = ndimage.map_coordinates(vorticity, line, order=1, mode="nearest")
    saddle = int(np.argmin(profile[1:-1])) + 1
    weaker, stronger = sorted((first, second), key=lambda peak: vorticity[peak])
    contrast = float(vorticity[weaker] - profile[saddle])
    if "vorticity_standard_error_z" not in field:
        threshold = 0.01 * max(float(vorticity[stronger]), TINY)
        return contrast > threshold, contrast, math.nan, math.inf
    error = field["vorticity_standard_error_z"]
    error_on_line = ndimage.map_coordinates(error, line, order=1, mode="nearest")
    contrast_error = float(np.hypot(error[weaker], error_on_line[saddle]))
    multiplier = field["confidence_multiplier"]
    resolved = contrast > multiplier * contrast_error and all(
        vorticity[peak] > multiplier * error[peak] for peak in peaks
    )
    return bool(resolved), contrast, contrast_error, contrast / max(contrast_error, TINY)


def _merged_orientation(field: Field, centre: np.ndarray) -> tuple[float, float]:
    """Return the direction in rad and the anisotropy of the long axis of one vortex.

    They follow from the second moments of the vorticity about ``centre``, over the connected area
    above 5 % of the peak.
    """
    vorticity = np.clip(field["vorticity_z"], 0.0, None)
    dx, dy = field["x"] - centre[0], field["y"] - centre[1]
    areas, _ = ndimage.label(vorticity >= 0.05 * np.nanmax(vorticity), structure=EIGHT_NEIGHBOURS)
    label = areas.flat[np.argmin(dx**2 + dy**2)]
    weight = np.where(areas == label if label else areas > 0, vorticity, 0.0)
    total = float(weight.sum())
    xx, yy, xy = (float(np.sum(weight * a * b) / total) for a, b in ((dx, dx), (dy, dy), (dx, dy)))
    return 0.5 * math.atan2(2.0 * xy, xx - yy), math.hypot(xx - yy, 2.0 * xy) / (xx + yy)


def _core_radius(
    field: Field, centre: np.ndarray, outward: np.ndarray | None
) -> tuple[float, bool]:
    """Return the radius in m of the largest mean swirl about ``centre``.

    ``outward`` limits the mean to the half plane it points into. The second value is true when the
    swirl still grows at the search radius; the radius is then NaN.
    """
    dx, dy = field["x"] - centre[0], field["y"] - centre[1]
    radius = np.sqrt(dx * dx + dy * dy)
    width = _sampling_spacing(field)
    used = (radius > 0.5 * width) & (radius < SEARCH_RADIUS)
    if outward is not None:
        used &= dx * outward[0] + dy * outward[1] >= 0.0
    # The swirl is taken in the frame that moves with the centre
    middle = np.unravel_index(np.argmin(radius), radius.shape)
    sign = np.sign(field["vorticity_z"][middle]) or 1.0
    u = field["velocity_x"] - field["velocity_x"][middle]
    v = field["velocity_y"] - field["velocity_y"][middle]
    distance = np.where(radius > 0, radius, 1.0)
    swirl = (sign * (u * (-dy / distance) + v * (dx / distance)))[used]
    edges = np.arange(0.5 * width, SEARCH_RADIUS + width, width)
    ring = np.clip(np.searchsorted(edges, radius[used], side="right") - 1, 0, None)
    rings = [k for k in np.unique(ring) if np.count_nonzero(ring == k) >= 3]
    if len(rings) < 3:
        return math.nan, False
    radii = [0.5 * (edges[k] + edges[min(k + 1, len(edges) - 1)]) for k in rings]
    mean_swirl = [float(swirl[ring == k].mean()) for k in rings]
    k = int(np.argmax(mean_swirl))
    peak_radius = radii[k]
    if 0 < k < len(rings) - 1:
        before, top, after = mean_swirl[k - 1 : k + 2]
        curvature = before - 2.0 * top + after
        if abs(curvature) > 1e-12:
            peak_radius += 0.5 * (before - after) / curvature * (radii[k] - radii[k - 1])
    if k == len(rings) - 1 or peak_radius >= SEARCH_RADIUS - 1.5 * width:
        return math.nan, True
    return float(peak_radius), False


class PairTracker:
    """Follow the two vortices of a run through its sampled planes, in time order.

    A merging pair passes through at most three stages: two resolved vortices; two peaks that can
    no longer be told apart, after which later noisy peaks do not bring the pair back; one vortex.
    """

    def __init__(self, pair: str) -> None:
        self.merging = pair == "merging"
        self.previous: list[np.ndarray] | None = None
        self.lost = False
        self.merged = False

    def _find(self, field: Field) -> tuple[list[np.ndarray], list[Index]]:
        """Return the centres, in the order of the previous plane, and their peaks."""
        vorticity = field["vorticity_z"]
        if self.merging:
            peaks = [] if self.merged else _merging_peaks(field, self.previous)
            if len(peaks) < 2:
                return [_strongest(field, np.abs(vorticity))[0]], []
            centres = [_centre(field, vorticity, peak) for peak in peaks]
        else:
            found = [_strongest(field, sign * vorticity) for sign in (1.0, -1.0)]
            centres, peaks = [centre for centre, _ in found], [peak for _, peak in found]
        if self.previous is None:
            return sorted(centres, key=lambda centre: (centre[1], centre[0]), reverse=True), peaks
        if _squared_distance(centres[::-1], self.previous) < _squared_distance(
            centres, self.previous
        ):
            centres = centres[::-1]
        return centres, peaks

    def advance(self, field: Field, time: float, step: int) -> dict[str, float | int | bool]:
        """Return the features in one plane, one value per entry of ``COLUMNS``."""
        centres, peaks = self._find(field)
        self.merged = self.merging and not peaks
        resolved, contrast, error, ratio = not self.merged, math.nan, math.nan, math.nan
        if peaks and self.merging:
            resolved, contrast, error, ratio = _saddle_contrast(field, peaks, centres)
        first, second = centres if peaks else (centres[0], NOWHERE)
        pair = resolved and bool(np.isfinite((first, second)).all())

        outward = first - second if pair else None
        radii, limited = [], []
        for centre, direction in (
            (first, outward),
            (second, None if outward is None else -outward),
        ):
            found = np.isfinite(centre).all()
            value, at_limit = _core_radius(field, centre, direction) if found else (math.nan, False)
            radii.append(value)
            limited.append(at_limit)
        angle = anisotropy = math.nan
        if self.merged:
            angle, anisotropy = _merged_orientation(field, first)
        elif pair:
            half = first - 0.5 * (first + second)
            angle = math.atan2(half[1], half[0])
        finite = [value for value in radii if math.isfinite(value)]
        separation = 0.0 if self.merged else float(np.linalg.norm(first - second))
        row = dict(
            zip(
                COLUMNS,
                (time, step, *first, *second, separation, *radii)
                + (float(np.mean(finite)) if finite else math.nan, angle, not resolved, *limited)
                + (contrast, error, ratio, anisotropy, self.merged),
                strict=True,
            )
        )
        if not self.merged:
            self.lost |= not resolved
            if self.lost:
                row |= dict.fromkeys(PAIR_COLUMNS, math.nan) | {"is_pair_unresolved": True}
            elif pair:
                self.previous = [first, second]
        return row
