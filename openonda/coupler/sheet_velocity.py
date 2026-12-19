"""Velocity of source and vortex elements at points far from them.

A deforming solid induces, outside itself, the flow of a source sheet and a
vortex sheet on its walls. The coupler needs that flow on the outer boundary of
the FVM domain, whose faces lie many element sizes away from every wall
triangle, so elements are grouped in an octree and a group acts as a point
source with its first moment, as in a Barnes-Hut treecode. A group is used
once its distance to the target exceeds ``acceptance`` times its radius;
otherwise its children are visited, and the elements themselves at the leaves.
Positions are in m, strengths of sources in m^3/s, of vortex elements in m^3/s
(vector) and velocities in m/s.
"""

from __future__ import annotations

from numba import prange
import numpy as np

from openonda.core._numba import cacheable_njit as njit

DIRECT_PAIR_LIMIT = 20_000_000
"""Target-element pairs below which the plain double sum is used, as it is exact."""

ACCEPTANCE = 20.0
"""Distance of a group from a target in units of its radius that allows its first-moment form."""

_MAXIMUM_CELLS_PER_AXIS = 1 << 20
"""Leaf cells per axis, bounded by the 21 bits of each axis of the cell code."""

_LEAF_PER_MINIMUM_DISTANCE = ACCEPTANCE
"""Leaf cells per minimum target-element distance, so that no leaf needs a direct sum."""


@njit(cache=True, parallel=True)
def direct_sheet_velocity(targets, centre, source, vortex, planar):
    """Velocity in m/s at ``targets`` of source and vortex elements at ``centre``.

    Point elements, kernel 1/(4 pi r^3), or with ``planar`` line elements along z,
    kernel 1/(2 pi r^2) with the z offset dropped.
    """
    induced = np.zeros_like(targets)
    for i in prange(targets.shape[0]):
        u = 0.0
        v = 0.0
        w = 0.0
        for j in range(centre.shape[0]):
            dx = targets[i, 0] - centre[j, 0]
            dy = targets[i, 1] - centre[j, 1]
            dz = 0.0 if planar else targets[i, 2] - centre[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            kernel = 1.0 / (2.0 * np.pi * r2) if planar else 1.0 / (4.0 * np.pi * r2 * np.sqrt(r2))
            q = kernel * source[j]
            ox, oy, oz = vortex[j, 0], vortex[j, 1], vortex[j, 2]
            u += q * dx + kernel * (oy * dz - oz * dy)
            v += q * dy + kernel * (oz * dx - ox * dz)
            w += q * dz + kernel * (ox * dy - oy * dx)
        induced[i, 0] = u
        induced[i, 1] = v
        induced[i, 2] = w
    return induced


@njit(cache=True)
def _kernel(rx, ry, rz, planar, kernel_vector, kernel_gradient):
    """Fill the kernel vector K and its gradient dK_i/dx_k at the offset ``r``."""
    kernel_vector[:] = 0.0
    kernel_gradient[:, :] = 0.0
    r = (rx, ry, rz)
    if planar:
        r2 = rx * rx + ry * ry
        scale = 1.0 / (2.0 * np.pi * r2)
        for i in range(2):
            kernel_vector[i] = r[i] * scale
            for k in range(2):
                identity = r2 if i == k else 0.0
                kernel_gradient[i, k] = (identity - 2.0 * r[i] * r[k]) * scale / r2
    else:
        r2 = rx * rx + ry * ry + rz * rz
        inverse = 1.0 / np.sqrt(r2)
        scale = inverse / (4.0 * np.pi * r2)
        for i in range(3):
            kernel_vector[i] = r[i] * scale
            for k in range(3):
                identity = r2 if i == k else 0.0
                kernel_gradient[i, k] = (identity - 3.0 * r[i] * r[k]) * scale / r2


@njit(cache=True)
def _add_group(induced, q, q_moment, vortex, vortex_moment, kernel_vector, kernel_gradient, work):
    """Add the velocity of a group with strength and first moment, with the kernel set."""
    for i in range(3):
        value = q * kernel_vector[i]
        for k in range(3):
            value -= q_moment[k] * kernel_gradient[i, k]
        induced[i] += value
    for a in range(3):
        for b in range(3):
            value = vortex[a] * kernel_vector[b]
            for k in range(3):
                value -= vortex_moment[a, k] * kernel_gradient[b, k]
            work[a, b] = value
    induced[0] += work[1, 2] - work[2, 1]
    induced[1] += work[2, 0] - work[0, 2]
    induced[2] += work[0, 1] - work[1, 0]


@njit(cache=True, parallel=True)
def _tree_velocity(
    targets,
    group_centre,
    group_radius,
    group_source,
    group_source_moment,
    group_vortex,
    group_vortex_moment,
    first_child,
    child_count,
    leaf_first,
    leaf_last,
    top_first,
    top_last,
    centre,
    source,
    vortex,
    acceptance,
    planar,
):
    induced = np.zeros_like(targets)
    stack_size = top_last - top_first + 8 * 24
    for target in prange(targets.shape[0]):
        stack = np.empty(stack_size, dtype=np.int64)
        kernel_vector = np.empty(3)
        kernel_gradient = np.empty((3, 3))
        work = np.empty((3, 3))
        zero_vector = np.zeros(3)
        zero_matrix = np.zeros((3, 3))
        result = np.zeros(3)
        depth = 0
        for group in range(top_first, top_last):
            stack[depth] = group
            depth += 1
        while depth > 0:
            depth -= 1
            group = stack[depth]
            rx = targets[target, 0] - group_centre[group, 0]
            ry = targets[target, 1] - group_centre[group, 1]
            rz = 0.0 if planar else targets[target, 2] - group_centre[group, 2]
            reach = acceptance * group_radius[group]
            if rx * rx + ry * ry + rz * rz >= reach * reach:
                _kernel(rx, ry, rz, planar, kernel_vector, kernel_gradient)
                _add_group(
                    result,
                    group_source[group],
                    group_source_moment[group],
                    group_vortex[group],
                    group_vortex_moment[group],
                    kernel_vector,
                    kernel_gradient,
                    work,
                )
            elif child_count[group] > 0:
                for child in range(first_child[group], first_child[group] + child_count[group]):
                    stack[depth] = child
                    depth += 1
            else:
                for element in range(leaf_first[group], leaf_last[group]):
                    ex = targets[target, 0] - centre[element, 0]
                    ey = targets[target, 1] - centre[element, 1]
                    ez = 0.0 if planar else targets[target, 2] - centre[element, 2]
                    _kernel(ex, ey, ez, planar, kernel_vector, kernel_gradient)
                    _add_group(
                        result,
                        source[element],
                        zero_vector,
                        vortex[element],
                        zero_matrix,
                        kernel_vector,
                        kernel_gradient,
                        work,
                    )
        for i in range(3):
            induced[target, i] = result[i]
    return induced


def _spread(codes: np.ndarray) -> np.ndarray:
    """Spread the 21 low bits of each integer so that two zero bits follow each bit."""
    codes = codes.astype(np.uint64) & np.uint64(0x1FFFFF)
    codes = (codes | (codes << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    codes = (codes | (codes << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    codes = (codes | (codes << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    codes = (codes | (codes << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    return (codes | (codes << np.uint64(2))) & np.uint64(0x1249249249249249)


def _minimum_distance(targets: np.ndarray, centre: np.ndarray, planar: bool) -> float:
    """Lower bound in m of the distance from any target to any element.

    It is the distance from the targets to the bounding box of the elements, in
    the plane if ``planar``, which no element is closer than.
    """
    columns = 2 if planar else 3
    lower = centre[:, :columns].min(axis=0)
    upper = centre[:, :columns].max(axis=0)
    points = targets[:, :columns]
    gap = np.maximum(np.maximum(lower - points, points - upper), 0.0)
    return float(np.min(np.linalg.norm(gap, axis=1)))


def _build_groups(centre, source, vortex, planar, leaf_size):
    """Return the octree of groups over elements sorted by cell code.

    Level 0 holds the leaf cells of edge ``leaf_size`` in m, the last level a few
    cells that contain all elements. Each group holds its element strengths, the
    first moments about its mean position and its radius, the largest distance
    of an element to that position.
    """
    columns = 2 if planar else 3
    position = np.zeros_like(centre)
    position[:, :columns] = centre[:, :columns]
    cell = np.floor((position - position.min(axis=0)) / leaf_size).astype(np.int64)
    code = (_spread(cell[:, 0]) | (_spread(cell[:, 1]) << np.uint64(1))) | (
        _spread(cell[:, 2]) << np.uint64(2)
    )
    order = np.argsort(code, kind="stable")
    code = code[order]
    centre = np.ascontiguousarray(position[order])
    source = np.ascontiguousarray(source[order])
    vortex = np.ascontiguousarray(vortex[order])

    arrays = {name: [] for name in ("centre", "radius", "q", "qm", "w", "wm")}
    firsts, lasts, codes = [], [], []
    level_codes = code
    level_start = []
    total = 0
    while True:
        boundary = np.flatnonzero(np.diff(level_codes.astype(np.int64)) != 0) + 1
        first = np.concatenate(([0], boundary))
        last = np.concatenate((boundary, [len(level_codes)]))
        count = (last - first).astype(np.float64)
        mean = np.add.reduceat(centre, first, axis=0) / count[:, None]
        owner = np.repeat(np.arange(len(first)), last - first)
        offset = centre - mean[owner]
        radius = np.maximum.reduceat(np.linalg.norm(offset, axis=1), first)
        arrays["centre"].append(mean)
        arrays["radius"].append(radius)
        arrays["q"].append(np.add.reduceat(source, first))
        arrays["qm"].append(np.add.reduceat(source[:, None] * offset, first, axis=0))
        arrays["w"].append(np.add.reduceat(vortex, first, axis=0))
        arrays["wm"].append(np.add.reduceat(vortex[:, :, None] * offset[:, None, :], first, axis=0))
        firsts.append(first)
        lasts.append(last)
        codes.append(level_codes[first])
        level_start.append(total)
        total += len(first)
        if len(first) <= 8 or len(codes) >= 21:
            break
        level_codes = level_codes >> np.uint64(3)

    first_child = np.zeros(total, dtype=np.int64)
    child_count = np.zeros(total, dtype=np.int64)
    for level in range(1, len(codes)):
        parent_of_child = np.searchsorted(codes[level], codes[level - 1] >> np.uint64(3))
        counts = np.bincount(parent_of_child, minlength=len(codes[level]))
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        first_child[level_start[level] : level_start[level] + len(counts)] = (
            level_start[level - 1] + starts
        )
        child_count[level_start[level] : level_start[level] + len(counts)] = counts
    leaf_first = np.zeros(total, dtype=np.int64)
    leaf_last = np.zeros(total, dtype=np.int64)
    leaf_first[: len(firsts[0])] = firsts[0]
    leaf_last[: len(lasts[0])] = lasts[0]
    stacked = {name: np.ascontiguousarray(np.concatenate(items)) for name, items in arrays.items()}
    top = (level_start[-1], total)
    return stacked, first_child, child_count, leaf_first, leaf_last, top, (centre, source, vortex)


def sheet_velocity(
    targets: np.ndarray,
    centre: np.ndarray,
    source: np.ndarray,
    vortex: np.ndarray,
    planar: bool,
    *,
    acceptance: float = ACCEPTANCE,
) -> np.ndarray:
    """Velocity in m/s at ``targets`` of source and vortex elements.

    Parameters
    ----------
    targets : numpy.ndarray
        Evaluation points, shape ``(N, 3)``, in m.
    centre : numpy.ndarray
        Element positions, shape ``(M, 3)``, in m.
    source : numpy.ndarray
        Source strengths, shape ``(M,)``, in m^3/s (per m of span if ``planar``).
    vortex : numpy.ndarray
        Vortex strengths, shape ``(M, 3)``, in m^3/s (per m of span if ``planar``).
    planar : bool
        Line elements along z with kernel 1/(2 pi r^2) instead of point elements.
    acceptance : float, default=20
        Distance of a group from a target in units of its radius that allows its
        first-moment form. The neglected second moment changes the velocity by
        about the square of the inverse of this number relative to the plain
        sum of the element velocities.

    Returns
    -------
    numpy.ndarray
        Velocity, shape ``(N, 3)``, in m/s.
    """
    targets = np.ascontiguousarray(targets, dtype=np.float64).reshape(-1, 3)
    centre = np.ascontiguousarray(centre, dtype=np.float64).reshape(-1, 3)
    source = np.ascontiguousarray(source, dtype=np.float64).reshape(-1)
    vortex = np.ascontiguousarray(vortex, dtype=np.float64).reshape(-1, 3)
    if len(targets) == 0 or len(centre) == 0:
        return np.zeros_like(targets)
    if len(targets) * len(centre) <= DIRECT_PAIR_LIMIT:
        return direct_sheet_velocity(targets, centre, source, vortex, planar)

    minimum = _minimum_distance(targets, centre, planar)
    columns = 2 if planar else 3
    extent = float(np.max(np.ptp(centre[:, :columns], axis=0)))
    leaf_size = max(minimum / _LEAF_PER_MINIMUM_DISTANCE, extent / _MAXIMUM_CELLS_PER_AXIS)
    leaf_size = max(leaf_size, np.finfo(float).tiny)
    groups, first_child, child_count, leaf_first, leaf_last, top, elements = _build_groups(
        centre, source, vortex, planar, leaf_size
    )
    sorted_centre, sorted_source, sorted_vortex = elements
    return _tree_velocity(
        targets,
        groups["centre"],
        groups["radius"],
        groups["q"],
        groups["qm"],
        groups["w"],
        groups["wm"],
        first_child,
        child_count,
        leaf_first,
        leaf_last,
        top[0],
        top[1],
        sorted_centre,
        sorted_source,
        sorted_vortex,
        float(acceptance),
        planar,
    )
