"""Velocity of source and vortex elements at points far from them.

A deforming solid induces, outside itself, the flow of a source sheet and a
vortex sheet on its walls. The coupler needs that flow on the outer boundary of
the FVM domain, whose faces lie many element sizes away from every wall
triangle, so elements are grouped in an octree and a group acts as a point
source with its first moment, as in a Barnes-Hut treecode. A group is used
once its distance to the target exceeds ``acceptance`` times its radius;
otherwise its children are visited, and the elements themselves at the leaves.
Positions are in m, source and vortex strengths in m^3/s and velocities in m/s.
"""

from __future__ import annotations

from typing import NamedTuple

from numba import prange
import numpy as np

from openonda.core._numba import cacheable_njit as njit

# Target-element pairs up to which the plain double sum is used, as it is exact.
DIRECT_PAIR_LIMIT = 20_000_000
# Distance of a group from a target in units of its radius that allows its first-moment form.
ACCEPTANCE = 20.0
# Leaf cells per axis, bounded by the 21 bits of each axis of the cell code.
_MAXIMUM_CELLS_PER_AXIS = 1 << 20
# Leaf cells per smallest target-element distance, so that most leaves act as groups.
_LEAVES_PER_DISTANCE = ACCEPTANCE
# Groups of the top level, and levels, at which the octree ends.
_TOP_GROUPS = 8
_MAXIMUM_LEVELS = 21


class _Elements(NamedTuple):
    """Positions in m and strengths in m^3/s of the elements, in the order of their cells."""

    centre: np.ndarray
    source: np.ndarray
    vortex: np.ndarray


class _Groups(NamedTuple):
    """Octree groups from the leaves up: strengths, first moments about the centre, and links.

    The radius is the largest distance in m of an element to the centre of its group.
    A leaf has no children and holds the elements ``first_element`` to ``last_element``.
    """

    centre: np.ndarray
    radius: np.ndarray
    source: np.ndarray
    source_moment: np.ndarray
    vortex: np.ndarray
    vortex_moment: np.ndarray
    first_child: np.ndarray
    child_count: np.ndarray
    first_element: np.ndarray
    last_element: np.ndarray


@njit(cache=True, parallel=True)
def direct_sheet_velocity(
    targets: np.ndarray, centre: np.ndarray, source: np.ndarray, vortex: np.ndarray, planar: bool
) -> np.ndarray:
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
def _kernel(
    rx: float,
    ry: float,
    rz: float,
    planar: bool,
    kernel_vector: np.ndarray,
    kernel_gradient: np.ndarray,
) -> None:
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
def _add_group(
    induced: np.ndarray,
    q: float,
    q_moment: np.ndarray,
    vortex: np.ndarray,
    vortex_moment: np.ndarray,
    kernel_vector: np.ndarray,
    kernel_gradient: np.ndarray,
    work: np.ndarray,
) -> None:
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
    targets: np.ndarray,
    groups: _Groups,
    top_first: int,
    elements: _Elements,
    acceptance: float,
    planar: bool,
) -> np.ndarray:
    """Return the velocity in m/s at ``targets``, from the groups ``top_first`` on downwards."""
    induced = np.zeros_like(targets)
    group_count = len(groups.radius)
    # A visit replaces one group by at most eight children on each level.
    stack_size = group_count - top_first + 8 * (_MAXIMUM_LEVELS + 3)
    for target in prange(targets.shape[0]):
        stack = np.empty(stack_size, dtype=np.int64)
        kernel_vector = np.empty(3)
        kernel_gradient = np.empty((3, 3))
        work = np.empty((3, 3))
        no_moment = np.zeros(3)
        no_vortex_moment = np.zeros((3, 3))
        result = np.zeros(3)
        depth = 0
        for group in range(top_first, group_count):
            stack[depth] = group
            depth += 1
        while depth > 0:
            depth -= 1
            group = stack[depth]
            rx = targets[target, 0] - groups.centre[group, 0]
            ry = targets[target, 1] - groups.centre[group, 1]
            rz = 0.0 if planar else targets[target, 2] - groups.centre[group, 2]
            reach = acceptance * groups.radius[group]
            if rx * rx + ry * ry + rz * rz >= reach * reach:
                _kernel(rx, ry, rz, planar, kernel_vector, kernel_gradient)
                _add_group(
                    result,
                    groups.source[group],
                    groups.source_moment[group],
                    groups.vortex[group],
                    groups.vortex_moment[group],
                    kernel_vector,
                    kernel_gradient,
                    work,
                )
            elif groups.child_count[group] > 0:
                first = groups.first_child[group]
                for child in range(first, first + groups.child_count[group]):
                    stack[depth] = child
                    depth += 1
            else:
                for element in range(groups.first_element[group], groups.last_element[group]):
                    ex = targets[target, 0] - elements.centre[element, 0]
                    ey = targets[target, 1] - elements.centre[element, 1]
                    ez = 0.0 if planar else targets[target, 2] - elements.centre[element, 2]
                    _kernel(ex, ey, ez, planar, kernel_vector, kernel_gradient)
                    _add_group(
                        result,
                        elements.source[element],
                        no_moment,
                        elements.vortex[element],
                        no_vortex_moment,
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
    """Return the smallest distance in m from a target to the bounding box of the elements.

    No element is closer to a target. With ``planar`` the distance is that in the plane.
    """
    columns = 2 if planar else 3
    lower = centre[:, :columns].min(axis=0)
    upper = centre[:, :columns].max(axis=0)
    points = targets[:, :columns]
    gap = np.maximum(np.maximum(lower - points, points - upper), 0.0)
    return float(np.min(np.linalg.norm(gap, axis=1)))


def _sorted_by_cell(elements: _Elements, leaf_size: float) -> tuple[_Elements, np.ndarray]:
    """Return the elements in the order of the codes of their leaf cells, and these codes.

    ``leaf_size`` is the edge of a leaf cell in m. Dropping three bits of a code gives the
    code of the parent cell.
    """
    lower = elements.centre.min(axis=0)
    cell = np.floor((elements.centre - lower) / leaf_size).astype(np.int64)
    code = (_spread(cell[:, 0]) | (_spread(cell[:, 1]) << np.uint64(1))) | (
        _spread(cell[:, 2]) << np.uint64(2)
    )
    order = np.argsort(code, kind="stable")
    return _Elements(*(values[order] for values in elements)), code[order]


def _group_level(elements: _Elements, first: np.ndarray, last: np.ndarray) -> tuple:
    """Return the strengths and moments of the groups of elements ``first`` to ``last``.

    The order is that of the first fields of :class:`_Groups`.
    """
    count = (last - first).astype(np.float64)
    centre = np.add.reduceat(elements.centre, first, axis=0) / count[:, None]
    offset = elements.centre - np.repeat(centre, last - first, axis=0)
    source, vortex = elements.source, elements.vortex
    return (
        centre,
        np.maximum.reduceat(np.linalg.norm(offset, axis=1), first),
        np.add.reduceat(source, first),
        np.add.reduceat(source[:, None] * offset, first, axis=0),
        np.add.reduceat(vortex, first, axis=0),
        np.add.reduceat(vortex[:, :, None] * offset[:, None, :], first, axis=0),
    )


def _build_groups(elements: _Elements, codes: np.ndarray) -> tuple[_Groups, int]:
    """Return the octree over elements sorted by cell code, and its first top-level group.

    The first level holds the leaf cells, the last one a few cells with all elements.
    """
    levels = []
    level_codes = [codes]
    element_ranges = None
    while True:
        first = np.flatnonzero(np.diff(codes, prepend=codes[:1] ^ np.uint64(1)))
        last = np.append(first[1:], len(codes))
        if element_ranges is None:
            element_ranges = first, last
        levels.append(_group_level(elements, first, last))
        level_codes.append(codes[first])
        if len(first) <= _TOP_GROUPS or len(levels) >= _MAXIMUM_LEVELS:
            break
        codes = codes >> np.uint64(3)
    del level_codes[0]

    sizes = [len(cells) for cells in level_codes]
    starts = np.cumsum([0, *sizes])
    total = int(starts[-1])
    first_child, child_count, first_element, last_element = np.zeros((4, total), dtype=np.int64)
    first_element[: sizes[0]], last_element[: sizes[0]] = element_ranges
    for level in range(1, len(levels)):
        parent = np.searchsorted(level_codes[level], level_codes[level - 1] >> np.uint64(3))
        counts = np.bincount(parent, minlength=sizes[level])
        groups = slice(starts[level], starts[level + 1])
        child_count[groups] = counts
        first_child[groups] = starts[level - 1] + np.cumsum(counts) - counts
    fields = (np.concatenate(values) for values in zip(*levels, strict=True))
    groups = _Groups(*fields, first_child, child_count, first_element, last_element)
    return groups, int(starts[-2])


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

    if planar:
        centre = np.column_stack((centre[:, :2], np.zeros(len(centre))))
    leaf_size = max(
        _minimum_distance(targets, centre, planar) / _LEAVES_PER_DISTANCE,
        float(np.max(np.ptp(centre, axis=0))) / _MAXIMUM_CELLS_PER_AXIS,
        np.finfo(float).tiny,
    )
    elements, codes = _sorted_by_cell(_Elements(centre, source, vortex), leaf_size)
    groups, top_first = _build_groups(elements, codes)
    return _tree_velocity(targets, groups, top_first, elements, float(acceptance), planar)
