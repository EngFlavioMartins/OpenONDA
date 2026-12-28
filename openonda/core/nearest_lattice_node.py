"""Nearest marked node of a uniform lattice, for every node, in linear time.

The squared Euclidean distance between lattice nodes is a sum over the axes, so the
nearest marked node is found one axis at a time: along z by two sweeps, then along y
and x by the lower envelope of parabolas (Felzenszwalb and Huttenlocher, 2012). All
distances are integers in units of the squared spacing, so the result is exact.

Among several marked nodes at the same distance the choice depends only on the
positions of the nodes relative to each other, not on the extent of the array. A
sub-box that contains every marked node therefore gives the same nearest node as the
whole lattice, which lets a caller restrict the transform to the nodes it reads.
"""

from __future__ import annotations

import numpy as np

from ._numba import cacheable_njit as njit

__all__ = ["nearest_marked_node"]


@njit(cache=True)
def _nearest_along_last_axis(marked: np.ndarray, nearest_k: np.ndarray) -> None:
    """Write to ``nearest_k`` the index k of the nearest marked node of each z line, or -1."""
    nx, ny, nz = marked.shape
    for i in range(nx):
        for j in range(ny):
            last = -1
            for k in range(nz):
                if marked[i, j, k]:
                    last = k
                nearest_k[i, j, k] = last
            following = -1
            for k in range(nz - 1, -1, -1):
                if marked[i, j, k]:
                    following = k
                previous = nearest_k[i, j, k]
                # The lower node wins a tie.
                if following >= 0 and (previous < 0 or following - k < k - previous):
                    nearest_k[i, j, k] = following


@njit(cache=True)
def _lower_envelope(
    cost: np.ndarray, count: int, vertex: np.ndarray, boundary: np.ndarray, argument: np.ndarray
) -> None:
    """Write to ``argument[q]`` the p that minimises ``(q - p)**2 + cost[p]``, or -1.

    A negative cost marks a p that offers no node.
    """
    last = -1
    for q in range(count):
        if cost[q] < 0:
            continue
        if last < 0:
            last = 0
            vertex[0] = q
            boundary[0] = -np.inf
            boundary[1] = np.inf
            continue
        # boundary[0] is -inf, so the search stops at the first parabola at the latest.
        while True:
            p = vertex[last]
            if q - p == 1:
                # Neighbouring nodes, the usual case inside a cloud, need no division.
                crossing = 0.5 * (cost[q] - cost[p] + q + p)
            else:
                crossing = ((cost[q] + q * q) - (cost[p] + p * p)) / (2.0 * (q - p))
            if crossing > boundary[last]:
                break
            last -= 1
        last += 1
        vertex[last] = q
        boundary[last] = crossing
        boundary[last + 1] = np.inf
    if last < 0:
        for q in range(count):
            argument[q] = -1
        return
    segment = 0
    for q in range(count):
        while boundary[segment + 1] < q:
            segment += 1
        argument[q] = vertex[segment]


@njit(cache=True)
def _nearest_marked_node(
    marked: np.ndarray, nearest_k: np.ndarray, nearest_j: np.ndarray, flat: np.ndarray
) -> None:
    """Write to ``flat`` the flat index of the marked node nearest to each node, or -1."""
    nx, ny, nz = marked.shape
    _nearest_along_last_axis(marked, nearest_k)

    longest = max(nx, ny)
    cost = np.empty(longest, dtype=np.int64)
    vertex = np.empty(longest, dtype=np.int64)
    boundary = np.empty(longest + 1, dtype=np.float64)
    argument = np.empty(longest, dtype=np.int64)

    for i in range(nx):
        for k in range(nz):
            for j in range(ny):
                along = nearest_k[i, j, k]
                cost[j] = -1 if along < 0 else (k - along) * (k - along)
            _lower_envelope(cost, ny, vertex, boundary, argument)
            for j in range(ny):
                nearest_j[i, j, k] = argument[j]

    # The x sweep reads lines that are far apart in memory. Gather one (x, z) plane
    # at a time into a buffer whose rows are those lines.
    plane_cost = np.empty((nz, nx), dtype=np.int64)
    plane_argument = np.empty((nz, nx), dtype=np.int64)
    for j in range(ny):
        for i in range(nx):
            for k in range(nz):
                across = nearest_j[i, j, k]
                if across < 0:
                    plane_cost[k, i] = -1
                else:
                    along = nearest_k[i, across, k]
                    plane_cost[k, i] = (j - across) * (j - across) + (k - along) * (k - along)
        for k in range(nz):
            _lower_envelope(plane_cost[k], nx, vertex, boundary, plane_argument[k])
        for i in range(nx):
            for k in range(nz):
                source = plane_argument[k, i]
                if source < 0:
                    flat[i, j, k] = -1
                else:
                    across = nearest_j[source, j, k]
                    flat[i, j, k] = (source * ny + across) * nz + nearest_k[source, across, k]


def nearest_marked_node(marked: np.ndarray) -> np.ndarray:
    """Return, for every node of a lattice, the nearest marked node.

    Parameters
    ----------
    marked : numpy.ndarray
        Boolean array of shape ``(nx, ny, nz)``.

    Returns
    -------
    numpy.ndarray
        Integer array of shape ``(nx, ny, nz)`` holding the index into
        ``marked.ravel()`` of the marked node nearest to each node, in the Euclidean
        distance of the node indices. A marked node holds its own index. Every entry
        is -1 when no node is marked.
    """
    marked = np.ascontiguousarray(marked, dtype=np.bool_)
    if marked.ndim != 3:
        raise ValueError("the marked nodes must form a three-dimensional array")
    # Four bytes per node hold the index on every lattice below 2**31 nodes.
    flat = np.empty(marked.shape, dtype=np.int32 if marked.size < 2**31 else np.int64)
    if marked.size == 0:
        return flat
    nearest_k = np.empty(marked.shape, dtype=np.int32)
    nearest_j = np.empty(marked.shape, dtype=np.int32)
    _nearest_marked_node(marked, nearest_k, nearest_j, flat)
    return flat
