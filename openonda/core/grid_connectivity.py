"""Connected regions of lattice nodes that walls separate."""

from __future__ import annotations

import numpy as np

from openonda.core._numba import cacheable_njit as njit


@njit(cache=True)
def connected_grid_components(
    magnitude: np.ndarray, groups: np.ndarray, links: np.ndarray
) -> np.ndarray:
    """Return the region of each lattice node, numbered in the order of its first node.

    Two neighbouring nodes belong to one region if both hold a strength, they are in one
    group and no wall crosses the link between them. The union-find needs one int32 for each
    node with strength besides the result.

    Parameters
    ----------
    magnitude : numpy.ndarray
        Strength magnitude of each node, of shape ``(nx, ny, nz)``. Nodes with zero get -1.
    groups : numpy.ndarray
        Integer group of each node.
    links : numpy.ndarray
        Links that a wall crosses: bit ``axis`` on the lower node of the link along that axis.
    """
    nx, ny, nz = magnitude.shape
    labels = np.full(magnitude.shape, -1, dtype=np.int32)
    active_count = 0
    for value in magnitude.flat:
        active_count += value > 0
    parents = np.arange(active_count, dtype=np.int32)
    node = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if not magnitude[i, j, k] > 0:
                    continue
                labels[i, j, k] = node
                for axis in range(3):
                    ni, nj, nk = i, j, k
                    if axis == 0:
                        ni -= 1
                    elif axis == 1:
                        nj -= 1
                    else:
                        nk -= 1
                    if ni < 0 or nj < 0 or nk < 0:
                        continue
                    neighbour = labels[ni, nj, nk]
                    if (
                        neighbour < 0
                        or links[ni, nj, nk] & (1 << axis)
                        or groups[ni, nj, nk] != groups[i, j, k]
                    ):
                        continue
                    first, second = node, neighbour
                    while parents[first] != first:
                        parents[first] = parents[parents[first]]
                        first = parents[first]
                    while parents[second] != second:
                        parents[second] = parents[parents[second]]
                        second = parents[second]
                    # Keeping the smaller root makes component labels follow the
                    # order of each component's first node.
                    if first < second:
                        parents[second] = first
                    else:
                        parents[first] = second
                node += 1

    for node in range(active_count):
        root = node
        while parents[root] != root:
            parents[root] = parents[parents[root]]
            root = parents[root]
        parents[node] = root
    component_count = 0
    for node in range(active_count):
        root = parents[node]
        if root == node:
            parents[node] = -component_count - 1
            component_count += 1
        else:
            parents[node] = parents[root]
    for index in range(labels.size):
        node = labels.flat[index]
        if node >= 0:
            labels.flat[index] = -parents[node] - 1
    return labels
