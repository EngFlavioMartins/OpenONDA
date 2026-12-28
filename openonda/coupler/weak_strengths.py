"""Removal of weak strengths from the transfer lattice, without moving any across a wall."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from openonda.core._numba import cacheable_njit as njit
from openonda.core.grid_connectivity import connected_grid_components

from .transfer_lattice import TransferLattice
from .vortex_moments import VortexMoments, correct_vortex_moments, strength_l1, vortex_moments


class WeakStrengthRemoval(NamedTuple):
    """Node strengths in m^3/s after the removal, and what the removal did.

    Attributes
    ----------
    strength : numpy.ndarray
        Strengths of the retained nodes with those of the removed ones moved onto them, zero
        on the others.
    corrected_strength : numpy.ndarray
        The same after the moment correction.
    moments : VortexMoments
        Moments the corrected strengths hold: those before the removal, less the fluid
        regions that were removed as a whole.
    uncorrected_region_count : int
        Fluid regions whose retained nodes cannot carry the correction; they keep all their
        strengths.
    uncorrected_region_l1 : float
        Sum of the strength magnitudes of these regions.
    """

    strength: np.ndarray
    corrected_strength: np.ndarray
    moments: VortexMoments
    uncorrected_region_count: int = 0
    uncorrected_region_l1: float = 0.0


def remove_weak_strengths(
    vortex_strength: np.ndarray, threshold: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the retained strengths and the removed part, both in m^3/s.

    A strength of magnitude ``|Gamma|`` above the threshold ``Gamma_tau`` is scaled by
    ``1 - (Gamma_tau/|Gamma|)^2``, so the removal sets in smoothly; weaker strengths are
    removed. ``threshold`` holds one value, or one per row.
    """
    magnitude = np.linalg.norm(vortex_strength, axis=1)
    threshold = np.broadcast_to(threshold, magnitude.shape)
    strong = magnitude > threshold
    scale = np.zeros_like(magnitude)
    scale[strong] = 1.0 - (threshold[strong] / magnitude[strong]) ** 2
    retained = vortex_strength * scale[:, None]
    return retained, vortex_strength - retained


@njit(cache=True)
def _neighbour(
    node: tuple[int, int, int], axis: int, step: int, labels: np.ndarray, links: np.ndarray
) -> tuple[int, int, int]:
    """Return the lattice neighbour of a node along an axis, or (-1, -1, -1).

    There is none beyond the edge of the lattice, across a wall-crossing link or in
    another region of ``labels``.
    """
    i = node[0] + (step if axis == 0 else 0)
    j = node[1] + (step if axis == 1 else 0)
    k = node[2] + (step if axis == 2 else 0)
    nx, ny, nz = labels.shape
    if i < 0 or j < 0 or k < 0 or i >= nx or j >= ny or k >= nz:
        return -1, -1, -1
    if labels[node] < 0 or labels[i, j, k] != labels[node]:
        return -1, -1, -1
    # A link is stored on the lower node of its edge.
    link = links[node] if step == 1 else links[i, j, k]
    if link & (1 << axis):
        return -1, -1, -1
    return i, j, k


@njit(cache=True)
def _nearest_retained_node(
    retained: np.ndarray, labels: np.ndarray, links: np.ndarray
) -> np.ndarray:
    """Return the flat index of the retained node nearest to each node, or -1.

    The distance is the number of lattice edges along a path that stays in the region of
    the node and crosses no wall. Among nodes at the same distance the first in lattice
    order is taken.
    """
    nx, ny, nz = retained.shape
    nearest = np.full(retained.size, -1, dtype=np.int64)
    queue = np.empty(retained.size, dtype=np.int64)
    last = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if retained[i, j, k] and labels[i, j, k] >= 0:
                    flat = (i * ny + j) * nz + k
                    nearest[flat] = flat
                    queue[last] = flat
                    last += 1
    first = 0
    while first < last:
        flat = queue[first]
        first += 1
        node = (flat // (ny * nz), (flat // nz) % ny, flat % nz)
        for axis in range(3):
            for step in (1, -1):
                i, j, k = _neighbour(node, axis, step, labels, links)
                if i < 0:
                    continue
                neighbour = (i * ny + j) * nz + k
                if nearest[neighbour] < 0:
                    nearest[neighbour] = nearest[flat]
                    queue[last] = neighbour
                    last += 1
    return nearest


@njit(cache=True)
def _move_removed_strength(
    removed: np.ndarray,
    output: np.ndarray,
    retained: np.ndarray,
    nearest: np.ndarray,
    labels: np.ndarray,
    links: np.ndarray,
) -> None:
    """Add each removed strength to its retained neighbours in equal parts, or to ``nearest``."""
    nx, ny, nz = retained.shape
    receivers = np.empty((6, 3), dtype=np.int64)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                strength = removed[i, j, k]
                if strength[0] == 0.0 and strength[1] == 0.0 and strength[2] == 0.0:
                    continue
                count = 0
                for axis in range(3):
                    for step in (1, -1):
                        ni, nj, nk = _neighbour((i, j, k), axis, step, labels, links)
                        if ni >= 0 and retained[ni, nj, nk]:
                            receivers[count] = (ni, nj, nk)
                            count += 1
                if count == 0:
                    flat = nearest[(i * ny + j) * nz + k]
                    if flat < 0:
                        continue
                    receivers[0] = (flat // (ny * nz), (flat // nz) % ny, flat % nz)
                    count = 1
                for ni, nj, nk in receivers[:count]:
                    for component in range(3):
                        output[ni, nj, nk, component] += strength[component] / count


def redistribute_removed_strength(
    removed_vortex_strength: np.ndarray,
    retained_vortex_strength: np.ndarray,
    shape: tuple[int, int, int],
    *,
    labels: np.ndarray | None = None,
    wall_crossing_links: np.ndarray | None = None,
    near_wall: np.ndarray | None = None,
) -> np.ndarray:
    """Return the retained strengths with the removed ones moved onto them, never across a wall.

    A removed strength goes in equal parts to the retained neighbours along the lattice
    axes. Without one it goes to the nearest retained node of its region, so that the
    region keeps its total: a dropped strength would come back through the moment
    correction as a smooth field over the whole region, wall layer included.

    Parameters
    ----------
    removed_vortex_strength, retained_vortex_strength : numpy.ndarray
        Strengths in m^3/s of the lattice nodes, shape ``(n, 3)``, see
        :func:`remove_weak_strengths`.
    shape : tuple[int, int, int]
        Nodes per axis of the lattice, whose edges are not periodic.
    labels : numpy.ndarray, optional
        Fluid region of each node, of shape ``shape``; negative on nodes without strength.
        The strength of a region without a retained node is lost.
    wall_crossing_links : numpy.ndarray, optional
        Lattice links that cross a wall, one bit per axis, of shape ``shape``.
    near_wall : numpy.ndarray, optional
        Mask of the nodes next to a wall. A strength that has no retained neighbour stays
        on its side of the boundary of this layer if that side holds a retained node, so
        that the outer flow adds no circulation to the wall layer.
    """
    removed = np.ascontiguousarray(removed_vortex_strength).reshape(*shape, 3)
    output = np.array(retained_vortex_strength).reshape(*shape, 3)
    if not np.any(removed):
        return output.reshape(-1, 3)
    retained = np.any(output != 0.0, axis=-1)
    if labels is None:
        labels = np.zeros(shape, dtype=np.int32)
    if wall_crossing_links is None:
        wall_crossing_links = np.zeros(shape, dtype=np.uint8)
    nearest = _nearest_retained_node(retained, labels, wall_crossing_links)
    if near_wall is not None:
        sides = np.where(labels < 0, -1, 2 * labels + near_wall.reshape(shape))
        same_side = _nearest_retained_node(
            retained, sides.astype(labels.dtype), wall_crossing_links
        )
        nearest = np.where(same_side >= 0, same_side, nearest)
    _move_removed_strength(removed, output, retained, nearest, labels, wall_crossing_links)
    return output.reshape(-1, 3)


def _regions(labels: np.ndarray) -> list[np.ndarray]:
    """Return the flat nodes of each fluid region, whose nodes share a label of zero or more."""
    labels = labels.reshape(-1)
    nodes = np.flatnonzero(labels >= 0)
    if not len(nodes):
        return []
    nodes = nodes[np.argsort(labels[nodes], kind="stable")]
    return np.split(nodes, np.flatnonzero(np.diff(labels[nodes])) + 1)


def _corrected(
    lattice: TransferLattice, nodes: np.ndarray, strength: np.ndarray, moments: VortexMoments
) -> np.ndarray:
    """Return the strengths of some nodes after the moment correction."""
    volume = np.full(len(nodes), lattice.particle_volume)
    return correct_vortex_moments(lattice.positions[nodes], strength, moments, volume)


def _correct_regions(
    lattice: TransferLattice, original: np.ndarray, moved: np.ndarray, labels: np.ndarray
) -> WeakStrengthRemoval:
    """Apply the moment correction to each fluid region by itself.

    ``original`` holds the node strengths before the removal and ``moved`` those after it.
    A region without a retained node disappears. One whose retained nodes cannot carry the
    correction keeps its strengths from before the removal, since a threshold cannot
    justify moving strength into another fluid region.
    """
    strength = moved.copy()
    corrected = moved.copy()
    dropped = VortexMoments.zero()
    count, l1 = 0, 0.0
    for region in _regions(labels):
        retained = region[np.linalg.norm(moved[region], axis=1) > 0.0]
        moments = vortex_moments(lattice.positions[region], original[region])
        if not len(retained):
            dropped = dropped + moments
            continue
        try:
            corrected[retained] = _corrected(lattice, retained, moved[retained], moments)
        except (ValueError, np.linalg.LinAlgError):
            strength[region] = corrected[region] = original[region]
            count += 1
            l1 += strength_l1(original[region])
    moments = vortex_moments(lattice.positions, original) - dropped
    return WeakStrengthRemoval(strength, corrected, moments, count, l1)


def remove_weak_node_strengths(
    lattice: TransferLattice, node_strength: np.ndarray, threshold: np.ndarray
) -> WeakStrengthRemoval:
    """Remove the weak node strengths and restore the total strength and the linear impulse.

    Next to walls each connected fluid region keeps its own moments.

    Parameters
    ----------
    lattice : TransferLattice
        Transfer lattice.
    node_strength : numpy.ndarray
        Node strengths in m^3/s, zero in the solid, shape ``(n, 3)``.
    threshold : numpy.ndarray
        Strength threshold of each node in m^3/s.
    """
    labels = None
    if lattice.wall_crossing_links is not None:
        labels = connected_grid_components(
            np.linalg.norm(node_strength, axis=1).reshape(lattice.box.shape),
            np.zeros(lattice.box.shape, dtype=np.int8),
            lattice.wall_crossing_links,
        )
    retained, removed = remove_weak_strengths(node_strength, threshold)
    moved = redistribute_removed_strength(
        removed,
        retained,
        lattice.box.shape,
        labels=labels,
        wall_crossing_links=lattice.wall_crossing_links,
        near_wall=lattice.near_wall,
    )
    if labels is not None:
        return _correct_regions(lattice, node_strength, moved, labels)
    moments = vortex_moments(lattice.positions, node_strength)
    nodes = np.flatnonzero(np.linalg.norm(moved, axis=1) > 0.0)
    corrected = moved.copy()
    if len(nodes) > 1:
        corrected[nodes] = _corrected(lattice, nodes, moved[nodes], moments)
    return WeakStrengthRemoval(moved, corrected, moments)


__all__ = [
    "WeakStrengthRemoval",
    "redistribute_removed_strength",
    "remove_weak_node_strengths",
    "remove_weak_strengths",
]
