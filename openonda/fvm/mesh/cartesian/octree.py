# SPDX-License-Identifier: GPL-3.0-or-later
"""Octree of the Cartesian mesher, refined by the rules of cfMesh.

The leaves lie on the integer lattice of the finest cells. They are kept in
Morton order, so that each leaf covers a range of consecutive Morton codes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

from numba import prange
import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..triangulated_surface import SurfaceBounds

# Three lattice coordinates of a node, at most 2**MAX_LEVEL each, fit into one int64.
MAX_LEVEL = 20

# Kinds of leaves: outside the fluid, a cell of the mesh, and one that a surface crosses.
OUTSIDE, FLUID, SURFACE = 0, 1, 2

# Lower corner of each child of a leaf in units of its width, x fastest.
CHILD_CORNERS = (np.arange(8)[:, np.newaxis] >> np.arange(3)) & 1

# Returns the kinds of boxes that are given by their lower and upper corners in m.
LeafClassifier = Callable[[np.ndarray, np.ndarray], np.ndarray]

_ROUND_OFF = 1.0e-15


class LeafTree(NamedTuple):
    """Leaves of an octree on the lattice of its finest cells.

    Attributes
    ----------
    origin : numpy.ndarray
        Lower corner of the root cube in m.
    size : float
        Edge length of the finest cells in m.
    max_level : int
        Level of the finest cells; the root cube has level 0.
    leaves : numpy.ndarray
        Rows ``(x, y, z, width, level, kind)`` in Morton order: lower corner and
        edge length in finest cells, level and kind.
    codes : numpy.ndarray
        Morton codes of the lower corners.
    """

    origin: np.ndarray
    size: float
    max_level: int
    leaves: np.ndarray
    codes: np.ndarray

    @classmethod
    def of(cls, leaves: np.ndarray, origin: np.ndarray, size: float, max_level: int) -> LeafTree:
        """Return the tree of leaves that are in Morton order."""
        return cls(np.asarray(origin, float), size, max_level, leaves, _morton_codes(leaves))


@njit(cache=True)
def _spread(value: int) -> int:
    """Return a number below 2**21 with two zero bits put after each of its bits."""
    value = (value | value << 32) & 0x1F00000000FFFF
    value = (value | value << 16) & 0x1F0000FF0000FF
    value = (value | value << 8) & 0x100F00F00F00F00F
    value = (value | value << 4) & 0x10C30C30C30C30C3
    return (value | value << 2) & 0x1249249249249249


@njit(cache=True)
def morton_code(x: int, y: int, z: int) -> int:
    """Return the place of a finest cell in the order in which an octree visits its cells."""
    return _spread(x) | _spread(y) << 1 | _spread(z) << 2


@njit(cache=True)
def _morton_codes(leaves: np.ndarray) -> np.ndarray:
    """Return the Morton codes of the lower corners of leaves."""
    codes = np.empty(len(leaves), dtype=np.int64)
    for leaf in range(len(leaves)):
        codes[leaf] = morton_code(leaves[leaf, 0], leaves[leaf, 1], leaves[leaf, 2])
    return codes


@njit(cache=True)
def leaf_at(tree: LeafTree, x: int, y: int, z: int) -> int:
    """Return the leaf that holds a finest cell, -1 outside the root cube."""
    if min(x, y, z) < 0 or max(x, y, z) >= 1 << tree.max_level:
        return -1
    return np.searchsorted(tree.codes, morton_code(x, y, z), side="right") - 1


@njit(cache=True)
def _neighbours(tree: LeafTree, leaf: int) -> np.ndarray:
    """Return the leaves of the same or a coarser level at the sides, edges and corners of one."""
    x, y, z, width, level = tree.leaves[leaf, :5]
    found = np.empty(26, dtype=np.int64)
    n_found = 0
    for step in range(27):
        dx, dy, dz = step % 3 - 1, step // 3 % 3 - 1, step // 9 - 1
        near = leaf_at(tree, x + dx * width, y + dy * width, z + dz * width)
        if near >= 0 and near != leaf and tree.leaves[near, 4] <= level:
            found[n_found] = near
            n_found += 1
    return found[:n_found]


# Choice of leaves. Threads that mark the same leaf write the same value.
@njit(cache=True, parallel=True)
def _too_coarse(tree: LeafTree) -> np.ndarray:
    """Return which leaves are more than one level coarser than a neighbour."""
    marked = np.zeros(len(tree.leaves), dtype=np.bool_)
    for leaf in prange(len(tree.leaves)):
        for near in _neighbours(tree, leaf):
            if tree.leaves[near, 4] + 1 < tree.leaves[leaf, 4]:
                marked[near] = True
    return marked


@njit(cache=True, parallel=True)
def _coarser_at_surface(tree: LeafTree) -> np.ndarray:
    """Return which leaves are coarser than a neighbour that a surface crosses."""
    level, kind = tree.leaves[:, 4], tree.leaves[:, 5]
    marked = np.zeros(len(tree.leaves), dtype=np.bool_)
    for leaf in prange(len(tree.leaves)):
        if kind[leaf] == SURFACE:
            for near in _neighbours(tree, leaf):
                if kind[near] != OUTSIDE and level[near] != level[leaf]:
                    marked[near] = True
    return marked


@njit(cache=True, parallel=True)
def _with_layer(tree: LeafTree, selected: np.ndarray) -> np.ndarray:
    """Return ``selected`` with all leaves that touch a selected one, finer ones too."""
    marked = selected.copy()
    for leaf in prange(len(tree.leaves)):
        for near in _neighbours(tree, leaf):
            if selected[near]:
                marked[leaf] = True
            if selected[leaf]:
                marked[near] = True
    return marked


@njit(cache=True)
def _with_coarser(tree: LeafTree, selected: np.ndarray) -> np.ndarray:
    """Return ``selected`` with the coarser neighbours of selected leaves, their own, and so on.

    Splitting all of them keeps neighbours within one level.
    """
    marked = selected.copy()
    front = list(np.flatnonzero(marked))
    while len(front) > 0:
        leaf = front.pop()
        for near in _neighbours(tree, leaf):
            if tree.leaves[near, 4] < tree.leaves[leaf, 4] and not marked[near]:
                marked[near] = True
                front.append(near)
    return marked


def halvings_below(size: float, requested: float) -> int:
    """Return how often a cell size is halved until it does not exceed a requested size.

    A size that exceeds the requested one by round-off only is not halved.
    """
    level = 0
    while size / 2**level > requested * (1.0 + _ROUND_OFF):
        level += 1
    return level


def halvings_strictly_below(size: float, requested: float) -> int:
    """Return how often a cell size is halved until it is smaller than a requested size."""
    level = 0
    while requested <= size * (1.0 + _ROUND_OFF):
        level += 1
        size /= 2.0
    return level


def halvings_in_box(size: float, requested: float, is_exact: bool) -> int:
    """Return how often the background size is halved for the cells of a refinement box.

    The cells are smaller than requested, as in cfMesh, unless sizes are exact.
    """
    halvings = halvings_below if is_exact else halvings_strictly_below
    return halvings(size, requested)


class Octree:
    """Octree whose leaves are split step by step.

    Parameters
    ----------
    origin : numpy.ndarray
        Lower corner of the root cube in m.
    size : float
        Edge length of the root cube in m.
    max_level : int
        Level of the finest cells.
    classify : callable
        Returns the kinds of new leaves from their lower and upper corners in m.
    first_level : callable
        Returns, from the same corners and the levels, the level to which each
        leaf is split at the start, -1 for a leaf that stays outside the fluid.

    Attributes
    ----------
    tree : LeafTree
        The present leaves.
    """

    def __init__(
        self,
        origin: np.ndarray,
        size: float,
        max_level: int,
        classify: LeafClassifier,
        first_level: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    ) -> None:
        self._classify = classify
        root = np.array([[0, 0, 0, 2**max_level, 0, OUTSIDE]], dtype=np.int64)
        self.tree = LeafTree.of(root, origin, size / 2**max_level, max_level)
        is_new = np.ones(1, dtype=bool)
        while is_new.any():
            level = self.leaves[is_new, 4]
            target = first_level(*self.corners(self.leaves[is_new]), level)
            is_split, is_done = np.zeros((2, len(is_new)), dtype=bool)
            is_split[is_new], is_done[is_new] = level < target, (target >= 0) & (target <= level)
            self.leaves[is_done, 5] = classify(*self.corners(self.leaves[is_done]))
            is_new = self._split(is_split)

    @property
    def leaves(self) -> np.ndarray:
        """Rows ``(x, y, z, width, level, kind)`` of the leaves in Morton order."""
        return self.tree.leaves

    def corners(self, leaves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the lower and upper corners in m of some leaves."""
        origin, size = self.tree.origin, self.tree.size
        return origin + size * leaves[:, :3], origin + size * (leaves[:, :3] + leaves[:, 3:4])

    def _split(self, is_split: np.ndarray) -> np.ndarray:
        """Replace leaves by their eight children, which are outside; return the children's mask."""
        parents = self.leaves[is_split]
        half = parents[:, 3] // 2
        if np.any(half < 1):
            raise ValueError("The refinement goes beyond the finest level of the octree")
        children = np.full((len(parents), 8, 6), OUTSIDE, dtype=np.int64)
        children[:, :, :3] = parents[:, np.newaxis, :3] + CHILD_CORNERS * half[:, None, None]
        children[:, :, 3] = half[:, np.newaxis]
        children[:, :, 4] = parents[:, np.newaxis, 4] + 1
        is_child = np.repeat(is_split, np.where(is_split, 8, 1))
        leaves = np.empty((len(is_child), 6), dtype=np.int64)
        leaves[is_child] = children.reshape(-1, 6)
        leaves[~is_child] = self.leaves[~is_split]
        self.tree = self.tree._replace(leaves=leaves, codes=_morton_codes(leaves))
        return is_child

    def refine(self, selected: np.ndarray, *, with_layer: bool = False) -> int:
        """Split the leaves in a mask and the coarser leaves around them.

        Parameters
        ----------
        selected : numpy.ndarray
            Mask of the leaves.
        with_layer : bool, default=False
            Whether to split all leaves that touch the selected ones too.

        Returns
        -------
        int
            Number of selected leaves.
        """
        n_selected = int(np.count_nonzero(selected))
        if n_selected:
            if with_layer:
                selected = _with_layer(self.tree, selected)
            is_new = self._split(_with_coarser(self.tree, selected))
            self.leaves[is_new, 5] = self._classify(*self.corners(self.leaves[is_new]))
        return n_selected

    def balance(self) -> None:
        """Split leaves until neighbours at sides, edges and corners are within one level."""
        while self.refine(_too_coarse(self.tree)):
            pass

    def refine_boxes(self, boxes: Sequence[SurfaceBounds], levels: Sequence[int]) -> None:
        """Split the leaves that meet a box, outside ones excepted, down to the level of the box."""
        margin = _ROUND_OFF * self.tree.size * 2**self.tree.max_level
        is_refined = True
        while is_refined:
            lower, upper = self.corners(self.leaves)
            lower, upper = lower - margin, upper + margin
            selected = np.zeros(len(self.leaves), dtype=bool)
            for box, level in zip(boxes, levels, strict=True):
                selected |= (
                    (self.leaves[:, 4] < level)
                    & np.all(lower <= box[1::2], axis=1)
                    & np.all(upper >= box[::2], axis=1)
                )
            is_refined = self.refine(selected & (self.leaves[:, 5] != OUTSIDE)) > 0

    def refine_at_surface(self) -> int:
        """Split the leaves that are coarser than a surface leaf beside them; return their number."""
        return self.refine(_coarser_at_surface(self.tree))
