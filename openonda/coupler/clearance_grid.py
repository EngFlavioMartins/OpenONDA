"""Coarse grid of wall distances that classifies the points far from a wall."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.spatial import cKDTree

# Largest number of cells of a clearance grid, 17 bytes each.
_MAXIMUM_CELLS = 4_000_000
# Cells along each edge of the blocks that share a query for their side of the wall.
_BLOCK_CELLS = 4
# Open edges of a wall this close to the domain bounds, relative to their size, lie on them.
_ON_BOUNDS = 1.0e-9


def points_along_edges(edges: np.ndarray, spacing: float) -> np.ndarray:
    """Return points on straight edges, the ends included, at most ``spacing`` (m) apart.

    ``edges`` holds the two end points of each edge, of shape ``(E, 2, 3)``, in m.
    """
    if not len(edges):
        return np.empty((0, 3))
    lengths = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    pieces = np.maximum(np.ceil(lengths / spacing), 1).astype(np.int64)
    owner = np.repeat(np.arange(len(edges)), pieces + 1)
    first_point = np.cumsum(pieces + 1) - pieces - 1
    step = np.arange(len(owner)) - np.repeat(first_point, pieces + 1)
    fraction = (step / pieces[owner])[:, None]
    return edges[owner, 0] + fraction * (edges[owner, 1] - edges[owner, 0])


class ClearanceGrid:
    """Lower bounds of the wall distance on a coarse grid, filled where it is asked for.

    Each cell holds the signed wall distance ``d_c`` at its centre, or a lower bound of
    its magnitude with its sign. The distance is 1-Lipschitz, so every point of a cell of
    half diagonal ``r`` lies at least ``|d_c| - r`` from the wall. Where that bound is
    positive no wall passes through the cell, and its points are on the side of its centre.

    Beyond an open edge of the surface the sign of the distance can change without a
    wall in between. A surface whose open edges all lie on the domain bounds has no
    such region inside the domain. For any other surface the side is taken from the
    centre only where the nearest wall point of every point of the cell is away from
    the open edges.

    Parameters
    ----------
    distance : callable
        Signed wall distance in m of points inside the domain bounds.
    distance_nearby : callable
        The same distance where a cheap search finds it, and the flags of these points.
    lower_bound : callable
        Lower bound in m of the unsigned wall distance of points.
    bounds : numpy.ndarray
        Domain bounds (xmin, xmax, ymin, ymax, zmin, zmax) in m.
    open_edges : numpy.ndarray
        End points of the open edges of the surface, of shape ``(E, 2, 3)``, in m.
    cell_size : float
        Requested cell size in m; it grows to keep the number of cells bounded.

    Attributes
    ----------
    radius : float
        Half the diagonal of a cell in m.
    open_edges_on_bounds : bool
        Whether every open edge of the surface lies on the domain bounds.
    """

    def __init__(
        self,
        distance: Callable[[np.ndarray], np.ndarray],
        distance_nearby: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
        lower_bound: Callable[[np.ndarray], np.ndarray],
        bounds: np.ndarray,
        open_edges: np.ndarray,
        cell_size: float,
    ) -> None:
        self._evaluate_distance = distance
        self._distance_nearby = distance_nearby
        self._lower_bound = lower_bound
        lower, upper = bounds[::2], bounds[1::2]
        extent = upper - lower
        size = max(float(cell_size), float(np.cbrt(np.prod(extent) / _MAXIMUM_CELLS)))
        self._shape = np.maximum(np.ceil(extent / size), 1).astype(np.int64)
        self._lower = lower.copy()
        self._size = extent / self._shape
        self.radius = 0.5 * float(np.linalg.norm(self._size))
        count = int(np.prod(self._shape))
        self._distance = np.full(count, np.nan)
        self._same_side = np.zeros(count, dtype=bool)

        self._edge_spacing = 0.5 * float(cell_size)
        edge_points = points_along_edges(open_edges, self._edge_spacing)
        tolerance = _ON_BOUNDS * float(np.max(np.abs(bounds)))
        on_bounds = np.any(
            (np.abs(edge_points - lower) <= tolerance) | (np.abs(edge_points - upper) <= tolerance),
            axis=1,
        )
        self.open_edges_on_bounds = bool(np.all(on_bounds))
        self._edge_tree = None if self.open_edges_on_bounds else cKDTree(edge_points)

    def lookup(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the centre distance and the same-side flag of the cell of each point.

        The points must lie inside the domain bounds.
        """
        index = np.floor((points - self._lower) / self._size).astype(np.int64)
        np.clip(index, 0, self._shape - 1, out=index)
        cell = (index[:, 0] * self._shape[1] + index[:, 1]) * self._shape[2] + index[:, 2]
        unknown = np.isnan(self._distance[cell])
        if np.any(unknown):
            self._fill(np.unique(cell[unknown]))
        return self._distance[cell], self._same_side[cell]

    def _fill(self, cells: np.ndarray) -> None:
        """Set the centre distance and the same-side flag of the numbered cells."""
        index = np.column_stack(np.unravel_index(cells, tuple(self._shape)))
        centre = self._lower + (index + 0.5) * self._size
        if self._edge_tree is None:
            self._distance[cells] = self._bounded_distance(index, centre)
            self._same_side[cells] = True
            return
        distance = self._evaluate_distance(centre)
        self._distance[cells] = distance
        to_edge = self._edge_tree.query(centre)[0] - 0.5 * self._edge_spacing
        self._same_side[cells] = to_edge > np.abs(distance) + 2.0 * self.radius

    def _bounded_distance(self, index: np.ndarray, centre: np.ndarray) -> np.ndarray:
        """Return the signed distance of cell centres or, far from the wall, a bound of it.

        ``index`` holds the indices of the cells in the grid, one row for each centre.
        """
        distance, known = self._distance_nearby(centre)
        far = np.flatnonzero(~known)
        if len(far):
            bound = self._lower_bound(centre[far])
            order = np.argsort(-bound, kind="stable")
            far, bound = far[order], bound[order]
            # The side comes from one query for a block of cells, at its cell with the largest
            # bound. No wall lies within the bound of a centre, so one that close is on its side.
            block = np.ravel_multi_index(index[far].T // _BLOCK_CELLS, tuple(self._shape))
            _, first, member = np.unique(block, return_index=True, return_inverse=True)
            side = np.sign(self._evaluate_distance(centre[far[first]]))
            gap = np.linalg.norm(centre[far] - centre[far[first]][member], axis=1)
            same_side = gap < bound * (1.0 - 1.0e-9)
            distance[far[same_side]] = (side[member] * bound)[same_side]
            known[far[same_side]] = True
        rest = np.flatnonzero(~known)
        if len(rest):
            distance[rest] = self._evaluate_distance(centre[rest])
        return distance
