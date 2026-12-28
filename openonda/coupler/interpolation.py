"""Reconstruction of the FVM velocity from cell values and gradients on an interpolation stencil."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from openonda.core._numba import cacheable_njit as njit

if TYPE_CHECKING:
    from scipy.spatial import cKDTree

    from .geometry import SolidBoundary

# Target rows per batch of the search along the walls, which holds a few arrays of rows by
# candidate cells at a time.
_ROW_CHUNK = 131072
# Distance in m below which a target lies on a cell centre and takes its value.
_ON_CELL_CENTRE = 1.0e-12


@njit(cache=True, fastmath=False)
def _sample_velocity(
    position: np.ndarray,
    cell_centre: np.ndarray,
    velocity: np.ndarray,
    gradient: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Blend the Taylor values of the stencil cells; a uniform velocity is kept exactly."""
    sampled = np.empty((len(position), 3))
    for row in range(len(position)):
        for component in range(3):
            reference = velocity[indices[row, 0], component]
            value = 0.0
            for neighbour in range(indices.shape[1]):
                weight = weights[row, neighbour]
                if weight == 0.0:
                    continue
                cell = indices[row, neighbour]
                increment = 0.0
                for axis in range(3):
                    increment += (position[row, axis] - cell_centre[cell, axis]) * gradient[
                        cell, axis, component
                    ]
                value += weight * (velocity[cell, component] - reference + increment)
            sampled[row, component] = reference + value
    return sampled


@dataclass(frozen=True)
class InterpolationStencil:
    """Cells and weights that give the FVM velocity at a fixed set of points.

    :meth:`FVMVelocityInterpolator.prepare` builds it once for a mesh; each evaluation
    uses the current FVM fields, including those of every coupling iteration.

    Attributes
    ----------
    position : numpy.ndarray
        Target points of shape ``(N, 3)`` in m.
    cell_centre : numpy.ndarray
        FVM cell centres of shape ``(M, 3)`` in m.
    indices : numpy.ndarray
        Stencil cells of each target, of shape ``(N, K)``.
    weights : numpy.ndarray
        Weights of the stencil cells, of shape ``(N, K)``; each row sums to one, and
        unused places have weight zero.
    """

    position: np.ndarray
    cell_centre: np.ndarray
    indices: np.ndarray
    weights: np.ndarray

    def sample(self, velocity: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        """Return the FVM velocity in m/s at the targets, of shape ``(N, 3)``.

        For cell ``k`` the Taylor value is ``u_k + (x_target - x_k) . grad(u)_k``; the
        values of the stencil cells are blended with the weights.

        Parameters
        ----------
        velocity : numpy.ndarray
            Cell-centred FVM velocity of shape ``(M, 3)`` in m/s.
        gradient : numpy.ndarray
            FVM velocity gradient ``d(u_j)/d(x_i)`` of shape ``(M, 3, 3)`` in 1/s.

        Raises
        ------
        ValueError
            If the fields do not have one row per FVM cell.
        """
        velocity = np.asarray(velocity, dtype=np.float64).reshape(-1, 3)
        gradient = np.asarray(gradient, dtype=np.float64).reshape(-1, 3, 3)
        if len(velocity) != len(self.cell_centre) or len(gradient) != len(self.cell_centre):
            raise ValueError("Velocity and gradient must have one row per FVM cell")
        return _sample_velocity(
            self.position, self.cell_centre, velocity, gradient, self.indices, self.weights
        )


def _plane_projection(points: np.ndarray) -> np.ndarray | None:
    """Return the projection on the plane or line that holds all points, ``None`` if in 3D."""
    relative = points - points.mean(axis=0)
    _, singular_values, basis = np.linalg.svd(relative, full_matrices=False)
    tolerance = max(relative.shape) * np.finfo(float).eps * singular_values.max(initial=0)
    resolved = basis[singular_values > tolerance]
    return None if len(resolved) == 3 else resolved.T @ resolved


def _inverse_square_weights(distance: np.ndarray) -> np.ndarray:
    """Return the normalized inverse-square weights of stencil cells at ``distance`` (m)."""
    weights = 1.0 / np.maximum(distance, _ON_CELL_CENTRE) ** 2
    on_centre = distance[:, 0] <= _ON_CELL_CENTRE
    weights[on_centre] = 0.0
    weights[on_centre, 0] = 1.0
    weights /= weights.sum(axis=1, keepdims=True)
    return weights


def _with_ties(radius: np.ndarray) -> np.ndarray:
    """Return the search radius in m that takes in all cells tied at ``radius`` (m)."""
    return radius + 64 * np.finfo(float).eps * np.maximum(1.0, radius)


class FVMVelocityInterpolator:
    """Second-order Taylor interpolation of the FVM velocity from the nearest cells.

    The Taylor values of the nearest cells are blended with inverse-square-distance
    weights. All cells tied at the last distance belong to the stencil, so the order of
    the cells selects no preferred direction. Exact cell gradients reproduce affine
    fields exactly. The vorticity transfer uses it for the reconstructed FVM velocity
    ``u_tilde^FVM`` on the faces of the lattice cubes.

    Parameters
    ----------
    cell_centre : numpy.ndarray
        FVM cell centres of shape ``(M, 3)`` in m.
    tree : scipy.spatial.cKDTree
        Search tree of ``cell_centre``, in the same order.
    neighbour_count : int, default=4
        Number of stencil cells without ties, at most ``M``.
    solid_boundary : SolidBoundary, optional
        Walls of the mesh. With them a stencil only holds cells that a straight line
        joins to the target without crossing a wall.
    """

    def __init__(
        self,
        cell_centre: np.ndarray,
        tree: cKDTree,
        neighbour_count: int = 4,
        *,
        solid_boundary: SolidBoundary | None = None,
    ) -> None:
        self._cell_centre = np.asarray(cell_centre, dtype=np.float64).reshape(-1, 3)
        self._tree = tree
        self._neighbour_count = min(max(int(neighbour_count), 1), len(self._cell_centre))
        self._solid_boundary = solid_boundary
        # Masks of the cell centres outside the walls, and of those already tested for it.
        self._in_fluid = np.ones(len(self._cell_centre), dtype=bool)
        self._is_tested = np.zeros(len(self._cell_centre), dtype=bool)
        self._centroid = self._cell_centre.mean(axis=0)
        self._projection = _plane_projection(self._cell_centre)

    def prepare(self, points: np.ndarray) -> InterpolationStencil:
        """Return the stencil of a set of points, valid while the mesh does not change.

        Parameters
        ----------
        points : numpy.ndarray
            Target points of shape ``(N, 3)`` in m; they are copied.

        Raises
        ------
        RuntimeError
            If no fluid cell can be reached from a point without crossing a wall.
        """
        points = np.array(points, dtype=np.float64).reshape(-1, 3)
        search_points = self._search_points(points)
        if self._solid_boundary is None:
            distance, cells = self._nearest_cells(search_points)
        else:
            distance, cells = self._nearest_cells_through_fluid(points, search_points)
        return InterpolationStencil(
            points, self._cell_centre, cells, _inverse_square_weights(distance)
        )

    def _search_points(self, points: np.ndarray) -> np.ndarray:
        """Return the points in the plane of the cell centres if these all lie in one.

        The offset normal to that plane is equal for all cells, so it must not enter the
        weights. The reconstruction still uses the original positions.
        """
        if self._projection is None:
            return points
        return self._centroid + (points - self._centroid) @ self._projection

    def _nearest_cells(self, search_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the distance in m and the index of the stencil cells of each point.

        Rows with fewer cells than the longest are filled with cell 0 at infinite distance.
        """
        count = self._neighbour_count
        # One more cell than needed shows whether a tie is cut off.
        query_count = min(count + 1, len(self._cell_centre))
        distance, cells = self._query(search_points, query_count)
        reach = _with_ties(distance[:, count - 1])
        tied = np.empty(0, dtype=np.int64)
        if query_count > count:
            tied = np.flatnonzero(
                (distance[:, count] <= reach) & (distance[:, 0] > _ON_CELL_CENTRE)
            )
        distance, cells = distance[:, :count], cells[:, :count]
        if not len(tied):
            return distance, cells
        shells = self._tree.query_ball_point(search_points[tied], r=reach[tied], workers=-1)
        extra = max(count, max(len(shell) for shell in shells)) - count
        distance = np.pad(distance, ((0, 0), (0, extra)), constant_values=np.inf)
        cells = np.pad(cells, ((0, 0), (0, extra)))
        for row, shell in zip(tied, shells, strict=True):
            cells[row, : len(shell)] = shell
            distance[row, : len(shell)] = np.linalg.norm(
                search_points[row] - self._cell_centre[shell], axis=1
            )
        return distance, cells

    def _nearest_cells_through_fluid(
        self, points: np.ndarray, search_points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return :meth:`_nearest_cells` among the cells that no wall hides from the point.

        The number of candidate cells doubles for the points whose stencil may continue
        beyond them.
        """
        cell_count = len(self._cell_centre)
        rows = np.arange(len(points))
        query_count = min(max(2 * self._neighbour_count, 8), cell_count)
        # Stencil entries: the row, the place in its stencil, the cell and its distance.
        entries: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        while len(rows):
            pending = []
            for start in range(0, len(rows), _ROW_CHUNK):
                chunk = rows[start : start + _ROW_CHUNK]
                distance, cells = self._query(search_points[chunk], query_count)
                offset = np.linalg.norm(points[chunk] - search_points[chunk], axis=1)
                reachable = self._reachable(points[chunk], cells, distance[:, -1] + offset)
                keep, incomplete = self._stencil_entries(distance, reachable)
                pending.append(chunk[incomplete])
                local, column = np.nonzero(keep)
                place = np.cumsum(keep, axis=1, dtype=np.int32)[local, column] - 1
                entries.append((chunk[local], place, cells[local, column], distance[local, column]))
            rows = np.concatenate(pending)
            query_count = min(2 * query_count, cell_count)
        width = max(
            (int(place.max()) + 1 for _, place, _, _ in entries if len(place)),
            default=self._neighbour_count,
        )
        distances = np.full((len(points), width), np.inf)
        indices = np.zeros((len(points), width), dtype=np.int32)
        for row, place, cells, distance in entries:
            distances[row, place] = distance
            indices[row, place] = cells
        return distances, indices

    def _reachable(self, points: np.ndarray, cells: np.ndarray, reach: np.ndarray) -> np.ndarray:
        """Return which candidate cells a straight line through the fluid joins to their point.

        ``reach`` is a distance in m of each point that takes in all its candidates. Without a
        solid that close no line needs a test.
        """
        walls = self._solid_boundary
        reachable = np.ones(cells.shape, dtype=bool)
        rows = np.flatnonzero(~walls.clear_of_solid(points, reach))
        if not len(rows):
            return reachable
        near = cells[rows]
        is_asked = np.zeros(len(self._cell_centre), dtype=bool)
        is_asked[near] = True
        asked = np.flatnonzero(is_asked & ~self._is_tested)
        self._in_fluid[asked] = ~walls.contains(self._cell_centre[asked])
        self._is_tested[asked] = True
        joined = self._in_fluid[near]
        targets = np.broadcast_to(points[rows, None, :], (*near.shape, 3))
        joined[joined] = ~walls.segments_cross_wall(
            self._cell_centre[near[joined]], targets[joined]
        )
        reachable[rows] = joined
        return reachable

    def _query(self, search_points: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the distance in m and the index of the ``count`` cells nearest to each point."""
        shape = (len(search_points), count)
        distance, cells = self._tree.query(search_points, k=count, workers=-1)
        return np.reshape(distance, shape), np.reshape(cells, shape).astype(np.int32)

    def _stencil_entries(
        self, distance: np.ndarray, reachable: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return which candidate cells form the stencil, and the rows that need more candidates.

        Rows hold the candidates in order of ``distance`` (m). A stencil reaches to the
        last of its first reachable cells and takes every reachable cell at that distance.
        A row that needs more candidates gets no entry.
        """
        count = self._neighbour_count
        complete = distance.shape[1] == len(self._cell_centre)
        order = np.cumsum(reachable, axis=1, dtype=np.int32)
        available = order[:, -1]
        if complete and np.any(available == 0):
            raise RuntimeError(
                "the interpolation stencil has no fluid cell reachable without crossing the wall"
            )
        last = np.argmax(reachable & (order == np.minimum(count, available)[:, None]), axis=1)
        reach = _with_ties(distance[np.arange(len(distance)), last])
        if complete:
            incomplete = np.zeros(len(distance), dtype=bool)
        else:
            incomplete = (available < count) | (distance[:, -1] <= reach)
        keep = reachable & (distance <= reach[:, None])
        keep[incomplete] = False
        return keep, incomplete


__all__ = ["FVMVelocityInterpolator", "InterpolationStencil"]
