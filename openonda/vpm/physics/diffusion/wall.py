"""Solid bodies on the diffusion lattice.

:class:`BodyWall` marks the lattice nodes inside a body and the lattice links that cross its
wall, from the queries that the coupler installs, and restores on the fluid side the strength
that the M4' kernel deposits behind a wall.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from openonda.core.cleanup import on_failure
from openonda.core.grid_connectivity import connected_grid_components
from openonda.core.m4_kernel import m4_prime

if TYPE_CHECKING:
    from .lattice import DiffusionLattice

# Nodes per axis of the lattice blocks that are tested for nearby solid as a whole.
_QUERY_BLOCK = 4
# Nodes per call of a body query
_QUERY_CHUNK = 65_536
# Spacings added to every clearance: it covers the storage precision of the coordinates.
_CLEAR_SLACK = 0.01


@dataclass(frozen=True)
class _LatticeWalls:
    """Solid nodes and wall links of one active grid of the lattice.

    ``origin`` in m has the f32 precision of the device; bit ``d`` of ``links`` marks the
    link from a node to its next neighbour along axis ``d`` that crosses a wall.
    """

    origin: np.ndarray
    spacing: float
    slab: tuple[float, float] | None
    solid: np.ndarray
    links: np.ndarray

    def is_grid(
        self,
        origin: np.ndarray,
        spacing: float,
        shape: tuple[int, int, int],
        slab: tuple[float, float] | None,
    ) -> bool:
        """Return whether this is the geometry of the given grid."""
        return (
            self.spacing == spacing
            and self.slab == slab
            and self.solid.shape == shape
            and np.array_equal(self.origin, origin)
        )

    def matching_nodes(
        self, origin: np.ndarray, shape: tuple[int, int, int], dtype: type
    ) -> list[np.ndarray]:
        """Return, per axis, the node of this grid at each node of another one, or -1.

        Nodes match when their coordinates are equal in the precision ``dtype``.
        """
        matches = []
        for axis, count in enumerate(shape):
            old = _axis_nodes(self.origin[axis], self.spacing, self.solid.shape[axis])
            new = _axis_nodes(origin[axis], self.spacing, count)
            old, new = old.astype(dtype), new.astype(dtype)
            place = np.minimum(np.searchsorted(old, new), len(old) - 1)
            matches.append(np.where(old[place] == new, place, -1))
        return matches


def _axis_nodes(origin: np.float32, spacing: float, count: int) -> np.ndarray:
    """Return the coordinates in m of the nodes along one axis."""
    return origin + np.arange(count, dtype=np.int64) * spacing


class BodyWall:
    """The body of a diffusion lattice: classifier callbacks, cached masks and wall links."""

    def __init__(self, lattice: DiffusionLattice) -> None:
        self.lattice = lattice
        # Body-aware diffusion is enabled by the first configure_body_classifier call.
        self.active: bool = False
        self.classifier: Callable[[np.ndarray], np.ndarray] | None = None
        self.segment_classifier: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
        self.clear_of_solid: Callable[[np.ndarray, float], np.ndarray] | None = None
        self.query_bounds: np.ndarray | None = None
        # Walls on the latest active grid, and whether the device grids hold them
        self._walls: _LatticeWalls | None = None
        self.uploaded: bool = False

    def configure_body_classifier(
        self,
        contains_interior: Callable[[np.ndarray], np.ndarray],
        *,
        query_bounds: np.ndarray | None = None,
        segments_cross_wall: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        clear_of_solid: Callable[[np.ndarray, float], np.ndarray] | None = None,
    ) -> None:
        """Install the queries of a body that stays in place until the next call.

        Parameters
        ----------
        contains_interior : callable
            Return a flag for each point, shape ``(n, 3)`` in m, strictly inside the solid.
        query_bounds : numpy.ndarray or None, default=None
            Bounds ``(xmin, xmax, ymin, ymax, zmin, zmax)`` of the body in m. Particles more
            than two spacings outside need no wall correction.
        segments_cross_wall : callable or None, default=None
            Return a flag for each segment, given start and end points, that crosses a wall.
        clear_of_solid : callable or None, default=None
            Return a flag for each point with no solid within a distance in m. The nodes and
            particles it rules out are not queried one by one.
        """
        if query_bounds is not None:
            query_bounds = np.array(query_bounds, dtype=np.float64).reshape(6)
            if not np.all(query_bounds[1::2] > query_bounds[::2]):
                raise ValueError("body query bounds must be increasing")
        self.classifier = contains_interior
        self.segment_classifier = segments_cross_wall
        self.clear_of_solid = clear_of_solid
        self.query_bounds = query_bounds
        self.active = True
        self._forget_walls()

    def _forget_walls(self, _error: BaseException | None = None) -> None:
        """Drop the walls of the latest grid, whose body has changed or whose query failed."""
        self._walls = None
        self.uploaded = False

    @property
    def solid_nodes(self) -> np.ndarray | None:
        """Flags of the nodes of the latest active grid inside the body."""
        return None if self._walls is None else self._walls.solid

    def prepare_mask(
        self, grid_min: np.ndarray, particle_spacing: float, nx: int, ny: int, nz: int
    ) -> None:
        """Fill the body mask and wall links of the lattice for one active grid.

        The body stays in place between two configurations, so nodes at the coordinates of
        the previous grid keep their flags.
        """
        lattice = self.lattice
        if not self.active or lattice.body_mask_grid is None:
            return
        origin = np.array(grid_min, dtype=np.float32).reshape(3)
        spacing, shape, slab = float(particle_spacing), (nx, ny, nz), lattice.slip_slab_bounds
        with on_failure(self._forget_walls):
            walls = self._walls
            if walls is None or not walls.is_grid(origin, spacing, shape, slab):
                self.uploaded = False
                if walls is not None and (walls.spacing, walls.slab) != (spacing, slab):
                    walls = None
                self._walls = walls = self._query_walls(origin, spacing, shape, slab, walls)
            if not self.uploaded:
                for grid, values in (
                    (lattice.body_mask_grid, walls.solid),
                    (lattice.body_link_grid, walls.links),
                ):
                    grid.fill(0)
                    lattice.upload_active_grid(grid, values, skip_zeros=True)
                self.uploaded = True

    def _query_walls(
        self,
        origin: np.ndarray,
        spacing: float,
        shape: tuple[int, int, int],
        slab: tuple[float, float] | None,
        previous: _LatticeWalls | None,
    ) -> _LatticeWalls:
        """Query the solid nodes and wall links of a grid, apart from those already known."""
        solid = np.zeros(shape, dtype=bool)
        links = np.zeros(shape, dtype=np.int32)
        axes = [_axis_nodes(origin[d], spacing, n) for d, n in enumerate(shape)]
        known: list[np.ndarray] | None = None
        if previous is not None:
            known = previous.matching_nodes(origin, shape, np.float32)
        for nodes in self._nodes_near_solid(origin, spacing, shape):
            if previous is not None and known is not None:
                old = np.column_stack([known[d][nodes[:, d]] for d in range(3)])
                found = np.all(old >= 0, axis=1)
                solid[tuple(nodes[found].T)] = previous.solid[tuple(old[found].T)]
                nodes = nodes[~found]
            points = np.column_stack([axes[d][nodes[:, d]] for d in range(3)])
            solid[tuple(nodes.T)] = self.interior_at_particles(points.astype(np.float32))
        if self.segment_classifier is None:
            return _LatticeWalls(origin, spacing, slab, solid, links)

        if previous is not None:
            # A link starts at the unrounded node, so it needs the same f64 coordinates.
            known = previous.matching_nodes(origin, shape, np.float64)
        for nodes in self._nodes_near_solid(origin, spacing, shape):
            nodes = nodes[~solid[tuple(nodes.T)]]
            for axis in range(3):
                inner = nodes[nodes[:, axis] + 1 < shape[axis]]
                inner = inner[~solid[tuple(_next_nodes(inner, axis).T)]]
                if previous is not None and known is not None:
                    old = np.column_stack([known[d][inner[:, d]] for d in range(3)])
                    found = np.flatnonzero(
                        np.all(old >= 0, axis=1) & (old[:, axis] + 1 < previous.solid.shape[axis])
                    )
                    # The previous grid holds no crossing for a link with a solid end.
                    ends = (old[found], _next_nodes(old[found], axis))
                    found = found[~np.any([previous.solid[tuple(end.T)] for end in ends], axis=0)]
                    links[tuple(inner[found].T)] |= previous.links[tuple(old[found].T)] & (
                        1 << axis
                    )
                    inner = np.delete(inner, found, axis=0)
                starts = np.column_stack([axes[d][inner[:, d]] for d in range(3)])
                stops = starts.copy()
                stops[:, axis] += spacing
                links[tuple(inner.T)] |= (
                    self.segments_cross_wall(starts, stops).astype(np.int32) << axis
                )
        return _LatticeWalls(origin, spacing, slab, solid, links)

    def _clear_of_solid(self, points: np.ndarray, distance: float) -> np.ndarray:
        """Flag the points known to have no solid within ``distance`` (m) along a folded path."""
        if self.clear_of_solid is None:
            return np.zeros(len(points), dtype=bool)
        # The mirror map of the slip planes never lengthens a path.
        return np.asarray(self.clear_of_solid(self.fold_slab_exterior_z(points), distance))

    def _nodes_near_solid(
        self, origin: np.ndarray, spacing: float, shape: tuple[int, int, int]
    ) -> Iterator[np.ndarray]:
        """Yield the indices, of shape ``(n, 3)``, of the nodes that may touch solid or a wall link.

        A block of nodes is left out when no solid lies within its half diagonal plus one
        spacing of its centre: its nodes are fluid and no wall crosses their links.
        """
        size = _QUERY_BLOCK
        counts = tuple(-(-n // size) for n in shape)
        blocks = size * np.column_stack(np.unravel_index(np.arange(np.prod(counts)), counts))
        centres = origin + spacing * (blocks + 0.5 * (size - 1))
        reach = (0.5 * (size - 1) * np.sqrt(3.0) + 1.0 + _CLEAR_SLACK) * spacing
        blocks = blocks[~self._clear_of_solid(centres, reach)]
        offsets = np.stack(np.meshgrid(*([np.arange(size)] * 3), indexing="ij"), axis=-1)
        per_chunk = max(_QUERY_CHUNK // size**3, 1)
        for start in range(0, len(blocks), per_chunk):
            nodes = blocks[start : start + per_chunk, None, :] + offsets.reshape(1, -1, 3)
            nodes = nodes.reshape(-1, 3)
            yield nodes[np.all(nodes < shape, axis=1)]

    def segments_cross_wall(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Test visibility on the physical wall, including reflected slab paths."""
        starts = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
        ends = np.asarray(ends, dtype=np.float64).reshape(-1, 3)
        classifier = self.segment_classifier
        if classifier is None:
            return np.zeros(len(starts), dtype=bool)

        def query(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            result = np.asarray(classifier(a, b), dtype=bool).reshape(-1)
            if len(result) != len(a):
                raise RuntimeError("body segment classifier must return one flag per segment")
            return result

        slab = self.lattice.slip_slab_bounds
        if slab is None or len(starts) == 0:
            return query(starts, ends)
        lower, upper = slab
        length = upper - lower
        # Splitting at mirror planes preserves the kink of the folded path.
        zmin = min(starts[:, 2].min(), ends[:, 2].min())
        zmax = max(starts[:, 2].max(), ends[:, 2].max())
        planes = lower + length * np.arange(
            int(np.floor((zmin - lower) / length)),
            int(np.ceil((zmax - lower) / length)) + 1,
        )
        delta = ends - starts
        fractions = np.ones((len(starts), len(planes) + 2))
        fractions[:, 0] = 0.0
        moving = np.abs(delta[:, 2]) > 0.0
        fractions[moving, 1:-1] = np.clip(
            (planes[None, :] - starts[moving, 2, None]) / delta[moving, 2, None],
            0,
            1,
        )
        fractions.sort(axis=1)
        result = np.zeros(len(starts), dtype=bool)
        for index in range(fractions.shape[1] - 1):
            rows = (fractions[:, index + 1] > fractions[:, index]) & ~result
            if not np.any(rows):
                continue
            a = starts[rows] + fractions[rows, index, None] * delta[rows]
            b = starts[rows] + fractions[rows, index + 1, None] * delta[rows]
            result[rows] |= query(self.fold_slab_exterior_z(a), self.fold_slab_exterior_z(b))
        return result

    def fold_slab_exterior_z(self, positions: np.ndarray) -> np.ndarray:
        """Map ghost z to its physical mirror, leaving in-slab coordinates exact."""
        points = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        slab = self.lattice.slip_slab_bounds
        if slab is None or len(points) == 0:
            return points
        lower, upper = map(float, slab)
        length = upper - lower
        if length <= 0.0:
            raise ValueError("slip-slab planes must be increasing")
        exterior = (points[:, 2] < lower) | (points[:, 2] > upper)
        if not np.any(exterior):
            return points
        folded = points.copy()
        phase = np.mod(points[exterior, 2] - lower, 2.0 * length)
        folded[exterior, 2] = lower + length - np.abs(phase - length)
        return folded

    def interior_at_particles(self, positions: np.ndarray) -> np.ndarray:
        """Classify strict solid interior before a remesh can erase input."""
        points = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        if not self.active:
            return np.zeros(len(points), dtype=bool)
        points = self.fold_slab_exterior_z(points)
        if self.classifier is not None:
            result = np.asarray(self.classifier(points), dtype=bool).reshape(-1)
            if len(result) != len(points):
                raise RuntimeError("body classifier must return one flag per particle")
            return result
        return np.zeros(len(points), dtype=bool)

    def _wall_moment_correction(
        self,
        point: np.ndarray,
        indices: np.ndarray,
        weights: np.ndarray,
        fluid: np.ndarray,
        origin: np.ndarray,
        spacing: float,
        shape: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Find bounded conservative weights on fluid-connected support.

        A cut stencil can need more than its original four nodes per axis
        to represent a particle between the wall and the nearest grid node.
        Expand locally before declaring the geometry under-resolved.
        """
        fractional = (point - origin) / spacing
        target = np.array([1.0, 0.0, 0.0, 0.0])
        for radius in range(1, 5):
            if radius > 1:
                offsets = np.stack(
                    np.meshgrid(*([np.arange(-radius, radius + 2)] * 3), indexing="ij"), axis=-1
                )
                indices = np.floor(fractional).astype(np.int64) + offsets.reshape(-1, 3)
                indices = indices[np.all((indices >= 0) & (indices < np.asarray(shape)), axis=1)]
                nodes = origin + spacing * indices
                fluid = ~self.interior_at_particles(nodes)
                fluid[fluid] &= ~self.segments_cross_wall(
                    np.broadcast_to(point, nodes[fluid].shape),
                    nodes[fluid],
                )
                weights = np.prod(m4_prime(fractional - indices), axis=1)
            relative = (origin + spacing * indices[fluid] - point) / spacing
            constraints = np.vstack((np.ones(fluid.sum()), relative.T))
            gram = constraints @ constraints.T
            if np.linalg.cond(gram) > 1e10:
                continue
            defect = target - constraints @ weights[fluid]
            correction = constraints.T @ np.linalg.solve(gram, defect)
            corrected = weights[fluid] + correction
            if not np.all(np.isfinite(corrected)) or np.sum(np.abs(corrected)) > 2.0:
                continue
            if np.max(np.abs(constraints @ corrected - target)) <= 1e-10:
                return indices[fluid], correction, radius
        raise RuntimeError(
            "GBD wall transfer has insufficient fluid-connected support for bounded moment "
            "conservation. Refine the particle spacing near the wall or narrow gap."
        )

    @staticmethod
    def _first_ring_moment_corrections(
        points: np.ndarray,
        indices: np.ndarray,
        weights: np.ndarray,
        fluid: np.ndarray,
        origin: np.ndarray,
        spacing: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve the bounded correction of many particles on their original stencils.

        The arrays hold one particle per row: ``indices`` of shape ``(n, 64, 3)``, the
        M4' ``weights`` and the ``fluid`` flags of shape ``(n, 64)``. Returns the rows
        whose correction passes the tests of :meth:`_wall_moment_correction` at its
        first radius, and the corrections of shape ``(n, 64)``, zero on the other nodes.
        """
        count = len(points)
        relative = (origin + spacing * indices - points[:, None, :]) / spacing
        constraints = np.empty((count, 64, 4))
        constraints[:, :, 0] = 1.0
        constraints[:, :, 1:] = relative
        constraints *= fluid[:, :, None]
        gram = np.einsum("nki,nkj->nij", constraints, constraints)
        target = np.array([1.0, 0.0, 0.0, 0.0])
        own = weights * fluid
        with np.errstate(all="ignore"):
            bounded = np.linalg.cond(gram) <= 1e10
        correction = np.zeros((count, 64))
        if np.any(bounded):
            defect = target - np.einsum("nki,nk->ni", constraints[bounded], own[bounded])
            solution = np.linalg.solve(gram[bounded], defect[:, :, None])[:, :, 0]
            correction[bounded] = np.einsum("nki,ni->nk", constraints[bounded], solution)
            corrected = own + correction
            residual = np.abs(np.einsum("nki,nk->ni", constraints, corrected) - target).max(axis=1)
            bounded &= (
                np.all(np.isfinite(corrected), axis=1)
                & (np.abs(corrected).sum(axis=1) <= 2.0)
                & (residual <= 1e-10)
            )
            correction[~bounded] = 0.0
        return bounded, correction

    def _wall_strength_fallback(
        self,
        point: np.ndarray,
        indices: np.ndarray,
        weights: np.ndarray,
        fluid: np.ndarray,
        origin: np.ndarray,
        spacing: float,
        shape: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deposit a particle's whole strength on fluid-connected nodes, without its first moments.

        Used where :meth:`_wall_moment_correction` finds no bounded support, which happens at
        a wall thinner than the lattice spacing (a sharp trailing edge). The fluid deposits are
        rescaled to unit sum when they carry at least a quarter of the strength; otherwise the
        strength moves to the nearest fluid-connected node. The returned values are corrections
        to the M4' deposits already on ``indices[fluid]``.
        """
        own = weights[fluid]
        total = float(np.sum(own))
        if fluid.any() and total >= 0.25:
            return indices[fluid], own * (1.0 / total - 1.0)
        fractional = (point - origin) / spacing
        base = np.floor(fractional).astype(np.int64)
        for radius in range(1, 5):
            offsets = np.stack(
                np.meshgrid(*([np.arange(-radius, radius + 2)] * 3), indexing="ij"), axis=-1
            ).reshape(-1, 3)
            candidates = base + offsets
            candidates = candidates[
                np.all((candidates >= 0) & (candidates < np.asarray(shape)), axis=1)
            ]
            nodes = origin + spacing * candidates
            open_nodes = ~self.interior_at_particles(nodes)
            open_nodes[open_nodes] &= ~self.segments_cross_wall(
                np.broadcast_to(point, nodes[open_nodes].shape),
                nodes[open_nodes],
            )
            if open_nodes.any():
                reachable = candidates[open_nodes]
                nearest = reachable[
                    np.argmin(np.sum((origin + spacing * reachable - point) ** 2, axis=1))
                ]
                return (
                    np.vstack((indices[fluid], nearest[None, :])),
                    np.concatenate((-own, [1.0])),
                )
        raise RuntimeError(
            "GBD wall transfer found no fluid-connected lattice node within four spacings of a "
            "particle at the wall."
        )

    def compute_m4_wall_corrections(
        self,
        positions: np.ndarray,
        strengths: np.ndarray,
        origin: np.ndarray,
        spacing: float,
        shape: tuple[int, int, int],
        wall_fallback_limit: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
        """Restore each wall-adjacent M4 deposit on local fluid support.

        Signed M4 weights are retained. A minimum-norm correction on fluid
        nodes enforces each source's zeroth and three first spatial moments.
        Failed/under-resolved support is rejected, never globally compensated,
        unless ``wall_fallback_limit`` is positive: a particle without bounded
        support then moves its whole strength to fluid-connected nodes, and the
        step fails only when those particles carry more than that fraction of
        the total strength.
        """
        points = np.asarray(positions, dtype=np.float64)
        gamma = np.asarray(strengths, dtype=np.float64)
        bounds = self.query_bounds
        if bounds is None:
            candidates = np.arange(len(points))
        else:
            pad = 2.0 * float(spacing)
            candidates = np.flatnonzero(
                np.all((points >= bounds[::2] - pad) & (points <= bounds[1::2] + pad), axis=1)
            )
        offsets = np.stack(
            np.meshgrid(np.arange(-1, 3), np.arange(-1, 3), np.arange(-1, 3), indexing="ij"),
            axis=-1,
        ).reshape(-1, 3)
        # A node of the stencil lies up to two spacings away along each axis.
        reach = (2.0 * np.sqrt(3.0) + _CLEAR_SLACK) * float(spacing)
        near = ~self._clear_of_solid(points[candidates], reach)
        node_chunks = []
        value_chunks = []
        touched = 0
        excluded_l1 = 0.0
        correction_l1 = 0.0
        expanded_support = 0
        fallback_particles = 0
        fallback_l1 = 0.0
        fallback_limit = float(wall_fallback_limit)
        grid_min = np.asarray(origin, dtype=np.float64)
        dimensions = np.asarray(shape)
        # The flags of the diffusion grid serve a transfer on the same grid.
        walls = self._walls
        known_solid = None
        if walls is not None and walls.is_grid(
            np.asarray(origin, dtype=np.float32),
            float(spacing),
            shape,
            self.lattice.slip_slab_bounds,
        ):
            known_solid = walls.solid
        for start in range(0, len(candidates), 512):
            particle_ids = candidates[start : start + 512][near[start : start + 512]]
            if not len(particle_ids):
                continue
            fractions = (points[particle_ids] - grid_min) / float(spacing)
            index_batch = np.floor(fractions).astype(np.int64)[:, None, :] + offsets
            valid_batch = np.all((index_batch >= 0) & (index_batch < dimensions), axis=2)
            safe_indices = np.clip(index_batch, 0, dimensions - 1)
            if known_solid is not None:
                solid_batch = (
                    known_solid[safe_indices[:, :, 0], safe_indices[:, :, 1], safe_indices[:, :, 2]]
                    & valid_batch
                )
            else:
                node_batch = grid_min + index_batch * float(spacing)
                solid_batch = (
                    self.interior_at_particles(node_batch.reshape(-1, 3)).reshape(
                        len(particle_ids), 64
                    )
                    & valid_batch
                )
            unavailable_batch = solid_batch.copy()
            if self.segment_classifier is not None:
                node_batch = grid_min + index_batch * float(spacing)
                sources = np.broadcast_to(points[particle_ids, None, :], node_batch.shape)
                fluid_side_candidates = valid_batch & ~solid_batch
                unavailable_batch[fluid_side_candidates] |= self.segments_cross_wall(
                    sources[fluid_side_candidates],
                    node_batch[fluid_side_candidates],
                )
            rows = np.flatnonzero(np.any(unavailable_batch, axis=1))
            if not len(rows):
                continue
            if not np.all(valid_batch[rows]):
                raise RuntimeError("GBD M4 support leaves the diffusion lattice near a solid")
            touched += len(rows)
            row_indices = index_batch[rows]
            row_weights = np.prod(m4_prime(fractions[rows, None, :] - row_indices), axis=2)
            row_fluid = ~unavailable_batch[rows]
            row_points = points[particle_ids[rows]]
            row_magnitude = np.linalg.norm(gamma[particle_ids[rows]], axis=1)
            # The original four nodes per axis carry the correction of most particles;
            # the others expand their support, or fall back, one at a time.
            bounded, row_correction = self._first_ring_moment_corrections(
                row_points, row_indices, row_weights, row_fluid, grid_min, float(spacing)
            )
            for local in np.flatnonzero(~bounded):
                particle = particle_ids[rows[local]]
                try:
                    correction_indices, correction, radius = self._wall_moment_correction(
                        points[particle],
                        row_indices[local],
                        row_weights[local],
                        row_fluid[local],
                        grid_min,
                        float(spacing),
                        shape,
                    )
                except RuntimeError:
                    if fallback_limit <= 0.0:
                        raise
                    correction_indices, correction = self._wall_strength_fallback(
                        points[particle],
                        row_indices[local],
                        row_weights[local],
                        row_fluid[local],
                        grid_min,
                        float(spacing),
                        shape,
                    )
                    radius = 0
                    fallback_particles += 1
                    fallback_l1 += float(row_magnitude[local])
                expanded_support += radius > 1
                node_chunks.append(correction_indices.astype(np.int32))
                value_chunks.append((correction[:, None] * gamma[particle]).astype(np.float32))
                correction_l1 += float(np.sum(np.abs(correction))) * float(row_magnitude[local])
            if np.any(bounded):
                keep = row_fluid & bounded[:, None]
                particle_row, node = np.nonzero(keep)
                node_chunks.append(row_indices[particle_row, node].astype(np.int32))
                value_chunks.append(
                    (
                        row_correction[particle_row, node, None]
                        * gamma[particle_ids[rows[particle_row]]]
                    ).astype(np.float32)
                )
                correction_l1 += float(
                    np.sum(np.abs(row_correction * keep).sum(axis=1) * row_magnitude)
                )
            # The initial device scatter included fluid nodes hidden
            # behind a wall. Remove those deposits before redistributing
            # on each particle's fluid side of the wall.
            particle_row, node = np.nonzero(unavailable_batch[rows] & ~solid_batch[rows])
            if len(particle_row):
                node_chunks.append(row_indices[particle_row, node].astype(np.int32))
                value_chunks.append(
                    (
                        -row_weights[particle_row, node, None]
                        * gamma[particle_ids[rows[particle_row]]]
                    ).astype(np.float32)
                )
            excluded_l1 += float(
                np.sum(np.abs(row_weights * unavailable_batch[rows]).sum(axis=1) * row_magnitude)
            )
        fallback_fraction = 0.0
        if fallback_particles:
            fallback_fraction = fallback_l1 / max(
                float(np.sum(np.linalg.norm(gamma, axis=1))), 1e-300
            )
            if fallback_fraction > fallback_limit:
                raise RuntimeError(
                    f"GBD wall transfer without bounded moment support for {fallback_particles} "
                    f"particles carrying {fallback_fraction:.3e} of the total vortex strength, "
                    f"above the limit {fallback_limit:.3e}. Refine the particle spacing near the "
                    "wall or narrow gap."
                )
        diagnostics = {
            "wall_adjacent_particles": touched,
            "excluded_signed_weight_l1": excluded_l1,
            "fluid_correction_l1": correction_l1,
            "expanded_support_particles": expanded_support,
            "fallback_particles": fallback_particles,
            "fallback_strength_fraction": fallback_fraction,
        }
        if not node_chunks:
            return np.empty((0, 3), dtype=np.int32), np.empty((0, 3), dtype=np.float32), diagnostics
        return np.concatenate(node_chunks), np.concatenate(value_chunks), diagnostics

    def correction_labels(self, magnitude: np.ndarray, groups: np.ndarray) -> np.ndarray:
        """Keep the moment correction within grid support connected through the fluid.

        Zero-strength nodes are excluded: a correction cannot jump across a
        wall by following an empty route around its far edge. Existing source
        group boundaries are retained as well.
        """
        if self._walls is None:
            raise RuntimeError("the wall links of this grid have not been prepared")
        return connected_grid_components(magnitude, groups, self._walls.links)


def _next_nodes(nodes: np.ndarray, axis: int) -> np.ndarray:
    """Return the neighbours one node further along ``axis``."""
    neighbours = nodes.copy()
    neighbours[:, axis] += 1
    return neighbours
