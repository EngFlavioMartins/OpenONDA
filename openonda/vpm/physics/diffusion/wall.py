"""Solid bodies on the diffusion lattice.

:class:`BodyWall` marks the lattice nodes inside a body and the lattice links that cross its
wall, from the queries that the coupler installs, and restores on the fluid side the strength
that the M4' kernel deposits behind a wall.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING

import numpy as np

from openonda.core.cleanup import on_failure
from openonda.core.grid_connectivity import connected_grid_components
from openonda.core.lattice_box import LatticeBox
from openonda.core.m4_kernel import m4_prime

if TYPE_CHECKING:
    from .lattice import DiffusionLattice

PointQuery = Callable[[np.ndarray], np.ndarray]
SegmentQuery = Callable[[np.ndarray, np.ndarray], np.ndarray]
ClearanceQuery = Callable[[np.ndarray, float], np.ndarray]

LOGGER = logging.getLogger("openonda.vpm")

# Nodes per axis of the lattice blocks that are tested for nearby solid as a whole.
_QUERY_BLOCK = 4
# Nodes per call of a body query
_QUERY_CHUNK = 65_536
# Particles per batch of M4' stencils, 64 nodes each
_STENCIL_CHUNK = 512
# Spacings added to every clearance: it covers the storage precision of the coordinates.
_CLEAR_SLACK = 0.01

# Largest reach in spacings of the nodes that take the strength of a cut stencil
_MAX_REACH = 4
_GRAM_CONDITION_LIMIT = 1e10
# Sum of the absolute corrected weights, one for a stencil without negative weights
_WEIGHT_SUM_LIMIT = 2.0
_MOMENT_TOLERANCE = 1e-10
# Distance in spacings below which a node counts as near in the local change of the weights
_NEAR_NODE = 0.5
# Least M4' weight on the fluid side for which a stencil is rescaled to unit sum
_MIN_FLUID_WEIGHT = 0.25


@dataclass(frozen=True)
class _LatticeWalls:
    """Solid nodes and wall links of one active box.

    Bit ``d`` of ``links`` marks the link from a node to its next neighbour along axis ``d``
    that crosses a wall.
    """

    box: LatticeBox
    slab: tuple[float, float] | None
    solid: np.ndarray
    links: np.ndarray

    def belong_to(self, box: LatticeBox, slab: tuple[float, float] | None) -> bool:
        """Return whether these are the walls of the given box."""
        return (
            self.box.spacing == box.spacing
            and self.slab == slab
            and self.box.shape == box.shape
            and np.array_equal(self.box.origin, box.origin.astype(self.box.origin.dtype))
        )

    def matching_indices(self, box: LatticeBox, dtype: type) -> list[np.ndarray]:
        """Return, per axis, the index in this box of each node of another one, or -1.

        Nodes match when their coordinates are equal in the precision ``dtype``.
        """
        matches = []
        for axis, count in enumerate(box.shape):
            old, new = (
                (part.origin[axis] + np.arange(n) * part.spacing).astype(dtype)
                for part, n in ((self.box, self.box.shape[axis]), (box, count))
            )
            place = np.minimum(np.searchsorted(old, new), len(old) - 1)
            matches.append(np.where(old[place] == new, place, -1))
        return matches


@dataclass(frozen=True)
class _CutStencils:
    """M4' stencils that reach behind a wall: one row per particle, one column per node."""

    particle: np.ndarray
    indices: np.ndarray
    weight: np.ndarray
    fluid: np.ndarray
    """Nodes in the fluid on the particle's side of every wall."""
    hidden: np.ndarray
    """Fluid nodes behind a wall."""


def empty_gbd_wall_transfer() -> dict[str, int | float]:
    """Return the near-wall M4' scatter budget of a GBD step without a wall."""
    return {
        "wall_adjacent_particles": 0,
        "excluded_signed_weight_l1": 0.0,
        "fluid_correction_l1": 0.0,
        "expanded_support_particles": 0,
        "fallback_particles": 0,
        "fallback_strength_fraction": 0.0,
    }


class BodyWall:
    """The body of a diffusion lattice: its queries, solid nodes and wall links."""

    def __init__(self, lattice: DiffusionLattice) -> None:
        self.lattice = lattice
        self._contains: PointQuery | None = None
        self._crosses_wall: SegmentQuery | None = None
        self._clear_of_solid: ClearanceQuery | None = None
        self._bounds: np.ndarray | None = None
        # Walls of the latest active box, and whether the device grids hold them
        self._walls: _LatticeWalls | None = None
        self.uploaded: bool = False

    def configure_body_classifier(
        self,
        contains_interior: PointQuery,
        *,
        query_bounds: np.ndarray | None = None,
        segments_cross_wall: SegmentQuery | None = None,
        clear_of_solid: ClearanceQuery | None = None,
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
        self._contains = contains_interior
        self._crosses_wall = segments_cross_wall
        self._clear_of_solid = clear_of_solid
        self._bounds = query_bounds
        self._forget_walls()

    def _forget_walls(self, _error: BaseException | None = None) -> None:
        """Drop the walls of the latest box, whose body has changed or whose query failed."""
        self._walls = None
        self.uploaded = False

    @property
    def active(self) -> bool:
        """Whether the lattice holds a body."""
        return self._contains is not None

    @property
    def cuts_links(self) -> bool:
        """Whether the body tells which lattice links cross its wall."""
        return self._crosses_wall is not None

    @property
    def solid_nodes(self) -> np.ndarray | None:
        """Flags of the nodes of the latest active box inside the body."""
        return None if self._walls is None else self._walls.solid

    def contains(self, positions: np.ndarray) -> np.ndarray:
        """Flag the positions in m, shape (N, 3), strictly inside the solid."""
        points = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        if self._contains is None:
            return np.zeros(len(points), dtype=bool)
        inside = np.asarray(self._contains(self._folded(points)), dtype=bool).reshape(-1)
        if len(inside) != len(points):
            raise RuntimeError("body classifier must return one flag per particle")
        return inside

    def segments_cross_wall(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Flag the segments between positions in m that cross a wall or the image of one."""
        starts = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
        ends = np.asarray(ends, dtype=np.float64).reshape(-1, 3)
        if self._crosses_wall is None or len(starts) == 0:
            return np.zeros(len(starts), dtype=bool)
        slab = self.lattice.slip_slab_bounds
        if slab is None:
            return self._query_segments(starts, ends)
        # A segment through a slip plane is folded back into the slab piece by piece
        lower, upper = slab
        width = upper - lower
        z_min = min(starts[:, 2].min(), ends[:, 2].min())
        z_max = max(starts[:, 2].max(), ends[:, 2].max())
        planes = lower + width * np.arange(
            int(np.floor((z_min - lower) / width)), int(np.ceil((z_max - lower) / width)) + 1
        )
        delta = ends - starts
        fractions = np.ones((len(starts), len(planes) + 2))
        fractions[:, 0] = 0.0
        moving = delta[:, 2] != 0.0
        fractions[moving, 1:-1] = np.clip(
            (planes[None, :] - starts[moving, 2, None]) / delta[moving, 2, None], 0, 1
        )
        fractions.sort(axis=1)
        crossing = np.zeros(len(starts), dtype=bool)
        for first, last in zip(fractions[:, :-1].T, fractions[:, 1:].T, strict=True):
            rows = (last > first) & ~crossing
            if np.any(rows):
                crossing[rows] = self._query_segments(
                    self._folded(starts[rows] + first[rows, None] * delta[rows]),
                    self._folded(starts[rows] + last[rows, None] * delta[rows]),
                )
        return crossing

    def _query_segments(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Ask the body which segments cross its wall."""
        crossing = np.asarray(self._crosses_wall(starts, ends), dtype=bool).reshape(-1)
        if len(crossing) != len(starts):
            raise RuntimeError("body segment classifier must return one flag per segment")
        return crossing

    def _folded(self, points: np.ndarray) -> np.ndarray:
        """Return the points with those beyond a slip plane replaced by their mirror image."""
        slab = self.lattice.slip_slab_bounds
        if slab is None:
            return points
        lower, upper = slab
        width = upper - lower
        outside = (points[:, 2] < lower) | (points[:, 2] > upper)
        if not np.any(outside):
            return points
        folded = points.copy()
        phase = np.mod(points[outside, 2] - lower, 2.0 * width)
        folded[outside, 2] = lower + width - np.abs(phase - width)
        return folded

    def _clear(self, points: np.ndarray, distance: float) -> np.ndarray:
        """Flag the points known to have no solid within ``distance`` (m) along a folded path."""
        if self._clear_of_solid is None:
            return np.zeros(len(points), dtype=bool)
        # The mirror map of the slip planes never lengthens a path.
        return np.asarray(self._clear_of_solid(self._folded(points), distance))

    def prepare(self, box: LatticeBox) -> None:
        """Fill the solid nodes and wall links of the lattice for one active box.

        The body stays in place between two configurations, so nodes at the coordinates of
        the previous box keep their flags.
        """
        if not self.active:
            return
        lattice = self.lattice
        slab = lattice.slip_slab_bounds
        with on_failure(self._forget_walls):
            walls = self._walls
            if walls is None or not walls.belong_to(box, slab):
                self.uploaded = False
                if walls is not None and (walls.box.spacing, walls.slab) != (box.spacing, slab):
                    walls = None
                solid = self._query_solid(box, walls)
                links = self._query_links(box, solid, walls)
                self._walls = walls = _LatticeWalls(box, slab, solid, links)
            if not self.uploaded:
                for grid, values in (
                    (lattice.body_mask_grid, walls.solid),
                    (lattice.body_link_grid, walls.links),
                ):
                    grid.fill(0)
                    lattice.upload(grid, values, skip_zeros=True)
                self.uploaded = True

    def _query_solid(self, box: LatticeBox, previous: _LatticeWalls | None) -> np.ndarray:
        """Return the flags of the solid nodes, asking only for those not known already."""
        solid = np.zeros(box.shape, dtype=bool)
        known = None if previous is None else previous.matching_indices(box, np.float32)
        for nodes in self._nodes_near_solid(box):
            if known is not None:
                old = np.column_stack([known[axis][nodes[:, axis]] for axis in range(3)])
                found = np.all(old >= 0, axis=1)
                solid[tuple(nodes[found].T)] = previous.solid[tuple(old[found].T)]
                nodes = nodes[~found]
            solid[tuple(nodes.T)] = self.contains(box.positions(nodes).astype(np.float32))
        return solid

    def _query_links(
        self, box: LatticeBox, solid: np.ndarray, previous: _LatticeWalls | None
    ) -> np.ndarray:
        """Return the wall links between fluid nodes, asking only for those not known already."""
        links = np.zeros(box.shape, dtype=np.int32)
        if not self.cuts_links:
            return links
        # A link starts at the unrounded node, so a known one needs the same f64 coordinates
        known = None if previous is None else previous.matching_indices(box, np.float64)
        for nodes in self._nodes_near_solid(box):
            nodes = nodes[~solid[tuple(nodes.T)]]
            for axis in range(3):
                starts = nodes[nodes[:, axis] + 1 < box.shape[axis]]
                starts = starts[~solid[tuple(_next_nodes(starts, axis).T)]]
                if known is not None:
                    old = np.column_stack([known[d][starts[:, d]] for d in range(3)])
                    found = np.flatnonzero(
                        np.all(old >= 0, axis=1) & (old[:, axis] + 1 < previous.box.shape[axis])
                    )
                    # The previous box holds no crossing for a link with a solid end
                    old = old[found]
                    fluid = ~previous.solid[tuple(old.T)]
                    fluid &= ~previous.solid[tuple(_next_nodes(old, axis).T)]
                    found = found[fluid]
                    links[tuple(starts[found].T)] |= previous.links[tuple(old[fluid].T)] & (
                        1 << axis
                    )
                    starts = np.delete(starts, found, axis=0)
                points = box.positions(starts)
                ends = points.copy()
                ends[:, axis] += box.spacing
                crossing = self.segments_cross_wall(points, ends)
                links[tuple(starts.T)] |= crossing.astype(np.int32) << axis
        return links

    def _nodes_near_solid(self, box: LatticeBox) -> Iterator[np.ndarray]:
        """Yield the indices, of shape ``(n, 3)``, of the nodes that may touch solid or a wall link.

        A block of nodes is left out when no solid lies within its half diagonal plus one
        spacing of its centre: its nodes are fluid and no wall crosses their links.
        """
        size = _QUERY_BLOCK
        counts = tuple(-(-n // size) for n in box.shape)
        blocks = size * np.column_stack(np.unravel_index(np.arange(np.prod(counts)), counts))
        centres = box.positions(blocks + 0.5 * (size - 1))
        reach = (0.5 * (size - 1) * np.sqrt(3.0) + 1.0 + _CLEAR_SLACK) * box.spacing
        blocks = blocks[~self._clear(centres, reach)]
        offsets = _cube_offsets(0, size)
        per_chunk = max(_QUERY_CHUNK // size**3, 1)
        for start in range(0, len(blocks), per_chunk):
            nodes = blocks[start : start + per_chunk, None, :] + offsets
            nodes = nodes.reshape(-1, 3)
            yield nodes[box.contains(nodes)]

    def compute_m4_wall_corrections(
        self,
        positions: np.ndarray,
        strengths: np.ndarray,
        box: LatticeBox,
        wall_fallback_limit: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
        """Return the corrections that move M4' deposits from behind a wall into the fluid.

        The weights on the fluid side of a particle take the smallest change that restores its
        strength and first moments, or else the smallest one that favours the near nodes.
        Without a bounded change on nodes within four spacings the particle moves its whole
        strength to the fluid side, and loses its first moments. The log gives the number of
        particles that need one of the last two, and the first of them.

        Parameters
        ----------
        positions, strengths : numpy.ndarray
            Particle positions in m and strengths in m^3/s, shape (N, 3).
        box : LatticeBox
            Nodes that hold the M4' deposits.
        wall_fallback_limit : float, default=0.0
            Largest fraction of the total strength on particles that lose their first moments.
            With zero the first of them raises.

        Returns
        -------
        nodes : numpy.ndarray
            Flat nodes, which can repeat.
        values : numpy.ndarray
            Strength in m^3/s to add to each of them, shape (n, 3), f32.
        budget : dict
            Number of particles next to a wall, absolute strength taken from the solid side
            and added on the fluid side, and the particles with expanded or incomplete support.
        """
        positions = np.asarray(positions, dtype=np.float64)
        strengths = np.asarray(strengths, dtype=np.float64)
        nodes = [np.empty(0, dtype=np.int64)]
        values = [np.empty((0, 3), dtype=np.float32)]
        touched = expanded = 0
        excluded = added = fallback_strength = 0.0
        near_node_points: list[np.ndarray] = []
        fallback_points: list[np.ndarray] = []
        for cut in self._cut_stencils(positions, box):
            strength = strengths[cut.particle]
            magnitude = np.linalg.norm(strength, axis=1)
            # The nodes of the stencil itself serve most particles
            relative = (box.positions(cut.indices) - positions[cut.particle, None]) / box.spacing
            bounded, change = _moment_changes(relative, cut.weight, cut.fluid)
            for row in np.flatnonzero(~bounded):
                point = positions[cut.particle[row]]
                own = cut.indices[row, cut.fluid[row]], cut.weight[row, cut.fluid[row]]
                support = self._expanded_support(point, box)
                if support is not None:
                    indices, weight_change, favours_near_nodes = support
                    expanded += 1
                    if favours_near_nodes:
                        near_node_points.append(point)
                elif wall_fallback_limit <= 0.0:
                    raise RuntimeError(
                        "GBD wall transfer has insufficient fluid-connected support for bounded "
                        f"moment conservation at {_place(point)}. Refine the particle spacing near "
                        "the wall or narrow gap."
                    )
                else:
                    indices, weight_change = self._strength_only_support(point, *own, box)
                    fallback_points.append(point)
                    fallback_strength += float(magnitude[row])
                nodes.append(box.flat(indices))
                values.append((weight_change[:, None] * strength[row]).astype(np.float32))
                added += float(np.sum(np.abs(weight_change))) * float(magnitude[row])
            for selected, weight in (
                (cut.fluid & bounded[:, None], change),
                # The deposits on fluid nodes behind a wall are taken back
                (cut.hidden, -cut.weight),
            ):
                row, node = np.nonzero(selected)
                nodes.append(box.flat(cut.indices[row, node]))
                values.append((weight[row, node, None] * strength[row]).astype(np.float32))
            touched += len(strength)
            added += float(np.sum(np.abs(change).sum(axis=1) * magnitude))
            excluded += float(np.sum(np.abs(cut.weight * ~cut.fluid).sum(axis=1) * magnitude))

        _log_points(
            logging.INFO,
            near_node_points,
            "taking weights that favour the near nodes, with strength and first moments kept",
        )
        _log_points(logging.WARNING, fallback_points, "keeping the strength without first moments")
        fallbacks = len(fallback_points)
        fallback_fraction = 0.0
        if fallbacks:
            total = max(float(np.sum(np.linalg.norm(strengths, axis=1))), 1e-300)
            fallback_fraction = fallback_strength / total
            if fallback_fraction > wall_fallback_limit:
                raise RuntimeError(
                    f"GBD wall transfer without bounded moment support for {fallbacks} "
                    f"particles carrying {fallback_fraction:.3e} of the total vortex strength, "
                    f"above the limit {wall_fallback_limit:.3e}. Refine the particle spacing near "
                    "the wall or narrow gap."
                )
        budget = {
            "wall_adjacent_particles": touched,
            "excluded_signed_weight_l1": excluded,
            "fluid_correction_l1": added,
            "expanded_support_particles": expanded,
            "fallback_particles": fallbacks,
            "fallback_strength_fraction": fallback_fraction,
        }
        return np.concatenate(nodes), np.concatenate(values), budget

    def _cut_stencils(self, positions: np.ndarray, box: LatticeBox) -> Iterator[_CutStencils]:
        """Yield the M4' stencils with a node inside the solid or behind a wall."""
        candidates = np.arange(len(positions))
        if self._bounds is not None:
            margin = 2.0 * box.spacing
            candidates = np.flatnonzero(
                np.all(
                    (positions >= self._bounds[::2] - margin)
                    & (positions <= self._bounds[1::2] + margin),
                    axis=1,
                )
            )
        # A node of the stencil lies up to two spacings away along each axis
        reach = (2.0 * np.sqrt(3.0) + _CLEAR_SLACK) * box.spacing
        candidates = candidates[~self._clear(positions[candidates], reach)]
        walls = self._walls
        known_solid = None
        if walls is not None and walls.belong_to(box, self.lattice.slip_slab_bounds):
            known_solid = walls.solid
        offsets = _cube_offsets(-1, 3)
        for start in range(0, len(candidates), _STENCIL_CHUNK):
            particle = candidates[start : start + _STENCIL_CHUNK]
            coordinates = box.coordinates(positions[particle])
            indices = np.floor(coordinates).astype(np.int64)[:, None, :] + offsets
            inside = box.contains(indices)
            node_positions = box.positions(indices)
            solid = np.zeros(inside.shape, dtype=bool)
            if known_solid is None:
                solid[inside] = self.contains(node_positions[inside])
            else:
                solid[inside] = known_solid[tuple(indices[inside].T)]
            fluid = inside & ~solid
            hidden = np.zeros(inside.shape, dtype=bool)
            sources = np.broadcast_to(positions[particle, None, :], node_positions.shape)
            hidden[fluid] = self.segments_cross_wall(sources[fluid], node_positions[fluid])
            rows = np.flatnonzero(np.any(solid | hidden, axis=1))
            if not len(rows):
                continue
            if not np.all(inside[rows]):
                raise RuntimeError("GBD M4 support leaves the diffusion lattice near a solid")
            yield _CutStencils(
                particle=particle[rows],
                indices=indices[rows],
                weight=np.prod(m4_prime(coordinates[rows, None, :] - indices[rows]), axis=2),
                fluid=fluid[rows] & ~hidden[rows],
                hidden=hidden[rows],
            )

    def _open_nodes(self, point: np.ndarray, reach: int, box: LatticeBox) -> np.ndarray:
        """Return the indices of the fluid nodes within ``reach`` spacings that a point can see."""
        base = np.floor(box.coordinates(point)).astype(np.int64)
        indices = base + _cube_offsets(-reach, reach + 2)
        indices = indices[box.contains(indices)]
        indices = indices[~self.contains(box.positions(indices))]
        nodes = box.positions(indices)
        return indices[~self.segments_cross_wall(np.broadcast_to(point, nodes.shape), nodes)]

    def _expanded_support(
        self, point: np.ndarray, box: LatticeBox
    ) -> tuple[np.ndarray, np.ndarray, bool] | None:
        """Return more fluid nodes than the stencil has, with the change of their weights.

        A particle between a wall and the nearest node can need more than four nodes per axis
        to keep its first moments. A particle on the wall, a full spacing from the nearest
        node, needs a change that favours the near nodes: an even one takes too much from the
        far ones; the last entry tells whether it was taken. None when neither is bounded at
        any reach up to the limit.
        """
        coordinates = box.coordinates(point)
        for local in (False, True):
            for reach in range(2, _MAX_REACH + 1):
                indices = self._open_nodes(point, reach, box)
                relative = (box.positions(indices) - point) / box.spacing
                weight = np.prod(m4_prime(coordinates - indices), axis=1)
                bounded, change = _moment_changes(
                    relative[None],
                    weight[None],
                    np.ones((1, len(indices)), dtype=bool),
                    local=local,
                )
                if bounded[0]:
                    return indices, change[0], local
        return None

    def _strength_only_support(
        self, point: np.ndarray, indices: np.ndarray, weight: np.ndarray, box: LatticeBox
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return fluid nodes that take the whole strength of a particle, and the weight change.

        ``indices`` and ``weight`` are the fluid part of its stencil. Its weights are rescaled
        to unit sum when they carry enough of the strength; otherwise the strength moves to
        the nearest fluid node. This happens at a wall thinner than the lattice spacing.
        """
        total = float(np.sum(weight))
        if total >= _MIN_FLUID_WEIGHT:
            return indices, weight * (1.0 / total - 1.0)
        for reach in range(1, _MAX_REACH + 1):
            open_nodes = self._open_nodes(point, reach, box)
            if len(open_nodes):
                distance = np.sum((box.positions(open_nodes) - point) ** 2, axis=1)
                nearest = open_nodes[np.argmin(distance)]
                return np.vstack((indices, nearest)), np.append(-weight, 1.0)
        raise RuntimeError(
            "GBD wall transfer found no fluid-connected lattice node within four spacings of a "
            "particle at the wall."
        )

    def correction_labels(self, magnitude: np.ndarray, groups: np.ndarray) -> np.ndarray:
        """Label the nodes with strength that are connected through the fluid and one group.

        A node without strength connects nothing, so a moment correction within one label
        does not pass a wall around its far edge.
        """
        if self._walls is None:
            raise RuntimeError("the wall links of this grid have not been prepared")
        return connected_grid_components(magnitude, groups, self._walls.links)


def _moment_changes(
    relative: np.ndarray, weight: np.ndarray, fluid: np.ndarray, *, local: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return the smallest change of the fluid weights that restores unit sum and zero moment.

    Every array holds one particle per row and one node per column; ``relative`` is the
    distance to the node in spacings. The first result flags the rows with a bounded change,
    the only ones that are not zero in the second. With ``local`` the change of a node
    counts with the square of its distance, so the near nodes take most of it.
    """
    constraints = np.concatenate((np.ones((*weight.shape, 1)), relative), axis=2)
    constraints *= fluid[:, :, None]
    own = weight * fluid
    target = np.array([1.0, 0.0, 0.0, 0.0])
    share = constraints
    if local:
        distance = np.sum(relative * relative, axis=2, keepdims=True)
        share = constraints / np.maximum(distance, _NEAR_NODE**2)
    gram = np.einsum("nki,nkj->nij", constraints, share)
    with np.errstate(all="ignore"):
        bounded = np.linalg.cond(gram) <= _GRAM_CONDITION_LIMIT
    change = np.zeros(weight.shape)
    if np.any(bounded):
        defect = target - np.einsum("nki,nk->ni", constraints[bounded], own[bounded])
        solution = np.linalg.solve(gram[bounded], defect[:, :, None])[:, :, 0]
        change[bounded] = np.einsum("nki,ni->nk", share[bounded], solution)
        changed = own + change
        residual = np.abs(np.einsum("nki,nk->ni", constraints, changed) - target).max(axis=1)
        bounded &= (
            np.all(np.isfinite(changed), axis=1)
            & (np.abs(changed).sum(axis=1) <= _WEIGHT_SUM_LIMIT)
            & (residual <= _MOMENT_TOLERANCE)
        )
        change[~bounded] = 0.0
    return bounded, change


def _place(point: np.ndarray) -> str:
    """Return the text of a position."""
    return "({:.4f}, {:.4f}, {:.4f}) m".format(*point)


def _log_points(level: int, points: list[np.ndarray], outcome: str) -> None:
    """Log how many particles of a diffusion step had an outcome, and the place of the first."""
    if points:
        LOGGER.log(
            level,
            "Grid diffusion at a wall: particles %s: %d, the first at %s",
            outcome,
            len(points),
            _place(points[0]),
        )


def _cube_offsets(first: int, stop: int) -> np.ndarray:
    """Return the index offsets ``first`` to ``stop - 1`` along all three axes, shape (n, 3)."""
    line = np.arange(first, stop)
    return np.stack(np.meshgrid(line, line, line, indexing="ij"), axis=-1).reshape(-1, 3)


def _next_nodes(indices: np.ndarray, axis: int) -> np.ndarray:
    """Return the neighbours one node further along ``axis``."""
    neighbours = indices.copy()
    neighbours[:, axis] += 1
    return neighbours
