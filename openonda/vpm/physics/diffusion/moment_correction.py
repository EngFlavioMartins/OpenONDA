"""Weak-node removal of the GBD regeneration, with a correction of nine moments.

Grid diffusion keeps the nodes whose strength reaches a threshold and drops the rest. The
strength of a dropped node moves to its nearest retained node, and the smallest weighted
change of the retained strengths then restores the total vortex strength, linear impulse and
angular impulse of the diffused field. The correction works on the whole cloud, or on each
particle group or connected fluid region by itself. Where the retained nodes cannot carry
the nine constraints, the strongest dropped nodes are kept too; where the correction would be
too large, the region keeps every node above the threshold and no moment is corrected there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree  # pyrefly: ignore[missing-module-attribute]

from openonda.core._numba import cacheable_njit as njit
from openonda.core.nearest_lattice_node import nearest_marked_node
from openonda.runtime import worker_thread_count

if TYPE_CHECKING:
    from openonda.core.lattice_box import LatticeBox
    from openonda.core.log_style import StepLog

    from .wall import BodyWall

SegmentQuery = Callable[[np.ndarray, np.ndarray], np.ndarray]

# Segments per call of a wall query, and retained nodes tried at a time behind a wall
_WALL_QUERY_CHUNK = 65_536
_NEIGHBOUR_BATCH = 32

# Limits of the constraint matrix: singular values below the first ratio count as zero
_RANK_TOLERANCE = 1.0e-12
_CONDITION_LIMIT = 1.0e12
# Largest normalized residual of a moment in storage precision
_RESIDUAL_LIMIT = 1.0e-5
# Largest correction as a fraction of the strength of the diffused field
_CORRECTION_LIMIT = 0.5
# Share of the squared strength across the main direction below which a field has one direction
_DIRECTION_TOLERANCE = 1.0e-12

_MOMENT_COUNT = 9
# Nodes needed to carry the moments of a general field, and of a field with one direction
_MIN_NODES = 4
_MIN_NODES_ONE_DIRECTION = 6


class MomentCorrectionError(RuntimeError):
    """The retained nodes of some regions cannot take the moments of the removed ones.

    ``labels`` names the regions, or holds one None for the complete cloud.
    """

    def __init__(self, message: str, labels: tuple[int | None, ...]) -> None:
        super().__init__(message)
        self.labels = labels


def empty_gbd_moment_correction() -> dict[str, bool | int | float]:
    """Return the moment-correction record of a GBD step that removed no node."""
    return {
        "applied": False,
        "nonzero_node_count": 0,
        "retained_node_count": 0,
        "removed_node_count": 0,
        "support_augmented_node_count": 0,
        "correction_fraction": 0.0,
        "normalized_vortex_strength_residual": 0.0,
        "normalized_linear_impulse_residual": 0.0,
        "normalized_angular_impulse_residual": 0.0,
    }


def remove_weak_nodes(
    strength: np.ndarray,
    magnitude: np.ndarray,
    nodes: np.ndarray,
    box: LatticeBox,
    groups: np.ndarray,
    wall: BodyWall,
    *,
    threshold: float,
    capacity: int,
    logger: StepLog,
) -> tuple[np.ndarray, dict[str, bool | int | float]]:
    """Move the strength of the nodes that are not retained onto the retained ones, in place.

    Parameters
    ----------
    strength, magnitude : numpy.ndarray
        Diffused strength in m^3/s, shape (nx, ny, nz, 3), and its magnitude.
    nodes : numpy.ndarray
        Flat nodes retained by the threshold.
    box : LatticeBox
        Nodes of the grid.
    groups : numpy.ndarray
        Particle group of every node with strength.
    wall : BodyWall
        Body of the lattice. Where it cuts lattice links, no strength passes its wall.
    threshold : float
        Least magnitude in m^3/s of a retained node.
    capacity : int
        Largest number of retained nodes.
    logger : StepLog
        Step log of the solver.

    Returns
    -------
    nodes : numpy.ndarray
        The retained nodes, followed by those added to carry the moments.
    record : dict
        Node counts, correction and residuals, see :func:`empty_gbd_moment_correction`.
    """
    record = empty_gbd_moment_correction()
    nonzero_count = int(np.count_nonzero(magnitude > 0.0))
    selected_count = len(nodes)
    if selected_count < nonzero_count:
        crosses_wall = wall.segments_cross_wall if wall.cuts_links else None
        labels = wall.correction_labels(magnitude, groups) if wall.cuts_links else groups
        removal = _WeakNodeRemoval(strength, magnitude, box, labels, crosses_wall, capacity)
        nodes = removal.with_moment_support(nodes)
        if len(nodes) > selected_count:
            _log_added_nodes(logger, "moment support", len(nodes) - selected_count, len(nodes))
        if len(nodes) < nonzero_count:
            nodes, correction = _corrected_nodes(removal, nodes, threshold, logger)
            record |= correction
    record |= {
        "nonzero_node_count": nonzero_count,
        "retained_node_count": len(nodes),
        "removed_node_count": nonzero_count - len(nodes),
        "support_augmented_node_count": len(nodes) - selected_count,
    }
    return nodes, record


def _corrected_nodes(
    removal: _WeakNodeRemoval, nodes: np.ndarray, threshold: float, logger: StepLog
) -> tuple[np.ndarray, dict[str, bool | float]]:
    """Write the corrected strengths of the retained nodes to the grid.

    A region that cannot be corrected keeps its nodes above the threshold, until the
    correction of all others succeeds.
    """
    while True:
        try:
            corrected, fraction, residuals = removal.corrected_strength(nodes)
            break
        except MomentCorrectionError as error:
            for label in error.labels:
                kept = removal.keep_region(nodes, label, threshold)
                added = len(kept) - len(nodes)
                _log_added_nodes(logger, f"retention of {_region_name(label)}", added, len(kept))
                nodes = kept
    removal.strength[nodes] = corrected
    logger.section(
        "gaussian blob diffusion moment correction",
        ("correction strength fraction", f"{fraction:.6e}"),
        ("strength residual, normalized", f"{residuals[0]:.6e}"),
    )
    return nodes, {
        "applied": True,
        "correction_fraction": fraction,
        "normalized_vortex_strength_residual": residuals[0],
        "normalized_linear_impulse_residual": residuals[1],
        "normalized_angular_impulse_residual": residuals[2],
    }


def _log_added_nodes(logger: StepLog, reason: str, added: int, total: int) -> None:
    """Log that nodes below the threshold were kept."""
    logger.section(
        f"gaussian blob diffusion {reason}",
        ("nodes, added", f"{added:,}"),
        ("nodes, retained", f"{total:,}"),
    )


@dataclass(frozen=True, eq=False)
class _NodeSet:
    """Flat nodes with their f64 positions in m and strengths in m^3/s."""

    nodes: np.ndarray
    position: np.ndarray
    strength: np.ndarray

    def __len__(self) -> int:
        return len(self.nodes)

    def __getitem__(self, members: np.ndarray) -> _NodeSet:
        return _NodeSet(self.nodes[members], self.position[members], self.strength[members])


class _LabelGroups:
    """Positions of the entries of an array that hold each label, found by one sort."""

    def __init__(self, labels: np.ndarray) -> None:
        self._order = np.argsort(labels, kind="stable")
        self._labels, first = np.unique(labels[self._order], return_index=True)
        self._bounds = np.append(first, len(labels))

    def members(self, label: int) -> np.ndarray:
        """Return the positions of ``label``, ascending; none when no entry holds it."""
        group = int(np.searchsorted(self._labels, label))
        if group == len(self._labels) or self._labels[group] != label:
            return self._order[:0]
        return self._order[self._bounds[group] : self._bounds[group + 1]]


class _WeakNodeRemoval:
    """Nodes of a diffused grid that give their strength to the retained ones.

    ``labels`` splits the grid into regions, each corrected by itself. Regions cut by walls
    always are; particle groups only when all of them retain enough nodes.
    """

    def __init__(
        self,
        strength: np.ndarray,
        magnitude: np.ndarray,
        box: LatticeBox,
        labels: np.ndarray,
        crosses_wall: SegmentQuery | None,
        capacity: int,
    ) -> None:
        # Views of the grids, which keep_region changes
        self.strength = strength.reshape(-1, 3)
        self.magnitude = magnitude.reshape(-1)
        self.labels = labels.reshape(-1)
        self.box = box
        self.crosses_wall = crosses_wall
        self.capacity = capacity
        self.by_label = True

    def _at(self, nodes: np.ndarray) -> _NodeSet:
        """Return the positions and strengths of the given nodes."""
        return _NodeSet(
            nodes,
            self.box.positions(self.box.indices(nodes)).astype(np.float64),
            self.strength[nodes].astype(np.float64),
        )

    def _removed(self, retained: np.ndarray) -> np.ndarray:
        """Return the nodes with strength that are not retained."""
        left_out = self.magnitude > 0.0
        left_out[retained] = False
        return np.flatnonzero(left_out)

    def with_moment_support(self, retained: np.ndarray) -> np.ndarray:
        """Return the retained nodes and the removed ones needed to carry the moments."""
        removed = self._removed(retained)
        complete = np.flatnonzero(self.magnitude > 0.0)
        retained_groups, removed_groups, complete_groups = (
            _LabelGroups(self.labels[nodes]) for nodes in (retained, removed, complete)
        )
        labels = np.unique(self.labels[complete])
        regions = [
            (
                complete[complete_groups.members(label)],
                retained[retained_groups.members(label)],
                removed[removed_groups.members(label)],
            )
            for label in labels
        ]
        self.by_label = self.crosses_wall is not None or (
            len(regions) > 1
            and all(len(own) >= self._least_node_count(region) for region, own, _ in regions)
        )
        if not self.by_label:
            regions = [(complete, retained, removed)]
        added: list[int] = []
        for region, own, left_out in regions:
            if len(left_out):
                room = self.capacity - len(retained) - len(added)
                added += self._missing_support(region, own, left_out, room)
        return np.concatenate((retained, np.array(added, dtype=retained.dtype)))

    def _least_node_count(self, region: np.ndarray) -> int:
        """Return the number of nodes that can carry the moments of a region."""
        one_direction = shared_direction(self.strength[region]) is not None
        return _MIN_NODES_ONE_DIRECTION if one_direction else _MIN_NODES

    def _missing_support(
        self, region: np.ndarray, retained: np.ndarray, removed: np.ndarray, room: int
    ) -> list[int]:
        """Return the strongest removed nodes of a region that complete its moment basis."""
        direction = shared_direction(self.strength[region])
        # A field with one direction has at most six independent moments
        needed_rank = _MOMENT_COUNT
        if direction is not None:
            needed_rank, _ = self._support_quality(region, direction)

        def complete(nodes: np.ndarray) -> bool:
            if len(nodes) < _MIN_NODES:
                return False
            rank, condition = self._support_quality(nodes, direction)
            return rank == needed_rank and condition <= _CONDITION_LIMIT

        if complete(retained):
            return []
        strongest = removed[np.argsort(-self.magnitude[removed], kind="stable")]
        for count in range(1, len(strongest) + 1):
            if count > room:
                raise RuntimeError(
                    "GBD regeneration needs more particles than max_n_particles="
                    f"{self.capacity} to keep its moments; increase the declared particle capacity"
                )
            if complete(np.concatenate((retained, strongest[:count]))):
                return strongest[:count].tolist()
        # Nothing is removed from the region any more
        return strongest.tolist()

    def _support_quality(
        self, nodes: np.ndarray, direction: np.ndarray | None
    ) -> tuple[int, float]:
        """Return the rank and condition number of the moment constraints on some nodes."""
        basis = _MomentBasis.on(self._at(nodes), self.box.spacing, direction)
        return _rank_and_condition(np.linalg.svd(basis.gram, compute_uv=False))

    def corrected_strength(
        self, retained: np.ndarray
    ) -> tuple[np.ndarray, float, tuple[float, float, float]]:
        """Return the strengths of the retained nodes with those of the removed ones added.

        The results are the f32 strengths, the correction as a fraction of the total strength
        and the normalized residuals of strength, linear and angular impulse.

        Raises
        ------
        MomentCorrectionError
            When the correction of a region is too large or loses the moments in storage
            precision.
        """
        removed = self._removed(retained)
        own, others = self._at(retained), self._at(removed)
        if len(removed) == 0:
            return own.strength.astype(np.float32), 0.0, (0.0, 0.0, 0.0)
        nearest = self._nearest_retained(retained, removed)
        if not self.by_label:
            return self._corrected(own, others, nearest, None)

        own_labels, other_labels = self.labels[retained], self.labels[removed]
        labels = np.union1d(own_labels, other_labels)
        if len(labels) == 1:
            return self._corrected(own, others, nearest, int(labels[0]))
        own_groups, other_groups = _LabelGroups(own_labels), _LabelGroups(other_labels)
        place = np.empty(len(retained), dtype=np.int64)
        corrected = own.strength.astype(np.float32)
        failures: list[MomentCorrectionError] = []
        for label in labels:
            members, leaving = own_groups.members(label), other_groups.members(label)
            if not len(leaving):
                continue
            if len(members) < _MIN_NODES:
                if self.crosses_wall is None:
                    return self._corrected(own, others, nearest, None)
                raise RuntimeError(
                    "GBD weak-strength removal has insufficient support in a fluid component; "
                    "increase the regeneration cap or reduce the removal threshold."
                )
            # A few removed nodes lie closer to another region and search their own again
            place[members] = np.arange(len(members))
            target = nearest[leaving]
            foreign = np.flatnonzero(own_labels[target] != label)
            target = place[target]
            if len(foreign):
                tree = cKDTree(self.box.indices(retained[members]))
                target[foreign] = tree.query(self.box.indices(removed[leaving[foreign]]))[1]
            try:
                corrected[members], _, _ = self._corrected(
                    own[members], others[leaving], target, int(label)
                )
            except MomentCorrectionError as error:
                failures.append(error)
        if failures:
            raise MomentCorrectionError(
                str(failures[0]), tuple(label for error in failures for label in error.labels)
            ) from failures[0]
        target_sums = moment_sums(own) + moment_sums(others)
        return corrected, *self._checked(own, corrected, target_sums, None)

    def _nearest_retained(self, retained: np.ndarray, removed: np.ndarray) -> np.ndarray:
        """Return the place in ``retained`` of the node nearest to each removed one."""
        marked = np.zeros(self.box.shape, dtype=bool)
        marked.reshape(-1)[retained] = True
        nearest = nearest_marked_node(marked).reshape(-1)[removed]
        place = np.empty(marked.size, dtype=np.int64)
        place[retained] = np.arange(len(retained))
        return place[nearest]

    def _corrected(
        self, retained: _NodeSet, removed: _NodeSet, nearest: np.ndarray, label: int | None
    ) -> tuple[np.ndarray, float, tuple[float, float, float]]:
        """Return the corrected strengths of one region, the correction and its residuals."""
        if self.crosses_wall is not None:
            nearest = nearest_in_sight(retained, removed, nearest, self.crosses_wall)
        corrected = retained.strength.copy()
        for component in range(3):
            corrected[:, component] += np.bincount(
                nearest, weights=removed.strength[:, component], minlength=len(retained)
            )
        target = moment_sums(retained) + moment_sums(removed)
        coarse = _NodeSet(retained.nodes, retained.position, corrected)
        missing = (target - moment_sums(coarse))[:_MOMENT_COUNT]
        if np.any(missing != 0.0):
            if len(retained) < _MIN_NODES:
                raise RuntimeError(
                    f"GBD moment correction requires at least {_MIN_NODES} retained nodes in "
                    f"{_region_name(label)}; got {len(retained)}"
                )
            direction = shared_direction(retained.strength, removed.strength)
            basis = _MomentBasis.on(retained, self.box.spacing, direction)
            basis.add_correction(corrected, retained.position, missing, label)
        stored = corrected.astype(np.float32)
        return stored, *self._checked(retained, stored, target, label)

    def _checked(
        self, retained: _NodeSet, stored: np.ndarray, target: np.ndarray, label: int | None
    ) -> tuple[float, tuple[float, float, float]]:
        """Return the correction and residuals of the stored strengths, or raise.

        ``target`` holds the moment sums of the diffused field.
        """
        region = _region_name(label)
        change = stored.astype(np.float64) - retained.strength
        if not np.all(np.isfinite(change)):
            raise RuntimeError(f"GBD moment correction produced non-finite strengths for {region}")
        total = max(target[9], np.finfo(np.float64).tiny)
        length = float(np.sqrt(np.mean(np.sum(retained.position**2, axis=1))))
        length = max(length, self.box.spacing)
        scales = total, max(target[10], total * length), max(target[11], total * length**2)
        actual = moment_sums(_NodeSet(retained.nodes, retained.position, stored.astype(np.float64)))
        difference = (target - actual)[:_MOMENT_COUNT].reshape(3, 3)
        strength, linear, angular = np.linalg.norm(difference, axis=1) / scales
        fraction = float(np.linalg.norm(change, axis=1).sum(dtype=np.float64) / total)
        if not max(strength, linear, angular) <= _RESIDUAL_LIMIT:
            message = (
                f"GBD moment correction loses the moments of {region} in storage precision: "
                f"normalized residuals gamma={strength:.6e}, linear={linear:.6e}, "
                f"angular={angular:.6e}, limit={_RESIDUAL_LIMIT:.6e}; "
                f"correction fraction={fraction:.6e}"
            )
            # Nearly dependent constraints, as in one lattice layer, need large corrections that
            # cancel. A region of its own can keep its nodes instead.
            if label is None:
                raise RuntimeError(message)
            raise MomentCorrectionError(message, (label,))
        if not fraction <= _CORRECTION_LIMIT:
            raise MomentCorrectionError(
                "GBD moment correction requires an excessive strength correction for "
                f"{region}: fraction={fraction:.6e}, limit={_CORRECTION_LIMIT:.6e}",
                (label,),
            )
        return fraction, (float(strength), float(linear), float(angular))

    def keep_region(self, retained: np.ndarray, label: int | None, threshold: float) -> np.ndarray:
        """Keep the nodes of a region above the threshold and leave its moments uncorrected.

        The weaker nodes give their strength to the nearest kept one and are cleared in the
        grids, so the region keeps its total strength and its weak fringe does not grow from
        step to step. Without a node above the threshold it keeps the strongest one. A label
        of None stands for the whole grid. Returns the retained nodes with the new ones added.
        """
        magnitude, strength = self.magnitude, self.strength
        region = magnitude > 0.0
        if label is not None:
            region &= self.labels == label
        is_retained = np.zeros(len(magnitude), dtype=bool)
        is_retained[retained] = True
        kept = region & (is_retained | (magnitude >= threshold))
        if not kept.any():
            kept[np.argmax(np.where(region, magnitude, -1.0))] = True
        cleared = np.flatnonzero(region & ~kept)
        if not len(cleared):
            raise RuntimeError("GBD moment correction has no additional diffused nodes to retain")
        kept_nodes = np.flatnonzero(kept)
        tree = cKDTree(self.box.indices(kept_nodes))
        target = kept_nodes[tree.query(self.box.indices(cleared))[1]]
        np.add.at(strength, target, strength[cleared])
        strength[cleared] = 0.0
        magnitude[cleared] = 0.0
        magnitude[target] = np.linalg.norm(strength[target], axis=-1)
        added = np.flatnonzero(kept & ~is_retained)
        required = len(retained) + len(added)
        if required > self.capacity:
            raise RuntimeError(
                f"GBD retention of {_region_name(label)} needs {required:,} particles, exceeding "
                f"max_n_particles={self.capacity:,}; increase the declared particle capacity"
            )
        return np.concatenate((retained, added))


def _region_name(label: int | None) -> str:
    """Return the name of a region in messages."""
    return "the complete cloud" if label is None else f"region {label}"


def nearest_in_sight(
    retained: _NodeSet, removed: _NodeSet, nearest: np.ndarray, crosses_wall: SegmentQuery
) -> np.ndarray:
    """Return the nearest retained node of each removed one that no wall hides.

    ``nearest`` holds the nearest one regardless of walls, and only the removed nodes for
    which it is hidden look further.
    """
    nearest = nearest.copy()
    hidden = np.concatenate(
        [
            crosses_wall(
                removed.position[start : start + _WALL_QUERY_CHUNK],
                retained.position[nearest[start : start + _WALL_QUERY_CHUNK]],
            )
            for start in range(0, len(removed), _WALL_QUERY_CHUNK)
        ]
    )
    pending = np.flatnonzero(hidden)
    if not len(pending):
        return nearest
    tree = cKDTree(retained.position, compact_nodes=False)
    # The ranks start at the first: the tree may order nodes at the same distance differently
    for first_rank in range(1, len(retained) + 1, _NEIGHBOUR_BATCH):
        ranks = np.arange(first_rank, min(first_rank + _NEIGHBOUR_BATCH, len(retained) + 1))
        still_hidden = []
        rows_per_query = _WALL_QUERY_CHUNK // len(ranks)
        for start in range(0, len(pending), rows_per_query):
            rows = pending[start : start + rows_per_query]
            sources = removed.position[rows]
            candidates = tree.query(sources, k=ranks, workers=worker_thread_count())[1]
            visible = ~crosses_wall(
                np.repeat(sources, len(ranks), axis=0),
                retained.position[candidates.reshape(-1)],
            ).reshape(candidates.shape)
            found = visible.any(axis=1)
            nearest[rows[found]] = candidates[found, visible[found].argmax(axis=1)]
            still_hidden.append(rows[~found])
        pending = np.concatenate(still_hidden)
        if not len(pending):
            return nearest
    raise RuntimeError(
        "GBD weak-strength removal has no fluid-connected retained node for a removed "
        "node; reduce the removal threshold or increase the regeneration cap."
    )


def shared_direction(*strengths: np.ndarray) -> np.ndarray | None:
    """Return the unit vector along which all the given strengths point, or None.

    The correction of such a field has to keep its direction: a general one would meet the
    moments with transverse strength that the flow does not have.
    """
    covariance = np.zeros((3, 3))
    for strength in strengths:
        strength = np.asarray(strength, dtype=np.float64)
        covariance += strength.T @ strength
    if not np.all(np.isfinite(covariance)):
        return None
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    total = float(eigenvalues.sum())
    if total <= 0.0 or total - eigenvalues[-1] > _DIRECTION_TOLERANCE * total:
        return None
    return eigenvectors[:, -1]


@dataclass(frozen=True, eq=False)
class _MomentBasis:
    """Constraints that the nine moments put on the strengths of a set of nodes.

    The strength of a node changes in proportion to its weight, along the columns of ``axes``.
    """

    weight: np.ndarray
    length: float
    axes: np.ndarray
    gram: np.ndarray

    @classmethod
    def on(cls, nodes: _NodeSet, spacing: float, direction: np.ndarray | None) -> _MomentBasis:
        """Return the constraints on a node set, weighted by its strength magnitudes.

        With a ``direction`` the strengths change along it alone.
        """
        magnitude = np.sqrt(np.einsum("ij,ij->i", nodes.strength, nodes.strength))
        total = float(magnitude.sum())
        if not np.isfinite(total) or total <= 0.0:
            raise RuntimeError("GBD moment correction has no finite retained strength")
        weight = magnitude / total
        squared_distance = np.einsum("ij,ij->i", nodes.position, nodes.position)
        length = max(float(np.sqrt(np.sum(weight * squared_distance))), spacing)
        axes = np.eye(3) if direction is None else np.ascontiguousarray(direction).reshape(3, 1)
        gram = _constraint_gram(nodes.position, weight, length, axes)
        return cls(weight, length, axes, gram)

    def add_correction(
        self, strength: np.ndarray, position: np.ndarray, missing: np.ndarray, label: int | None
    ) -> None:
        """Add to the strengths the smallest weighted change with the ``missing`` moments."""
        units = np.repeat([1.0, self.length, self.length**2], 3)
        multipliers, _, _, singular_values = np.linalg.lstsq(
            self.gram, missing / units, rcond=_RANK_TOLERANCE
        )
        rank, condition = _rank_and_condition(singular_values)
        needed_rank = _MOMENT_COUNT if self.axes.shape[1] == 3 else 1
        if rank < needed_rank or not condition <= _CONDITION_LIMIT:
            raise RuntimeError(
                "GBD moment correction constraints are rank-deficient or ill-conditioned for "
                f"{_region_name(label)}: rank={rank}, condition={condition:.6e}, "
                f"limit={_CONDITION_LIMIT:.6e}"
            )
        _add_constraint_forces(strength, position, self.weight, self.length, self.axes, multipliers)


def _rank_and_condition(singular_values: np.ndarray) -> tuple[int, float]:
    """Return the numerical rank and the condition number of the modes that count."""
    largest = singular_values[0]
    if not np.isfinite(largest) or largest <= 0.0:
        return 0, np.inf
    rank = int(np.count_nonzero(singular_values > _RANK_TOLERANCE * largest))
    return rank, float(largest / singular_values[rank - 1])


@njit(cache=True)
def _fill_constraints(x, y, z, axes, rows):  # pragma: no cover - compiled
    """Write the moments of a unit strength along each axis at one scaled position.

    Rows 0-2 hold the strength ``g``, 3-5 ``x x g`` and 6-8 ``x x (x x g) / 3``.
    """
    third = 1.0 / 3.0
    for m in range(axes.shape[1]):
        gx, gy, gz = axes[0, m], axes[1, m], axes[2, m]
        projection = x * gx + y * gy + z * gz
        radius_squared = x * x + y * y + z * z
        rows[0, m] = gx
        rows[1, m] = gy
        rows[2, m] = gz
        rows[3, m] = y * gz - z * gy
        rows[4, m] = z * gx - x * gz
        rows[5, m] = x * gy - y * gx
        rows[6, m] = (x * projection - radius_squared * gx) * third
        rows[7, m] = (y * projection - radius_squared * gy) * third
        rows[8, m] = (z * projection - radius_squared * gz) * third


@njit(cache=True)
def _constraint_gram(position, weight, length, axes):  # pragma: no cover - compiled
    """Return the 9 x 9 weighted Gram matrix of the constraints on all nodes."""
    gram = np.zeros((9, 9))
    rows = np.empty((9, axes.shape[1]))
    for n in range(position.shape[0]):
        _fill_constraints(
            position[n, 0] / length, position[n, 1] / length, position[n, 2] / length, axes, rows
        )
        for a in range(9):
            for b in range(a, 9):
                total = 0.0
                for m in range(axes.shape[1]):
                    total += rows[a, m] * rows[b, m]
                gram[a, b] += weight[n] * total
    for a in range(9):
        for b in range(a):
            gram[a, b] = gram[b, a]
    return gram


@njit(cache=True)
def _add_constraint_forces(  # pragma: no cover - compiled
    strength, position, weight, length, axes, multipliers
):
    """Add ``weight * axes @ rows.T @ multipliers`` to the strength of every node, in place."""
    rows = np.empty((9, axes.shape[1]))
    for n in range(position.shape[0]):
        _fill_constraints(
            position[n, 0] / length, position[n, 1] / length, position[n, 2] / length, axes, rows
        )
        for m in range(axes.shape[1]):
            amount = 0.0
            for a in range(9):
                amount += rows[a, m] * multipliers[a]
            for c in range(3):
                strength[n, c] += weight[n] * amount * axes[c, m]


def moment_sums(nodes: _NodeSet) -> np.ndarray:
    """Return the sums over a node set of its moments and of their magnitudes.

    Entries 0-2 hold the strength ``G``, 3-5 ``x x G``, 6-8 ``x x (x x G) / 3`` and 9-11 the
    sums of the magnitudes of the three.
    """
    return _moment_sums(nodes.position, nodes.strength)


@njit(cache=True)
def _moment_sums(position, strength):  # pragma: no cover - compiled
    """Sum with Neumaier's compensation, so rounding does not grow with the number of nodes."""
    total = np.zeros(12)
    compensation = np.zeros(12)
    term = np.empty(12)
    third = 1.0 / 3.0
    for n in range(position.shape[0]):
        x, y, z = position[n, 0], position[n, 1], position[n, 2]
        gx, gy, gz = strength[n, 0], strength[n, 1], strength[n, 2]
        lx = y * gz - z * gy
        ly = z * gx - x * gz
        lz = x * gy - y * gx
        ax = (y * lz - z * ly) * third
        ay = (z * lx - x * lz) * third
        az = (x * ly - y * lx) * third
        term[0], term[1], term[2] = gx, gy, gz
        term[3], term[4], term[5] = lx, ly, lz
        term[6], term[7], term[8] = ax, ay, az
        term[9] = np.sqrt(gx * gx + gy * gy + gz * gz)
        term[10] = np.sqrt(lx * lx + ly * ly + lz * lz)
        term[11] = np.sqrt(ax * ax + ay * ay + az * az)
        for m in range(12):
            partial = total[m] + term[m]
            if abs(total[m]) >= abs(term[m]):
                compensation[m] += (total[m] - partial) + term[m]
            else:
                compensation[m] += (term[m] - partial) + total[m]
            total[m] = partial
    return total + compensation
