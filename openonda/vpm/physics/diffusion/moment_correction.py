"""Weak-node removal with the nine-moment correction of the GBD regeneration.

Grid diffusion keeps the nodes whose strength reaches a threshold and drops the rest.
The dropped strength moves to its nearest retained node, and a weighted minimum-norm
correction then restores the total vortex strength, linear impulse and angular impulse of
the complete diffused field. The retained support is augmented first when its geometry
cannot carry the nine constraints, and a component whose correction would be too large
keeps its diffused field instead. It runs on the host; the sums over the nodes are compiled
kernels that hold a few scalars per node at a time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from openonda.core._numba import cacheable_njit as njit
from openonda.core.nearest_lattice_node import nearest_marked_node

# Removed nodes per batch of wall-visibility queries.
_WALL_QUERY_CHUNK = 65536

_GBD_MOMENT_RCOND = 1.0e-12
_GBD_MOMENT_CONDITION_LIMIT = 1.0e12
_GBD_MOMENT_RESIDUAL_LIMIT = 1.0e-5
# If the complete post-diffusion field has one vortex-vector direction, the
# moment correction must stay in that physical subspace.  A fully vector-valued
# nine-moment solve can otherwise satisfy the same global moments by inventing
# transverse strength components.
_GBD_DIRECTION_SUBSPACE_TOLERANCE = 1.0e-12
# A deficient support normally needs at most three replacements.  Limit the
# cap-full search to a small weakest-node frontier so each candidate is judged
# with fixed 9x9 algebra instead of an O(N_retained) trial cloud.
_GBD_MOMENT_REPLACEMENT_POOL_SIZE = 32
# A moment correction whose L1 change is comparable with the complete diffused
# field is no longer small.  Stop before mutating the production grid instead of
# accepting a cloud that meets the moments numerically but not physically.
_GBD_MOMENT_CORRECTION_FRACTION_LIMIT = 0.5


class GBDMomentCorrectionError(RuntimeError):
    """A retained support cannot safely represent its discarded moments.

    ``correction_label`` is the first fluid component that failed, or None for the
    complete cloud; ``correction_labels`` holds every component that failed in the
    same pass, so the caller can keep the diffused field of all of them at once.
    """

    def __init__(
        self,
        message: str,
        *,
        correction_label: int | None,
        correction_labels: tuple[int, ...] | None = None,
    ):
        super().__init__(message)
        self.correction_label = correction_label
        self.correction_labels = (
            (correction_label,) if correction_labels is None else tuple(correction_labels)
        )


def nearest_retained_lattice_nodes(
    survivor_index: np.ndarray, removed_index: np.ndarray
) -> np.ndarray:
    """Return, for each removed lattice node, the position in ``survivor_index`` of its nearest node.

    Both arguments are integer node indices of shape ``(n, 3)``. The distance is
    Euclidean in node indices; among equidistant survivors the choice is that of
    :func:`~openonda.core.nearest_lattice_node.nearest_marked_node`.
    """
    lower = np.minimum(survivor_index.min(axis=0), removed_index.min(axis=0))
    shape = tuple(
        int(n)
        for n in np.maximum(survivor_index.max(axis=0), removed_index.max(axis=0)) - lower + 1
    )
    survivor_flat = np.ravel_multi_index(tuple((survivor_index - lower).T), shape)
    removed_flat = np.ravel_multi_index(tuple((removed_index - lower).T), shape)
    marked = np.zeros(shape, dtype=bool)
    marked.ravel()[survivor_flat] = True
    nearest_flat = nearest_marked_node(marked).ravel()[removed_flat]
    del marked
    order = np.empty(int(np.prod(shape)), dtype=np.int64)
    order[survivor_flat] = np.arange(len(survivor_flat))
    return order[nearest_flat]


def nearest_fluid_connected_nodes(
    survivors: np.ndarray,
    removed: np.ndarray,
    segments_cross_wall: Callable | None = None,
    *,
    nearest: np.ndarray | None = None,
) -> np.ndarray:
    """Return nearest retained nodes, querying occluded alternatives in batches.

    ``nearest`` is the nearest retained node of each removed node when the caller
    already has it (see :func:`nearest_retained_lattice_nodes`); the search tree is
    then built only if a wall hides one of them.
    """
    tree = None

    def search_tree():
        nonlocal tree
        if tree is None:
            from scipy.spatial import cKDTree  # pyrefly: ignore[missing-module-attribute]

            tree = cKDTree(survivors, compact_nodes=False)
        return tree

    if nearest is None:
        nearest = search_tree().query(removed, k=1, workers=-1)[1]
    if segments_cross_wall is None:
        return nearest

    for start in range(0, len(removed), _WALL_QUERY_CHUNK):
        stop = min(start + _WALL_QUERY_CHUNK, len(removed))
        hidden = segments_cross_wall(removed[start:stop], survivors[nearest[start:stop]])
        nearest[start:stop][hidden] = -1
    pending = np.flatnonzero(nearest < 0)
    # Asking for a list of ranks stores only that list's results, rather than
    # a growing removed-by-retained matrix. Most removed nodes use the initial
    # nearest result; only those behind the wall enter these geometry queries.
    # The ranks start at the first: of several equidistant nodes the tree may
    # rank first another one than the hidden node found above.
    for first_rank in range(1, len(survivors) + 1, 32):
        if not len(pending):
            break
        ranks = np.arange(first_rank, min(first_rank + 32, len(survivors) + 1))
        batch_size = max(1, _WALL_QUERY_CHUNK // len(ranks))
        for start in range(0, len(pending), batch_size):
            rows = pending[start : start + batch_size]
            candidates = search_tree().query(removed[rows], k=ranks, workers=-1)[1]
            sources = np.broadcast_to(removed[rows, None, :], (*candidates.shape, 3))
            connected = ~segments_cross_wall(
                sources.reshape(-1, 3), survivors[candidates].reshape(-1, 3)
            ).reshape(candidates.shape)
            found = connected.any(axis=1)
            nearest[rows[found]] = candidates[found, connected[found].argmax(axis=1)]
        pending = pending[nearest[pending] < 0]
    if len(pending):
        raise RuntimeError(
            "GBD weak-strength removal has no fluid-connected retained node for a removed "
            "node; reduce the removal threshold or increase the regeneration cap."
        )
    return nearest


@njit(cache=True)
def _fill_constraint_rows(x, y, z, rows):  # pragma: no cover - compiled
    """Write the nine constraint rows of one scaled position; see ``moment_constraint_rows``."""
    third = 1.0 / 3.0
    radius_squared = x * x + y * y + z * z
    rows[:, :] = 0.0
    rows[0, 0] = rows[1, 1] = rows[2, 2] = 1.0
    rows[3, 1] = -z
    rows[3, 2] = y
    rows[4, 0] = z
    rows[4, 2] = -x
    rows[5, 0] = -y
    rows[5, 1] = x
    rows[6, 0] = (x * x - radius_squared) * third
    rows[6, 1] = x * y * third
    rows[6, 2] = x * z * third
    rows[7, 0] = y * x * third
    rows[7, 1] = (y * y - radius_squared) * third
    rows[7, 2] = y * z * third
    rows[8, 0] = z * x * third
    rows[8, 1] = z * y * third
    rows[8, 2] = (z * z - radius_squared) * third


@njit(cache=True)
def _moment_gram_kernel(
    position, weights, length_scale, direction, directional
):  # pragma: no cover
    """Weighted Gram matrix of the constraint rows, or of their projection on ``direction``."""
    gram = np.zeros((9, 9))
    rows = np.empty((9, 3))
    projected = np.empty(9)
    for n in range(position.shape[0]):
        _fill_constraint_rows(
            position[n, 0] / length_scale,
            position[n, 1] / length_scale,
            position[n, 2] / length_scale,
            rows,
        )
        weight = weights[n]
        if directional:
            for a in range(9):
                projected[a] = (
                    rows[a, 0] * direction[0]
                    + rows[a, 1] * direction[1]
                    + rows[a, 2] * direction[2]
                )
            for a in range(9):
                for b in range(a, 9):
                    gram[a, b] += weight * projected[a] * projected[b]
        else:
            for a in range(9):
                for b in range(a, 9):
                    gram[a, b] += weight * (
                        rows[a, 0] * rows[b, 0] + rows[a, 1] * rows[b, 1] + rows[a, 2] * rows[b, 2]
                    )
    for a in range(9):
        for b in range(a):
            gram[a, b] = gram[b, a]
    return gram


@njit(cache=True)
def _add_moment_correction(  # pragma: no cover - compiled
    strength, position, weights, length_scale, multipliers, direction, directional
):
    """Add the minimum-norm correction ``w_p R_p^T lambda`` to the strengths, in place."""
    rows = np.empty((9, 3))
    for n in range(position.shape[0]):
        _fill_constraint_rows(
            position[n, 0] / length_scale,
            position[n, 1] / length_scale,
            position[n, 2] / length_scale,
            rows,
        )
        if directional:
            scalar = 0.0
            for a in range(9):
                scalar += (
                    rows[a, 0] * direction[0]
                    + rows[a, 1] * direction[1]
                    + rows[a, 2] * direction[2]
                ) * multipliers[a]
            scalar *= weights[n]
            for c in range(3):
                strength[n, c] += scalar * direction[c]
        else:
            for c in range(3):
                value = 0.0
                for a in range(9):
                    value += rows[a, c] * multipliers[a]
                strength[n, c] += weights[n] * value


@njit(cache=True)
def _moment_state_kernel(position, strength):  # pragma: no cover - compiled
    """Compensated sums of the strength, impulse and angular impulse, and of their magnitudes.

    Entries 0-2 hold the sum of ``G``, 3-5 of ``x x G``, 6-8 of ``x x (x x G) / 3`` and
    9-11 of the magnitudes of the three. The sums use Neumaier's compensation, so their
    rounding error does not grow with the number of nodes.
    """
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


def moment_constraint_rows(scaled_position: np.ndarray) -> np.ndarray:
    """Return one bounded chunk of the nine GBD moment constraints."""
    radius_squared = np.einsum(
        "ij,ij->i",
        scaled_position,
        scaled_position,
    )
    rows = np.zeros((len(scaled_position), 9, 3), dtype=np.float64)
    rows[:, :3, :] = np.eye(3)
    rows[:, 3, 1] = -scaled_position[:, 2]
    rows[:, 3, 2] = scaled_position[:, 1]
    rows[:, 4, 0] = scaled_position[:, 2]
    rows[:, 4, 2] = -scaled_position[:, 0]
    rows[:, 5, 0] = -scaled_position[:, 1]
    rows[:, 5, 1] = scaled_position[:, 0]
    rows[:, 6:, :] = (
        np.einsum("ij,ik->ijk", scaled_position, scaled_position)
        - radius_squared[:, None, None] * np.eye(3)
    ) / 3.0
    return rows


def moment_gram(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    particle_spacing: float,
    direction: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Build the bounded-memory weighted moment Gram matrix.

    With a ``direction`` the corrections are restricted to the one vector direction
    of a rank-one field; the constraint rows are projected onto it.
    """
    support = "moment" if direction is None else "directional moment"
    weight_magnitude = np.sqrt(np.einsum("ij,ij->i", vortex_strength, vortex_strength))
    weight_sum = float(weight_magnitude.sum(dtype=np.float64))
    if not np.isfinite(weight_sum) or weight_sum <= 0.0:
        raise RuntimeError(f"GBD {support} support has no finite retained strength")
    weights = weight_magnitude / weight_sum
    length_scale = max(
        float(
            np.sqrt(
                np.sum(
                    weights
                    * np.einsum(
                        "ij,ij->i",
                        position,
                        position,
                    )
                )
            )
        ),
        float(particle_spacing),
    )
    gram = _moment_gram_kernel(
        np.ascontiguousarray(position, dtype=np.float64),
        weights,
        length_scale,
        np.zeros(3) if direction is None else np.ascontiguousarray(direction, dtype=np.float64),
        direction is not None,
    )
    return gram, length_scale, weights


def rank_one_direction(*vortex_strengths: np.ndarray) -> np.ndarray | None:
    """Return the shared vortex-vector direction of a rank-one field, if any."""
    covariance = np.zeros((3, 3), dtype=np.float64)
    for vortex_strength in vortex_strengths:
        strength = np.asarray(vortex_strength, dtype=np.float64)
        covariance += strength.T @ strength
    if not np.all(np.isfinite(covariance)):
        return None
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    total_energy = float(eigenvalues.sum(dtype=np.float64))
    if total_energy <= 0.0:
        return None
    transverse_fraction = max(0.0, total_energy - float(eigenvalues[-1])) / total_energy
    if transverse_fraction > _GBD_DIRECTION_SUBSPACE_TOLERANCE:
        return None
    return eigenvectors[:, -1]


def moment_gram_quality(gram: np.ndarray) -> tuple[int, float]:
    """Return numerical rank and condition under the moment-correction limits."""
    if not np.all(np.isfinite(gram)):
        return 0, float("inf")
    singular_values = np.linalg.svd(gram, compute_uv=False)
    if len(singular_values) == 0 or singular_values[0] <= 0.0:
        return 0, float("inf")
    cutoff = _GBD_MOMENT_RCOND * singular_values[0]
    rank = int(np.count_nonzero(singular_values > cutoff))
    condition = (
        float("inf")
        if rank == 0 or singular_values[rank - 1] <= 0.0
        else float(singular_values[0] / singular_values[rank - 1])
    )
    return rank, condition


class _LabelGroups:
    """Positions of the entries of an array that hold each label, found by one sort."""

    def __init__(self, labels: np.ndarray) -> None:
        self._order = np.argsort(labels, kind="stable")
        self._labels, first = np.unique(labels[self._order], return_index=True)
        self._bounds = np.append(first, len(labels))

    def members(self, label: int) -> np.ndarray:
        """Positions of ``label``, ascending; empty when no entry holds it."""
        group = int(np.searchsorted(self._labels, label))
        if group == len(self._labels) or self._labels[group] != label:
            return self._order[:0]
        return self._order[self._bounds[group] : self._bounds[group + 1]]


def _quality_improves(trial_rank: int, trial_condition: float, rank: int, condition: float) -> bool:
    """Whether a trial support has a higher rank, or the same rank and a lower condition."""
    if trial_rank != rank:
        return trial_rank > rank
    if not np.isfinite(trial_condition):
        return False
    return not np.isfinite(condition) or trial_condition < condition * (1.0 - 1.0e-10)


@dataclass(frozen=True)
class _CloudGroups:
    """Members of each label among the nonzero, retained and candidate nodes."""

    nonzero: _LabelGroups
    retained: _LabelGroups
    candidate: _LabelGroups


class _SupportAugmentation:
    """Selected lattice nodes of a moment correction, augmented scope by scope.

    The selection is the retained nodes, replaced in place, followed by the nodes
    appended here. A candidate is never one of the retained nodes, so it is selected
    exactly when it is in ``introduced``.
    """

    def __init__(
        self,
        flat_grid: np.ndarray,
        flat_magnitude: np.ndarray,
        shape: tuple[int, ...],
        grid_min_np: np.ndarray,
        particle_spacing: float,
        cap: int,
        retained_flat: np.ndarray,
        nonzero_flat: np.ndarray,
        candidate_flat: np.ndarray,
        groups: _CloudGroups | None,
    ) -> None:
        self.flat_grid = flat_grid
        self.flat_magnitude = flat_magnitude
        self.shape = shape
        self.grid_min_np = grid_min_np
        self.particle_spacing = particle_spacing
        self.cap = cap
        self.nonzero_flat = nonzero_flat
        self.candidate_flat = candidate_flat
        self.groups = groups
        self.selected_base = retained_flat.copy()
        self.selected_extra: list[int] = []
        self.introduced: set[int] = set()
        self.retired: set[int] = set()

    def selected_count(self) -> int:
        """Return the number of selected nodes."""
        return len(self.selected_base) + len(self.selected_extra)

    def selection(self) -> np.ndarray:
        """Return the flat indices of every selected node."""
        return np.concatenate((self.selected_base, np.asarray(self.selected_extra, dtype=np.int64)))

    def support_geometry(self, selected_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the float64 positions and strengths of the given flat nodes."""
        sx, sy, sz = np.unravel_index(selected_flat, self.shape)
        position = np.stack(
            [
                self.grid_min_np[0] + sx * self.particle_spacing,
                self.grid_min_np[1] + sy * self.particle_spacing,
                self.grid_min_np[2] + sz * self.particle_spacing,
            ],
            axis=1,
        ).astype(np.float64)
        strength = self.flat_grid[selected_flat].astype(np.float64)
        return position, strength

    def support_gram(
        self, selected_flat: np.ndarray, direction: np.ndarray | None
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Return the moment Gram matrix, length scale and weights of the given nodes."""
        position, strength = self.support_geometry(selected_flat)
        return moment_gram(position, strength, self.particle_spacing, direction)

    def support_quality(
        self, selected_flat: np.ndarray, direction: np.ndarray | None
    ) -> tuple[int, float]:
        """Return the rank and condition of the moment basis of the given nodes."""
        if len(selected_flat) < 4:
            return 0, float("inf")
        gram, _length_scale, _weights = self.support_gram(selected_flat, direction)
        return moment_gram_quality(gram)

    def augment_scope(self, label: int | None) -> None:
        """Add or exchange nodes until the scope's moment basis has full rank.

        Raises when the cap leaves no exchange that reaches full rank.
        """
        scope = _AugmentationScope(self, label)
        # A per-group correction needs no basis for a group from which no
        # node was removed.
        if len(scope.candidates) == 0:
            return
        direction = rank_one_direction(self.flat_grid[scope.nonzero])
        # A scalar strength correction along one fixed 3-D direction has
        # at most six independent moment modes. Degenerate geometries can carry
        # fewer, so the target is the rank of the complete support before removal.
        target_rank = 9
        if direction is not None:
            complete_gram, _complete_scale, _complete_weights = self.support_gram(
                scope.nonzero, direction
            )
            target_rank, _complete_condition = moment_gram_quality(complete_gram)

        rank, condition = self.support_quality(scope.selection(), direction)
        if rank == target_rank and condition <= _GBD_MOMENT_CONDITION_LIMIT:
            return
        candidate_order = np.argsort(-self.flat_magnitude[scope.candidates], kind="stable")
        candidates = scope.candidates[candidate_order]
        filled = self._fill_capacity(scope, candidates, direction, target_rank, rank, condition)
        if filled is None:
            return
        rank, condition = filled
        rank, condition, done = self._exchange_at_cap(
            scope, candidates, direction, target_rank, rank, condition
        )
        if done:
            return
        scope_name = "the complete cloud" if label is None else f"group {label!r}"
        raise RuntimeError(
            "GBD moment correction cannot form full-rank support within the "
            f"regeneration cap for {scope_name}: rank={rank}/{target_rank}, "
            f"condition={condition:.6e}, retained={self.selected_count():,}, cap={self.cap:,}"
        )

    def _fill_capacity(
        self,
        scope: _AugmentationScope,
        candidates: np.ndarray,
        direction: np.ndarray | None,
        target_rank: int,
        rank: int,
        condition: float,
    ) -> tuple[int, float] | None:
        """Append the strongest candidates while the cap allows.

        Returns None once the basis is complete or every candidate is selected, and
        otherwise the rank and condition when the cap is reached.
        """
        for candidate in candidates:
            if self.selected_count() >= self.cap:
                return rank, condition
            candidate_int = int(candidate)
            if candidate_int in self.introduced:
                continue
            self.selected_extra.append(candidate_int)
            scope.extra_positions.append(self.selected_count() - 1)
            self.introduced.add(candidate_int)
            rank, condition = self.support_quality(scope.selection(), direction)
            if rank == target_rank and condition <= _GBD_MOMENT_CONDITION_LIMIT:
                return None
        # Every nonzero node in this scope is now retained, so there is
        # no discarded strength for its moment basis to redistribute.
        return None

    def _exchange_at_cap(
        self,
        scope: _AugmentationScope,
        candidates: np.ndarray,
        direction: np.ndarray | None,
        target_rank: int,
        rank: int,
        condition: float,
    ) -> tuple[int, float, bool]:
        """Exchange weak selected nodes for stronger candidates that improve the basis.

        A full cap can still leave a deficient support, for example four nearly
        collinear strongest nodes. Returns the final rank and condition and whether
        the basis is complete.
        """
        while self.selected_count() >= self.cap:
            scoped_flat = scope.selection()
            if len(scoped_flat) < 4:
                break
            position, strength = self.support_geometry(scoped_flat)
            gram, length_scale, _weights = self.support_gram(scoped_flat, direction)
            rank, condition = moment_gram_quality(gram)
            if rank == target_rank and condition <= _GBD_MOMENT_CONDITION_LIMIT:
                return rank, condition, True
            raw_gram = gram * float(np.linalg.norm(strength, axis=1).sum(dtype=np.float64))
            weakest_order = np.argsort(self.flat_magnitude[scoped_flat], kind="stable")[
                :_GBD_MOMENT_REPLACEMENT_POOL_SIZE
            ]
            accepted, rank, condition = self._accept_exchange(
                scope,
                candidates,
                direction,
                raw_gram,
                length_scale,
                position[weakest_order],
                strength[weakest_order],
                scope.selection(with_indices=True)[weakest_order],
                scoped_flat[weakest_order],
                rank,
                condition,
            )
            if not accepted:
                break
            if rank == target_rank and condition <= _GBD_MOMENT_CONDITION_LIMIT:
                return rank, condition, True
        return rank, condition, False

    def _accept_exchange(
        self,
        scope: _AugmentationScope,
        candidates: np.ndarray,
        direction: np.ndarray | None,
        raw_gram: np.ndarray,
        length_scale: float,
        replacement_position: np.ndarray,
        replacement_strength: np.ndarray,
        replacement_indices: np.ndarray,
        replacement_flat: np.ndarray,
        rank: int,
        condition: float,
    ) -> tuple[bool, int, float]:
        """Exchange the first, strongest candidate that strictly improves the basis.

        Returns whether an exchange was made and the resulting rank and condition.
        """
        replacement_rows = moment_constraint_rows(replacement_position / length_scale)
        if direction is not None:
            replacement_rows = np.einsum("ijk,k->ij", replacement_rows, direction)
            replacement_contributions = np.einsum(
                "i,ij,ik->ijk",
                np.linalg.norm(replacement_strength, axis=1),
                replacement_rows,
                replacement_rows,
            )
        else:
            replacement_contributions = np.einsum(
                "i,ijk,ilk->ijl",
                np.linalg.norm(replacement_strength, axis=1),
                replacement_rows,
                replacement_rows,
            )
        for candidate in candidates:
            candidate_int = int(candidate)
            if candidate_int in self.introduced or candidate_int in self.retired:
                continue
            cx, cy, cz = np.unravel_index(candidate_int, self.shape)
            candidate_position = np.asarray(
                [
                    self.grid_min_np[0] + cx * self.particle_spacing,
                    self.grid_min_np[1] + cy * self.particle_spacing,
                    self.grid_min_np[2] + cz * self.particle_spacing,
                ],
                dtype=np.float64,
            )
            candidate_rows = moment_constraint_rows(candidate_position[None, :] / length_scale)[0]
            if direction is not None:
                candidate_rows = candidate_rows @ direction
                candidate_contribution = self.flat_magnitude[candidate_int] * np.outer(
                    candidate_rows, candidate_rows
                )
            else:
                candidate_contribution = self.flat_magnitude[candidate_int] * (
                    candidate_rows @ candidate_rows.T
                )
            improving_replacements: list[int] = []
            for local_index, removed_contribution in enumerate(replacement_contributions):
                trial_gram = raw_gram - removed_contribution + candidate_contribution
                trial_rank, trial_condition = moment_gram_quality(trial_gram)
                if _quality_improves(trial_rank, trial_condition, rank, condition):
                    improving_replacements.append(local_index)
            # The replacements are weakest first, so a stronger selected node is kept
            # unless the exact recomputed support of a weaker exchange does not improve.
            for local_index in improving_replacements:
                replacement_index = int(replacement_indices[local_index])
                removed_flat = int(replacement_flat[local_index])
                scope.replace_selected(replacement_index, candidate_int)
                trial_rank, trial_condition = self.support_quality(scope.selection(), direction)
                if not _quality_improves(trial_rank, trial_condition, rank, condition):
                    scope.replace_selected(replacement_index, removed_flat)
                    continue
                self.retired.add(removed_flat)
                self.introduced.discard(removed_flat)
                self.introduced.add(candidate_int)
                return True, trial_rank, trial_condition
        return False, rank, condition


class _AugmentationScope:
    """The selected nodes of one label, or of the whole cloud, during augmentation."""

    def __init__(self, augmentation: _SupportAugmentation, label: int | None) -> None:
        self._augmentation = augmentation
        groups = augmentation.groups
        scoped = label is not None and groups is not None
        # Positions in the selection of the nodes of this scope: its retained nodes,
        # then the nodes appended while this scope is augmented.
        self.base_positions = (
            groups.retained.members(label)
            if scoped
            else np.arange(len(augmentation.selected_base), dtype=np.int64)
        )
        self.extra_positions: list[int] = []
        self.candidates = (
            augmentation.candidate_flat[groups.candidate.members(label)]
            if scoped
            else augmentation.candidate_flat
        )
        self.nonzero = (
            augmentation.nonzero_flat[groups.nonzero.members(label)]
            if scoped
            else augmentation.nonzero_flat
        )

    def selection(self, *, with_indices: bool = False) -> np.ndarray:
        """Return the flat nodes of the scope, or their positions in the selection."""
        if with_indices:
            return np.concatenate(
                (self.base_positions, np.asarray(self.extra_positions, dtype=np.int64))
            )
        augmentation = self._augmentation
        offset = len(augmentation.selected_base)
        appended = np.asarray(
            [augmentation.selected_extra[position - offset] for position in self.extra_positions],
            dtype=np.int64,
        )
        return np.concatenate((augmentation.selected_base[self.base_positions], appended))

    def replace_selected(self, position: int, node: int) -> None:
        """Put ``node`` at ``position`` of the selection."""
        augmentation = self._augmentation
        if position < len(augmentation.selected_base):
            augmentation.selected_base[position] = node
        else:
            augmentation.selected_extra[position - len(augmentation.selected_base)] = node


def augment_moment_correction_support(
    grid_np: np.ndarray,
    vortex_strength_magnitude: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
    iz: np.ndarray,
    grid_min_np: np.ndarray,
    particle_spacing: float,
    cap: int,
    labels: np.ndarray | None = None,
    strict_labels: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
    """Introduce the strongest removed nodes needed for a well-conditioned moment basis.

    The threshold/cap selection remains the physical decision on the particle
    count.  This method only augments that set when its geometry cannot
    carry the nine moment constraints.  It first fills unused
    capacity, then (only when the cap is full) exchanges the weakest
    retained node for the strongest discarded candidate that improves the
    moment basis.  It never exceeds the cap.

    The final boolean selects a moment correction per group.  If any group
    was sparse in the original threshold result, the correction is global.
    """
    shape = vortex_strength_magnitude.shape
    flat_grid = grid_np.reshape(-1, 3)
    flat_magnitude = vortex_strength_magnitude.reshape(-1)
    retained_flat = np.ravel_multi_index((ix, iy, iz), shape).astype(np.int64)
    nonzero_flat = np.flatnonzero(flat_magnitude > 0.0)
    if len(retained_flat) >= len(nonzero_flat):
        return ix, iy, iz, 0, False

    retained_marker = np.zeros(flat_magnitude.shape, dtype=bool)
    retained_marker[retained_flat] = True
    candidate_flat = nonzero_flat[~retained_marker[nonzero_flat]]

    flat_labels = None if labels is None else np.asarray(labels).reshape(-1)
    preserve_groups = False
    unique_labels: np.ndarray | None = None
    groups: _CloudGroups | None = None
    if flat_labels is not None:
        # One sort per array gives the members of every label; a scan of the whole
        # cloud for each label would cost the cloud size times the number of labels.
        groups = _CloudGroups(
            nonzero=_LabelGroups(flat_labels[nonzero_flat]),
            retained=_LabelGroups(flat_labels[retained_flat]),
            candidate=_LabelGroups(flat_labels[candidate_flat]),
        )
        unique_labels = np.unique(flat_labels[nonzero_flat])

        def minimum_group_support(label: int) -> int:
            group_nonzero = nonzero_flat[groups.nonzero.members(label)]
            return 6 if rank_one_direction(flat_grid[group_nonzero]) is not None else 4

        preserve_groups = strict_labels or (
            len(unique_labels) > 1
            and all(
                len(groups.retained.members(label)) >= minimum_group_support(int(label))
                for label in unique_labels
            )
        )

    augmentation = _SupportAugmentation(
        flat_grid,
        flat_magnitude,
        shape,
        grid_min_np,
        particle_spacing,
        cap,
        retained_flat,
        nonzero_flat,
        candidate_flat,
        groups,
    )
    if preserve_groups:
        assert unique_labels is not None
        for label in unique_labels:
            augmentation.augment_scope(int(label))
    else:
        augmentation.augment_scope(None)

    augmented_ix, augmented_iy, augmented_iz = np.unravel_index(augmentation.selection(), shape)
    return (
        np.asarray(augmented_ix),
        np.asarray(augmented_iy),
        np.asarray(augmented_iz),
        len(augmentation.introduced),
        preserve_groups,
    )


def retain_diffused_component(
    grid_np: np.ndarray,
    magnitude: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
    iz: np.ndarray,
    cap: int,
    labels: np.ndarray | None,
    correction_label: int | None,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Keep a component whose moment correction is too large, without its sub-threshold fringe.

    A rank-complete retained basis can still need an excessive strength correction when a
    small disconnected component loses much of its local strength. The component keeps its
    nodes at or above the regeneration ``threshold`` (its strongest node when none reaches
    it), and every weaker node of the component adds its vortex strength to the nearest
    kept node of the same component and is cleared. The component's total strength is kept
    exactly; its higher moments change by at most the cleared strength times the distance
    to the node that took it. Keeping every nonzero diffused node instead let a fringe of
    near-zero nodes grow by one lattice shell per step, each step failing the correction
    again (a rotor run gained thousands of empty particles per step ahead of its wake).
    ``grid_np`` and ``magnitude`` are updated in place. Capacity remains a hard limit.
    """
    component = magnitude > 0.0
    if correction_label is not None:
        if labels is None:
            raise RuntimeError(
                "GBD retention of a diffused component requires its correction labels"
            )
        component &= labels == correction_label
    retained = np.zeros(magnitude.shape, dtype=bool)
    retained[ix, iy, iz] = True
    keep = component & (retained | (magnitude >= threshold))
    if not keep.any():
        strongest = np.unravel_index(
            int(np.argmax(np.where(component, magnitude, -1.0))), magnitude.shape
        )
        keep[strongest] = True
    cleared = component & ~keep
    if not cleared.any():
        raise RuntimeError("GBD moment correction has no additional diffused nodes to retain")
    kept_index = np.argwhere(keep)
    cleared_index = np.argwhere(cleared)
    from scipy.spatial import cKDTree

    _, nearest = cKDTree(kept_index).query(cleared_index)
    target = kept_index[nearest]
    np.add.at(
        grid_np,
        (target[:, 0], target[:, 1], target[:, 2]),
        grid_np[cleared_index[:, 0], cleared_index[:, 1], cleared_index[:, 2]],
    )
    grid_np[cleared] = 0.0
    magnitude[cleared] = 0.0
    touched = np.unique(target, axis=0)
    magnitude[touched[:, 0], touched[:, 1], touched[:, 2]] = np.linalg.norm(
        grid_np[touched[:, 0], touched[:, 1], touched[:, 2]], axis=-1
    )
    added_ix, added_iy, added_iz = np.where(keep & ~retained)
    added_count = len(added_ix)
    required = len(ix) + added_count
    if required > cap:
        scope = "the complete cloud" if correction_label is None else f"group {correction_label}"
        raise RuntimeError(
            "GBD retention of the diffused field of "
            f"{scope} needs {required:,} particles, exceeding max_n_particles={cap:,}; "
            "increase the declared particle capacity"
        )
    return (
        np.concatenate((ix, added_ix)),
        np.concatenate((iy, added_iy)),
        np.concatenate((iz, added_iz)),
        added_count,
    )


_MomentState = tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[float, float, float]]


def _moment_state(position: np.ndarray, vortex_strength: np.ndarray) -> _MomentState:
    """Return the strength, linear and angular moments of nodes and their magnitude scales."""
    sums = _moment_state_kernel(
        np.ascontiguousarray(position, dtype=np.float64),
        np.ascontiguousarray(vortex_strength, dtype=np.float64),
    )
    moments = (sums[0:3], sums[3:6], sums[6:9])
    scales = (float(sums[9]), float(sums[10]), float(sums[11]))
    return moments, scales


def _normalized_moment_residuals(
    survivor_position: np.ndarray,
    stored: np.ndarray,
    survivor_state: _MomentState,
    removed_state: _MomentState,
    particle_spacing: float,
) -> tuple[np.ndarray, float]:
    """Return the normalized moment residuals of the stored field and the strength scale.

    The target is the moments of the survivors and the removed nodes together.
    """
    survivor_moments, survivor_scales = survivor_state
    removed_moments, removed_scales = removed_state
    target_moments = tuple(
        survivor + removed
        for survivor, removed in zip(survivor_moments, removed_moments, strict=True)
    )
    target_scales = tuple(
        survivor + removed
        for survivor, removed in zip(survivor_scales, removed_scales, strict=True)
    )
    actual_moments, _actual_scales = _moment_state(survivor_position, stored)
    complete_strength_scale = max(target_scales[0], np.finfo(np.float64).tiny)
    position_scale = max(
        float(np.sqrt(np.einsum("ij,ij->i", survivor_position, survivor_position).mean())),
        float(particle_spacing),
    )
    normalization = (
        complete_strength_scale,
        max(target_scales[1], complete_strength_scale * position_scale),
        max(target_scales[2], complete_strength_scale * position_scale**2),
    )
    relative_residual = np.asarray(
        [
            np.linalg.norm(target - actual) / scale
            for target, actual, scale in zip(
                target_moments, actual_moments, normalization, strict=True
            )
        ],
        dtype=np.float64,
    )
    return relative_residual, complete_strength_scale


def _moment_multipliers(
    gram: np.ndarray,
    right_hand_side: np.ndarray,
    directional: bool,
    scope: str,
) -> np.ndarray:
    """Solve the moment constraints for their multipliers; raise on a poor basis.

    A directional basis may be rank-deficient; the full basis needs all nine modes.
    """
    multipliers, _residual, rank, singular_values = np.linalg.lstsq(
        gram,
        right_hand_side,
        rcond=_GBD_MOMENT_RCOND,
    )
    if directional:
        condition = (
            float("inf")
            if rank == 0 or singular_values[rank - 1] <= 0.0
            else float(singular_values[0] / singular_values[rank - 1])
        )
        if not np.isfinite(condition) or condition > _GBD_MOMENT_CONDITION_LIMIT:
            raise RuntimeError(
                "GBD directional moment correction constraints are ill-conditioned "
                f"for {scope}: rank={rank}, condition={condition:.6e}, "
                f"limit={_GBD_MOMENT_CONDITION_LIMIT:.6e}"
            )
        if not np.all(np.isfinite(multipliers)):
            raise RuntimeError(
                f"GBD directional moment correction produced non-finite multipliers for {scope}"
            )
        return multipliers
    condition = (
        float("inf")
        if len(singular_values) == 0 or singular_values[-1] <= 0.0
        else float(singular_values[0] / singular_values[-1])
    )
    if rank < 9 or not np.isfinite(condition) or condition > _GBD_MOMENT_CONDITION_LIMIT:
        raise RuntimeError(
            "GBD moment correction constraints are rank-deficient or ill-conditioned "
            f"for {scope}: rank={rank}/9, condition={condition:.6e}, "
            f"limit={_GBD_MOMENT_CONDITION_LIMIT:.6e}"
        )
    if not np.all(np.isfinite(multipliers)):
        raise RuntimeError(f"GBD moment correction produced non-finite multipliers for {scope}")
    return multipliers


class _MomentRedistribution:
    """Nearest-node coarsening and moment correction of the removed strength of a lattice."""

    def __init__(
        self,
        storage_dtype: np.dtype,
        particle_spacing: float,
        diagnostics: dict[str, bool | int | float] | None,
        segments_cross_wall: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
    ) -> None:
        self.storage_dtype = storage_dtype
        self.particle_spacing = particle_spacing
        self.diagnostics = diagnostics
        self.segments_cross_wall = segments_cross_wall

    def validate(
        self,
        survivor_position: np.ndarray,
        raw_survivor_strength: np.ndarray,
        removed_position: np.ndarray,
        removed_strength: np.ndarray,
        corrected: np.ndarray,
        *,
        scope: str,
        record_diagnostics: bool = False,
        correction_label: int | None = None,
        survivor_state: _MomentState | None = None,
        removed_state: _MomentState | None = None,
    ) -> np.ndarray:
        """Cast the corrected strengths to storage precision and check their moments.

        Raises when the stored moments miss the target or the correction is excessive.
        """
        stored = corrected.astype(self.storage_dtype, copy=False)
        stored_float64 = stored.astype(np.float64, copy=False)
        if not np.all(np.isfinite(stored_float64)):
            raise RuntimeError(f"GBD moment correction produced non-finite strengths for {scope}")

        # The states of the unchanged inputs are those the redistribution measured.
        relative_residual, complete_strength_scale = _normalized_moment_residuals(
            survivor_position,
            stored_float64,
            survivor_state or _moment_state(survivor_position, raw_survivor_strength),
            removed_state or _moment_state(removed_position, removed_strength),
            self.particle_spacing,
        )
        correction_fraction = float(
            np.linalg.norm(stored_float64 - raw_survivor_strength, axis=1).sum(dtype=np.float64)
            / complete_strength_scale
        )
        if not np.all(np.isfinite(relative_residual)) or np.any(
            relative_residual > _GBD_MOMENT_RESIDUAL_LIMIT
        ):
            message = (
                "GBD moment correction failed after the cast to storage precision for "
                f"{scope}: normalized residuals "
                f"gamma={relative_residual[0]:.6e}, "
                f"linear={relative_residual[1]:.6e}, "
                f"angular={relative_residual[2]:.6e}, "
                f"limit={_GBD_MOMENT_RESIDUAL_LIMIT:.6e}; "
                f"correction fraction={correction_fraction:.6e}"
            )
            # Large cancelling corrections from nearly dependent constraints
            # (e.g. one slab layer) lose the moments when cast to storage
            # precision. A fluid component keeps its diffused field instead.
            if correction_label is not None:
                raise GBDMomentCorrectionError(message, correction_label=correction_label)
            raise RuntimeError(message)

        if (
            not np.isfinite(correction_fraction)
            or correction_fraction > _GBD_MOMENT_CORRECTION_FRACTION_LIMIT
        ):
            raise GBDMomentCorrectionError(
                "GBD moment correction requires an excessive strength correction for "
                f"{scope}: fraction={correction_fraction:.6e}, "
                f"limit={_GBD_MOMENT_CORRECTION_FRACTION_LIMIT:.6e}",
                correction_label=correction_label,
            )
        if record_diagnostics and self.diagnostics is not None:
            self.diagnostics.update(
                correction_fraction=correction_fraction,
                normalized_vortex_strength_residual=float(relative_residual[0]),
                normalized_linear_impulse_residual=float(relative_residual[1]),
                normalized_angular_impulse_residual=float(relative_residual[2]),
            )
        return stored

    def redistribute(
        self,
        survivor_position: np.ndarray,
        survivor_vortex_strength: np.ndarray,
        removed_position: np.ndarray,
        removed_vortex_strength: np.ndarray,
        nearest: np.ndarray,
        *,
        scope: str,
        record_diagnostics: bool = False,
        correction_label: int | None = None,
    ) -> np.ndarray:
        """Move removed strength to its nearest survivor, then restore the nine moments."""
        weight_magnitude = np.linalg.norm(survivor_vortex_strength, axis=1)
        weight_sum = float(weight_magnitude.sum())
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            raise RuntimeError(f"GBD moment correction has no finite retained strength for {scope}")
        if len(removed_position) == 0:
            return survivor_vortex_strength.astype(self.storage_dtype, copy=False)

        nearest = nearest_fluid_connected_nodes(
            survivor_position, removed_position, self.segments_cross_wall, nearest=nearest
        )
        corrected = survivor_vortex_strength.copy()
        for component in range(3):
            corrected[:, component] += np.bincount(
                nearest,
                weights=removed_vortex_strength[:, component],
                minlength=len(corrected),
            )

        survivor_state = _moment_state(survivor_position, survivor_vortex_strength)
        removed_state = _moment_state(removed_position, removed_vortex_strength)
        corrected_moments, _corrected_scales = _moment_state(survivor_position, corrected)
        residuals = tuple(
            survivor + removed - current
            for survivor, removed, current in zip(
                survivor_state[0], removed_state[0], corrected_moments, strict=True
            )
        )
        if any(np.any(np.abs(residual) > 0.0) for residual in residuals):
            corrected = self._moment_corrected(
                survivor_position,
                survivor_vortex_strength,
                removed_vortex_strength,
                corrected,
                residuals,
                scope,
            )
        return self.validate(
            survivor_position,
            survivor_vortex_strength,
            removed_position,
            removed_vortex_strength,
            corrected,
            scope=scope,
            record_diagnostics=record_diagnostics,
            correction_label=correction_label,
            survivor_state=survivor_state,
            removed_state=removed_state,
        )

    def _moment_corrected(
        self,
        survivor_position: np.ndarray,
        survivor_vortex_strength: np.ndarray,
        removed_vortex_strength: np.ndarray,
        corrected: np.ndarray,
        residuals: tuple[np.ndarray, ...],
        scope: str,
    ) -> np.ndarray:
        """Return the coarsened strengths plus the minimum-norm moment correction."""
        if len(survivor_position) < 4:
            raise RuntimeError(
                "GBD moment correction requires at least four retained nodes "
                f"for {scope}; got {len(survivor_position)}"
            )
        direction = rank_one_direction(survivor_vortex_strength, removed_vortex_strength)
        gram, length_scale, weights = moment_gram(
            survivor_position,
            survivor_vortex_strength,
            self.particle_spacing,
            direction,
        )
        right_hand_side = np.concatenate(
            (
                residuals[0],
                residuals[1] / length_scale,
                residuals[2] / length_scale**2,
            )
        )
        if not np.all(np.isfinite(gram)) or not np.all(np.isfinite(right_hand_side)):
            raise RuntimeError(f"GBD moment correction formed non-finite constraints for {scope}")
        multipliers = _moment_multipliers(gram, right_hand_side, direction is not None, scope)
        moment_corrected = corrected.copy()
        _add_moment_correction(
            moment_corrected,
            survivor_position,
            weights,
            length_scale,
            multipliers,
            np.zeros(3) if direction is None else np.ascontiguousarray(direction, dtype=np.float64),
            direction is not None,
        )
        return moment_corrected

    def redistribute_by_label(
        self,
        retained: _LatticeNodes,
        discarded: _LatticeNodes,
        nearest: np.ndarray,
        strict_labels: bool,
    ) -> np.ndarray:
        """Correct each label on its own; a sparse label corrects the complete cloud.

        Raises one error that names every label whose correction fails.
        """
        unique_labels = np.union1d(retained.labels, discarded.labels)
        if len(unique_labels) == 1:
            return self.redistribute(
                retained.position,
                retained.strength,
                discarded.position,
                discarded.strength,
                nearest,
                scope=f"group {unique_labels[0]!r}",
                record_diagnostics=True,
                correction_label=int(unique_labels[0]),
            )
        # The members of each label come from one sort, and the work of a label is
        # proportional to its own size.
        survivor_groups = _LabelGroups(retained.labels)
        discarded_groups = _LabelGroups(discarded.labels)
        position_in_group = np.empty(len(retained.labels), dtype=np.int64)
        corrected = np.zeros_like(retained.strength)
        # The components are independent, so one pass finds every one that fails.
        failures: list[GBDMomentCorrectionError] = []
        for label in unique_labels:
            survivors = survivor_groups.members(label)
            removed = discarded_groups.members(label)
            if not len(removed):
                corrected[survivors] = retained.strength[survivors]
                continue
            if len(survivors) < 4:
                if strict_labels:
                    raise RuntimeError(
                        "GBD weak-strength removal has insufficient support in a fluid "
                        "component; increase the regeneration cap or reduce the removal "
                        "threshold."
                    )
                return self.redistribute(
                    retained.position,
                    retained.strength,
                    discarded.position,
                    discarded.strength,
                    nearest,
                    scope=f"the complete cloud (sparse group {label!r})",
                    record_diagnostics=True,
                )
            # The nearest retained node of the cloud serves where it has this label; the
            # few removed nodes that lie closer to another label search their own.
            position_in_group[survivors] = np.arange(len(survivors))
            group_nearest = nearest[removed]
            foreign = np.flatnonzero(retained.labels[group_nearest] != label)
            group_nearest = position_in_group[group_nearest]
            if len(foreign):
                from scipy.spatial import cKDTree  # pyrefly: ignore[missing-module-attribute]

                group_nearest[foreign] = cKDTree(retained.index[survivors]).query(
                    discarded.index[removed[foreign]]
                )[1]
            try:
                corrected[survivors] = self.redistribute(
                    retained.position[survivors],
                    retained.strength[survivors],
                    discarded.position[removed],
                    discarded.strength[removed],
                    group_nearest,
                    scope=f"group {label!r}",
                    correction_label=int(label),
                )
            except GBDMomentCorrectionError as error:
                if error.correction_label is None:
                    raise
                failures.append(error)
        if failures:
            raise GBDMomentCorrectionError(
                str(failures[0]),
                correction_label=failures[0].correction_label,
                correction_labels=tuple(error.correction_label for error in failures),
            ) from failures[0]
        return self.validate(
            retained.position,
            retained.strength,
            discarded.position,
            discarded.strength,
            corrected,
            scope="the complete cloud after the per-group correction",
            record_diagnostics=True,
        )


@dataclass(frozen=True)
class _LatticeNodes:
    """Lattice indices, float64 positions and strengths, and labels of a set of nodes."""

    index: np.ndarray
    position: np.ndarray
    strength: np.ndarray
    labels: np.ndarray | None

    @classmethod
    def at(
        cls,
        grid_np: np.ndarray,
        i: np.ndarray,
        j: np.ndarray,
        k: np.ndarray,
        grid_min_np: np.ndarray,
        particle_spacing: float,
        labels: np.ndarray | None,
    ) -> _LatticeNodes:
        """Gather the nodes at lattice indices ``(i, j, k)``."""
        position = np.stack(
            [
                grid_min_np[0] + i * particle_spacing,
                grid_min_np[1] + j * particle_spacing,
                grid_min_np[2] + k * particle_spacing,
            ],
            axis=1,
        ).astype(np.float64)
        return cls(
            index=np.column_stack((i, j, k)).astype(np.int64, copy=False),
            position=position,
            strength=grid_np[i, j, k].astype(np.float64),
            labels=None if labels is None else labels[i, j, k],
        )


def redistribute_removed_moments(
    grid_np: np.ndarray,
    vortex_strength_magnitude: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
    iz: np.ndarray,
    grid_min_np: np.ndarray,
    particle_spacing: float,
    labels: np.ndarray | None = None,
    diagnostics: dict[str, bool | int | float] | None = None,
    strict_labels: bool = False,
    segments_cross_wall: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Coarsen removed nodes locally while preserving diffusive moments.

    The retained cloud preserves total vortex strength, linear impulse, and
    angular impulse of the complete post-diffusion grid.  A nearest-node
    coarsening first keeps discarded tail strength close to its physical
    location; a weighted minimum-norm correction then satisfies the nine
    moment constraints.  Discarded nodes alone are queried against the
    retained-node tree, and the constraint algebra is evaluated in bounded
    chunks so memory use does not grow by 27 float64 values per survivor.

    The returned values have already been rounded to the storage dtype and
    validated.  Singular geometry, excessive correction, or moments that fail
    after the cast to storage precision raise before the production grid is mutated.
    """
    retained = _LatticeNodes.at(grid_np, ix, iy, iz, grid_min_np, particle_spacing, labels)
    discarded_mask = vortex_strength_magnitude > 0.0
    discarded_mask[ix, iy, iz] = False
    discarded_i, discarded_j, discarded_k = np.where(discarded_mask)
    if len(discarded_i) == 0:
        if diagnostics is not None:
            diagnostics.update(
                correction_fraction=0.0,
                normalized_vortex_strength_residual=0.0,
                normalized_linear_impulse_residual=0.0,
                normalized_angular_impulse_residual=0.0,
            )
        return retained.strength.astype(grid_np.dtype, copy=False)
    discarded = _LatticeNodes.at(
        grid_np, discarded_i, discarded_j, discarded_k, grid_min_np, particle_spacing, labels
    )
    redistribution = _MomentRedistribution(
        grid_np.dtype, particle_spacing, diagnostics, segments_cross_wall
    )
    # Nearest retained node of every removed node, over the whole cloud.
    nearest = nearest_retained_lattice_nodes(retained.index, discarded.index)
    if labels is None:
        return redistribution.redistribute(
            retained.position,
            retained.strength,
            discarded.position,
            discarded.strength,
            nearest,
            scope="the complete cloud",
            record_diagnostics=True,
        )
    return redistribution.redistribute_by_label(retained, discarded, nearest, strict_labels)
