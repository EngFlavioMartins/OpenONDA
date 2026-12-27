"""Fast multipole induction on the particle tree, entirely on the compute device.

One evaluation builds the binary particle tree, forms the source moments of its cells (P2M,
M2M), classifies the cell pairs, translates distant pairs into local expansions (M2L, L2L,
L2P) and sums the remaining near pairs exactly with the regularized kernel (P2P). The
velocity gradient is the analytic derivative of the same local expansion.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import math
from typing import TYPE_CHECKING, Any, NamedTuple, Self
import warnings

import numpy as np
import taichi as ti

from ....kernels.base import RadialVortexKernel, make_vortex_kernel
from ....kernels.registry import kernel_names, treecode_kernel_names
from ....numerics.tensors import compute_stretching_rates, skew
from ....runtime.device_fields import DeviceFields, copy_entries, zero_vectors
from ..base import STRETCHING_MODES, TaichiField, validate_stretching_scheme
from ..treecode.evaluator import DEFAULT_MULTIPOLE_ORDER, DEFAULT_THETA
from ..treecode.lbvh import (
    MAX_TREE_DEPTH,
    TaichiTreecode,
    tree_storage_bytes,
)

if TYPE_CHECKING:
    from ...engine import PhysicsEngine

# Powers (a, b, c) of the third-order Cartesian expansion of moments and locals
_MULTI_INDICES = (
    (0, 0, 0),
    (0, 0, 1),
    (0, 1, 0),
    (1, 0, 0),
    (0, 0, 2),
    (0, 1, 1),
    (0, 2, 0),
    (1, 0, 1),
    (1, 1, 0),
    (2, 0, 0),
    (0, 0, 3),
    (0, 1, 2),
    (0, 2, 1),
    (0, 3, 0),
    (1, 0, 2),
    (1, 1, 1),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
    (3, 0, 0),
)
_MOMENT_COUNT = len(_MULTI_INDICES)
_LOCAL_COUNT = len(_MULTI_INDICES)
# The M2L keeps the terms with |alpha| + |beta| <= 4: orders 5 and 6 change no error at
# two digits and cost a quarter of the M2L time.
_DERIVATIVE_ORDER = 4
_DERIVATIVE_INDICES = tuple(
    (a, b, total - a - b)
    for total in range(_DERIVATIVE_ORDER + 1)
    for a in range(total + 1)
    for b in range(total - a + 1)
)
_DERIVATIVE_COUNT = len(_DERIVATIVE_INDICES)
_DERIVATIVE_POSITION = {alpha: index for index, alpha in enumerate(_DERIVATIVE_INDICES)}
# M2L terms of each local coefficient beta: (moment index alpha, derivative index of
# alpha + beta, (-1)**|alpha| / beta!), unrolled at compile time.
_M2L_TERMS = tuple(
    tuple(
        (
            alpha_index,
            _DERIVATIVE_POSITION[tuple(a + b for a, b in zip(alpha, beta, strict=True))],
            (-1.0) ** sum(alpha) / math.prod(math.factorial(value) for value in beta),
        )
        for alpha_index, alpha in enumerate(_MULTI_INDICES)
        if sum(alpha) + sum(beta) <= _DERIVATIVE_ORDER
    )
    for beta in _MULTI_INDICES
)
_ONE_OVER_FOUR_PI = 0.07957747154594767

DEFAULT_LEAF_SIZE = 32
DEFAULT_SEPARATION_FACTOR = 3.0
_VELOCITY_TAIL_RELATIVE_TOLERANCE = 1.0e-5
_GRADIENT_TAIL_RELATIVE_TOLERANCE = 1.0e-5

# Cell pairs that one traversal thread classifies before it reserves output slots, because
# the shared list counters limit the speed of the traversal
_TRAVERSAL_CHUNK = 16
# Pairs per particle and active cells per particle of a new workspace; both grow on demand
_PAIR_CAPACITY_FACTOR = 16
_ACTIVE_CELL_FRACTION = 0.25
_MAX_PAIR_CAPACITY = (1 << 30) - 1  # A queued pair can produce two i32 entries.
_MAX_LIST_GROWTH_RETRIES = 8
# The workspace doubles up to the limit, since every growth compiles the kernels again, and
# grows by the factor beyond it, where a doubled workspace would not fit a small device.
_CAPACITY_DOUBLING_LIMIT = 1_000_000
_CAPACITY_GROWTH = 1.25


class _ListCapacities(NamedTuple):
    """Cell pairs that the interaction lists and the traversal queues hold."""

    m2l: int
    near: int
    queue: int

    @property
    def storage_bytes(self) -> int:
        """Bytes of the pair arrays."""
        # M2L sources become ordered near sources after the far-field pass.
        return 4 * (self.m2l + max(self.m2l, self.near) + 2 * self.near + 4 * self.queue)


def _initial_list_capacities(max_n_particles: int) -> _ListCapacities:
    """Return the list capacities of a new workspace."""
    pairs = min(_PAIR_CAPACITY_FACTOR * max_n_particles, _MAX_PAIR_CAPACITY)
    return _ListCapacities(pairs, pairs, pairs)


def _initial_active_cells(max_n_particles: int, leaf_size: int) -> int:
    """Return the active cells a new workspace stores, about 2.3 per full leaf of particles."""
    return math.ceil(max(_ACTIVE_CELL_FRACTION, 3.0 / leaf_size) * max_n_particles)


class _InteractionListCapacityError(RuntimeError):
    """The pair lists are too small; raised before any list is consumed."""

    def __init__(self, capacities: _ListCapacities, counts: _ListCapacities) -> None:
        self.counts = counts
        super().__init__(f"FMM interaction lists hold {capacities}; the traversal needs {counts}")


class _ExpansionCapacityError(RuntimeError):
    """The expansion storage is too small; raised before any expansion is written."""

    def __init__(self, capacity: int, active_cells: int) -> None:
        self.active_cells = active_cells
        super().__init__(
            f"FMM expansion storage holds {capacity} cells; the source tree has {active_cells}"
        )


def _double_factorial(value: int) -> int:
    """Return ``value!!`` for the derivative-table coefficient builder."""
    result = 1
    for factor in range(value, 0, -2):
        result *= factor
    return result


def _derivative_formulas() -> tuple[tuple[tuple[float, int, int, int], ...], ...]:
    """Return the fixed formulas of the ``1/(4*pi*r)`` derivatives up to ``_DERIVATIVE_ORDER``.

    The derivative of multi-index ``alpha``, of order ``k = |alpha|``, is
    ``r**-(k + 1) * sum(coefficient * ux**i * uy**j * uz**l)`` with ``u = x / r``
    the unit displacement. Each entry lists the ``(coefficient, i, j, l)`` terms
    of one derivative, in the order of ``_DERIVATIVE_INDICES``; the M2L kernel
    unrolls them at compile time.
    """
    formulas = []
    for alpha in _DERIVATIVE_INDICES:
        order = sum(alpha)
        terms = []
        for px in range(alpha[0] // 2 + 1):
            for py in range(alpha[1] // 2 + 1):
                for pz in range(alpha[2] // 2 + 1):
                    p = (px, py, pz)
                    contraction_count = sum(p)
                    remainder = tuple(alpha[axis] - 2 * p[axis] for axis in range(3))
                    numerator = math.prod(math.factorial(value) for value in alpha)
                    denominator = math.prod(
                        math.factorial(remainder[axis]) * math.factorial(p[axis])
                        for axis in range(3)
                    )
                    sign = -1.0 if (order - contraction_count) % 2 else 1.0
                    coefficient = (
                        sign
                        * _double_factorial(2 * (order - contraction_count) - 1)
                        * numerator
                        / (2**contraction_count * denominator)
                        * _ONE_OVER_FOUR_PI
                    )
                    terms.append((coefficient, *remainder))
        formulas.append(tuple(terms))
    return tuple(formulas)


_DERIVATIVE_FORMULAS = _derivative_formulas()


@ti.data_oriented
class FMMDeviceWorkspace:
    """Fields and kernels of the FMM for a fixed particle capacity, in single precision.

    Parameters
    ----------
    max_n_particles : int
        Particle capacity.
    kernel_name : str
        Vortex kernel of the target queries.
    radial_factors : callable
        Taichi function of ``(r / sigma, sigma, with_gradient)`` that returns the velocity
        and gradient factors of a particle pair in m^-3 and m^-5.
    velocity_tail_cutoff, gradient_tail_cutoff : float
        Distance in core radii beyond which the kernel acts as a point vortex.
    leaf_size : int
        Most particles in a leaf cell.
    separation_factor : float
        A cell pair is expanded when its centre distance exceeds this factor times the sum
        of the cell sizes.
    list_capacities : _ListCapacities
        Capacity of the pair lists.
    max_active_cells : int
        Number of cells with an expansion.
    """

    def __init__(
        self,
        max_n_particles: int,
        *,
        kernel_name: str,
        radial_factors: Callable,
        velocity_tail_cutoff: float,
        gradient_tail_cutoff: float,
        leaf_size: int,
        separation_factor: float,
        list_capacities: _ListCapacities,
        max_active_cells: int,
    ) -> None:
        self.max_n_particles = max_n_particles
        self.max_nodes = 2 * max_n_particles
        self.radial_factors = radial_factors
        self.velocity_tail_cutoff = velocity_tail_cutoff
        self.gradient_tail_cutoff = gradient_tail_cutoff
        self.leaf_size = leaf_size
        self.separation_factor = separation_factor
        self.list_capacities = list_capacities
        self.max_m2l_pairs, self.max_near_pairs, self.max_queue_pairs = list_capacities
        self.max_active_cells = max_active_cells
        # Target queries walk this tree at the settings of TreecodeInduction. Kernels that
        # the tree does not support use it as the cell hierarchy only.
        self.tree = TaichiTreecode(
            max_n_particles,
            kernel_name if kernel_name in treecode_kernel_names() else "gaussian",
            theta=DEFAULT_THETA,
            multipole_order=DEFAULT_MULTIPOLE_ORDER,
            traversal_block_dim=0,
            hierarchy_only=True,
        )
        fields = DeviceFields()
        # The interaction tree stops at the leaf cells, above the single particles where the
        # binary tree ends. Only its active cells have an expansion, in slots of their own.
        self.multipole = fields.vector(3, dtype=ti.f32, shape=self.max_active_cells * _MOMENT_COUNT)
        self.local = fields.vector(3, dtype=ti.f32, shape=self.max_active_cells * _LOCAL_COUNT)
        self._expansion_slot = fields.scalar(dtype=ti.i32, shape=self.max_nodes)
        self._active_internal_nodes = fields.scalar(dtype=ti.i32, shape=self.max_nodes)
        self._active_leaf_nodes = fields.scalar(dtype=ti.i32, shape=self.max_n_particles)
        self._particle_cell = fields.scalar(dtype=ti.i32, shape=self.max_n_particles)
        self._level_node_count = fields.scalar(dtype=ti.i32, shape=MAX_TREE_DEPTH)
        self._level_node_start = fields.scalar(dtype=ti.i32, shape=MAX_TREE_DEPTH)
        self._level_node_cursor = fields.scalar(dtype=ti.i32, shape=MAX_TREE_DEPTH)
        self._active_internal_count = fields.scalar(dtype=ti.i32, shape=())
        self._active_leaf_count = fields.scalar(dtype=ti.i32, shape=())
        self._coefficient_a = fields.scalar(dtype=ti.i32, shape=_MOMENT_COUNT)
        self._coefficient_b = fields.scalar(dtype=ti.i32, shape=_MOMENT_COUNT)
        self._coefficient_c = fields.scalar(dtype=ti.i32, shape=_MOMENT_COUNT)
        self.m2l_target = fields.scalar(dtype=ti.i32, shape=self.max_m2l_pairs)
        self.m2l_source = fields.scalar(
            dtype=ti.i32, shape=max(self.max_m2l_pairs, self.max_near_pairs)
        )
        self.near_target = fields.scalar(dtype=ti.i32, shape=self.max_near_pairs)
        self.near_source = fields.scalar(dtype=ti.i32, shape=self.max_near_pairs)
        self._m2l_count = fields.scalar(dtype=ti.i32, shape=())
        self._near_count = fields.scalar(dtype=ti.i32, shape=())
        self._list_error = fields.scalar(dtype=ti.i32, shape=())
        # Target cells, source cells and pair count of the two alternating traversal queues
        self._queues = tuple(
            (
                fields.scalar(dtype=ti.i32, shape=self.max_queue_pairs),
                fields.scalar(dtype=ti.i32, shape=self.max_queue_pairs),
                fields.scalar(dtype=ti.i32, shape=()),
            )
            for _ in range(2)
        )
        self._queue_peak_count = fields.scalar(dtype=ti.i32, shape=())
        self._near_target_count = fields.scalar(dtype=ti.i32, shape=self.max_nodes)
        self._near_scan_a = fields.scalar(dtype=ti.i32, shape=self.max_nodes)
        self._near_scan_b = fields.scalar(dtype=ti.i32, shape=self.max_nodes)
        self.velocity = fields.vector(3, dtype=ti.f32, shape=self.max_n_particles)
        self.gradient = fields.matrix(3, 3, dtype=ti.f32, shape=self.max_n_particles)
        # Sources in the order of the tree, so that the near field reads a cell contiguously
        self._sorted_position = fields.vector(3, dtype=ti.f32, shape=self.max_n_particles)
        self._sorted_strength = fields.vector(3, dtype=ti.f32, shape=self.max_n_particles)
        self._sorted_core_radius = fields.scalar(dtype=ti.f32, shape=self.max_n_particles)
        fields.finalize()
        self._device_fields = fields
        powers = np.asarray(_MULTI_INDICES, dtype=np.int32)
        self._coefficient_a.from_numpy(powers[:, 0])
        self._coefficient_b.from_numpy(powers[:, 1])
        self._coefficient_c.from_numpy(powers[:, 2])

    def destroy(self) -> None:
        """Release the fields of the FMM and its tree."""
        self.tree.destroy()
        self._device_fields.destroy()

    @ti.func
    def _factorial(self, value: ti.i32) -> ti.f32:
        result = ti.cast(1.0, ti.f32)
        for i in ti.static(range(1, _DERIVATIVE_ORDER + 1)):
            if i <= value:
                result *= ti.cast(i, ti.f32)
        return result

    @ti.func
    def _small_power(self, value: ti.f32, exponent: ti.i32) -> ti.f32:
        result = ti.cast(1.0, ti.f32)
        for power in ti.static(range(_DERIVATIVE_ORDER)):
            if power < exponent:
                result *= value
        return result

    @ti.func
    def _well_separated(self, target: ti.i32, source: ti.i32) -> ti.i32:
        result = 0
        if target != source:
            displacement = self.tree.node_centre[target] - self.tree.node_centre[source]
            distance = ti.sqrt(displacement.dot(displacement))
            cell_radius = self.tree.node_half_size[target] + self.tree.node_half_size[source]
            pair_core_radius_bound = 0.5 * (
                self.tree.node_max_radius[target] + self.tree.node_max_radius[source]
            )
            velocity_regularization_radius = self.velocity_tail_cutoff * pair_core_radius_bound
            gradient_regularization_radius = self.gradient_tail_cutoff * pair_core_radius_bound
            if (
                distance > self.separation_factor * cell_radius
                and distance > cell_radius + velocity_regularization_radius
                and distance > cell_radius + gradient_regularization_radius
            ):
                result = 1
        return result

    @ti.func
    def _is_fmm_leaf(self, node: ti.i32) -> ti.i32:
        return 1 if self.tree.node_particle_count[node] <= self.leaf_size else 0

    @ti.func
    def _is_active_cell(self, node: ti.i32) -> ti.i32:
        parent = self.tree.node_parent[node]
        active = self._is_fmm_leaf(node) == 0
        if parent < 0:  # noqa: SIM114 - do not read a negative parent in Taichi.
            active = True
        elif self._is_fmm_leaf(parent) == 0:
            active = True
        return 1 if active else 0

    @ti.kernel
    def _count_active_cells(self, node_count: ti.i32):
        for level in range(MAX_TREE_DEPTH):
            self._level_node_count[level] = 0
        self._active_leaf_count[None] = 0
        for node in range(node_count):
            if self._is_fmm_leaf(node) == 0:
                ti.atomic_add(self._level_node_count[self.tree.node_depth[node]], 1)

    @ti.kernel
    def _initialize_active_cell_offsets(self):
        total = 0
        ti.loop_config(serialize=True)
        for level in range(MAX_TREE_DEPTH):
            self._level_node_start[level] = total
            self._level_node_cursor[level] = total
            total += self._level_node_count[level]
        self._active_internal_count[None] = total

    @ti.kernel
    def _write_active_cell_schedule(self, node_count: ti.i32):
        for node in range(node_count):
            if self._is_fmm_leaf(node) == 0:
                destination = ti.atomic_add(self._level_node_cursor[self.tree.node_depth[node]], 1)
                self._active_internal_nodes[destination] = node
                self._expansion_slot[node] = destination
            elif self._is_active_cell(node) != 0:
                destination = ti.atomic_add(self._active_leaf_count[None], 1)
                self._active_leaf_nodes[destination] = node
                self._expansion_slot[node] = self._active_internal_count[None] + destination
                first = self.tree.node_particle_start[node]
                for slot in range(first, first + self.tree.node_particle_count[node]):
                    self._particle_cell[slot] = node

    @ti.kernel
    def _zero_locals(self, active_cell_count: ti.i32):
        for coefficient in range(active_cell_count * _LOCAL_COUNT):
            self.local[coefficient] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def _p2m_pass(self):
        for leaf_slot in range(self._active_leaf_count[None]):
            node = self._active_leaf_nodes[leaf_slot]
            first = self.tree.node_particle_start[node]
            for coefficient in range(_MOMENT_COUNT):
                a = self._coefficient_a[coefficient]
                b = self._coefficient_b[coefficient]
                c = self._coefficient_c[coefficient]
                moment = ti.Vector([0.0, 0.0, 0.0])
                for slot in range(first, first + self.tree.node_particle_count[node]):
                    particle = self.tree.sorted_indices[slot]
                    offset = self.tree.position[particle] - self.tree.node_centre[node]
                    scale = (
                        self._small_power(offset[0], a)
                        * self._small_power(offset[1], b)
                        * self._small_power(offset[2], c)
                        / self._factorial(a)
                        / self._factorial(b)
                        / self._factorial(c)
                    )
                    moment += self.tree.vortex_strength[particle] * scale
                self.multipole[self._expansion_slot[node] * _MOMENT_COUNT + coefficient] = moment

    @ti.kernel
    def _m2m_level(self, level: ti.i32):
        for internal_slot in range(self._level_node_count[level]):
            node = self._active_internal_nodes[self._level_node_start[level] + internal_slot]
            node_base = self._expansion_slot[node] * _MOMENT_COUNT
            for alpha_index in range(_MOMENT_COUNT):
                alpha_a = self._coefficient_a[alpha_index]
                alpha_b = self._coefficient_b[alpha_index]
                alpha_c = self._coefficient_c[alpha_index]
                translated = ti.Vector([0.0, 0.0, 0.0])
                for child_slot in ti.static(range(2)):
                    child = (
                        self.tree.node_left[node] if child_slot == 0 else self.tree.node_right[node]
                    )
                    child_base = self._expansion_slot[child] * _MOMENT_COUNT
                    offset = self.tree.node_centre[child] - self.tree.node_centre[node]
                    for beta_index in range(_MOMENT_COUNT):
                        beta_a = self._coefficient_a[beta_index]
                        beta_b = self._coefficient_b[beta_index]
                        beta_c = self._coefficient_c[beta_index]
                        if beta_a <= alpha_a and beta_b <= alpha_b and beta_c <= alpha_c:
                            da = alpha_a - beta_a
                            db = alpha_b - beta_b
                            dc = alpha_c - beta_c
                            scale = (
                                self._small_power(offset[0], da)
                                * self._small_power(offset[1], db)
                                * self._small_power(offset[2], dc)
                                / self._factorial(da)
                                / self._factorial(db)
                                / self._factorial(dc)
                            )
                            translated += self.multipole[child_base + beta_index] * scale
                self.multipole[node_base + alpha_index] = translated

    @ti.kernel
    def _start_traversal(
        self, targets: ti.template(), sources: ti.template(), queue_count: ti.template()
    ):
        """Empty the pair lists and queue the pair of the root cell with itself."""
        self._m2l_count[None] = 0
        self._near_count[None] = 0
        self._list_error[None] = 0
        targets[0] = self.tree._root[None]
        sources[0] = self.tree._root[None]
        queue_count[None] = 1
        self._queue_peak_count[None] = 1

    @ti.func
    def _dual_tree_action(self, target: ti.i32, source: ti.i32) -> ti.i32:
        """0: M2L pair, 1: near pair, 2: split the target, 3: split the source."""
        action = 0
        if self._well_separated(target, source) == 1:
            action = 0
        else:
            target_is_leaf = self._is_fmm_leaf(target)
            source_is_leaf = self._is_fmm_leaf(source)
            if target_is_leaf == 1 and source_is_leaf == 1:
                # Singleton self pairs still contribute a finite velocity Jacobian.
                action = 1
            else:
                split_target = source_is_leaf == 1
                if target_is_leaf == 0 and source_is_leaf == 0:
                    split_target = (
                        self.tree.node_half_size[target] >= self.tree.node_half_size[source]
                    )
                action = 2 if split_target else 3
        return action

    @ti.kernel
    def _dual_tree_pass(
        self,
        in_target: ti.template(),
        in_source: ti.template(),
        in_count: ti.template(),
        out_target: ti.template(),
        out_source: ti.template(),
        out_count: ti.template(),
    ):
        """Classify every queued pair; the pairs to split enter the other queue.

        A queue that overflowed in an earlier pass is incomplete, so nothing is read from it.
        """
        self._queue_peak_count[None] = ti.max(self._queue_peak_count[None], in_count[None])
        pair_count = 0
        if self._queue_peak_count[None] <= self.max_queue_pairs:
            out_count[None] = 0
            pair_count = in_count[None]
        for chunk in range((pair_count + _TRAVERSAL_CHUNK - 1) // _TRAVERSAL_CHUNK):
            first = chunk * _TRAVERSAL_CHUNK
            action = ti.Vector([-1] * _TRAVERSAL_CHUNK, dt=ti.i32)
            m2l_total = 0
            near_total = 0
            queue_total = 0
            for j in ti.static(range(_TRAVERSAL_CHUNK)):
                if first + j < pair_count:
                    action[j] = self._dual_tree_action(in_target[first + j], in_source[first + j])
                    if action[j] == 0:
                        m2l_total += 1
                    elif action[j] == 1:
                        near_total += 1
                    else:
                        queue_total += 2
            m2l_slot = 0
            near_slot = 0
            queue_slot = 0
            if m2l_total > 0:
                m2l_slot = ti.atomic_add(self._m2l_count[None], m2l_total)
            if near_total > 0:
                near_slot = ti.atomic_add(self._near_count[None], near_total)
            if queue_total > 0:
                queue_slot = ti.atomic_add(out_count[None], queue_total)
            if (
                m2l_slot + m2l_total > self.max_m2l_pairs
                or near_slot + near_total > self.max_near_pairs
                or queue_slot + queue_total > self.max_queue_pairs
            ):
                ti.atomic_max(self._list_error[None], 1)
            else:
                for j in ti.static(range(_TRAVERSAL_CHUNK)):
                    if action[j] >= 0:
                        target = in_target[first + j]
                        source = in_source[first + j]
                        if action[j] == 0:
                            self.m2l_target[m2l_slot] = target
                            self.m2l_source[m2l_slot] = source
                            m2l_slot += 1
                        elif action[j] == 1:
                            self.near_target[near_slot] = target
                            self.near_source[near_slot] = source
                            near_slot += 1
                        elif action[j] == 2:
                            out_target[queue_slot] = self.tree.node_left[target]
                            out_source[queue_slot] = source
                            out_target[queue_slot + 1] = self.tree.node_right[target]
                            out_source[queue_slot + 1] = source
                            queue_slot += 2
                        else:
                            out_target[queue_slot] = target
                            out_source[queue_slot] = self.tree.node_left[source]
                            out_target[queue_slot + 1] = target
                            out_source[queue_slot + 1] = self.tree.node_right[source]
                            queue_slot += 2

    def _build_interaction_lists(self, level_count: int) -> None:
        """Sort all cell pairs into the M2L and near lists.

        Every pass descends one level of one of the two trees, so twice the level count
        empties the queue.
        """
        self._start_traversal(*self._queues[0])
        for index in range(2 * level_count):
            self._dual_tree_pass(*self._queues[index % 2], *self._queues[1 - index % 2])
        counts = [int(count[None]) for _, _, count in self._queues]
        if int(self._list_error[None]):
            raise _InteractionListCapacityError(
                self.list_capacities,
                _ListCapacities(
                    int(self._m2l_count[None]),
                    int(self._near_count[None]),
                    max(*counts, int(self._queue_peak_count[None])),
                ),
            )
        if any(counts):
            raise RuntimeError("the FMM traversal did not finish within its passes")

    @ti.kernel
    def _m2l_pass(self, m2l_count: ti.i32):
        """Contract p=3 source moments into p=3 target locals, to total order 4.

        The 35 derivatives of ``1/(4*pi*r)`` and the 180 moment-local terms are
        fixed formulas unrolled at compile time and kept in registers. The
        polynomial is evaluated in the unit displacement and multiplied by
        ``r**-(k + 1)`` once, so f32 does not overflow for close cells; M2L
        pairs are well separated, so the displacement is never zero.
        """
        for pair in range(m2l_count):
            target = self.m2l_target[pair]
            source = self.m2l_source[pair]
            displacement = self.tree.node_centre[target] - self.tree.node_centre[source]
            inverse_radius = ti.rsqrt(displacement.dot(displacement))
            direction = displacement * inverse_radius
            power = ti.Matrix.zero(ti.f32, 3, _DERIVATIVE_ORDER + 1)
            for axis in ti.static(range(3)):
                power[axis, 0] = 1.0
                for exponent in ti.static(range(1, _DERIVATIVE_ORDER + 1)):
                    power[axis, exponent] = power[axis, exponent - 1] * direction[axis]
            radial = ti.Vector.zero(ti.f32, _DERIVATIVE_ORDER + 1)
            radial[0] = inverse_radius
            for order in ti.static(range(1, _DERIVATIVE_ORDER + 1)):
                radial[order] = radial[order - 1] * inverse_radius
            derivative = ti.Vector.zero(ti.f32, _DERIVATIVE_COUNT)
            # Blocks of 16 keep each unrolled loop under Taichi's 32-iteration warning.
            for block in ti.static(range(0, _DERIVATIVE_COUNT, 16)):
                for index in ti.static(range(block, min(block + 16, _DERIVATIVE_COUNT))):
                    value = ti.cast(0.0, ti.f32)
                    for term in ti.static(_DERIVATIVE_FORMULAS[index]):
                        value += term[0] * power[0, term[1]] * power[1, term[2]] * power[2, term[3]]
                    derivative[index] = value * radial[ti.static(sum(_DERIVATIVE_INDICES[index]))]
            source_base = self._expansion_slot[source] * _MOMENT_COUNT
            target_base = self._expansion_slot[target] * _LOCAL_COUNT
            for beta_index in ti.static(range(_LOCAL_COUNT)):
                translated = ti.Vector([0.0, 0.0, 0.0])
                for term in ti.static(_M2L_TERMS[beta_index]):
                    translated += (
                        term[2] * derivative[term[1]] * self.multipole[source_base + term[0]]
                    )
                for component in ti.static(range(3)):
                    ti.atomic_add(
                        self.local[target_base + beta_index][component],
                        translated[component],
                    )

    @ti.kernel
    def _l2l_level(self, level: ti.i32):
        for internal_slot in range(self._level_node_count[level]):
            node = self._active_internal_nodes[self._level_node_start[level] + internal_slot]
            for child_slot in ti.static(range(2)):
                child = self.tree.node_left[node] if child_slot == 0 else self.tree.node_right[node]
                offset = self.tree.node_centre[child] - self.tree.node_centre[node]
                parent_base = self._expansion_slot[node] * _LOCAL_COUNT
                child_base = self._expansion_slot[child] * _LOCAL_COUNT
                for beta_index in range(_LOCAL_COUNT):
                    beta_a = self._coefficient_a[beta_index]
                    beta_b = self._coefficient_b[beta_index]
                    beta_c = self._coefficient_c[beta_index]
                    translated = ti.Vector([0.0, 0.0, 0.0])
                    for gamma_index in range(_LOCAL_COUNT):
                        gamma_a = self._coefficient_a[gamma_index]
                        gamma_b = self._coefficient_b[gamma_index]
                        gamma_c = self._coefficient_c[gamma_index]
                        if gamma_a >= beta_a and gamma_b >= beta_b and gamma_c >= beta_c:
                            da = gamma_a - beta_a
                            db = gamma_b - beta_b
                            dc = gamma_c - beta_c
                            scale = (
                                self._factorial(gamma_a)
                                / self._factorial(beta_a)
                                / self._factorial(da)
                                * self._factorial(gamma_b)
                                / self._factorial(beta_b)
                                / self._factorial(db)
                                * self._factorial(gamma_c)
                                / self._factorial(beta_c)
                                / self._factorial(dc)
                                * self._small_power(offset[0], da)
                                * self._small_power(offset[1], db)
                                * self._small_power(offset[2], dc)
                            )
                            translated += self.local[parent_base + gamma_index] * scale
                    self.local[child_base + beta_index] += translated

    @ti.kernel
    def _l2p_pass(self, count: ti.i32):
        for slot in range(count):
            particle = self.tree.sorted_indices[slot]
            node = self._particle_cell[slot]
            base = self._expansion_slot[node] * _LOCAL_COUNT
            offset = self.tree.position[particle] - self.tree.node_centre[node]
            x, y, z = offset[0], offset[1], offset[2]
            # Gradient and second derivatives of the vector potential at the particle
            a_x = (
                self.local[base + 3]
                + 2.0 * self.local[base + 9] * x
                + self.local[base + 8] * y
                + self.local[base + 7] * z
                + 3.0 * self.local[base + 19] * x * x
                + 2.0 * self.local[base + 18] * x * y
                + 2.0 * self.local[base + 17] * x * z
                + self.local[base + 16] * y * y
                + self.local[base + 15] * y * z
                + self.local[base + 14] * z * z
            )
            a_y = (
                self.local[base + 2]
                + self.local[base + 8] * x
                + 2.0 * self.local[base + 6] * y
                + self.local[base + 5] * z
                + self.local[base + 18] * x * x
                + 2.0 * self.local[base + 16] * x * y
                + self.local[base + 15] * x * z
                + 3.0 * self.local[base + 13] * y * y
                + 2.0 * self.local[base + 12] * y * z
                + self.local[base + 11] * z * z
            )
            a_z = (
                self.local[base + 1]
                + self.local[base + 7] * x
                + self.local[base + 5] * y
                + 2.0 * self.local[base + 4] * z
                + self.local[base + 17] * x * x
                + self.local[base + 15] * x * y
                + 2.0 * self.local[base + 14] * x * z
                + self.local[base + 12] * y * y
                + 2.0 * self.local[base + 11] * y * z
                + 3.0 * self.local[base + 10] * z * z
            )
            a_xx = (
                2.0 * self.local[base + 9]
                + 6.0 * self.local[base + 19] * x
                + 2.0 * self.local[base + 18] * y
                + 2.0 * self.local[base + 17] * z
            )
            a_xy = (
                self.local[base + 8]
                + 2.0 * self.local[base + 18] * x
                + 2.0 * self.local[base + 16] * y
                + self.local[base + 15] * z
            )
            a_xz = (
                self.local[base + 7]
                + 2.0 * self.local[base + 17] * x
                + self.local[base + 15] * y
                + 2.0 * self.local[base + 14] * z
            )
            a_yy = (
                2.0 * self.local[base + 6]
                + 2.0 * self.local[base + 16] * x
                + 6.0 * self.local[base + 13] * y
                + 2.0 * self.local[base + 12] * z
            )
            a_yz = (
                self.local[base + 5]
                + self.local[base + 15] * x
                + 2.0 * self.local[base + 12] * y
                + 2.0 * self.local[base + 11] * z
            )
            a_zz = (
                2.0 * self.local[base + 4]
                + 2.0 * self.local[base + 14] * x
                + 2.0 * self.local[base + 11] * y
                + 6.0 * self.local[base + 10] * z
            )
            self.velocity[particle] = ti.Vector([a_y[2] - a_z[1], a_z[0] - a_x[2], a_x[1] - a_y[0]])
            self.gradient[particle] = ti.Matrix(
                [
                    [a_xy[2] - a_xz[1], a_yy[2] - a_yz[1], a_yz[2] - a_zz[1]],
                    [a_xz[0] - a_xx[2], a_yz[0] - a_xy[2], a_zz[0] - a_xz[2]],
                    [a_xx[1] - a_xy[0], a_xy[1] - a_yy[0], a_xz[1] - a_yz[0]],
                ]
            )

    @ti.kernel
    def _count_near_targets(self, node_count: ti.i32, pair_count: ti.i32):
        for node in range(node_count):
            self._near_target_count[node] = 0
        for pair in range(pair_count):
            ti.atomic_add(self._near_target_count[self.near_target[pair]], 1)

    @ti.kernel
    def _scan_near_counts(
        self,
        source: ti.template(),
        destination: ti.template(),
        node_count: ti.i32,
        stride: ti.i32,
    ):
        """Add the partial sum ``stride`` nodes earlier: one step of a parallel prefix sum."""
        for node in range(node_count):
            value = source[node]
            if node >= stride:
                value += source[node - stride]
            destination[node] = value

    @ti.kernel
    def _initialize_near_cursor(
        self,
        inclusive_count: ti.template(),
        cursor: ti.template(),
        node_count: ti.i32,
    ):
        for node in range(node_count):
            cursor[node] = inclusive_count[node] - self._near_target_count[node]

    @ti.kernel
    def _order_near_sources(self, cursor: ti.template(), pair_count: ti.i32):
        """Group the source cells by target cell in the M2L source array, free at this point."""
        for pair in range(pair_count):
            target = self.near_target[pair]
            destination = ti.atomic_add(cursor[target], 1)
            self.m2l_source[destination] = self.near_source[pair]

    @ti.kernel
    def _sort_sources(self, particle_count: ti.i32):
        for slot in range(particle_count):
            particle = self.tree.sorted_indices[slot]
            self._sorted_position[slot] = self.tree.position[particle]
            self._sorted_strength[slot] = self.tree.vortex_strength[particle]
            self._sorted_core_radius[slot] = self.tree.core_radius[particle]

    @ti.kernel
    def _near_field_target_pass(self, inclusive_count: ti.template(), particle_count: ti.i32):
        """Add the exact near field to the velocity and gradient of every particle."""
        for target_slot in range(particle_count):
            target = self.tree.sorted_indices[target_slot]
            target_node = self._particle_cell[target_slot]
            pair_count = self._near_target_count[target_node]
            pair_start = inclusive_count[target_node] - pair_count
            velocity = self.velocity[target]
            gradient = self.gradient[target]
            target_position = self._sorted_position[target_slot]
            target_core_radius = self._sorted_core_radius[target_slot]
            for pair in range(pair_start, pair_start + pair_count):
                source_node = self.m2l_source[pair]
                source_start = self.tree.node_particle_start[source_node]
                source_count = self.tree.node_particle_count[source_node]
                for source_slot in range(source_start, source_start + source_count):
                    displacement = target_position - self._sorted_position[source_slot]
                    radius = ti.sqrt(displacement.dot(displacement))
                    sigma = 0.5 * (target_core_radius + self._sorted_core_radius[source_slot])
                    source_strength = self._sorted_strength[source_slot]
                    factors = self.radial_factors(radius / sigma, sigma, True)
                    velocity += source_strength.cross(displacement) * factors[0]
                    cross_product = factors[1] * displacement.cross(source_strength)
                    gradient += factors[0] * skew(source_strength) + cross_product.outer_product(
                        displacement
                    )
            self.velocity[target] = velocity
            self.gradient[target] = gradient

    def _near_field_pass(self, node_count: int, particle_count: int, pair_count: int) -> None:
        """Group the near pairs by target cell and add their exact sums to the outputs."""
        self._count_near_targets(node_count, pair_count)
        source, destination = self._near_scan_a, self._near_scan_b
        copy_entries(self._near_target_count, source, node_count)
        stride = 1
        while stride < node_count:
            self._scan_near_counts(source, destination, node_count, stride)
            source, destination = destination, source
            stride *= 2
        self._initialize_near_cursor(source, destination, node_count)
        self._order_near_sources(destination, pair_count)
        self._sort_sources(particle_count)
        self._near_field_target_pass(source, particle_count)

    def evaluate(
        self,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
    ) -> None:
        """Compute ``velocity`` and ``gradient`` of the workspace at ``count`` particles.

        Parameters
        ----------
        position, vortex_strength, core_radius : ti.Field
            Particle fields in m, m^3/s and m; only the first ``count`` entries are read.
        count : int
            Number of particles, at least 1.

        Raises
        ------
        _ExpansionCapacityError, _InteractionListCapacityError
            If the storage is too small for these particles; no output has been written.
        """
        self.tree.build(position, vortex_strength, core_radius, count)
        level_count = self._compute_multipoles(count)
        self._build_interaction_lists(level_count)
        m2l_count = int(self._m2l_count[None])
        if m2l_count > 0:
            self._m2l_pass(m2l_count)
        for level in range(level_count):
            self._l2l_level(level)
        self._l2p_pass(count)
        self._near_field_pass(2 * count - 1, count, int(self._near_count[None]))
        ti.sync()

    def _compute_multipoles(self, count: int) -> int:
        """Compute the moments of the active cells of the built tree; return the level count."""
        node_count = 2 * count - 1
        level_count = int(self.tree._max_depth[None]) + 1
        self._count_active_cells(node_count)
        self._initialize_active_cell_offsets()
        self._write_active_cell_schedule(node_count)
        active_cells = int(self._active_internal_count[None]) + int(self._active_leaf_count[None])
        if active_cells > self.max_active_cells:
            raise _ExpansionCapacityError(self.max_active_cells, active_cells)
        self._zero_locals(active_cells)
        self._p2m_pass()
        for level in range(level_count - 1, -1, -1):
            self._m2m_level(level)
        return level_count


class FMMInduction:
    """Fast multipole induction, at a cost of O(N) in single precision.

    The velocity gradient follows from the same expansions as the velocity, and the
    stretching rate is its contraction with the vortex strength. The expansions are of
    third order. Every registered vortex kernel is supported for the particles. Target
    points walk the source tree at the settings of :class:`TreecodeInduction`, which
    supports the Gaussian and Winckelmans kernels only.

    Relative L2 errors at the default settings against an f64 direct sum, on a Gaussian
    vortex ring of 9,528 particles (radius R, core 0.1 R, spacing 0.05 R): 4.1e-4 for the
    velocity, 1.7e-3 for its gradient and 1.2e-2 for the transposed stretching rate, and at
    target points 4.4e-4 for the velocity and 1.6e-3 for the gradient.

    Parameters
    ----------
    stretching_scheme : {"direct", "transposed", "mixed"}, default="transposed"
        Formulation of ``d alpha/dt``. The induced velocity does not depend on it.
    leaf_size : int, default=32
        Most particles in a leaf cell.
    separation_factor : float, default=3.0
        A cell pair is expanded when its centre distance exceeds this factor times the sum
        of the cell sizes; closer pairs are summed exactly. Smaller leaves and a smaller
        factor are faster and less accurate: on a dense block of 57,344 particles the
        relative gradient error and time are 7.1e-3 and 1.0 for 32 and 3.0, 1.2e-2 and 0.6
        for 8 and 3.0, 2.2e-2 and 0.35 for 16 and 2.0.

    Raises
    ------
    ValueError
        If the stretching formulation, leaf size or separation factor is not supported.
    """

    supported_devices = frozenset({"auto", "cpu", "vulkan", "metal", "cuda"})
    supported_kernels = kernel_names()
    supports_f64 = False

    def __init__(
        self,
        *,
        stretching_scheme: str = "transposed",
        leaf_size: int = DEFAULT_LEAF_SIZE,
        separation_factor: float = DEFAULT_SEPARATION_FACTOR,
    ) -> None:
        if leaf_size < 1:
            raise ValueError(f"leaf_size must be at least 1; got {leaf_size!r}")
        if separation_factor < 1.0:
            raise ValueError(f"separation_factor must be at least 1; got {separation_factor!r}")
        self.method = "fmm"
        self.stretching_scheme = validate_stretching_scheme(stretching_scheme)
        self._stretching_mode = STRETCHING_MODES[self.stretching_scheme]
        self.leaf_size = int(leaf_size)
        self.separation_factor = float(separation_factor)
        self.kernel = make_vortex_kernel("gaussian")
        self.physics: PhysicsEngine | None = None
        self._workspace: FMMDeviceWorkspace | None = None
        # Releases the cache of a wrapping backend before the workspace grows
        self._reclaim_stage_cache: Callable[[], None] | None = None
        # Whether the tree holds the sources of an open fixed_source_targets scope
        self._sources_fixed = False

    def configuration(self) -> dict[str, Any]:
        """Return the restart record of this backend."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "method": str(self.method),
            "stretching_scheme": self.stretching_scheme,
            "kernel": str(self.kernel.name),
        }

    def build(self) -> Self:
        """Return a fresh unbound backend with the same settings."""
        return type(self)(
            stretching_scheme=self.stretching_scheme,
            leaf_size=self.leaf_size,
            separation_factor=self.separation_factor,
        )

    def bind(self, physics: "PhysicsEngine", *, kernel: RadialVortexKernel | None = None) -> Self:
        """Bind the backend to ``physics``; the first evaluation allocates the workspace."""
        if physics.accumulator_dtype != ti.f32:
            raise ValueError("FMMInduction supports precision='f32' only")
        self.close()
        self.physics = physics
        self.kernel = make_vortex_kernel(physics.particle_kernel) if kernel is None else kernel
        return self

    @property
    def _bound_physics(self) -> "PhysicsEngine":
        if self.physics is None:
            raise RuntimeError("FMMInduction must be bound before evaluation")
        return self.physics

    def close(self) -> None:
        """Release the device storage; the next evaluation allocates it again."""
        workspace, self._workspace = self._workspace, None
        if workspace is not None:
            ti.sync()
            workspace.destroy()

    @contextmanager
    def stage_workspace(self, count: int, *, reclaim: Callable[[], None]) -> Iterator[None]:
        """Reserve the storage for ``count`` particles before a wrapping backend allocates.

        ``reclaim`` releases the cache of that backend when an evaluation in this scope has
        to grow the storage.
        """
        self._reclaim_stage_cache = reclaim
        try:
            self._ensure_workspace(count)
            yield
        finally:
            self._reclaim_stage_cache = None

    def _ensure_workspace(self, count: int) -> FMMDeviceWorkspace:
        """Return a workspace that holds ``count`` particles."""
        limit = self._bound_physics.max_n_particles
        if count > limit:
            raise ValueError(f"source count {count} exceeds FMM capacity {limit}")
        current = self._workspace
        if current is None:
            return self._replace_workspace(
                count, _initial_list_capacities(count), _initial_active_cells(count, self.leaf_size)
            )
        if count <= current.max_n_particles:
            return current
        capacity = min(
            limit,
            max(
                count,
                math.ceil(_CAPACITY_GROWTH * current.max_n_particles),
                min(2 * current.max_n_particles, _CAPACITY_DOUBLING_LIMIT),
            ),
        )
        return self._replace_workspace(
            capacity,
            _ListCapacities(*map(max, _initial_list_capacities(capacity), current.list_capacities)),
            max(_initial_active_cells(capacity, self.leaf_size), current.max_active_cells),
        )

    def _replace_workspace(
        self, capacity: int, list_capacities: _ListCapacities, active_cells: int
    ) -> FMMDeviceWorkspace:
        """Release the workspace, then allocate one of the given size."""
        if self._reclaim_stage_cache is not None:
            self._reclaim_stage_cache()
        self.close()
        physics = self._bound_physics
        velocity_tail, gradient_tail = self.kernel.dimensionless_tail_cutoffs(
            _VELOCITY_TAIL_RELATIVE_TOLERANCE, _GRADIENT_TAIL_RELATIVE_TOLERANCE
        )
        self._workspace = FMMDeviceWorkspace(
            capacity,
            kernel_name=self.kernel.name,
            radial_factors=physics.radial_functions["radial_factors_"],
            velocity_tail_cutoff=velocity_tail,
            gradient_tail_cutoff=gradient_tail,
            leaf_size=self.leaf_size,
            separation_factor=self.separation_factor,
            list_capacities=list_capacities,
            max_active_cells=active_cells,
        )
        return self._workspace

    def _grow_workspace(
        self,
        workspace: FMMDeviceWorkspace,
        error: _InteractionListCapacityError | _ExpansionCapacityError,
    ) -> FMMDeviceWorkspace:
        """Enlarge the storage that ``error`` reports as too small.

        Only a full queue stops the traversal. Without one the counts are the complete
        demand; after one they are lower bounds, so an overflowed list grows by at least half.
        """
        pairs, active_cells = workspace.list_capacities, workspace.max_active_cells
        if isinstance(error, _ExpansionCapacityError):
            active_cells = math.ceil(1.25 * error.active_cells)
            change = f"expansion storage from {workspace.max_active_cells} to {active_cells} cells"
        else:
            queue_complete = error.counts.queue <= pairs.queue
            grown = {}
            for name, capacity, required in zip(pairs._fields, pairs, error.counts, strict=True):
                if required > capacity:
                    grown[name] = math.ceil(1.25 * required)
                    if name == "queue" or not queue_complete:
                        grown[name] = max(math.ceil(1.5 * capacity), grown[name])
            pairs = pairs._replace(**grown)
            if max(pairs) > _MAX_PAIR_CAPACITY:
                raise RuntimeError("FMM interaction lists exceed the i32 range") from error
            change = f"interaction-list storage from {workspace.list_capacities} to {pairs}"
        warnings.warn(
            f"Growing FMM {change}; retrying the unchanged particle stage",
            RuntimeWarning,
            stacklevel=3,
        )
        return self._replace_workspace(workspace.max_n_particles, pairs, active_cells)

    def estimated_workspace_bytes(self, max_n_particles: int) -> int:
        """Return the approximate device memory of the FMM fields for a particle capacity.

        The estimate holds the initial interaction lists; allocator metadata and compiled
        kernels are not part of it.
        """
        nodes = 2 * max_n_particles
        cells = _initial_active_cells(max_n_particles, self.leaf_size)
        words = (
            3 * cells * (_MOMENT_COUNT + _LOCAL_COUNT)
            + 5 * nodes  # Expansion slots, internal cells and near-pair counts
            + 2 * max_n_particles  # Leaf cells and the cell of every particle
            + 19 * max_n_particles  # Velocity, gradient and sorted sources
        )
        return (
            4 * words
            + _initial_list_capacities(max_n_particles).storage_bytes
            + tree_storage_bytes(max_n_particles)
        )

    def evaluate_stage(
        self,
        *,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
        velocity_out: TaichiField,
        vortex_strength_rate_out: TaichiField,
        velocity_gradient_out: TaichiField | None = None,
        strength_rate_enabled: bool = True,
    ) -> None:
        """Evaluate velocity, stretching rate and optional gradient of one stage.

        The arguments are those of :meth:`InductionMethod.evaluate_stage`. Storage that is
        too small is enlarged and the evaluation repeated before any output is written.
        """
        if count == 0:
            return
        workspace = self._ensure_workspace(count)
        for attempt in range(_MAX_LIST_GROWTH_RETRIES + 1):
            try:
                workspace.evaluate(position, vortex_strength, core_radius, count)
                break
            except (_InteractionListCapacityError, _ExpansionCapacityError) as error:
                if attempt == _MAX_LIST_GROWTH_RETRIES:
                    raise RuntimeError(
                        "the FMM storage is still too small after "
                        f"{_MAX_LIST_GROWTH_RETRIES} enlargements"
                    ) from error
                workspace = self._grow_workspace(workspace, error)
        copy_entries(workspace.velocity, velocity_out, count)
        if velocity_gradient_out is not None:
            copy_entries(workspace.gradient, velocity_gradient_out, count)
        if strength_rate_enabled:
            compute_stretching_rates(
                workspace.gradient,
                workspace.tree.vortex_strength,
                vortex_strength_rate_out,
                self._stretching_mode,
                count,
            )
        else:
            zero_vectors(vortex_strength_rate_out, count)

    @contextmanager
    def fixed_source_targets(
        self,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
    ) -> Iterator[None]:
        """Build the tree of the sources once for all target batches of the scope."""
        self._ensure_workspace(count).tree.build(position, vortex_strength, core_radius, count)
        self._sources_fixed = True
        try:
            yield
        finally:
            self._sources_fixed = False

    def evaluate_targets(
        self,
        *,
        target_position: TaichiField,
        source_position: TaichiField,
        source_vortex_strength: TaichiField,
        source_core_radius: TaichiField,
        target_velocity: TaichiField | None,
        target_velocity_gradient: TaichiField | None,
        target_count: int,
        source_count: int,
        include_freestream: bool,
        background_velocity: TaichiField,
    ) -> None:
        """Evaluate the sources at arbitrary points.

        The arguments are those of :meth:`InductionMethod.evaluate_targets`. The tree is
        rebuilt unless a :meth:`fixed_source_targets` scope is open.

        Raises
        ------
        NotImplementedError
            If the tree does not support the vortex kernel.
        """
        if self.kernel.name not in treecode_kernel_names():
            raise NotImplementedError(
                f"FMMInduction has no target queries for the {self.kernel.name} kernel; "
                f"use DirectInduction or one of the kernels {sorted(treecode_kernel_names())}"
            )
        tree = self._ensure_workspace(source_count).tree
        if not self._sources_fixed:
            tree.build(source_position, source_vortex_strength, source_core_radius, source_count)
        tree.evaluate_targets(
            target_position,
            target_velocity,
            target_velocity_gradient,
            background_velocity if include_freestream else self._bound_physics.zero_velocity,
            target_count,
        )

    def evaluate_gaussian_source_vorticity(
        self,
        *,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
        vorticity_out: TaichiField,
    ) -> None:
        """Evaluate the f32 vorticity of Gaussian cores at the supplied sources."""
        tree = self._ensure_workspace(count).tree
        tree.build(position, vortex_strength, core_radius, count)
        tree.compute_gaussian_particle_vorticity(vorticity_out, count)


__all__ = ["FMMInduction"]
