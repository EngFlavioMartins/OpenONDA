"""Barnes-Hut traversal of a linear bounding volume hierarchy (LBVH) on the device.

The tree is built on the device in five steps:

1. bounding box of the particles (parallel min/max reduction);
2. 30-bit Morton codes, 10 bits per axis with one scale for all axes;
3. stable radix sort of the active codes, so equal codes keep the particle order;
4. binary radix tree of Karras (2012), one thread per internal node;
5. multipole moments from the leaves to the root, one kernel per tree level.

Internal node ``i`` finds its range ``[first, last]`` and its split from the common prefix
length of the sorted codes, with the index as tie-break; internal node 0 is the root.
"""

import logging
import math

import taichi as ti

from ....kernels.base import make_vortex_kernel
from ....kernels.registry import kernel_definition, treecode_kernel_names
from ....numerics.tensors import skew
from ....runtime.backend import dispatch_size
from ....runtime.device_fields import DeviceFields, TaichiField

# Targets per traversal dispatch. A long kernel trips the watchdog of an integrated GPU, which
# resets the device; a CUDA device needs many more targets at once to keep its cores busy.
# Every target owns its stack and output slot, so the batches do not change the result.
_TRAVERSAL_BATCH_SIZE = 4096
_CUDA_TRAVERSAL_BATCH_SIZE = 65536
# Topology passes are cheap relative to traversal, but a malformed parent link
# must never leave one giant Vulkan kernel spinning until the driver resets.
_TOPOLOGY_BATCH_SIZE = 4096
# Core radii beyond which the Gaussian exp(-rho^2) is left out of the particle vorticity
VORTICITY_REACH = 4.5
# Deepest tree that is accepted, and the entries of one traversal stack: a depth-first
# walk keeps one pending sibling per level. Clustered clouds in a large box pass 48 levels.
MAX_TREE_DEPTH = 96
# Radix sort of the 30-bit Morton keys: four 8-bit digits, an even pass count
# so the permutation ends in ``sorted_indices``.  Each block of particles is
# counted and scattered by one sequential walk, which keeps the scatter stable
# without atomics; a block of 128 bounds that walk while the digit-by-block
# offset table stays at two entries per particle.
_RADIX_BITS = 8
_RADIX_DIGITS = 1 << _RADIX_BITS
_RADIX_PASSES = 4
_RADIX_BLOCK = 128


def traversal_batch_size() -> int:
    """Return the number of targets per traversal dispatch on the running backend."""
    cuda = ti.lang.impl.current_cfg().arch == ti.cuda
    return _CUDA_TRAVERSAL_BATCH_SIZE if cuda else _TRAVERSAL_BATCH_SIZE


def tree_storage_bytes(max_n_particles: int) -> int:
    """Return the device bytes of a tree with third-order moments, without particle outputs.

    The runtime may not have started, so the stacks count for the largest batch of any backend.
    """
    # Source copy (7 words), Morton codes and two permutations (3), radix offsets (2)
    particle_words = 7 + 3 + 2
    # Centre, size and moments (14), dipole and quadrupole (36), links and range (7), box (6)
    node_words = 14 + 36 + 7 + 6
    words = particle_words * max_n_particles + node_words * 2 * max_n_particles
    return 4 * (words + MAX_TREE_DEPTH * _CUDA_TRAVERSAL_BATCH_SIZE)


@ti.data_oriented
class TaichiTreecode:
    """Source hierarchy of a particle cloud and its Barnes-Hut traversal.

    :meth:`build` copies the particles and builds the tree. The particle fields and the
    target fields are then evaluated by a stack-based traversal that expands a node when it
    passes the opening criterion and opens it otherwise.

    Parameters
    ----------
    max_n_particles : int
        Particle capacity.
    kernel_type : str
        Name of the regularization kernel, one of ``treecode_kernel_names()``.
    theta : float, default=0.5
        Barnes-Hut opening angle. A smaller angle opens more nodes.
    multipole_order : {1, 2, 3}, default=1
        Order of the far-field expansion of a node: net strength, dipole, quadrupole.
    sort_particle_targets : bool, default=False
        Traverse the particles in Morton order; the results keep the particle order.
    traversal_block_dim : int, default=128
        Taichi block size of the traversal loops; zero selects the default of the backend.
    hierarchy_only : bool, default=False
        Allocate no output fields for :meth:`evaluate_particles`.
    """

    def __init__(
        self,
        max_n_particles: int,
        kernel_type: str,
        *,
        theta: float = 0.5,
        multipole_order: int = 1,
        sort_particle_targets: bool = False,
        traversal_block_dim: int = 128,
        hierarchy_only: bool = False,
    ) -> None:
        if kernel_type not in treecode_kernel_names():
            raise ValueError(
                f"the treecode does not evaluate the {kernel_type!r} kernel; "
                f"use one of {', '.join(treecode_kernel_names())}"
            )
        self.max_n_particles = max_n_particles
        self.theta_sq = theta * theta
        self.multipole_order = multipole_order
        self.sort_particle_targets = sort_particle_targets
        self.traversal_block_dim = traversal_block_dim
        self.batch_size = traversal_batch_size()
        functions = kernel_definition(kernel_type).device_factory(ti.f32)
        self._q = functions["q_"]
        self._zeta = functions["zeta_"]
        self._zeta_prime = functions["zeta_prime_"]
        self._zeta_double_prime = functions["zeta_double_prime_"]
        self._radial_factors = functions["radial_factors_"]
        # Core radii beyond which a kernel equals the singular one to f32 precision
        self._tail_cutoff = max(
            make_vortex_kernel(kernel_type).dimensionless_tail_cutoffs(1e-7, 1e-7)
        )
        max_nodes = 2 * max_n_particles

        fields = DeviceFields()
        # Copy of the sources
        self.position = fields.vector(3, dtype=ti.f32, shape=max_n_particles)
        self.vortex_strength = fields.vector(3, dtype=ti.f32, shape=max_n_particles)
        self.core_radius = fields.scalar(dtype=ti.f32, shape=max_n_particles)

        # Centre and half diagonal of the node bounding box
        self.node_centre = fields.vector(3, dtype=ti.f32, shape=max_nodes)
        self.node_half_size = fields.scalar(dtype=ti.f32, shape=max_nodes)

        # Multipole moments
        self.node_net_vortex_strength = fields.vector(3, dtype=ti.f32, shape=max_nodes)
        # Sum of the source strength magnitudes, the scale against which a
        # node's net strength counts as cancelled.
        self.node_strength_magnitude = fields.scalar(dtype=ti.f32, shape=max_nodes)
        self.node_com = fields.vector(3, dtype=ti.f32, shape=max_nodes)
        self.node_avg_radius = fields.scalar(dtype=ti.f32, shape=max_nodes)
        self.node_min_radius = fields.scalar(dtype=ti.f32, shape=max_nodes)
        self.node_max_radius = fields.scalar(dtype=ti.f32, shape=max_nodes)
        if multipole_order >= 2:
            # First moment about node_com: M[b, a] = sum_j d_b Gamma_a, d = x_j - node_com
            self.node_vortex_strength_dipole = fields.matrix(3, 3, dtype=ti.f32, shape=max_nodes)
        if multipole_order >= 3:
            # Second moment: Q[node, k][a, b] = sum_j Gamma_k d_a d_b
            self.node_vortex_strength_quadrupole = fields.matrix(
                3, 3, dtype=ti.f32, shape=(max_nodes, 3)
            )

        # Binary tree structure (left/right child, -1 = none)
        self.node_left = fields.scalar(dtype=ti.i32, shape=max_nodes)
        self.node_right = fields.scalar(dtype=ti.i32, shape=max_nodes)
        # Parent pointer (root = -1); derived from the child links after build.
        self.node_parent = fields.scalar(dtype=ti.i32, shape=max_nodes)
        # Depth from the root, used by the level-synchronous multipole pass.
        self.node_depth = fields.scalar(dtype=ti.i32, shape=max_nodes)
        self.node_is_leaf = fields.scalar(dtype=ti.i32, shape=max_nodes)
        self.node_particle_start = fields.scalar(dtype=ti.i32, shape=max_nodes)
        self.node_particle_count = fields.scalar(dtype=ti.i32, shape=max_nodes)

        # LBVH build fields
        self.morton_codes = fields.scalar(dtype=ti.u32, shape=max_n_particles)
        # Radix-sort scratch: the particle permutation alternates between
        # sorted_indices and its swap buffer from one digit pass to the next.
        # The offset table holds one counter per (digit, particle block), and
        # its exclusive scan is split into chunks of about sqrt(size) entries
        # with one partial sum each.
        self.sorted_indices = fields.scalar(dtype=ti.i32, shape=max_n_particles)
        self._sorted_indices_swap = fields.scalar(dtype=ti.i32, shape=max_n_particles)
        radix_offset_capacity = _RADIX_DIGITS * (-(-max_n_particles // _RADIX_BLOCK))
        self._radix_offsets = fields.scalar(dtype=ti.i32, shape=radix_offset_capacity)
        self._radix_chunk_offsets = fields.scalar(
            dtype=ti.i32, shape=math.isqrt(radix_offset_capacity) + 2
        )
        # Node AABB
        self._node_aabb_min = fields.vector(3, dtype=ti.f32, shape=max_nodes)
        self._node_aabb_max = fields.vector(3, dtype=ti.f32, shape=max_nodes)

        if not hierarchy_only:
            # Velocity and velocity gradient at the particles
            self.velocity = fields.vector(3, dtype=ti.f32, shape=max_n_particles)
            self.velocity_gradient = fields.matrix(3, 3, dtype=ti.f32, shape=max_n_particles)
        # Pending nodes of the depth-first walk of every target of a batch
        self.traversal_stack = fields.scalar(dtype=ti.i32, shape=(self.batch_size, MAX_TREE_DEPTH))

        self._root = fields.scalar(dtype=ti.i32, shape=())
        self._max_depth = fields.scalar(dtype=ti.i32, shape=())
        self._topology_error = fields.scalar(dtype=ti.i32, shape=())

        # Bounding box of all particles
        self._aabb_min = fields.vector(3, dtype=ti.f32, shape=())
        self._aabb_max = fields.vector(3, dtype=ti.f32, shape=())

        fields.finalize()
        self._device_fields = fields

        self.n_particles_total = 0
        # Deepest tree built so far, logged at each new maximum
        self.max_built_depth = 0

    def destroy(self) -> None:
        """Release this treecode's scratch allocation."""
        self._device_fields.destroy()

    def build(
        self,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
    ) -> None:
        """Copy the sources and build the tree on the device.

        Parameters
        ----------
        position, vortex_strength : ti.Vector.field
            Source positions in m and strengths in m^3/s.
        core_radius : ti.field
            Core radii in m.
        count : int
            Active particles at the start of the fields.
        """
        if not 1 <= count <= self.max_n_particles:
            raise ValueError(
                f"cannot build a tree of {count} particles with capacity {self.max_n_particles}"
            )
        self.n_particles_total = count
        self._copy_particle_fields(position, vortex_strength, core_radius, count)
        self._build_lbvh(count)

    @ti.kernel
    def _copy_particle_fields(
        self,
        pos: ti.template(),
        strg: ti.template(),
        rad: ti.template(),
        N: ti.i32,
    ):
        """Copy the sources into the f32 fields of the tree."""
        for i in range(N):
            self.position[i] = pos[i]
            self.vortex_strength[i] = strg[i]
            self.core_radius[i] = rad[i]

    @ti.func
    def _clz32(self, x: ti.u32) -> ti.i32:
        """Count leading zeros of a 32-bit word (x may be 0 -> 32)."""
        n = 0
        if x == ti.u32(0):
            n = 32
        else:
            v = x
            while (v & ti.u32(0x80000000)) == ti.u32(0):
                v = v << ti.u32(1)
                n += 1
        return n

    @ti.func
    def _delta(self, i: ti.i32, j: ti.i32, N: ti.i32) -> ti.i32:
        """Karras delta: common-prefix length of sorted Morton keys i and j.

        Out-of-range j -> -1.  Equal keys fall back to the index tie-break
        (32 + clz(i^j)), which makes the effective keys distinct and bounds the
        tree depth (so duplicate Morton cells cannot create an unbounded chain).
        """
        res = -1
        if j >= 0 and j < N:
            ki = self.morton_codes[self.sorted_indices[i]]
            kj = self.morton_codes[self.sorted_indices[j]]
            x = ki ^ kj
            if x == ti.u32(0):  # noqa: SIM108
                res = 32 + self._clz32(ti.u32(i) ^ ti.u32(j))
            else:
                res = self._clz32(x)
        return res

    @ti.kernel
    def _build_karras_parallel_kernel(self, N: ti.i32):
        """Parallel Karras 2012 radix-tree build.

        Internal node ``i`` is stored at field index ``N + i`` and covers a
        contiguous sorted range; leaf ``j`` is stored at field index ``j``.
        Internal node 0 is always the root (covers [0, N-1]).
        """
        # -- init all nodes (parallel) --
        for idx in range(2 * N - 1):
            self.node_left[idx] = -1
            self.node_right[idx] = -1
            self.node_is_leaf[idx] = 0
            self.node_particle_start[idx] = -1
            self.node_particle_count[idx] = 0
        # -- leaves (parallel) --
        for j in range(N):
            self.node_is_leaf[j] = 1
            self.node_particle_start[j] = j
            self.node_particle_count[j] = 1
        # Each internal node gets one independent thread.
        for i in range(N - 1):
            # Direction of the range (toward the neighbour with longer prefix).
            dl = self._delta(i, i - 1, N)
            dr = self._delta(i, i + 1, N)
            d = 1
            if dr <= dl:
                d = -1
            delta_min = self._delta(i, i - d, N)
            # Exponential search for a far end of the range.
            l_max = 2
            while self._delta(i, i + l_max * d, N) > delta_min:
                l_max *= 2
            # Binary search for the precise other end.
            range_length = 0
            t = l_max >> 1
            while t >= 1:
                if self._delta(i, i + (range_length + t) * d, N) > delta_min:
                    range_length += t
                t = t >> 1
            j = i + range_length * d
            first = ti.min(i, j)
            last = ti.max(i, j)
            # Find the split, the last index of the left subrange.
            node_delta = self._delta(first, last, N)
            split = first
            stride = last - first
            cont = 1
            while cont == 1:
                stride = (stride + 1) >> 1
                newsplit = split + stride
                if newsplit < last and self._delta(first, newsplit, N) > node_delta:
                    split = newsplit
                if stride <= 1:
                    cont = 0
            # A child is a leaf when its sub-range holds one element, else internal.
            left = split if split == first else (N + split)
            right = (split + 1) if (split + 1) == last else (N + split + 1)
            idx = N + i
            self.node_left[idx] = left
            self.node_right[idx] = right
            self.node_particle_start[idx] = first
            self.node_particle_count[idx] = last - first + 1

    @ti.kernel
    def _radix_sort_kernel(
        self, N: ti.i32, n_blocks: ti.i32, chunk_length: ti.i32, n_chunks: ti.i32
    ):
        """Stable LSD radix sort of the active Morton keys into ``sorted_indices``.

        Each pass orders the particles by one 8-bit digit.  One thread per block
        of ``_RADIX_BLOCK`` particles counts its digits into the digit-major
        offset table, the table is exclusively scanned (partial sums per chunk,
        then a scan over the chunks), and the same thread scatters its block in
        sequence, so equal digits keep their order and equal Morton keys end in
        ascending particle index.  The top-level loops run in order on the
        device, so the whole sort needs no host synchronisation.
        """
        n_slots = _RADIX_DIGITS * n_blocks
        buffers = ti.static((self.sorted_indices, self._sorted_indices_swap))
        for sweep in ti.static(range(_RADIX_PASSES)):
            source = ti.static(buffers[sweep % 2])
            target = ti.static(buffers[1 - sweep % 2])
            shift = ti.static(sweep * _RADIX_BITS)
            for block in range(n_blocks):
                for digit in range(_RADIX_DIGITS):
                    self._radix_offsets[digit * n_blocks + block] = 0
                for slot in range(block * _RADIX_BLOCK, ti.min((block + 1) * _RADIX_BLOCK, N)):
                    particle = slot
                    if ti.static(sweep > 0):
                        particle = source[slot]
                    digit = ti.i32((self.morton_codes[particle] >> shift) & (_RADIX_DIGITS - 1))
                    entry = digit * n_blocks + block
                    self._radix_offsets[entry] = self._radix_offsets[entry] + 1
            for chunk in range(n_chunks):
                partial_sum = 0
                for entry in range(
                    chunk * chunk_length, ti.min((chunk + 1) * chunk_length, n_slots)
                ):
                    count = self._radix_offsets[entry]
                    self._radix_offsets[entry] = partial_sum
                    partial_sum += count
                self._radix_chunk_offsets[chunk] = partial_sum
            # A one-pass outer loop keeps this prefix sum over chunks serial; Taichi
            # parallelizes only the outermost loop of a kernel.
            for _ in range(1):
                chunk_sum = 0
                for chunk in range(n_chunks):
                    count = self._radix_chunk_offsets[chunk]
                    self._radix_chunk_offsets[chunk] = chunk_sum
                    chunk_sum += count
            for block in range(n_blocks):
                for slot in range(block * _RADIX_BLOCK, ti.min((block + 1) * _RADIX_BLOCK, N)):
                    particle = slot
                    if ti.static(sweep > 0):
                        particle = source[slot]
                    digit = ti.i32((self.morton_codes[particle] >> shift) & (_RADIX_DIGITS - 1))
                    entry = digit * n_blocks + block
                    rank = self._radix_offsets[entry]
                    target[self._radix_chunk_offsets[entry // chunk_length] + rank] = particle
                    self._radix_offsets[entry] = rank + 1

    def _sort_morton(self, N: int) -> None:
        """Sort particle indices by Morton key into ``sorted_indices``."""
        n_blocks = -(-N // _RADIX_BLOCK)
        n_slots = _RADIX_DIGITS * n_blocks
        chunk_length = max(_RADIX_BLOCK, math.isqrt(n_slots))
        self._radix_sort_kernel(N, n_blocks, chunk_length, -(-n_slots // chunk_length))

    def _build_lbvh(self, N: int) -> None:
        """Build the hierarchy of the copied sources and its moments."""
        self._compute_aabb_kernel(N)
        self._compute_morton_codes_kernel(N, self._aabb_min, self._aabb_max)
        self._sort_morton(N)
        self._build_karras_parallel_kernel(N)
        # Internal node 0 follows the N leaves; a single particle is its own root.
        self._root[None] = N if N > 1 else 0
        self._compute_parents_kernel(N)
        self._leaf_multipole_init_kernel(N)

        self._max_depth[None] = 0
        self._topology_error[None] = 0
        n_nodes = 2 * N - 1
        topology_batch = dispatch_size(_TOPOLOGY_BATCH_SIZE)
        for start in range(0, n_nodes, topology_batch):
            count = min(topology_batch, n_nodes - start)
            self._compute_depths_kernel(N, start, count)
            ti.sync()
        max_depth = int(self._max_depth[None])
        if self._topology_error[None] != 0 or max_depth >= MAX_TREE_DEPTH:
            raise RuntimeError(
                f"the source tree is deeper than {MAX_TREE_DEPTH} levels or has a cycle"
            )
        if max_depth > self.max_built_depth:
            self.max_built_depth = max_depth
            logging.getLogger("openonda.vpm").info(
                "LBVH tree depth, new maximum: %d of %d", max_depth, MAX_TREE_DEPTH
            )
        # One combine kernel per level, deepest -> root.  Each level reads only the
        # already-finalised level below it.
        for level in range(max_depth, -1, -1):
            self._combine_level_kernel(N, level)
        ti.sync()

    @ti.kernel
    def _compute_aabb_kernel(self, N: ti.i32):
        """Parallel min/max reduction over particle position.

        The box starts at particle 0, in a serial store that runs before the
        parallel ``range(N)`` loop, so no coordinate bound is assumed; the
        per-particle atomics then reduce concurrently across threads (no
        ``serialize`` needed).
        """
        self._aabb_min[None] = self.position[0]
        self._aabb_max[None] = self.position[0]
        for i in range(N):
            p = self.position[i]
            for k in ti.static(range(3)):
                ti.atomic_min(self._aabb_min[None][k], p[k])
                ti.atomic_max(self._aabb_max[None][k], p[k])

    @ti.func
    def _expand_bits(self, v: ti.u32) -> ti.u32:
        """Insert two zero bits between the bits of a 10-bit integer."""
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    @ti.kernel
    def _compute_morton_codes_kernel(
        self,
        N: ti.i32,
        aabb_min: ti.template(),
        aabb_max: ti.template(),
    ):
        """Quantize f32 position to 30-bit Morton codes (10 bits/axis)."""
        # One scale for all axes keeps the cells of a long wake close to cubes; the FMM
        # accepts pairs of long, thin cells only at a larger distance, so it needs more pairs.
        longest_side = (aabb_max[None] - aabb_min[None]).max()
        codes_per_metre = 0.0
        if longest_side > 0.0:
            codes_per_metre = 1023.0 / longest_side

        for i in range(N):
            p = self.position[i]
            qi = ti.Vector([ti.u32(0), ti.u32(0), ti.u32(0)])
            for k in ti.static(range(3)):
                q = ti.u32(ti.floor((p[k] - aabb_min[None][k]) * codes_per_metre))
                qi[k] = ti.min(q, ti.u32(1023))
            code = ti.u32(0)
            code |= self._expand_bits(qi[0]) << 2
            code |= self._expand_bits(qi[1]) << 1
            code |= self._expand_bits(qi[2])
            self.morton_codes[i] = code

    @ti.kernel
    def _compute_parents_kernel(self, N: ti.i32):
        """Derive node_parent from the child links set by the Karras kernel.

        Robust by construction: every node is the child of exactly one internal
        node, so scanning internal nodes and writing parent[child]=idx covers
        all non-root nodes; the root is the only node never written and keeps
        its -1 sentinel.
        """
        for idx in range(2 * N - 1):
            self.node_parent[idx] = -1
        for idx in range(N, 2 * N - 1):
            left = self.node_left[idx]
            right = self.node_right[idx]
            if left >= 0:
                self.node_parent[left] = idx
            if right >= 0:
                self.node_parent[right] = idx

    @ti.kernel
    def _leaf_multipole_init_kernel(self, N: ti.i32):
        """Seed leaf multipoles/AABB directly from particles."""
        for j in range(N):
            p = self.sorted_indices[j]
            self.node_net_vortex_strength[j] = self.vortex_strength[p]
            self.node_strength_magnitude[j] = self.vortex_strength[p].norm()
            self.node_avg_radius[j] = self.core_radius[p]
            self.node_min_radius[j] = self.core_radius[p]
            self.node_max_radius[j] = self.core_radius[p]
            self.node_com[j] = self.position[p]
            if ti.static(self.multipole_order >= 2):
                self.node_vortex_strength_dipole[j] = ti.Matrix.zero(ti.f32, 3, 3)
            if ti.static(self.multipole_order >= 3):
                for k in ti.static(range(3)):
                    self.node_vortex_strength_quadrupole[j, k] = ti.Matrix.zero(ti.f32, 3, 3)
            self.node_centre[j] = self.position[p]
            self.node_half_size[j] = 0.0
            self._node_aabb_min[j] = self.position[p]
            self._node_aabb_max[j] = self.position[p]

    @ti.kernel
    def _compute_depths_kernel(
        self,
        N: ti.i32,
        start_node: ti.i32,
        count: ti.i32,
    ):
        """Depth (distance to root) of every node, and the max over the tree.

        One thread per node climbs ``node_parent`` to the root counting hops, so
        no ordering is required.  ``_max_depth`` bounds the level-synchronous
        combine loop; it is the only host read in the multipole pass.
        """
        for local_node in range(count):
            idx = start_node + local_node
            d = 0
            node = self.node_parent[idx]
            while node >= 0 and d < MAX_TREE_DEPTH:
                node = self.node_parent[node]
                d += 1
            if node >= 0:
                ti.atomic_max(self._topology_error[None], 1)
            self.node_depth[idx] = d
            ti.atomic_max(self._max_depth[None], d)

    @ti.kernel
    def _combine_level_kernel(self, N: ti.i32, level: ti.i32):
        """Combine every internal node at ``level`` from its two children.

        Called once per level, deepest first.  A node at ``level`` has children at
        ``level + 1`` that the previous launch already finalised, so this is a
        pure read of the level below - no cross-thread hazard, correct on every
        backend without a fence.  Leaves (idx < N) are seeded separately.
        """
        for idx in range(N, 2 * N - 1):
            if self.node_depth[idx] == level:
                self._combine_node(idx)

    @ti.func
    def _combine_node(self, idx: ti.i32):
        left = self.node_left[idx]
        right = self.node_right[idx]
        net_vortex_strength = (
            self.node_net_vortex_strength[left] + self.node_net_vortex_strength[right]
        )
        self.node_net_vortex_strength[idx] = net_vortex_strength
        self.node_strength_magnitude[idx] = (
            self.node_strength_magnitude[left] + self.node_strength_magnitude[right]
        )

        mag_l = ti.sqrt(
            self.node_net_vortex_strength[left].dot(self.node_net_vortex_strength[left])
        )
        mag_r = ti.sqrt(
            self.node_net_vortex_strength[right].dot(self.node_net_vortex_strength[right])
        )
        total_mag = mag_l + mag_r
        com = ti.Vector([0.0, 0.0, 0.0])
        if total_mag > 0.0:
            com = (self.node_com[left] * mag_l + self.node_com[right] * mag_r) / total_mag
        else:
            com = (self.node_com[left] + self.node_com[right]) * 0.5
        self.node_com[idx] = com

        d_left = self.node_com[left] - com
        d_right = self.node_com[right] - com
        vortex_strength_left = self.node_net_vortex_strength[left]
        vortex_strength_right = self.node_net_vortex_strength[right]
        if ti.static(self.multipole_order >= 2):
            dipole = ti.Matrix.zero(ti.f32, 3, 3)
            for b in ti.static(range(3)):
                for a in ti.static(range(3)):
                    dipole[b, a] = (
                        self.node_vortex_strength_dipole[left][b, a]
                        + d_left[b] * vortex_strength_left[a]
                        + self.node_vortex_strength_dipole[right][b, a]
                        + d_right[b] * vortex_strength_right[a]
                    )
            self.node_vortex_strength_dipole[idx] = dipole

        if ti.static(self.multipole_order >= 3):
            # Quadrupole shift: Q'_k[a,b] = Q_k[a,b] + s_a D[b,k] + s_b D[a,k]
            # + vortex_strength_k s_a s_b, with s the child COM offset and D the
            # child's own dipole (D[b,k] = sum d_b vortex_strength_k about child COM).
            dip_l = self.node_vortex_strength_dipole[left]
            dip_r = self.node_vortex_strength_dipole[right]
            for k in ti.static(range(3)):
                quad = ti.Matrix.zero(ti.f32, 3, 3)
                for a in ti.static(range(3)):
                    for b in ti.static(range(3)):
                        quad[a, b] = (
                            self.node_vortex_strength_quadrupole[left, k][a, b]
                            + d_left[a] * dip_l[b, k]
                            + d_left[b] * dip_l[a, k]
                            + vortex_strength_left[k] * d_left[a] * d_left[b]
                            + self.node_vortex_strength_quadrupole[right, k][a, b]
                            + d_right[a] * dip_r[b, k]
                            + d_right[b] * dip_r[a, k]
                            + vortex_strength_right[k] * d_right[a] * d_right[b]
                        )
                self.node_vortex_strength_quadrupole[idx, k] = quad

        count_l = max(self.node_particle_count[left], 1)
        count_r = max(self.node_particle_count[right], 1)
        total_count = count_l + count_r
        average_core_radius = (
            self.node_avg_radius[left] * count_l + self.node_avg_radius[right] * count_r
        ) / total_count
        self.node_avg_radius[idx] = average_core_radius
        self.node_min_radius[idx] = ti.min(self.node_min_radius[left], self.node_min_radius[right])
        self.node_max_radius[idx] = ti.max(self.node_max_radius[left], self.node_max_radius[right])

        aabb_min = ti.Vector([0.0, 0.0, 0.0])
        aabb_max = ti.Vector([0.0, 0.0, 0.0])
        for k in ti.static(range(3)):
            aabb_min[k] = ti.min(self._node_aabb_min[left][k], self._node_aabb_min[right][k])
            aabb_max[k] = ti.max(self._node_aabb_max[left][k], self._node_aabb_max[right][k])
        self._node_aabb_min[idx] = aabb_min
        self._node_aabb_max[idx] = aabb_max

        centre = (aabb_min + aabb_max) * 0.5
        self.node_centre[idx] = centre
        half_size = ti.sqrt((aabb_max - aabb_min).dot(aabb_max - aabb_min)) * 0.5
        self.node_half_size[idx] = half_size

    @ti.func
    def _dipole_vortex_strength_dot_r(self, node: ti.i32, r_vec: ti.template()) -> ti.math.vec3:
        """Return sum vortex_strength_j * dot(r_vec, x_j - node_com)."""
        moment = self.node_vortex_strength_dipole[node]
        out = ti.Vector([0.0, 0.0, 0.0])
        for a in ti.static(range(3)):
            for b in ti.static(range(3)):
                out[a] += moment[b, a] * r_vec[b]
        return out

    @ti.func
    def _dipole_vortex_strength_cross_d(self, node: ti.i32) -> ti.math.vec3:
        """Return sum vortex_strength_j x (x_j - node_com)."""
        moment = self.node_vortex_strength_dipole[node]
        return ti.Vector(
            [
                moment[2, 1] - moment[1, 2],
                moment[0, 2] - moment[2, 0],
                moment[1, 0] - moment[0, 1],
            ]
        )

    @ti.func
    def _dipole_cross_columns(self, node: ti.i32, r_vec: ti.template()) -> ti.Matrix:
        """Matrix whose column b is r_vec x sum_j d_{j,b} vortex_strength_j."""
        moment = self.node_vortex_strength_dipole[node]
        out = ti.Matrix.zero(ti.f32, 3, 3)
        for b in ti.static(range(3)):
            vortex_strength_b = ti.Vector([moment[b, 0], moment[b, 1], moment[b, 2]])
            col = r_vec.cross(vortex_strength_b)
            for a in ti.static(range(3)):
                out[a, b] = col[a]
        return out

    @ti.func
    def _quad_P_matrix(self, node: ti.i32, r_vec: ti.template()) -> ti.Matrix:
        """P[k, j] = (Q_k r)_j = sum_p vortex_strength_{p,k} (r . d_p) d_{p,j}."""
        out = ti.Matrix.zero(ti.f32, 3, 3)
        for k in ti.static(range(3)):
            for j in ti.static(range(3)):
                acc = 0.0
                for b in ti.static(range(3)):
                    acc += self.node_vortex_strength_quadrupole[node, k][j, b] * r_vec[b]
                out[k, j] = acc
        return out

    @ti.func
    def _quad_B_vector(self, node: ti.i32, P: ti.template(), r_vec: ti.template()) -> ti.math.vec3:
        """B_k = r^T Q_k r = sum_p vortex_strength_{p,k} (r . d_p)^2  (= P_k . r)."""
        out = ti.Vector([0.0, 0.0, 0.0])
        for k in ti.static(range(3)):
            out[k] = P[k, 0] * r_vec[0] + P[k, 1] * r_vec[1] + P[k, 2] * r_vec[2]
        return out

    @ti.func
    def _quad_trace_vector(self, node: ti.i32) -> ti.math.vec3:
        """trQ_k = sum_p vortex_strength_{p,k} |d_p|^2."""
        out = ti.Vector([0.0, 0.0, 0.0])
        for k in ti.static(range(3)):
            out[k] = (
                self.node_vortex_strength_quadrupole[node, k][0, 0]
                + self.node_vortex_strength_quadrupole[node, k][1, 1]
                + self.node_vortex_strength_quadrupole[node, k][2, 2]
            )
        return out

    @ti.func
    def _quad_A_vector(self, P: ti.template()) -> ti.math.vec3:
        """A_i = eps_ijk P[k, j] = sum_p (r . d_p) (d_p x alpha_p)_i."""
        return ti.Vector([P[2, 1] - P[1, 2], P[0, 2] - P[2, 0], P[1, 0] - P[0, 1]])

    @ti.func
    def _far_velocity_node(
        self,
        node: ti.i32,
        r_vec: ti.template(),
        r_mag: ti.f32,
        sigma: ti.f32,
    ) -> ti.math.vec3:
        r2 = r_mag * r_mag
        r3 = r2 * r_mag
        r5 = r3 * r2
        q_val = self._q(r_mag / sigma)
        net_vortex_strength = self.node_net_vortex_strength[node]
        vel = -q_val * r_vec.cross(net_vortex_strength) / r3
        if ti.static(self.multipole_order >= 2):
            zeta_val = self._zeta(r_mag / sigma) / (sigma * sigma * sigma)
            term1 = q_val / r3
            term2 = 3.0 * q_val / r5 - zeta_val / r2
            moment_dot = self._dipole_vortex_strength_dot_r(node, r_vec)
            cross_moment = self._dipole_vortex_strength_cross_d(node)
            vel += -term1 * cross_moment - term2 * r_vec.cross(moment_dot)
            if ti.static(self.multipole_order >= 3):
                # Quadrupole:  u += g A + (g/2) r x trQ + (g'/2r) r x B,
                # g = term2 (from (d.grad)^2 F = 2g rd d + [g|d|^2 + (g'/r) rd^2] r).
                zeta_p = self._zeta_prime(r_mag / sigma)
                g_prime_over_r = (
                    5.0 * zeta_val / (r2 * r2)
                    - 15.0 * q_val / (r5 * r2)
                    - zeta_p / (sigma * sigma * sigma * sigma * r3)
                )
                P = self._quad_P_matrix(node, r_vec)
                A = self._quad_A_vector(P)
                B = self._quad_B_vector(node, P, r_vec)
                trQ = self._quad_trace_vector(node)
                vel += term2 * A + r_vec.cross(0.5 * (term2 * trQ + g_prime_over_r * B))
        return vel

    @ti.func
    def _far_gradient_node(
        self,
        node: ti.i32,
        r_vec: ti.template(),
        r_mag: ti.f32,
        sigma: ti.f32,
    ) -> ti.Matrix:
        r2 = r_mag * r_mag
        r3 = r2 * r_mag
        r4 = r2 * r2
        r5 = r3 * r2
        r7 = r5 * r2
        r_sigma = r_mag / sigma
        q_val = self._q(r_sigma)
        zeta_val = self._zeta(r_sigma) / (sigma * sigma * sigma)
        net_vortex_strength = self.node_net_vortex_strength[node]
        term1 = q_val / r3
        term2 = 3.0 * q_val / r5 - zeta_val / r2
        gradu = term1 * skew(net_vortex_strength) + term2 * r_vec.cross(
            net_vortex_strength
        ).outer_product(r_vec)
        if ti.static(self.multipole_order >= 2):
            zeta_prime_val = self._zeta_prime(r_sigma)
            t1p_over_r = zeta_val / r2 - 3.0 * q_val / r5
            t2p_over_r = (
                5.0 * zeta_val / r4
                - 15.0 * q_val / r7
                - zeta_prime_val / (sigma * sigma * sigma * sigma * r3)
            )
            moment_dot = self._dipole_vortex_strength_dot_r(node, r_vec)
            cross_moment = self._dipole_vortex_strength_cross_d(node)
            cross_columns = self._dipole_cross_columns(node, r_vec)
            gradu += (
                -t1p_over_r * skew(moment_dot)
                - t2p_over_r * r_vec.cross(moment_dot).outer_product(r_vec)
                + term2 * cross_moment.outer_product(r_vec)
                - term2 * cross_columns
            )
            if ti.static(self.multipole_order >= 3):
                # Quadrupole:  grad u += 1/2 [ -skew(c1) + (r x c2) (x) r
                #                              + 2h (A (x) r + X) + 2g W ]
                # with g = term2, h = g'/r (= t2p_over_r), c1_k = h B_k + g trQ_k,
                # c2_k = (h'/r) B_k + h trQ_k, X[:,m] = r x P[:,m], and
                # W[i,m] = eps_ijk Q_k[j,m].
                sigma4 = sigma * sigma * sigma * sigma
                zeta_pp = self._zeta_double_prime(r_sigma)
                g_dbl_prime = (
                    7.0 * zeta_prime_val / (sigma4 * r3)
                    - 30.0 * zeta_val / r4
                    + 90.0 * q_val / r7
                    - zeta_pp / (sigma4 * sigma * r2)
                )
                h_val = t2p_over_r
                hp_over_r = g_dbl_prime / r2 - h_val / r2
                P = self._quad_P_matrix(node, r_vec)
                A = self._quad_A_vector(P)
                B = self._quad_B_vector(node, P, r_vec)
                trQ = self._quad_trace_vector(node)
                c1 = h_val * B + term2 * trQ
                c2 = hp_over_r * B + h_val * trQ
                X = ti.Matrix.zero(ti.f32, 3, 3)
                W = ti.Matrix.zero(ti.f32, 3, 3)
                for m in ti.static(range(3)):
                    p_m = ti.Vector([P[0, m], P[1, m], P[2, m]])
                    col = r_vec.cross(p_m)
                    for i in ti.static(range(3)):
                        X[i, m] = col[i]
                    W[0, m] = (
                        self.node_vortex_strength_quadrupole[node, 2][1, m]
                        - self.node_vortex_strength_quadrupole[node, 1][2, m]
                    )
                    W[1, m] = (
                        self.node_vortex_strength_quadrupole[node, 0][2, m]
                        - self.node_vortex_strength_quadrupole[node, 2][0, m]
                    )
                    W[2, m] = (
                        self.node_vortex_strength_quadrupole[node, 1][0, m]
                        - self.node_vortex_strength_quadrupole[node, 0][1, m]
                    )
                gradu += 0.5 * (
                    -skew(c1)
                    + r_vec.cross(c2).outer_product(r_vec)
                    + 2.0 * h_val * (A.outer_product(r_vec) + X)
                    + 2.0 * term2 * W
                )
        return gradu

    @ti.func
    def _leaf_velocity_sum(
        self,
        node: int,
        target_pos: ti.template(),
        target_rad: ti.f32,
        self_idx: int,
    ) -> ti.math.vec3:
        vel = ti.Vector([0.0, 0.0, 0.0])
        start = self.node_particle_start[node]
        count = self.node_particle_count[node]
        for k in range(count):
            j = self.sorted_indices[start + k]
            if j != self_idx:
                r_vec_j = target_pos - self.position[j]
                r_mag_j = ti.sqrt(r_vec_j.dot(r_vec_j))
                sigma = 0.5 * (target_rad + self.core_radius[j])
                radial = self._radial_factors(r_mag_j / sigma, sigma, False)
                vel -= radial[0] * r_vec_j.cross(self.vortex_strength[j])
        return vel

    @ti.func
    def _target_leaf_velocity_sum(self, node: int, target_pos: ti.template()) -> ti.math.vec3:
        vel = ti.Vector([0.0, 0.0, 0.0])
        start = self.node_particle_start[node]
        count = self.node_particle_count[node]
        for k in range(count):
            j = self.sorted_indices[start + k]
            r_vec_j = target_pos - self.position[j]
            r_mag_j = ti.sqrt(r_vec_j.dot(r_vec_j))
            sigma = self.core_radius[j]
            radial = self._radial_factors(r_mag_j / sigma, sigma, False)
            vel -= radial[0] * r_vec_j.cross(self.vortex_strength[j])
        return vel

    @ti.func
    def _leaf_gradient_sum(
        self,
        node: int,
        target_pos: ti.template(),
        target_rad: ti.f32,
    ) -> ti.Matrix:
        gradu = ti.Matrix.zero(ti.f32, 3, 3)
        start = self.node_particle_start[node]
        count = self.node_particle_count[node]
        for k in range(count):
            j = self.sorted_indices[start + k]
            r_vec_j = target_pos - self.position[j]
            r_mag_j = ti.sqrt(r_vec_j.dot(r_vec_j))
            sigma = 0.5 * (target_rad + self.core_radius[j])
            radial = self._radial_factors(r_mag_j / sigma, sigma, True)
            cross_j = r_vec_j.cross(self.vortex_strength[j])
            gradu += radial[0] * skew(self.vortex_strength[j]) + radial[1] * cross_j.outer_product(
                r_vec_j
            )
        return gradu

    @ti.func
    def _node_core_is_admissible(
        self, node: ti.i32, distance: ti.f32, maximum_pair_radius: ti.f32
    ) -> ti.i32:
        """Accept common cores or a node wholly outside the regularization tail."""
        average = self.node_avg_radius[node]
        minimum = self.node_min_radius[node]
        maximum = self.node_max_radius[node]
        net_strength = self.node_net_vortex_strength[node]
        # Mixed cores need direct evaluation nearby. Far enough away, every
        # source's regularization differs from the singular kernel by less
        # than f32 accuracy, regardless of the spread in core radii. Rejecting
        # these distant nodes makes core-spreading wakes effectively quadratic.
        # Both tests are relative, so they do not depend on the units of the case.
        radius_spread = maximum - minimum
        nearly_cancelled = net_strength.norm() <= 1e-6 * self.node_strength_magnitude[node]
        source_extent = (
            self.node_half_size[node] + (self.node_com[node] - self.node_centre[node]).norm()
        )
        outside_tail = distance - source_extent > (self._tail_cutoff * maximum_pair_radius)
        return (
            1 if ((radius_spread <= 1e-5 * average or outside_tail) and not nearly_cancelled) else 0
        )

    @ti.func
    def _target_leaf_gradient_sum(self, node: int, target_pos: ti.template()) -> ti.Matrix:
        gradu = ti.Matrix.zero(ti.f32, 3, 3)
        start = self.node_particle_start[node]
        count = self.node_particle_count[node]
        for k in range(count):
            j = self.sorted_indices[start + k]
            r_vec_j = target_pos - self.position[j]
            r_mag_j = ti.sqrt(r_vec_j.dot(r_vec_j))
            sigma = self.core_radius[j]
            radial = self._radial_factors(r_mag_j / sigma, sigma, True)
            cross_j = r_vec_j.cross(self.vortex_strength[j])
            gradu += radial[0] * skew(self.vortex_strength[j]) + radial[1] * cross_j.outer_product(
                r_vec_j
            )
        return gradu

    @ti.func
    def _push_children(self, row: ti.i32, node: ti.i32, stack_ptr: ti.i32) -> ti.i32:
        """Push the children of an internal node onto one row of the traversal stack.

        The row cannot overflow: the build rejects a tree deeper than the stack.
        """
        self.traversal_stack[row, stack_ptr] = self.node_right[node]
        self.traversal_stack[row, stack_ptr + 1] = self.node_left[node]
        return stack_ptr + 2

    @ti.func
    def _expand_node(
        self,
        node: ti.i32,
        r_sq: ti.f32,
        r_mag: ti.f32,
        theta_sq: ti.f32,
        maximum_pair_radius: ti.f32,
    ) -> ti.i32:
        """Return whether the expansion of a node may replace it at distance ``r_mag``.

        A target inside the mean core radius of a node opens it: the inverse powers of the
        multipole derivatives can overflow there, even for a leaf with zero moments.
        """
        node_size = 2.0 * self.node_half_size[node]
        return (
            r_mag > self.node_avg_radius[node]
            and (node_size * node_size / r_sq) < theta_sq
            and self._node_core_is_admissible(node, r_mag, maximum_pair_radius) != 0
        )

    @ti.kernel
    def _evaluate_particles_kernel(
        self, theta_sq: ti.f32, start_slot: ti.i32, count: ti.i32, with_gradient: ti.template()
    ):
        """Evaluate the velocity, and the gradient on request, at one batch of particles.

        Pairs use the mean core radius of target and source. A particle induces no velocity
        on itself, but its own core does contribute to the gradient at its centre.
        """
        root = self._root[None]
        if ti.static(self.traversal_block_dim > 0):
            ti.loop_config(block_dim=self.traversal_block_dim)
        for local_slot in range(count):
            slot = start_slot + local_slot
            i = slot
            if ti.static(self.sort_particle_targets):
                i = self.sorted_indices[slot]
            velocity = ti.Vector([0.0, 0.0, 0.0])
            gradient = ti.Matrix.zero(ti.f32, 3, 3)
            target_pos = self.position[i]
            target_rad = self.core_radius[i]
            self.traversal_stack[local_slot, 0] = root
            stack_ptr = 1
            while stack_ptr > 0:
                stack_ptr -= 1
                node = self.traversal_stack[local_slot, stack_ptr]
                r_vec = target_pos - self.node_com[node]
                r_sq = r_vec.dot(r_vec)
                r_mag = ti.sqrt(r_sq)
                pair_radius = 0.5 * (target_rad + self.node_max_radius[node])
                if self._expand_node(node, r_sq, r_mag, theta_sq, pair_radius):
                    sigma = 0.5 * (target_rad + self.node_avg_radius[node])
                    velocity += self._far_velocity_node(node, r_vec, r_mag, sigma)
                    if ti.static(with_gradient):
                        gradient += self._far_gradient_node(node, r_vec, r_mag, sigma)
                elif self.node_is_leaf[node] == 1:
                    velocity += self._leaf_velocity_sum(node, target_pos, target_rad, i)
                    if ti.static(with_gradient):
                        gradient += self._leaf_gradient_sum(node, target_pos, target_rad)
                else:
                    stack_ptr = self._push_children(local_slot, node, stack_ptr)
            self.velocity[i] = velocity
            if ti.static(with_gradient):
                self.velocity_gradient[i] = gradient

    def evaluate_particles(self, *, with_gradient: bool) -> None:
        """Evaluate the induced velocity at every particle into ``velocity``.

        ``with_gradient`` also fills ``velocity_gradient`` in the same traversal.
        """
        count = self.n_particles_total
        for start in range(0, count, self.batch_size):
            self._evaluate_particles_kernel(
                self.theta_sq, start, min(self.batch_size, count - start), with_gradient
            )
            ti.sync()

    @ti.kernel
    def _evaluate_targets_kernel(
        self,
        target_position: ti.template(),
        target_velocity: ti.template(),
        target_gradient: ti.template(),
        freestream_velocity: ti.template(),
        theta_sq: ti.f32,
        target_start: ti.i32,
        count: ti.i32,
        write_velocity: ti.template(),
        write_gradient: ti.template(),
    ):
        """Evaluate one batch of targets read from ``target_position``.

        The velocity includes ``freestream_velocity``; the gradient holds the induced
        part only.
        """
        root = self._root[None]
        if ti.static(self.traversal_block_dim > 0):
            ti.loop_config(block_dim=self.traversal_block_dim)
        for local_target in range(count):
            target = target_start + local_target
            target_pos = target_position[target]
            velocity = ti.Vector([0.0, 0.0, 0.0])
            gradient = ti.Matrix.zero(ti.f32, 3, 3)
            self.traversal_stack[local_target, 0] = root
            stack_ptr = 1
            while stack_ptr > 0:
                stack_ptr -= 1
                node = self.traversal_stack[local_target, stack_ptr]
                r_vec = target_pos - self.node_com[node]
                r_sq = r_vec.dot(r_vec)
                r_mag = ti.sqrt(r_sq)
                if self._expand_node(node, r_sq, r_mag, theta_sq, self.node_max_radius[node]):
                    sigma = self.node_avg_radius[node]
                    if ti.static(write_velocity):
                        velocity += self._far_velocity_node(node, r_vec, r_mag, sigma)
                    if ti.static(write_gradient):
                        gradient += self._far_gradient_node(node, r_vec, r_mag, sigma)
                elif self.node_is_leaf[node] == 1:
                    if ti.static(write_velocity):
                        velocity += self._target_leaf_velocity_sum(node, target_pos)
                    if ti.static(write_gradient):
                        gradient += self._target_leaf_gradient_sum(node, target_pos)
                else:
                    stack_ptr = self._push_children(local_target, node, stack_ptr)
            if ti.static(write_velocity):
                target_velocity[target] = velocity + freestream_velocity[None]
            if ti.static(write_gradient):
                target_gradient[target] = gradient

    def evaluate_targets(
        self,
        target_position: TaichiField,
        target_velocity: TaichiField | None,
        target_gradient: TaichiField | None,
        freestream_velocity: TaichiField,
        target_count: int,
    ) -> None:
        """Evaluate the velocity and gradient of the built tree at target points.

        The caller owns the target fields; an output that is ``None`` is not computed.
        """
        for start in range(0, target_count, self.batch_size):
            self._evaluate_targets_kernel(
                target_position,
                target_velocity,
                target_gradient,
                freestream_velocity,
                self.theta_sq,
                start,
                min(self.batch_size, target_count - start),
                target_velocity is not None,
                target_gradient is not None,
            )

    @ti.kernel
    def _gaussian_particle_vorticity(self, output: ti.template(), start: ti.i32, count: ti.i32):
        for local in range(count):
            target = start + local
            position = self.position[target]
            radius = self.core_radius[target]
            value = ti.Vector.zero(ti.f32, 3)
            self.traversal_stack[local, 0] = self._root[None]
            stack_ptr = 1
            while stack_ptr > 0:
                stack_ptr -= 1
                node = self.traversal_stack[local, stack_ptr]
                distance = ti.max(
                    ti.max(
                        self._node_aabb_min[node] - position, position - self._node_aabb_max[node]
                    ),
                    0.0,
                )
                # The largest source radius bounds the pair-mean core radius
                # of every source in the node.
                reach = 0.5 * VORTICITY_REACH * (radius + self.node_max_radius[node])
                if distance.dot(distance) > reach * reach:
                    continue
                if self.node_particle_count[node] <= 32:
                    first = self.node_particle_start[node]
                    for offset in range(self.node_particle_count[node]):
                        source = self.sorted_indices[first + offset]
                        delta = position - self.position[source]
                        sigma = 0.5 * (radius + self.core_radius[source])
                        rho = ti.sqrt(delta.dot(delta)) / sigma
                        if rho < VORTICITY_REACH:
                            value += (
                                self._zeta(rho)
                                / (sigma * sigma * sigma)
                                * self.vortex_strength[source]
                            )
                else:
                    stack_ptr = self._push_children(local, node, stack_ptr)
            output[target] = value

    def compute_gaussian_particle_vorticity(self, output: TaichiField, count: int) -> None:
        """Sum f32 Gaussian density at source centres, including self terms.

        The caller must build the hierarchy for the current accepted state.
        Output retains the original particle ordering and pair-mean radii.
        Sources beyond ``VORTICITY_REACH`` core radii are left out: their
        density is below 2e-9 of its central value, under the f32 rounding
        of the sum. No multipole approximation enters.
        """
        if count != self.n_particles_total:
            raise ValueError("Vorticity targets must match the built source hierarchy")
        for start in range(0, count, self.batch_size):
            self._gaussian_particle_vorticity(output, start, min(self.batch_size, count - start))
