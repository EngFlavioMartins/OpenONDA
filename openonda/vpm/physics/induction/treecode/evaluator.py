"""Barnes-Hut induction: the velocity of distant particle groups from multipole expansions."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Self

import taichi as ti

from ....kernels.base import RadialVortexKernel, make_vortex_kernel
from ....kernels.registry import treecode_kernel_names
from ....numerics.tensors import compute_stretching_rates
from ....runtime.device_fields import copy_entries, zero_vectors
from ..base import STRETCHING_MODES, TaichiField, validate_stretching_scheme
from .lbvh import TaichiTreecode, tree_storage_bytes

if TYPE_CHECKING:
    from ...engine import PhysicsEngine

DEFAULT_THETA = 0.4
DEFAULT_MULTIPOLE_ORDER = 3
_DEFAULT_TRAVERSAL_BLOCK_DIM = 128
# Smallest tree worth allocating; the storage of a node is small and every growth compiles
# the kernels again.
_MIN_TREE_CAPACITY = 8192


class TreecodeInduction:
    """Barnes-Hut summation on a binary particle tree, at a cost of O(N log N).

    The tree is rebuilt for every evaluation, because each Runge-Kutta stage moves the
    particles and changes their strengths. The stretching rate is the contraction of the
    velocity gradient from the same traversal. The Gaussian and Winckelmans kernels are
    supported, in single precision.

    On a Gaussian vortex ring of 14,052 particles (radius 1 m, core 0.1 m, spacing 0.03 m)
    the relative L2 error at the default settings against an f64 direct sum is 3.4e-4 for
    the velocity and 8.7e-4 for its gradient. It falls with the resolution of the ring: 5.5e-4
    and 1.3e-3 at 6,248 particles, 2.0e-4 and 5.7e-4 at 61,200.

    Parameters
    ----------
    stretching_scheme : {"direct", "transposed", "mixed"}, default="transposed"
        Formulation of ``d alpha/dt``. The induced velocity does not depend on it.
    theta : float, default=0.4
        Opening angle in ``(0, 2)``. A smaller angle is more accurate and slower.
    multipole_order : {1, 2, 3}, default=3
        Order of the far-field expansion.
    sort_particle_targets : bool, default=False
        Traverse the particles in spatial order. The result does not change.
    traversal_block_dim : int, default=128
        Taichi block size of the traversal loops; zero selects the default of the backend.
        It affects the speed only.

    Raises
    ------
    ValueError
        If the stretching formulation or a tree setting is not supported.
    """

    supported_kernels = frozenset(treecode_kernel_names())
    supported_devices = frozenset({"auto", "cpu", "vulkan", "cuda", "metal"})
    supports_f64 = False

    def __init__(
        self,
        *,
        stretching_scheme: str = "transposed",
        theta: float = DEFAULT_THETA,
        multipole_order: int = DEFAULT_MULTIPOLE_ORDER,
        sort_particle_targets: bool = False,
        traversal_block_dim: int = _DEFAULT_TRAVERSAL_BLOCK_DIM,
    ) -> None:
        if not 0.0 < theta < 2.0:
            raise ValueError("treecode theta must be in (0, 2)")
        if multipole_order not in (1, 2, 3):
            raise ValueError("treecode multipole_order must be 1, 2, or 3")
        if traversal_block_dim < 0:
            raise ValueError("treecode traversal_block_dim must be a non-negative integer")
        self.method = "treecode"
        self.stretching_scheme = validate_stretching_scheme(stretching_scheme)
        self._stretching_mode = STRETCHING_MODES[self.stretching_scheme]
        self.theta = float(theta)
        self.multipole_order = multipole_order
        self.sort_particle_targets = sort_particle_targets
        self.traversal_block_dim = traversal_block_dim
        self.kernel = make_vortex_kernel("gaussian")
        self.physics: PhysicsEngine | None = None
        self._tree: TaichiTreecode | None = None
        # Whether the tree holds the sources of an open fixed_source_targets scope
        self._sources_fixed = False

    def configuration(self) -> dict[str, Any]:
        """Return the restart record of this backend."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "method": str(self.method),
            "theta": self.theta,
            "multipole_order": self.multipole_order,
            "stretching_scheme": self.stretching_scheme,
            "sort_particle_targets": self.sort_particle_targets,
            "traversal_block_dim": self.traversal_block_dim,
            "kernel": str(self.kernel.name),
        }

    def build(self) -> Self:
        """Return a fresh unbound backend with the same settings."""
        return type(self)(
            stretching_scheme=self.stretching_scheme,
            theta=self.theta,
            multipole_order=self.multipole_order,
            sort_particle_targets=self.sort_particle_targets,
            traversal_block_dim=self.traversal_block_dim,
        )

    def bind(self, physics: "PhysicsEngine", *, kernel: RadialVortexKernel | None = None) -> Self:
        """Bind the backend to ``physics``; the tree is allocated by the first evaluation."""
        self.physics = physics
        self.kernel = make_vortex_kernel(physics.particle_kernel) if kernel is None else kernel
        return self

    @property
    def _bound_physics(self) -> "PhysicsEngine":
        if self.physics is None:
            raise RuntimeError("TreecodeInduction must be bound before evaluation")
        return self.physics

    def estimated_workspace_bytes(self, max_n_particles: int) -> int:
        """Return the approximate device memory of the tree for a particle capacity."""
        # Velocity and gradient at the particles take 12 words each.
        return tree_storage_bytes(max_n_particles) + 4 * 12 * max_n_particles

    def _build_tree(
        self,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
    ) -> TaichiTreecode:
        """Build the tree of the given sources, in larger storage when they outgrow it."""
        physics = self._bound_physics
        tree = self._tree
        if count > physics.max_n_particles:
            raise ValueError(
                f"source count {count} exceeds treecode capacity {physics.max_n_particles}"
            )
        if tree is None or count > tree.max_n_particles:
            capacity = max(_MIN_TREE_CAPACITY, count, 2 * tree.max_n_particles if tree else 0)
            if tree is not None:
                self._tree = None
                ti.sync()
                tree.destroy()
            tree = self._tree = TaichiTreecode(
                min(physics.max_n_particles, capacity),
                self.kernel.name,
                theta=self.theta,
                multipole_order=self.multipole_order,
                sort_particle_targets=self.sort_particle_targets,
                traversal_block_dim=self.traversal_block_dim,
            )
        tree.build(position, vortex_strength, core_radius, count)
        return tree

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

        The arguments are those of :meth:`InductionMethod.evaluate_stage`.
        """
        if count == 0:
            return
        tree = self._build_tree(position, vortex_strength, core_radius, count)
        with_gradient = strength_rate_enabled or velocity_gradient_out is not None
        tree.evaluate_particles(with_gradient=with_gradient)
        copy_entries(tree.velocity, velocity_out, count)
        if velocity_gradient_out is not None:
            copy_entries(tree.velocity_gradient, velocity_gradient_out, count)
        if strength_rate_enabled:
            compute_stretching_rates(
                tree.velocity_gradient,
                tree.vortex_strength,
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
        self._build_tree(position, vortex_strength, core_radius, count)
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
        """
        tree = self._tree
        if tree is None or not self._sources_fixed:
            tree = self._build_tree(
                source_position, source_vortex_strength, source_core_radius, source_count
            )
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
        tree = self._build_tree(position, vortex_strength, core_radius, count)
        tree.compute_gaussian_particle_vorticity(vorticity_out, count)


__all__ = ["TreecodeInduction"]
