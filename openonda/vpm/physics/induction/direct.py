"""Direct summation of the induced velocity over all particle pairs."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, Self

import taichi as ti

from ...kernels.base import RadialVortexKernel, make_vortex_kernel
from ...kernels.registry import kernel_names
from ...runtime.device_fields import zero_vectors
from .base import STRETCHING_MODES, TaichiField, validate_stretching_scheme
from .treecode.lbvh import TaichiTreecode

if TYPE_CHECKING:
    from ..engine import PhysicsEngine


class DirectInduction:
    """Exact summation over all particle pairs, at a cost of O(N^2).

    It suits small clouds and reference solutions. The velocity and the stretching rate
    come from one pass over the pairs; the velocity gradient, when requested, from a second.

    Parameters
    ----------
    stretching_scheme : {"direct", "transposed", "mixed"}, default="transposed"
        Formulation of ``dGamma/dt``: ``G @ Gamma``, ``G.T @ Gamma`` or their mean, with
        ``G`` the velocity gradient. The induced velocity does not depend on it.
    """

    supported_kernels = kernel_names()
    supported_devices = frozenset({"auto", "cpu", "vulkan", "cuda", "metal"})
    supports_f64 = True

    def __init__(self, *, stretching_scheme: str = "transposed") -> None:
        self.stretching_scheme = validate_stretching_scheme(stretching_scheme)
        self._stretching_mode = STRETCHING_MODES[self.stretching_scheme]
        self.method = "direct"
        self.kernel = make_vortex_kernel("gaussian")
        self.physics: PhysicsEngine | None = None
        self.max_n_particles = 1
        self._strain_rate: TaichiField = None
        # Source tree of the vorticity sum, grown with the particle count
        self._vorticity_tree: TaichiTreecode | None = None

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
        return type(self)(stretching_scheme=self.stretching_scheme)

    def bind(self, physics: PhysicsEngine, *, kernel: RadialVortexKernel | None = None) -> Self:
        """Bind the backend to ``physics`` and allocate its strain-rate field."""
        self.physics = physics
        self.kernel = make_vortex_kernel(physics.particle_kernel) if kernel is None else kernel
        self.max_n_particles = physics.max_n_particles
        self._strain_rate = ti.Matrix.field(
            3, 3, dtype=physics.accumulator_dtype, shape=self.max_n_particles
        )
        return self

    @property
    def _bound_physics(self) -> PhysicsEngine:
        if self.physics is None:
            raise RuntimeError("DirectInduction must be bound before evaluation")
        return self.physics

    def estimated_workspace_bytes(self, max_n_particles: int) -> int:
        """Return zero: the pair sums need no storage of their own."""
        return 0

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
        physics = self._bound_physics
        if not 0 <= count <= self.max_n_particles:
            raise ValueError(
                f"stage count {count} exceeds induction capacity {self.max_n_particles}"
            )
        if count == 0:
            return

        # A requested gradient is a separate pass, so velocity and strength
        # rate do not depend on whether it is requested.
        if strength_rate_enabled:
            physics.compute_velocity_and_stretching_rate_kernel(
                position,
                vortex_strength,
                core_radius,
                velocity_out,
                vortex_strength_rate_out,
                physics.zero_velocity,
                self._stretching_mode,
                count,
            )
        else:
            physics.compute_velocities_kernel(
                position,
                vortex_strength,
                core_radius,
                velocity_out,
                physics.zero_velocity,
                count,
            )
            zero_vectors(vortex_strength_rate_out, count)
        if velocity_gradient_out is not None:
            physics.compute_velocity_gradients_kernel(
                position,
                vortex_strength,
                core_radius,
                velocity_gradient_out,
                self._strain_rate,
                count,
            )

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

        The arguments are those of :meth:`InductionMethod.evaluate_targets`.
        """
        physics = self._bound_physics
        if target_velocity is not None:
            physics.compute_target_velocity_kernel(
                target_position,
                source_position,
                source_vortex_strength,
                source_core_radius,
                target_velocity,
                background_velocity if include_freestream else physics.zero_velocity,
                target_count,
                source_count,
            )
        if target_velocity_gradient is not None:
            physics.compute_target_velocity_gradient_kernel(
                target_position,
                source_position,
                source_vortex_strength,
                source_core_radius,
                target_velocity_gradient,
                target_count,
                source_count,
            )

    def fixed_source_targets(
        self,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
    ) -> AbstractContextManager[None]:
        """Return an empty scope: the direct sum has no source hierarchy to keep."""
        return nullcontext()

    def evaluate_gaussian_source_vorticity(
        self,
        *,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
        vorticity_out: TaichiField,
    ) -> None:
        """Evaluate the f32 vorticity of Gaussian cores at the supplied sources.

        A source tree selects the particles within reach of each core, so that the cost
        does not grow with the square of the particle count.
        """
        tree = self._vorticity_tree
        if tree is None or count > tree.max_n_particles:
            capacity = max(count, 2 * tree.max_n_particles if tree else 0)
            if tree is not None:
                self._vorticity_tree = None
                ti.sync()
                tree.destroy()
            capacity = min(self.max_n_particles, capacity)
            tree = self._vorticity_tree = TaichiTreecode(
                max_n_particles=capacity,
                kernel_type="gaussian",
                hierarchy_only=True,
            )
        tree.build(position, vortex_strength, core_radius, count)
        tree.compute_gaussian_particle_vorticity(vorticity_out, count)


__all__ = ["DirectInduction"]
