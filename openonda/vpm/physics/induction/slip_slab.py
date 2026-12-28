"""Induction between two free-slip span planes, with the slab images of every particle.

Only the physical particles are advanced. The field of their images comes from a Gaussian
mesh and never enters the particle set.
"""

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

from openonda.core.cleanup import on_failure
from openonda.core.slip_slab_images import onto_slab_planes, plane_tolerance

from ...config.configuration_values import configuration_value
from ...kernels.base import RadialVortexKernel, make_vortex_kernel
from ...kernels.registry import kernel_definition
from ...numerics.tensors import stretching_rate
from .base import STRETCHING_MODES, InductionMethod, TaichiField
from .fmm.device import FMMInduction
from .gaussian_mesh.session import GaussianSlabSettings

if TYPE_CHECKING:
    from ..engine import PhysicsEngine
    from .gaussian_mesh.session import GaussianSlabFieldSession

_MAX_IMAGE_SHELLS = 1024


def _runtime_is_cuda() -> bool:
    """Return whether Taichi runs on CUDA."""
    return ti.lang.impl.current_cfg().arch == ti.cuda


def _mesh_execution_backend(backend: str) -> str:
    """Return where the slab image fields run for the ``GaussianSlabSettings.backend``.

    With ``"auto"`` they follow the particles: CUDA particles need the CUDA mesh
    installation, and the CPU is used only for particles on another device or when
    ``backend="cpu"`` asks for it.
    """
    if backend == "cupy_cuda" and not _runtime_is_cuda():
        raise RuntimeError("GaussianSlabSettings(backend='cupy_cuda') needs particles on CUDA")
    if backend == "cpu" or not _runtime_is_cuda():
        return "cpu"
    # CuPy is an optional dependency of CUDA runs only.
    from .gaussian_mesh.availability import (
        GaussianMeshUnavailableError,
        require_gaussian_mesh_runtime,
    )

    try:
        require_gaussian_mesh_runtime()
    except GaussianMeshUnavailableError as error:
        error.add_note(
            "The particles run on CUDA, so the slab images do too. To evaluate them on "
            "the CPU instead, pass gaussian_mesh_settings=GaussianSlabSettings(backend='cpu')."
        )
        raise
    return "cupy_cuda"


@ti.kernel
def _add_stage_images(
    host_velocity: ti.types.ndarray(ndim=2),
    host_gradient: ti.types.ndarray(ndim=3),
    velocity: ti.template(),
    gradient: ti.template(),
    strength: ti.template(),
    rate: ti.template(),
    start: ti.i32,
    count: ti.i32,
    mode: ti.i32,
    add_rate: ti.i32,
    add_gradient: ti.template(),
):
    """Add the image field of one chunk of particles to the field of the particles."""
    for i in range(count):
        target = start + i
        image_gradient = ti.Matrix.zero(velocity.dtype, 3, 3)
        for a in ti.static(range(3)):
            velocity[target][a] += host_velocity[i, a]
            for b in ti.static(range(3)):
                image_gradient[a, b] = host_gradient[i, a, b]
        if ti.static(add_gradient):
            gradient[target] += image_gradient
        if add_rate == 1:
            rate[target] += stretching_rate(image_gradient, strength[target], mode)


def settings_for_capacity(settings: GaussianSlabSettings, capacity: int) -> GaussianSlabSettings:
    """Raise the image-field limits so a cloud of ``capacity`` particles never meets them.

    The source and query counts, the source stencils of both parities in the smooth pool
    (index and weights per source, 25 % margin) and the core-correction index (a cell and a
    source entry per particle) are sized from the declared particle capacity, the run's own
    size limit, so a run stops at ``max_n_particles`` and at no smaller hidden limit.
    Larger settings are kept; memory is only taken as a field needs it.
    """
    order = int(settings.mesh.order)
    stencil = int(1.25 * capacity * 2 * (12 + 3 * order * 8))
    correction = int(1.25 * capacity * (56 + 2 * 8))
    scratch = max(settings.max_scratch_bytes, stencil)
    correction = max(settings.max_correction_bytes, correction)
    return replace(
        settings,
        max_sources=min(2**30, max(settings.max_sources, capacity)),
        max_query_points=min(2**30, max(settings.max_query_points, 2 * capacity)),
        max_scratch_bytes=scratch,
        max_correction_bytes=correction,
        max_total_bytes=max(settings.max_total_bytes, scratch + correction),
    )


class SlipSlabInduction:
    """Three-dimensional induction between two free-slip span planes.

    A particle of strength ``(Gx, Gy, Gz)`` has the image ``(-Gx, -Gy, Gz)`` behind each
    plane, and every image has further images behind the other plane. Their field is a broad
    Gaussian field on a mesh, a local correction that restores the core of the particle
    kernel, and a closed-form sum of the distant image rows. The omitted part is bounded
    before any result is used.

    The base backend evaluates the particles on each other with pair-mean cores. At target
    points one mesh field holds the particles and their images.

    Planar flow is one particle layer between planes one particle spacing apart. The z
    bounds of ``Numerics.domain_bounds`` must equal the planes. The viscous schemes and the
    stabilization add the slab images of their own fields.

    Parameters
    ----------
    base : InductionMethod
        Induction of the particles without planes, e.g. ``FMMInduction()``.
    z_min, z_max : float
        Lower and upper slip planes in m.
    tail_tolerance : float, default=1e-4
        Bound on the omitted image field, relative to ``velocity_scale`` and
        ``gradient_scale``.
    max_shells : int, default=129
        Largest number of image shells to sum; at most 1024.
    velocity_scale, gradient_scale : float, default=1.0
        Reference velocity in m/s and velocity gradient in 1/s for the bound.
    gaussian_mesh_settings : GaussianSlabSettings
        Mesh resolution and memory limits of the image field.
    """

    method = "slip_slab"

    def __init__(
        self,
        base: InductionMethod,
        *,
        z_min: float,
        z_max: float,
        tail_tolerance: float = 1e-4,
        max_shells: int = 129,
        velocity_scale: float = 1.0,
        gradient_scale: float = 1.0,
        gaussian_mesh_settings: GaussianSlabSettings = GaussianSlabSettings(),
    ) -> None:
        if not (math.isfinite(z_min) and math.isfinite(z_max) and z_min < z_max):
            raise ValueError(f"the slip planes need z_min < z_max; got {z_min!r} and {z_max!r}")
        if not 0.0 < tail_tolerance < 1.0:
            raise ValueError(f"tail_tolerance must be in (0, 1); got {tail_tolerance!r}")
        if not isinstance(max_shells, int) or not 3 <= max_shells <= _MAX_IMAGE_SHELLS:
            raise ValueError(
                f"max_shells must be an integer from 3 to {_MAX_IMAGE_SHELLS}; got {max_shells!r}"
            )
        if not (0.0 < velocity_scale < math.inf and 0.0 < gradient_scale < math.inf):
            raise ValueError("velocity_scale and gradient_scale must be positive and finite")
        self.base = base
        self.z_min, self.z_max = float(z_min), float(z_max)
        self.tail_tolerance = float(tail_tolerance)
        self.max_shells = max_shells
        self.velocity_scale, self.gradient_scale = float(velocity_scale), float(gradient_scale)
        self.gaussian_mesh_settings = gaussian_mesh_settings
        self.stretching_scheme = base.stretching_scheme
        self.supported_kernels = base.supported_kernels
        self.supported_devices = base.supported_devices
        self.supports_f64 = base.supports_f64
        self.kernel = base.kernel
        self.physics: PhysicsEngine | None = None
        # Bounds and cost of the last image evaluation, for the run reports
        self.last_tail: dict[str, Any] | None = None
        # Where the image fields run; set by bind
        self.mesh_execution_backend: str | None = None
        self._mesh_session: GaussianSlabFieldSession | None = None
        self._mesh_cleanup_error: BaseException | None = None

    @property
    def _bound_physics(self) -> "PhysicsEngine":
        """Return the physics the backend is bound to; raise before ``bind``."""
        if self.physics is None:
            raise RuntimeError("SlipSlabInduction must be bound before evaluation")
        return self.physics

    def configuration(self) -> dict[str, Any]:
        """Return the restart record of this backend, with that of its base."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "method": str(self.method),
            "z_min": self.z_min,
            "z_max": self.z_max,
            "tail_tolerance": self.tail_tolerance,
            "max_shells": self.max_shells,
            "velocity_scale": self.velocity_scale,
            "gradient_scale": self.gradient_scale,
            "stretching_scheme": self.stretching_scheme,
            "base": self.base.configuration(),
            "kernel": str(self.kernel.name),
            "gaussian_mesh_settings": configuration_value(self.gaussian_mesh_settings),
        }

    def build(self) -> "SlipSlabInduction":
        """Return an unbound copy with a freshly built base induction."""
        return type(self)(
            self.base.build(),
            z_min=self.z_min,
            z_max=self.z_max,
            tail_tolerance=self.tail_tolerance,
            max_shells=self.max_shells,
            velocity_scale=self.velocity_scale,
            gradient_scale=self.gradient_scale,
            gaussian_mesh_settings=self.gaussian_mesh_settings,
        )

    def bind(
        self, physics: "PhysicsEngine", *, kernel: RadialVortexKernel | None = None
    ) -> "SlipSlabInduction":
        """Bind the base induction and the image fields to ``physics``.

        Also records the slip planes on the diffusion lattice, so grid diffusion adds the
        slab images.
        """
        registered = make_vortex_kernel(physics.particle_kernel)
        if kernel is not None and kernel != registered:
            raise ValueError(f"slab images require the registered {registered.name} kernel")
        ratio = kernel_definition(physics.particle_kernel).slab_split.partner_ratio
        if self.gaussian_mesh_settings.mesh.broadening_ratio < ratio:
            raise ValueError(
                f"{physics.particle_kernel} slab images need GaussianMeshParameters "
                f"broadening_ratio >= {ratio:.6g}, the width of its Gaussian partner"
            )
        # A missing CUDA installation must stop the run before any device allocation.
        self.mesh_execution_backend = _mesh_execution_backend(self.gaussian_mesh_settings.backend)
        self.close_mesh_session()
        self.base.bind(physics, kernel=registered)
        self.kernel = self.base.kernel
        self.physics = physics
        physics.lattice.slip_slab_bounds = (self.z_min, self.z_max)
        self.gaussian_mesh_settings = settings_for_capacity(
            self.gaussian_mesh_settings, physics.max_n_particles
        )
        return self

    def estimated_workspace_bytes(self, max_n_particles: int) -> int:
        """Return the device memory of the base backend; the image fields size themselves."""
        return self.base.estimated_workspace_bytes(max_n_particles)

    def _evaluate_images(
        self,
        position: np.ndarray,
        strength: np.ndarray,
        radius: np.ndarray,
        targets: np.ndarray,
        *,
        source_only: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return velocity and gradient of the images, with the particles if ``source_only``."""
        physics = self._bound_physics
        self.last_tail = None
        if self._mesh_session is None:
            # The session loads the mesh operators, which runs without slip planes never need.
            from .gaussian_mesh.session import GaussianSlabFieldSession

            self._mesh_session = GaussianSlabFieldSession(
                z_min=self.z_min,
                z_max=self.z_max,
                tail_tolerance=self.tail_tolerance,
                max_shells=self.max_shells,
                velocity_scale=self.velocity_scale,
                gradient_scale=self.gradient_scale,
                settings=self.gaussian_mesh_settings,
                execution_backend=self.mesh_execution_backend,
                dtype=np.dtype(physics.np_dtype).name,
                kernel=physics.particle_kernel,
            )
        velocity, gradient, report = self._mesh_session.evaluate(
            onto_slab_planes(position, (self.z_min, self.z_max)),
            strength,
            radius,
            targets,
            source_only=source_only,
        )
        self.last_tail = self._tail_report(report)
        return velocity, gradient

    def _tail_report(self, report: Mapping[str, Any]) -> dict[str, Any]:
        """Return the bounds on the omitted image field, relative to the reference scales."""
        velocity, gradient = (
            report.get(f"{name}_tail_bound", 0.0) + report.get(f"{name}_correction_bound", 0.0)
            for name in ("velocity", "gradient")
        )
        return {
            "shell": report.get("shell", 0),
            "velocity": velocity,
            "gradient": gradient,
            "relative": max(velocity / self.velocity_scale, gradient / self.gradient_scale),
            "seconds": report.get("seconds", 0.0),
            "tail_error_method": self.gaussian_mesh_settings.tail_error_method,
            "mesh": report,
        }

    def close_mesh_session(self) -> None:
        """Release the image fields; the base backend keeps its storage."""
        if self._mesh_cleanup_error is not None:
            raise RuntimeError(
                "the Gaussian mesh could not be released earlier"
            ) from self._mesh_cleanup_error
        if self._mesh_session is not None:
            with on_failure(self._latch_mesh_cleanup_error):
                self._mesh_session.close()
            self._mesh_session = None

    def _latch_mesh_cleanup_error(self, error: BaseException) -> None:
        """Record a failed release, so that later calls refuse to continue."""
        self._mesh_cleanup_error = error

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
        """Evaluate velocity, gradient and strength rate of the particles and their images.

        The base backend evaluates the particles with pair-mean cores and the mesh adds
        every slab image. No output is written unless the image bounds meet the tolerance.
        """
        if count == 0:
            return
        transfers = self._bound_physics.transfers
        host_position = transfers.download(position, count)
        z = host_position[:, 2]
        excess = max(self.z_min - float(z.min()), float(z.max()) - self.z_max)
        if excess > plane_tolerance((self.z_min, self.z_max)):
            raise RuntimeError(f"a particle left the slip slab by {excess:.3g} m in an RK stage")
        with (
            self.base.stage_workspace(count, reclaim=self.close_mesh_session)
            if isinstance(self.base, FMMInduction)
            else nullcontext()
        ):
            images = self._evaluate_images(
                host_position,
                transfers.download(vortex_strength, count),
                transfers.download(core_radius, count),
                host_position,
                source_only=False,
            )
            self.base.evaluate_stage(
                position=position,
                vortex_strength=vortex_strength,
                core_radius=core_radius,
                count=count,
                velocity_out=velocity_out,
                vortex_strength_rate_out=vortex_strength_rate_out,
                velocity_gradient_out=velocity_gradient_out,
                strength_rate_enabled=strength_rate_enabled,
            )
        velocity_chunk = transfers.buffer(velocity_out, "upload")
        gradient_chunk = transfers.buffer(velocity_out, "upload", (3, 3))
        for start in range(0, count, transfers.chunk_size):
            size = min(transfers.chunk_size, count - start)
            velocity_chunk[:size] = images[0][start : start + size]
            gradient_chunk[:size] = images[1][start : start + size]
            _add_stage_images(
                velocity_chunk,
                gradient_chunk,
                velocity_out,
                velocity_gradient_out,
                vortex_strength,
                vortex_strength_rate_out,
                start,
                size,
                STRETCHING_MODES[self.stretching_scheme],
                int(strength_rate_enabled),
                velocity_gradient_out is not None,
            )
            ti.sync()

    def fixed_source_targets(
        self,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
    ) -> AbstractContextManager[None]:
        """Return an empty scope: the mesh recognises unchanged sources by their values."""
        return nullcontext()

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
        """Evaluate the sources and all their images at arbitrary points.

        The arguments are those of :meth:`InductionMethod.evaluate_targets`. One mesh field
        holds the sources and the images, so that they cancel at the planes; the base
        backend is not called.
        """
        if target_count == 0:
            return
        transfers = self._bound_physics.transfers
        velocity, gradient = self._evaluate_images(
            transfers.download(source_position, source_count),
            transfers.download(source_vortex_strength, source_count),
            transfers.download(source_core_radius, source_count),
            transfers.download(target_position, target_count),
            source_only=True,
        )
        if target_velocity is not None:
            if include_freestream:
                velocity = velocity + background_velocity[None].to_numpy()
            transfers.upload(velocity, target_velocity)
        if target_velocity_gradient is not None:
            transfers.upload(gradient, target_velocity_gradient)

    def evaluate_gaussian_source_vorticity(
        self,
        *,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
        vorticity_out: TaichiField,
    ) -> None:
        """Evaluate the vorticity of the particles without their images."""
        self.base.evaluate_gaussian_source_vorticity(
            position=position,
            vortex_strength=vortex_strength,
            core_radius=core_radius,
            count=count,
            vorticity_out=vorticity_out,
        )


__all__ = ["SlipSlabInduction"]
