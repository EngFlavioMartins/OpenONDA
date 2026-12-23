"""Shared device workspace of the VPM physics.

:class:`PhysicsEngine` owns the Taichi kernels of the selected particle kernel, the fields for
evaluations at arbitrary points and the grid of the viscous diffusion schemes. The induced
velocity itself comes from the induction method that the solver binds to it.
"""

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

from openonda.core.slip_slab_images import slab_image_particles

from ..config.constants import MAX_N_PARTICLES
from ..kernels.base import make_device_vortex_kernels
from ..kernels.registry import kernel_definition
from ..numerics.kernels_common import create_kernels
from ..runtime.host_transfers import TRANSFER_CHUNK_SIZE, HostTransfers
from .diffusion.core_spreading import make_core_spreading_kernel
from .diffusion.lattice import DiffusionLattice
from .diffusion.random_walk import make_random_walk_kernel
from .induction.base import InductionMethod, TaichiDataType, TaichiField
from .induction.treecode.lbvh import VORTICITY_REACH

if TYPE_CHECKING:
    from ..particles.container import Particles

# A compiled Taichi kernel; its arguments are Taichi fields and scalars.
TaichiKernel = Callable[..., Any]

# Fewest particles for which the Gaussian vorticity is summed through a source tree.
_VORTICITY_TREE_MIN_PARTICLES = 2048

# Fraction of a particle's vortex strength its core may leave beyond the image reach.
_VORTICITY_TAIL = 1.0e-4


def _kernel_reach(kernel: str) -> float:
    """Core radii beyond which a kernel misses at most ``_VORTICITY_TAIL`` of its vortex strength.

    The enclosed vortex strength of a high-order core overshoots before it settles,
    so the reach is the last radius where the defect still exceeds the tail.
    """
    radius = np.linspace(0.0, 64.0, 64001)
    defect = np.abs(1.0 - 4.0 * np.pi * kernel_definition(kernel).q(radius))
    return float(radius[np.flatnonzero(defect > _VORTICITY_TAIL)[-1] + 1])


class PhysicsEngine:
    """Kernels, target fields and diffusion grid shared by the VPM operators.

    Parameters
    ----------
    particle_kernel : str, default="gaussian"
        Name of the regularization kernel of the particles.
    max_n_particles : int, default=MAX_N_PARTICLES
        Particle capacity of the device fields.
    accumulator_dtype : taichi data type, default=ti.f32
        Precision of the fields and sums, ``ti.f32`` or ``ti.f64``.
    max_evaluation_points : int, default=TRANSFER_CHUNK_SIZE
        Target points of one batch; a larger query runs in several batches.

    Attributes
    ----------
    induction : InductionMethod
        Induction method of the particles, set by the solver. Target queries use the same
        method as the Runge-Kutta stages.
    transfers : HostTransfers
        Copies between NumPy arrays and the fields of this workspace.
    lattice : DiffusionLattice
        Grid of the DVH and GBD diffusion schemes.
    last_solid_projection : dict or None
        Record of the wall projection of the current step, written by the coupler.
    """

    # Kernels compiled for the particle kernel.
    compute_velocities_kernel: TaichiKernel
    compute_vorticities_kernel: TaichiKernel
    compute_velocity_gradients_kernel: TaichiKernel
    compute_velocity_and_stretching_rate_kernel: TaichiKernel
    compute_target_velocity_kernel: TaichiKernel
    compute_target_vorticity_kernel: TaichiKernel
    compute_target_velocity_gradient_kernel: TaichiKernel

    induction: InductionMethod

    def __init__(
        self,
        particle_kernel: str = "gaussian",
        max_n_particles: int = MAX_N_PARTICLES,
        accumulator_dtype: TaichiDataType = ti.f32,
        max_evaluation_points: int = TRANSFER_CHUNK_SIZE,
    ) -> None:
        if max_evaluation_points < 1:
            raise ValueError("max_evaluation_points must be at least 1")
        self.particle_kernel = particle_kernel.lower()
        self.max_n_particles = max_n_particles
        self.accumulator_dtype = accumulator_dtype
        self.np_dtype = np.float32 if accumulator_dtype == ti.f32 else np.float64
        self.max_evaluation_points = max_evaluation_points
        self.angular_core_coefficient = kernel_definition(
            self.particle_kernel
        ).angular_core_coefficient

        self.transfers = HostTransfers()
        self.lattice = DiffusionLattice()
        self.last_solid_projection: dict[str, Any] | None = None

        # Background velocity of an evaluation without a freestream
        self.zero_velocity = ti.Vector.field(3, dtype=accumulator_dtype, shape=())
        self.zero_velocity[None] = [0.0, 0.0, 0.0]
        # Rate output of evaluations whose caller needs the velocity only
        self.discarded_strength_rate = ti.Vector.field(
            3, dtype=accumulator_dtype, shape=max_n_particles
        )

        points = max_evaluation_points
        self.target_position = ti.Vector.field(3, dtype=accumulator_dtype, shape=points)
        self.target_velocity = ti.Vector.field(3, dtype=accumulator_dtype, shape=points)
        self.target_vorticity = ti.Vector.field(3, dtype=accumulator_dtype, shape=points)
        self.target_velocity_gradient = ti.Matrix.field(3, 3, dtype=accumulator_dtype, shape=points)
        # Position, strength and core radius of one batch of slab images, allocated on first use
        self._image_fields: tuple[TaichiField, TaichiField, TaichiField] | None = None

        self.radial_functions = make_device_vortex_kernels(self.particle_kernel, accumulator_dtype)
        for name, kernel in create_kernels(self.radial_functions).items():
            setattr(self, name, kernel)
        self.update_radius_csm_kernel = make_core_spreading_kernel(
            self.radial_functions["diffusivity_constant_"], accumulator_dtype
        )
        self.update_position_rwm_kernel = make_random_walk_kernel(accumulator_dtype)

    def report_rows(self) -> list[tuple[str, str]]:
        """Return the physics-model configuration as log detail rows."""
        return [
            ("kernel", self.particle_kernel),
            ("particles, max", f"{self.max_n_particles:,}"),
        ]

    def target_batches(self, count: int) -> Iterator[tuple[int, int]]:
        """Yield the ``(start, stop)`` ranges that split ``count`` points into batches."""
        for start in range(0, count, self.max_evaluation_points):
            yield start, min(start + self.max_evaluation_points, count)

    def compute_target_velocity(
        self, particles: "Particles", points: np.ndarray, *, include_freestream: bool = True
    ) -> np.ndarray:
        """Evaluate the velocity induced by the particles at arbitrary points.

        Parameters
        ----------
        particles : Particles
            Source particles.
        points : numpy.ndarray
            Target points in m, shape ``(M, 3)``.
        include_freestream : bool, default=True
            Add the background velocity of the particles.

        Returns
        -------
        numpy.ndarray
            Velocity in m/s, shape ``(M, 3)``.
        """
        velocity, _ = self._evaluate_targets(particles, points, include_freestream, False)
        return velocity

    def compute_target_velocity_and_gradient(
        self, particles: "Particles", points: np.ndarray, *, include_freestream: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the velocity and its gradient at arbitrary points in one pass.

        Parameters
        ----------
        particles : Particles
            Source particles.
        points : numpy.ndarray
            Target points in m, shape ``(M, 3)``.
        include_freestream : bool, default=True
            Add the background velocity of the particles.

        Returns
        -------
        velocity : numpy.ndarray
            Velocity in m/s, shape ``(M, 3)``.
        gradient : numpy.ndarray
            Gradient ``J[:, i, j] = du_i/dx_j`` in 1/s, shape ``(M, 3, 3)``.
        """
        return self._evaluate_targets(particles, points, include_freestream, True)

    def _evaluate_targets(
        self, particles: "Particles", points: np.ndarray, include_freestream: bool, gradient: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the target points in batches; the gradient is zero unless requested."""
        n_sources = len(particles)
        velocities = np.zeros((len(points), 3), dtype=self.np_dtype)
        gradients = np.zeros((len(points) if gradient else 0, 3, 3), dtype=self.np_dtype)
        if n_sources == 0 and include_freestream:
            velocities += particles.velocity_background_cpu()
        if n_sources == 0 or len(points) == 0:
            return velocities, gradients

        sources = (particles.position, particles.vortex_strength, particles.core_radius)
        with self.induction.fixed_source_targets(*sources, n_sources):
            for start, stop in self.target_batches(len(points)):
                self.transfers.upload(points[start:stop], self.target_position)
                self.induction.evaluate_targets(
                    target_position=self.target_position,
                    source_position=particles.position,
                    source_vortex_strength=particles.vortex_strength,
                    source_core_radius=particles.core_radius,
                    target_velocity=self.target_velocity,
                    target_velocity_gradient=self.target_velocity_gradient if gradient else None,
                    target_count=stop - start,
                    source_count=n_sources,
                    include_freestream=include_freestream,
                    background_velocity=particles.velocity_background,
                )
                velocities[start:stop] = self.transfers.download(self.target_velocity, stop - start)
                if gradient:
                    gradients[start:stop] = self.transfers.download(
                        self.target_velocity_gradient, stop - start
                    )
        return velocities, gradients

    def compute_vorticities(self, particles: "Particles") -> None:
        """Evaluate the regularized vorticity at every particle into ``particles.vorticity``.

        The vorticity is the sum of ``zeta(r / sigma) Gamma / sigma^3`` over all particles, the
        particle itself included, with ``sigma`` the mean core radius of the pair. The slip-slab
        images are added when slip planes are bound.
        """
        count = len(particles)
        if count == 0:
            return
        if (
            self.particle_kernel == "gaussian"
            and self.accumulator_dtype == ti.f32
            and count >= _VORTICITY_TREE_MIN_PARTICLES
        ):
            self.induction.evaluate_gaussian_source_vorticity(
                position=particles.position,
                vortex_strength=particles.vortex_strength,
                core_radius=particles.core_radius,
                count=count,
                vorticity_out=particles.vorticity,
            )
        else:
            self.compute_vorticities_kernel(
                particles.position,
                particles.vortex_strength,
                particles.core_radius,
                particles.vorticity,
                count,
            )
        if self.lattice.slip_slab_bounds is not None:
            self._add_slab_image_vorticities(particles, self.lattice.slip_slab_bounds)

    def _add_slab_image_vorticities(
        self, particles: "Particles", slab: tuple[float, float]
    ) -> None:
        """Add the slip-slab images to the vorticity at the particles.

        Only images within the kernel reach of a particle are summed; beyond
        it a Gaussian is below f32 rounding, and another core encloses all but
        ``_VORTICITY_TAIL`` of its vortex strength.
        """
        count = len(particles)
        position = np.asarray(particles.position_cpu(), dtype=np.float64)
        strength = np.asarray(particles.vortex_strength_cpu(), dtype=np.float64)
        core = np.asarray(particles.core_radius_cpu(), dtype=np.float64)
        gaussian = self.particle_kernel == "gaussian"
        reach = VORTICITY_REACH if gaussian else _kernel_reach(self.particle_kernel)
        reach *= float(core.max())
        image_position, image_strength, owner = slab_image_particles(
            position, strength, slab, reach
        )
        # Both sets in the order of z, so that a batch of targets meets one range of images
        order = np.argsort(image_position[:, 2])
        images = (image_position[order], image_strength[order], core[owner[order]])
        image_z = images[0][:, 2]
        targets = np.argsort(position[:, 2])

        if self._image_fields is None:
            size, dtype = self.max_evaluation_points, self.accumulator_dtype
            self._image_fields = (
                ti.Vector.field(3, dtype, shape=size),
                ti.Vector.field(3, dtype, shape=size),
                ti.field(dtype, shape=size),
            )
        vorticity = np.array(particles.vorticity_cpu(), dtype=np.float64)
        for start, stop in self.target_batches(count):
            rows = targets[start:stop]
            batch = position[rows]
            low, high = np.searchsorted(image_z, (batch[0, 2] - reach, batch[-1, 2] + reach))
            if low == high:
                continue
            self.transfers.upload(batch, self.target_position)
            for first, last in self.target_batches(high - low):
                for values, field in zip(images, self._image_fields, strict=True):
                    self.transfers.upload(values[low + first : low + last], field)
                self.compute_target_vorticity_kernel(
                    self.target_position,
                    *self._image_fields,
                    self.target_vorticity,
                    len(rows),
                    last - first,
                )
                vorticity[rows] += self.transfers.download(self.target_vorticity, len(rows))
        self.transfers.upload(vorticity, particles.vorticity)


__all__ = ["PhysicsEngine"]
