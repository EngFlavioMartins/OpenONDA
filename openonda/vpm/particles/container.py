"""Particle storage for the VPM solver."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import Any, TypeVar

import numpy as np
import taichi as ti

from openonda.core import log_style

from ..config.constants import MAX_N_PARTICLES
from ..runtime.host_transfers import HostTransfers

FIELD_TRAILING_SHAPES: dict[str, tuple[int, ...]] = {
    "core_radius": (),
    "particle_volume": (),
    "kinematic_viscosity": (),
    "eddy_viscosity": (),
    "effective_viscosity": (),
    "group_id": (),
    "zone_id": (),
    "position": (3,),
    "velocity": (3,),
    "vortex_strength": (3,),
    "vorticity": (3,),
    "velocity_gradient": (3, 3),
    "strain_rate": (3, 3),
}
"""Shape of one entry of every particle field."""

_STORED_FIELDS = tuple(
    name for name in FIELD_TRAILING_SHAPES if name not in ("vorticity", "effective_viscosity")
)
"""Fields that define a particle; the other two follow from them."""

F = TypeVar("F", bound=Callable[..., Any])


def cached_particle_property(func: F) -> F:
    """Cache the host copy of a Biot-Savart source field for one particle-state revision.

    Particle fields can be changed several times while the solver clock stays
    fixed (for example by a stabilization worker or a coupled wake update).
    A step number is therefore not a cache key.  ``Particles.touch_state``
    publishes a new monotone revision whenever a source field changes. Derived
    fields (velocity, gradients, vorticity, viscosities) change without a new
    revision and must not use this cache.
    """
    cache_name = f"_{func.__name__}_cache"
    cache_revision_name = f"_{func.__name__}_cache_revision"

    @wraps(func)
    def wrapper(self: Any, use_cache: bool = True) -> Any:
        cache_valid = (
            use_cache
            and getattr(self, cache_revision_name, None) == self.state_revision
            and hasattr(self, cache_name)
        )
        if not cache_valid:
            setattr(self, cache_name, func(self))
            setattr(self, cache_revision_name, self.state_revision)
        return getattr(self, cache_name)

    return wrapper


def inside_box(position: np.ndarray, bounds: Sequence[float]) -> np.ndarray:
    """Return the mask of the positions inside a closed axis-aligned box.

    Parameters
    ----------
    position : numpy.ndarray
        Coordinates, shape ``(N, 3)``, in m.
    bounds : sequence of float
        ``[xmin, xmax, ymin, ymax, zmin, zmax]`` in m; an infinite bound
        leaves its side open.

    Returns
    -------
    numpy.ndarray
        Boolean mask, shape ``(N,)``; a point on a face is inside.

    Raises
    ------
    ValueError
        If ``bounds`` does not contain six values.
    """
    if len(bounds) != 6:
        raise ValueError("bounds must be [xmin, xmax, ymin, ymax, zmin, zmax]")
    xmin, xmax, ymin, ymax, zmin, zmax = (float(value) for value in bounds)
    return (
        (xmin <= position[:, 0])
        & (position[:, 0] <= xmax)
        & (ymin <= position[:, 1])
        & (position[:, 1] <= ymax)
        & (zmin <= position[:, 2])
        & (position[:, 2] <= zmax)
    )


def _validate_finite_array(arr: np.ndarray, name: str) -> None:
    """Check that an array contains only finite (non-NaN, non-Inf) values."""
    if not np.all(np.isfinite(arr)):
        nan_count = np.sum(np.isnan(arr))
        inf_count = np.sum(np.isinf(arr))
        raise ValueError(
            f"Invalid particle data in '{name}': "
            f"detected {nan_count} NaN and {inf_count} Inf values. "
            f"Cannot add particles with non-finite values."
        )


def _coerce_int_id_array(arr: np.ndarray | None, N: int) -> np.ndarray:
    """Coerce an integer ID array to a contiguous ``np.int32`` array."""
    if arr is None:
        return np.zeros(N, dtype=np.int32)
    if isinstance(arr, int):
        return np.full(N, arr, dtype=np.int32)
    return np.ascontiguousarray(arr, dtype=np.int32)


@dataclass(frozen=True)
class _ParticleBatch:
    """Host arrays of one particle batch in the container's float precision."""

    position: np.ndarray
    velocity: np.ndarray
    vortex_strength: np.ndarray
    vorticity: np.ndarray
    core_radius: np.ndarray
    particle_volume: np.ndarray
    kinematic_viscosity: np.ndarray
    eddy_viscosity: np.ndarray
    effective_viscosity: np.ndarray
    group_id: np.ndarray
    zone_id: np.ndarray
    velocity_gradient: np.ndarray
    strain_rate: np.ndarray


def _host_batch_arrays(
    float_dtype: np.dtype, required: dict[str, np.ndarray], optional: dict[str, np.ndarray | None]
) -> dict[str, np.ndarray]:
    """Return the required arrays as contiguous ``float_dtype`` copies after a finite check.

    Optional arrays that are given are only checked here; they are converted with the
    defaults in :func:`_complete_batch`.
    """
    for name, values in required.items():
        _validate_finite_array(values, name)
    for name, values in optional.items():
        if values is not None:
            _validate_finite_array(values, name)
    return {
        name: np.ascontiguousarray(values, dtype=float_dtype) for name, values in required.items()
    }


def _complete_batch(
    float_dtype: np.dtype,
    arrays: dict[str, np.ndarray],
    eddy_viscosity: np.ndarray | None,
    group_id: np.ndarray | None,
    zone_id: np.ndarray | None,
    velocity_gradient: np.ndarray | None,
    strain_rate: np.ndarray | None,
) -> _ParticleBatch:
    """Return the full batch after shape checks, with zero defaults for missing fields."""
    N = arrays["position"].shape[0]
    if any(arrays[name].shape != (N, 3) for name in ("position", "velocity", "vortex_strength")):
        raise ValueError("position, velocity, and vortex_strength must have shape (N, 3)")
    if any(
        arrays[name].shape != (N,)
        for name in ("core_radius", "particle_volume", "kinematic_viscosity")
    ):
        raise ValueError("Radius, particle_volume, and viscosity must have shape (N,).")
    if eddy_viscosity is None:
        eddy_viscosity = np.zeros(N, dtype=float_dtype)
    else:
        eddy_viscosity = np.ascontiguousarray(eddy_viscosity, dtype=float_dtype)
        if eddy_viscosity.shape != (N,):
            raise ValueError("Turbulent viscosity must have shape (N,).")
    group_id = _coerce_int_id_array(group_id, N)
    zone_id = _coerce_int_id_array(zone_id, N)
    if group_id.shape != (N,) or zone_id.shape != (N,):
        raise ValueError("Group and zone IDs must have shape (N,).")
    tensors = []
    for tensor in (velocity_gradient, strain_rate):
        if tensor is None:
            tensors.append(np.zeros((N, 3, 3), dtype=float_dtype))
        else:
            tensors.append(np.ascontiguousarray(tensor, dtype=float_dtype))
    if tensors[0].shape != (N, 3, 3) or tensors[1].shape != (N, 3, 3):
        raise ValueError("Velocity gradient and strain rate must have shape (N, 3, 3).")
    return _ParticleBatch(
        position=arrays["position"],
        velocity=arrays["velocity"],
        vortex_strength=arrays["vortex_strength"],
        # Vorticity is vortex strength divided by particle volume.
        vorticity=(arrays["vortex_strength"] / arrays["particle_volume"][:, None]).astype(
            float_dtype
        ),
        core_radius=arrays["core_radius"],
        particle_volume=arrays["particle_volume"],
        kinematic_viscosity=arrays["kinematic_viscosity"],
        eddy_viscosity=eddy_viscosity,
        effective_viscosity=arrays["kinematic_viscosity"] + eddy_viscosity,
        group_id=group_id,
        zone_id=zone_id,
        velocity_gradient=tensors[0],
        strain_rate=tensors[1],
    )


@ti.data_oriented
class Particles:
    """Fixed-capacity device container for a VPM particle cloud.

    Parameters
    ----------
    max_n_particles : int, default=MAX_N_PARTICLES
        Capacity allocated once in Taichi fields. Runtime append/removal can
        change the active particle count but cannot resize the allocation.
    float_dtype : {'f32', 'f64'}, default='f32'
        Compute precision for floating particle fields.

    Attributes
    ----------
    position, velocity, vortex_strength, vorticity : ti.Vector.field
        Active-prefix vector fields of shape ``(N, 3)`` in m, m/s, m^3/s, and
        1/s respectively.
    core_radius, particle_volume : ti.field
        Scalar fields of shape ``(N,)`` in m and m^3.
    kinematic_viscosity, eddy_viscosity, effective_viscosity : ti.field
        Scalar viscosity fields of shape ``(N,)`` in m^2/s.
    velocity_gradient, strain_rate : ti.Matrix.field
        Tensor fields of shape ``(N, 3, 3)`` in 1/s.
    group_id, zone_id : ti.field
        Int32 labels of shape ``(N,)``.
    n_particles_total : int
        Active particle count; all public CPU accessors return only the prefix
        ``[0:n_particles_total)``.

    Notes
    -----
    Device fields are mutable and are the numerical source of truth. Methods
    ending in ``_cpu`` download/copy active data and may be cached until the
    particle state revision changes. Mutations of position, vortex strength,
    core radius, or particle count must invalidate source caches through
    :meth:`touch_state`; the provided mutators do so automatically.
    """

    def __init__(
        self,
        max_n_particles: int = MAX_N_PARTICLES,
        float_dtype: str = "f32",
        logger: log_style.StepLog | None = None,
    ):
        """Allocate the fixed-capacity Taichi particle fields.

        Construction allocates device memory and starts with zero active
        particles. It does not insert an initial condition. A new solver must
        be constructed when a larger capacity is required. ``logger`` receives
        the particle-count records and the capacity warning; without it the
        container reports nothing.
        """
        self._logger = logger or log_style.StepLog.disabled()
        self._max_particles = max_n_particles
        self._capacity_warning_emitted = False
        self.float_dtype = float_dtype or "f32"
        self._taichi_dtype = ti.f32 if self.float_dtype == "f32" else ti.f64
        self.n_particles_total = 0
        # Version of the Biot-Savart sources (position, vortex strength, core radius and
        # count), read by the consumers that cache a source tree or a host copy.
        self._state_revision = 0
        self._np_float_dtype = np.float32 if self.float_dtype == "f32" else np.float64
        self._transfers = HostTransfers()
        self._init_taichi_fields()

    @property
    def capacity(self) -> int:
        """Return allocated particle capacity, the hard insertion ceiling."""
        return int(self._max_particles)

    @property
    def state_revision(self) -> int:
        """Return the monotone source-state revision for cached induction data."""
        return self._state_revision

    def touch_state(self) -> None:
        """Invalidate cached CPU snapshots/acceleration structures after mutation."""
        self._state_revision += 1

    def _init_taichi_fields(self) -> None:
        """Allocate every particle field at the full capacity."""
        dtype = self._taichi_dtype
        self.position = ti.Vector.field(3, dtype=dtype, shape=self._max_particles)
        self.velocity = ti.Vector.field(3, dtype=dtype, shape=self._max_particles)
        self.vortex_strength = ti.Vector.field(3, dtype=dtype, shape=self._max_particles)
        self.vorticity = ti.Vector.field(3, dtype=dtype, shape=self._max_particles)
        self.core_radius = ti.field(dtype=dtype, shape=self._max_particles)
        self.particle_volume = ti.field(dtype=dtype, shape=self._max_particles)
        self.kinematic_viscosity = ti.field(dtype=dtype, shape=self._max_particles)
        self.eddy_viscosity = ti.field(dtype=dtype, shape=self._max_particles)
        self.effective_viscosity = ti.field(dtype=dtype, shape=self._max_particles)
        self.group_id = ti.field(dtype=ti.i32, shape=self._max_particles)
        self.zone_id = ti.field(dtype=ti.i32, shape=self._max_particles)
        self.velocity_gradient = ti.Matrix.field(3, 3, dtype=dtype, shape=self._max_particles)
        self.strain_rate = ti.Matrix.field(3, 3, dtype=dtype, shape=self._max_particles)

        # Device-side sum of the vortex strength, read back as one vector.
        self._net_vortex_strength = ti.Vector.field(3, dtype=dtype, shape=())

        # Global background velocity (single 3D vector shared by all particles)
        self.velocity_background = ti.Vector.field(3, dtype=dtype, shape=())
        self.velocity_background[None] = [0.0, 0.0, 0.0]

    def _check_capacity(self, needed: int) -> None:
        """Raise if ``needed`` particles do not fit the fields allocated at start-up."""
        if needed <= self._max_particles:
            return
        current = int(self.n_particles_total)
        raise ValueError(
            f"Particle insertion would exceed capacity: current particle count={current}, "
            f"requested new particles={max(0, needed - current)}, "
            f"configured capacity={self._max_particles}. "
            "Increase max_n_particles before constructing the solver; the fields cannot grow "
            "at run time because Taichi keeps the memory of replaced fields."
        )

    def _warn_near_capacity(self) -> None:
        """Warn once when the active particle count reaches 80% of capacity."""
        full = self.n_particles_total >= 0.80 * self._max_particles
        if full and not self._capacity_warning_emitted:
            self._capacity_warning_emitted = True
            self._logger.warning(
                f"Particle capacity warning: active particle count={self.n_particles_total}, "
                f"configured capacity={self._max_particles}, threshold=80%"
            )

    @ti.kernel
    def _compute_strain_rate_tensor(
        self,
        velocity_gradient: ti.template(),
        strain_rate: ti.template(),
        count: ti.i32,
    ):
        """Compute strain rate tensor from velocity gradient tensor."""
        for i in range(count):
            for j in ti.static(range(3)):
                for k in ti.static(range(3)):
                    strain_rate[i][j, k] = 0.5 * (
                        velocity_gradient[i][j, k] + velocity_gradient[i][k, j]
                    )

    @ti.kernel
    def _extract_velocity_curl(self, dst: ti.types.ndarray(), start_idx: ti.i32, n: ti.i32):
        """Copy curl(u) of ``n`` velocity Jacobians to a NumPy array."""
        for i in range(n):
            gradient = self.velocity_gradient[start_idx + i]
            dst[i, 0] = gradient[2, 1] - gradient[1, 2]
            dst[i, 1] = gradient[0, 2] - gradient[2, 0]
            dst[i, 2] = gradient[1, 0] - gradient[0, 1]

    @ti.kernel
    def _sum_vortex_strength(self, n: ti.i32):
        """Sum the vortex strength of the first ``n`` particles on the device."""
        self._net_vortex_strength[None] = ti.Vector.zero(self._taichi_dtype, 3)
        for i in range(n):
            self._net_vortex_strength[None] += self.vortex_strength[i]

    def net_vortex_strength(self) -> np.ndarray:
        """Return the sum of active vortex strengths, shape ``(3,)`` in m^3/s."""
        n = self.n_particles_total
        if n == 0:
            return np.zeros(3, dtype=self._np_float_dtype)
        self._sum_vortex_strength(n)
        return self._net_vortex_strength[None].to_numpy()

    def remove_particles_by_bounds(
        self, bounds: Sequence[float], invert_selection: bool = False
    ) -> int:
        """Remove the particles inside a box, or those outside it, and keep the order of the rest.

        Parameters
        ----------
        bounds : sequence of float
            ``[xmin, xmax, ymin, ymax, zmin, zmax]`` in m; an infinite bound leaves its
            side open.
        invert_selection : bool, default=False
            Remove the particles outside the box instead.

        Returns
        -------
        int
            Number of particles removed.

        Examples
        --------
        Remove the far wake, beyond x = 10 m:

        >>> particles.remove_particles_by_bounds([10, np.inf, -np.inf, np.inf, -np.inf, np.inf])
        """
        n = self.n_particles_total
        inside = inside_box(self._transfers.download(self.position, n), bounds)
        keep = inside if invert_selection else ~inside
        n_removed = n - int(keep.sum())
        if n_removed == 0:
            return 0
        self.replace_from_numpy(
            **{
                name: self._transfers.download(getattr(self, name), n)[keep]
                for name in _STORED_FIELDS
            }
        )
        return n_removed

    def _upload_batch(self, batch: _ParticleBatch, start: int) -> None:
        """Write a particle batch into every field from entry ``start``."""
        for name in FIELD_TRAILING_SHAPES:
            self._transfers.upload(getattr(batch, name), getattr(self, name), start=start)

    # Host copies of the Biot-Savart source fields are cached per state revision;
    # every other field is downloaded on each call.
    @cached_particle_property
    def position_cpu(self) -> np.ndarray:
        """Return active positions as a CPU copy, shape ``(N, 3)`` in m.

        The result contains only the active prefix. The cache is invalidated
        by :meth:`touch_state`; pass ``use_cache=False`` for a fresh transfer.
        """
        return self._transfers.download(self.position, self.n_particles_total)

    def velocity_cpu(self) -> np.ndarray:
        """Return active velocities as a CPU copy, shape ``(N, 3)`` in m/s."""
        return self._transfers.download(self.velocity, self.n_particles_total)

    @cached_particle_property
    def vortex_strength_cpu(self) -> np.ndarray:
        """Return active vortex strengths as a CPU copy, shape ``(N, 3)`` in m^3/s."""
        return self._transfers.download(self.vortex_strength, self.n_particles_total)

    @cached_particle_property
    def core_radius_cpu(self) -> np.ndarray:
        """Return active core radii as a CPU copy, shape ``(N,)`` in m."""
        return self._transfers.download(self.core_radius, self.n_particles_total)

    def particle_volume_cpu(self) -> np.ndarray:
        """Return active quadrature volumes as a CPU copy, shape ``(N,)`` in m^3."""
        return self._transfers.download(self.particle_volume, self.n_particles_total)

    def kinematic_viscosity_cpu(self) -> np.ndarray:
        """Return molecular viscosity as a CPU copy, shape ``(N,)`` in m^2/s."""
        return self._transfers.download(self.kinematic_viscosity, self.n_particles_total)

    def eddy_viscosity_cpu(self) -> np.ndarray:
        """Return modeled turbulent viscosity as a CPU copy, shape ``(N,)`` in m^2/s."""
        return self._transfers.download(self.eddy_viscosity, self.n_particles_total)

    def effective_viscosity_cpu(self) -> np.ndarray:
        """Return molecular plus eddy viscosity as a CPU copy, shape ``(N,)`` in m^2/s."""
        return self._transfers.download(self.effective_viscosity, self.n_particles_total)

    def group_id_cpu(self) -> np.ndarray:
        """Return int32 group labels as a CPU copy, shape ``(N,)``."""
        return self._transfers.download(self.group_id, self.n_particles_total)

    def velocity_gradient_cpu(self) -> np.ndarray:
        """Return velocity Jacobians as a CPU copy, shape ``(N, 3, 3)`` in 1/s."""
        return self._transfers.download(self.velocity_gradient, self.n_particles_total)

    def strain_rate_cpu(self) -> np.ndarray:
        """Return symmetric strain tensors as a CPU copy, shape ``(N, 3, 3)`` in 1/s."""
        return self._transfers.download(self.strain_rate, self.n_particles_total)

    def vorticity_cpu(self) -> np.ndarray:
        """Return vorticity vectors as a CPU copy, shape ``(N, 3)`` in 1/s."""
        return self._transfers.download(self.vorticity, self.n_particles_total)

    def velocity_curl_cpu(self) -> np.ndarray:
        """Return curl(u) from the current velocity Jacobians, shape ``(N, 3)`` in 1/s.

        The curl is formed on the device, so only three of the nine Jacobian
        entries per particle are transferred. Velocity refreshes do not change
        the source-state revision, so this transfer is never cached.
        """
        n = self.n_particles_total
        out = np.empty((n, 3), dtype=self._np_float_dtype)
        buffer = self._transfers.buffer(self.velocity_gradient, "curl", (3,))
        for low in range(0, n, len(buffer)):
            count = min(len(buffer), n - low)
            self._extract_velocity_curl(buffer, low, count)
            ti.sync()
            out[low : low + count] = buffer[:count]
        return out

    def zone_id_cpu(self) -> np.ndarray:
        """Return int32 zone labels as a CPU copy, shape ``(N,)``."""
        return self._transfers.download(self.zone_id, self.n_particles_total)

    def velocity_background_cpu(self) -> np.ndarray:
        """Return the uniform background velocity as a copy, shape ``(3,)`` in m/s."""
        v = self.velocity_background[None]
        return np.array([v[0], v[1], v[2]], dtype=self._np_float_dtype)

    def set_freestream_velocity(self, velocity: np.ndarray) -> None:
        """Set the global background velocity stored with the particle cloud.

        Parameters
        ----------
        velocity : numpy.ndarray
            Three-vector ``(ux, uy, uz)`` in m/s. The value is copied into the
            scalar Taichi background field and is added by configured target
            or stage operators according to their ``include_freestream`` flag.

        Raises
        ------
        ValueError
            If the input cannot provide exactly three components.
        """
        self.velocity_background[None] = [
            float(velocity[0]),
            float(velocity[1]),
            float(velocity[2]),
        ]

    def __len__(self) -> int:
        """Return the active particle count, excluding unused capacity slots."""
        return int(self.n_particles_total)

    def report_rows(self) -> list:
        """Return particle-system statistics as log detail rows."""
        N = self.n_particles_total
        rows: list[log_style.Row] = [("particles", f"{N:,}")]

        if N == 0:
            rows.append(("status", "empty, no particles"))
            return rows

        position = self.position_cpu()
        core_radius = self.core_radius_cpu()
        particle_volume = self.particle_volume_cpu()
        vortex_strength = self.vortex_strength_cpu()
        velocity = self.velocity_cpu()

        vortex_strength_magnitude = np.linalg.norm(vortex_strength, axis=1)
        velocity_magnitude = np.linalg.norm(velocity, axis=1)

        bbox_min = np.min(position, axis=0)
        bbox_max = np.max(position, axis=0)
        domain_size = bbox_max - bbox_min

        rows.append(("spatial extent:", ""))
        for index, axis in enumerate("xyz"):
            rows.append((f"  {axis}", f"[{bbox_min[index]:.3e}, {bbox_max[index]:.3e}]", "m"))
            rows.append((f"  {axis}, span", f"{domain_size[index]:.3e}", "m"))

        rows.extend(
            (
                ("core radius:", ""),
                ("  min", f"{np.min(core_radius):.4e}", "m"),
                ("  mean", f"{np.mean(core_radius):.4e}", "m"),
                ("  max", f"{np.max(core_radius):.4e}", "m"),
                ("particle volume:", ""),
                ("  min", f"{np.min(particle_volume):.4e}", "m^3"),
                ("  mean", f"{np.mean(particle_volume):.4e}", "m^3"),
                ("  max", f"{np.max(particle_volume):.4e}", "m^3"),
                ("  total", f"{np.sum(particle_volume):.4e}", "m^3"),
                ("vortex strength magnitude:", ""),
                ("  min", f"{np.min(vortex_strength_magnitude):.4e}", "m^3/s"),
                ("  mean", f"{np.mean(vortex_strength_magnitude):.4e}", "m^3/s"),
                ("  max", f"{np.max(vortex_strength_magnitude):.4e}", "m^3/s"),
                ("velocity magnitude:", ""),
                ("  min", f"{np.min(velocity_magnitude):.4e}", "m/s"),
                ("  mean", f"{np.mean(velocity_magnitude):.4e}", "m/s"),
                ("  max", f"{np.max(velocity_magnitude):.4e}", "m/s"),
            )
        )

        group_id = self.group_id_cpu()
        unique_groups = np.unique(group_id)
        if len(unique_groups) > 1:
            rows.append(("particle groups", f"{len(unique_groups):,}"))
            for gid in unique_groups:
                count = int(np.sum(group_id == gid))
                rows.append((f"  group {gid}", f"{count:,}", f"particles, {100 * count / N:.1f}%"))
        return rows

    def __str__(self) -> str:
        """Return the particle-system statistics as one indented block."""
        return "\n".join(
            log_style.record("vpm", "particle system", *self.report_rows()).split("\n")[1:]
        )

    def __getitem__(self, index: int | slice) -> dict[str, np.ndarray]:
        """Return one active particle record as independent CPU values.

        Parameters
        ----------
        index : int or slice
            Python index into the active prefix.

        Returns
        -------
        dict[str, numpy.ndarray]
            Position, velocity, vortex strength, geometry, viscosity, labels, and
            diagnostic tensor values. Returned arrays are CPU copies.
        """
        return {
            "position": self.position_cpu()[index],
            "velocity": self.velocity_cpu()[index],
            "vortex_strength": self.vortex_strength_cpu()[index],
            "core_radius": self.core_radius_cpu()[index],
            "particle_volume": self.particle_volume_cpu()[index],
            "kinematic_viscosity": self.kinematic_viscosity_cpu()[index],
            "eddy_viscosity": self.eddy_viscosity_cpu()[index],
            "effective_viscosity": self.effective_viscosity_cpu()[index],
            "group_id": self.group_id_cpu()[index],
            "velocity_gradient": self.velocity_gradient_cpu()[index],
            "strain_rate": self.strain_rate_cpu()[index],
            "vorticity": self.vorticity_cpu()[index],
            "zone_id": self.zone_id_cpu()[index],
        }

    def _log_particle_count(self, change: log_style.Row) -> None:
        """Report the particle count left behind by an operation that changed it."""
        total = int(self.n_particles_total)
        capacity = self.capacity
        fraction = 100.0 * total / capacity if capacity else 0.0
        self._logger.section(
            "particles",
            change,
            ("count", total),
            ("capacity", capacity),
            ("utilization", fraction, "%"),
        )

    def _log_particles_added(self, count: int) -> None:
        """Report the initial particle count and capacity warnings; progress reports later growth."""
        self._warn_near_capacity()
        if self.n_particles_total == count:
            self._log_particle_count(("added", count))

    def _log_particles_replaced(self, previous: int) -> None:
        """Report the particle count after the whole particle set was replaced."""
        self._log_particle_count(("count, previous", previous))

    def add_vortex_particles(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        vortex_strength: np.ndarray,
        core_radius: np.ndarray,
        particle_volume: np.ndarray,
        kinematic_viscosity: np.ndarray,
        eddy_viscosity: np.ndarray | None = None,
        group_id: np.ndarray | None = None,
        zone_id: np.ndarray | None = None,
        velocity_gradient: np.ndarray | None = None,
    ) -> None:
        """Append a batch of particles after a check of its shapes and values.

        Parameters
        ----------
        position, velocity, vortex_strength : numpy.ndarray
            Fields with shape ``(N, 3)`` in m, m/s, and m^3/s.
        core_radius, particle_volume, kinematic_viscosity : numpy.ndarray
            Fields with shape ``(N,)`` in m, m^3, and m^2/s.
        eddy_viscosity : numpy.ndarray or None
            Optional turbulent-viscosity field of shape ``(N,)`` in m^2/s.
        group_id, zone_id : numpy.ndarray or None
            Optional int-like labels of shape ``(N,)``.
        velocity_gradient : numpy.ndarray or None
            Optional Jacobian field with shape ``(N, 3, 3)`` in 1/s.

        Raises
        ------
        ValueError
            If data are non-finite, shapes differ, or the fixed capacity would
            be exceeded.

        Notes
        -----
        The append mutates the active prefix, derives vorticity as
        ``vortex_strength / particle_volume``, initializes missing diagnostic
        tensors to zero, and increments the source-state revision.
        """
        float_dtype = self._np_float_dtype
        arrays = _host_batch_arrays(
            float_dtype,
            {
                "position": position,
                "velocity": velocity,
                "vortex_strength": vortex_strength,
                "core_radius": core_radius,
                "particle_volume": particle_volume,
                "kinematic_viscosity": kinematic_viscosity,
            },
            {"eddy_viscosity": eddy_viscosity, "velocity_gradient": velocity_gradient},
        )
        batch = _complete_batch(
            float_dtype, arrays, eddy_viscosity, group_id, zone_id, velocity_gradient, None
        )
        N = len(batch.position)
        total_particles = self.n_particles_total + N
        self._check_capacity(total_particles)
        self._upload_batch(batch, self.n_particles_total)
        self.n_particles_total = total_particles

        self.touch_state()
        self._log_particles_added(N)

    def replace_from_numpy(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        vortex_strength: np.ndarray,
        core_radius: np.ndarray,
        particle_volume: np.ndarray,
        kinematic_viscosity: np.ndarray,
        eddy_viscosity: np.ndarray | None = None,
        group_id: np.ndarray | None = None,
        zone_id: np.ndarray | None = None,
        velocity_gradient: np.ndarray | None = None,
        strain_rate: np.ndarray | None = None,
    ) -> None:
        """Replace the active particle cloud from validated NumPy arrays.

        Parameters
        ----------
        position, velocity, vortex_strength : numpy.ndarray
            Arrays with shape ``(N, 3)`` in m, m/s, and m^3/s.
        core_radius, particle_volume, kinematic_viscosity : numpy.ndarray
            Arrays with shape ``(N,)`` in m, m^3, and m^2/s.
        eddy_viscosity : numpy.ndarray or None, default=None
            Optional turbulent viscosity, shape ``(N,)`` in m^2/s; defaults to
            zero.
        group_id, zone_id : numpy.ndarray or None, default=None
            Optional int32 labels, shape ``(N,)``; defaults to zero.
        velocity_gradient, strain_rate : numpy.ndarray or None, default=None
            Optional tensors with shape ``(N, 3, 3)`` in 1/s; defaults to zero.

        Raises
        ------
        ValueError
            If inputs are non-finite, shapes are inconsistent, or ``N`` exceeds
            capacity.

        Side Effects
        ------------
        Replaces every active device field, synchronizes the device count,
        invalidates caches, and records the replaced particle set.
        """
        previous = int(self.n_particles_total)
        float_dtype = self._np_float_dtype
        arrays = _host_batch_arrays(
            float_dtype,
            {
                "position": position,
                "velocity": velocity,
                "vortex_strength": vortex_strength,
                "core_radius": core_radius,
                "particle_volume": particle_volume,
                "kinematic_viscosity": kinematic_viscosity,
            },
            {
                "eddy_viscosity": eddy_viscosity,
                "velocity_gradient": velocity_gradient,
                "strain_rate": strain_rate,
            },
        )
        N = arrays["position"].shape[0]
        if N == 0:
            self.n_particles_total = 0
            self.touch_state()
            self._log_particles_replaced(previous)
            return
        batch = _complete_batch(
            float_dtype, arrays, eddy_viscosity, group_id, zone_id, velocity_gradient, strain_rate
        )
        self._check_capacity(N)
        self._upload_batch(batch, 0)
        self.n_particles_total = N
        self.touch_state()
        self._log_particles_replaced(previous)

    def remove_all_particles(self) -> None:
        """Set the active count to zero and increment the source-state revision.

        Unused capacity is retained.
        """
        self.n_particles_total = 0
        self.touch_state()

    def set_field(self, field_name: str, values: np.ndarray) -> None:
        """Replace one active particle field after shape validation.

        Parameters
        ----------
        field_name : str
            Standard field name such as ``position``, ``vortex_strength``,
            ``core_radius``, or ``velocity_gradient``.
        values : numpy.ndarray
            Values with leading dimension ``N`` and trailing shape ``()``,
            ``(3,)``, or ``(3, 3)`` according to the field. Units follow the
            corresponding container attribute.

        Raises
        ------
        ValueError
            If the field is unknown or the shape of ``values`` does not match it.

        Notes
        -----
        The values are not checked for finiteness. Every write invalidates the cached
        host copies and source trees.
        """
        if field_name not in FIELD_TRAILING_SHAPES:
            raise ValueError(f"unknown particle field {field_name!r}")
        shape = (self.n_particles_total, *FIELD_TRAILING_SHAPES[field_name])
        if values.shape != shape:
            raise ValueError(f"{field_name} must have shape {shape}, got {values.shape}")
        self._transfers.upload(values, getattr(self, field_name))
        self.touch_state()

    @ti.kernel
    def _copy_particles_grouped_kernel(
        self,
        dest_offset: ti.i32,
        src_count: ti.i32,
        src_pos: ti.template(),
        src_vel: ti.template(),
        src_str: ti.template(),
        src_rad: ti.template(),
        src_vol: ti.template(),
        src_gid: ti.template(),
        p_viscosity: float,
    ):
        for i in range(src_count):
            dest_idx = dest_offset + i
            self.position[dest_idx] = src_pos[i]
            self.velocity[dest_idx] = src_vel[i]
            self.vortex_strength[dest_idx] = src_str[i]
            self.core_radius[dest_idx] = src_rad[i]
            self.particle_volume[dest_idx] = src_vol[i]
            self.group_id[dest_idx] = src_gid[i]
            self.kinematic_viscosity[dest_idx] = p_viscosity
            self.eddy_viscosity[dest_idx] = 0.0
            self.effective_viscosity[dest_idx] = p_viscosity

            vol = src_vol[i]
            if vol > 1e-15:
                self.vorticity[dest_idx] = src_str[i] / vol
            else:
                self.vorticity[dest_idx] = ti.Vector([0.0, 0.0, 0.0])

            self.zone_id[dest_idx] = 0
            self.velocity_gradient[dest_idx].fill(0.0)
            self.strain_rate[dest_idx].fill(0.0)

    def add_vortex_particles_from_fields_grouped(
        self,
        count: int,
        position: ti.template(),
        velocity: ti.template(),
        vortex_strength: ti.template(),
        core_radius: ti.template(),
        particle_volume: ti.template(),
        group_id: ti.template(),
        kinematic_viscosity: float = 1.5e-5,
    ) -> bool:
        """Append particles from Taichi fields, each with its own group label.

        Parameters
        ----------
        count : int
            Number of source entries to append.
        position, velocity, vortex_strength : ti.Vector.field
            Source vectors with shape ``(count, 3)`` in m, m/s, and m^3/s.
        core_radius, particle_volume : ti.field
            Source scalars with shape ``(count,)`` in m and m^3.
        group_id : ti.field
            Per-particle int32 labels with shape ``(count,)``.
        kinematic_viscosity : float, default=1.5e-5
            Molecular viscosity assigned to the batch in m^2/s.

        Returns
        -------
        bool
            ``True`` when appended; ``False`` when capacity would overflow.
        """
        start_idx = self.n_particles_total

        if start_idx + count > self._max_particles:
            return False

        self._copy_particles_grouped_kernel(
            start_idx,
            count,
            position,
            velocity,
            vortex_strength,
            core_radius,
            particle_volume,
            group_id,
            kinematic_viscosity,
        )

        self.n_particles_total += count
        self.touch_state()
        self._log_particles_added(count)
        return True
