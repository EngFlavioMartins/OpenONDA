"""Particle storage of the VPM solver."""

from collections.abc import Sequence

import numpy as np
import taichi as ti

from openonda.core import log_style

from ..config.constants import MAX_N_PARTICLES
from ..runtime.device_fields import TaichiField
from ..runtime.host_transfers import HostTransfers

FIELD_SHAPES: dict[str, tuple[int, ...]] = {
    "position": (3,),
    "velocity": (3,),
    "vortex_strength": (3,),
    "vorticity": (3,),
    "core_radius": (),
    "particle_volume": (),
    "kinematic_viscosity": (),
    "eddy_viscosity": (),
    "effective_viscosity": (),
    "group_id": (),
    "zone_id": (),
    "velocity_gradient": (3, 3),
    "strain_rate": (3, 3),
}
"""Shape of one entry of every particle field."""

DERIVED_FIELDS = frozenset({"vorticity", "effective_viscosity"})
"""Fields that follow from the others when particles are added."""

_REQUIRED_FIELDS = frozenset(
    {
        "position",
        "velocity",
        "vortex_strength",
        "core_radius",
        "particle_volume",
        "kinematic_viscosity",
    }
)
_LABEL_FIELDS = frozenset({"group_id", "zone_id"})

# Fraction of the capacity at which the log warns.
_CAPACITY_WARNING = 0.8


def inside_box(position: np.ndarray, bounds: Sequence[float]) -> np.ndarray:
    """Return the mask of the positions inside a closed axis-aligned box.

    Parameters
    ----------
    position : numpy.ndarray
        Coordinates in m, shape ``(N, 3)``.
    bounds : sequence of float
        ``[xmin, xmax, ymin, ymax, zmin, zmax]`` in m; an infinite bound leaves its side open.

    Returns
    -------
    numpy.ndarray
        Boolean mask, shape ``(N,)``; a point on a face is inside.
    """
    if len(bounds) != 6:
        raise ValueError("bounds must be [xmin, xmax, ymin, ymax, zmin, zmax]")
    # In the precision of the positions, so that a particle on a face is inside
    low, high = np.asarray(bounds, dtype=position.dtype).reshape(3, 2).T
    return np.all((low <= position) & (position <= high), axis=1)


@ti.data_oriented
class Particles:
    """Particle fields on the compute device, allocated once at a fixed capacity.

    The first ``n_particles_total`` entries of every field are the particles. A method that ends
    in ``_cpu`` returns a host copy of them; the copies of position, vortex strength and core
    radius are kept until the next change of these fields and must not be modified.

    Parameters
    ----------
    max_n_particles : int, default=MAX_N_PARTICLES
        Particle capacity.
    float_dtype : {'f32', 'f64'}, default='f32'
        Precision of the fields.
    logger : StepLog or None, default=None
        Receives the particle count and the capacity warning.

    Attributes
    ----------
    position, velocity, vortex_strength, vorticity : taichi vector field
        In m, m/s, m^3/s and 1/s.
    core_radius, particle_volume : taichi field
        In m and m^3.
    kinematic_viscosity, eddy_viscosity, effective_viscosity : taichi field
        Molecular and turbulent viscosity and their sum, in m^2/s.
    velocity_gradient, strain_rate : taichi matrix field
        ``du_i/dx_j`` and its symmetric part, in 1/s.
    group_id, zone_id : taichi field
        Integer labels.
    velocity_background : taichi vector field
        Uniform background velocity in m/s, one entry.
    n_particles_total : int
        Number of particles.
    dtype : taichi data type
        Precision of the fields, ``ti.f32`` or ``ti.f64``.
    np_dtype : type
        The same precision as a NumPy type.
    """

    position: TaichiField
    velocity: TaichiField
    vortex_strength: TaichiField
    vorticity: TaichiField
    core_radius: TaichiField
    particle_volume: TaichiField
    kinematic_viscosity: TaichiField
    eddy_viscosity: TaichiField
    effective_viscosity: TaichiField
    group_id: TaichiField
    zone_id: TaichiField
    velocity_gradient: TaichiField
    strain_rate: TaichiField

    def __init__(
        self,
        max_n_particles: int = MAX_N_PARTICLES,
        float_dtype: str = "f32",
        logger: log_style.StepLog | None = None,
    ) -> None:
        self.capacity = max_n_particles
        self.dtype = {"f32": ti.f32, "f64": ti.f64}[float_dtype]
        self.np_dtype: type[np.floating] = {"f32": np.float32, "f64": np.float64}[float_dtype]
        self.n_particles_total = 0
        self._logger = logger or log_style.StepLog.disabled()
        self._capacity_warning_emitted = False
        self._transfers = HostTransfers()
        self._state_revision = 0
        # Host copies of the source fields, with the state revision they belong to
        self._host_copies: dict[str, tuple[int, np.ndarray]] = {}
        for name, shape in FIELD_SHAPES.items():
            dtype = ti.i32 if name in _LABEL_FIELDS else self.dtype
            if len(shape) == 2:
                field = ti.Matrix.field(*shape, dtype=dtype, shape=self.capacity)
            elif len(shape) == 1:
                field = ti.Vector.field(*shape, dtype=dtype, shape=self.capacity)
            else:
                field = ti.field(dtype=dtype, shape=self.capacity)
            setattr(self, name, field)
        self.velocity_background = ti.Vector.field(3, dtype=self.dtype, shape=())
        self.velocity_background[None] = [0.0, 0.0, 0.0]

    def __len__(self) -> int:
        """Return the number of particles."""
        return self.n_particles_total

    @property
    def state_revision(self) -> int:
        """Number of changes of the position, vortex strength, core radius or particle count.

        A source tree, an induced velocity or a host copy is valid at one revision.
        """
        return self._state_revision

    def touch_state(self) -> None:
        """Start a new state revision; call it after a kernel has written a source field."""
        self._state_revision += 1

    # Host copies

    def _host_copy(self, name: str) -> np.ndarray:
        """Return a host copy of a source field, downloaded once per state revision."""
        revision, values = self._host_copies.get(name, (None, None))
        if revision != self._state_revision:
            values = self._transfers.download(getattr(self, name), self.n_particles_total)
            self._host_copies[name] = (self._state_revision, values)
        return values

    def position_cpu(self) -> np.ndarray:
        """Return the positions in m, shape ``(N, 3)``."""
        return self._host_copy("position")

    def vortex_strength_cpu(self) -> np.ndarray:
        """Return the vortex strengths in m^3/s, shape ``(N, 3)``."""
        return self._host_copy("vortex_strength")

    def core_radius_cpu(self) -> np.ndarray:
        """Return the core radii in m, shape ``(N,)``."""
        return self._host_copy("core_radius")

    def velocity_cpu(self) -> np.ndarray:
        """Return the velocities in m/s, shape ``(N, 3)``."""
        return self._transfers.download(self.velocity, self.n_particles_total)

    def vorticity_cpu(self) -> np.ndarray:
        """Return the vorticity in 1/s, shape ``(N, 3)``."""
        return self._transfers.download(self.vorticity, self.n_particles_total)

    def particle_volume_cpu(self) -> np.ndarray:
        """Return the particle volumes in m^3, shape ``(N,)``."""
        return self._transfers.download(self.particle_volume, self.n_particles_total)

    def kinematic_viscosity_cpu(self) -> np.ndarray:
        """Return the molecular viscosities in m^2/s, shape ``(N,)``."""
        return self._transfers.download(self.kinematic_viscosity, self.n_particles_total)

    def eddy_viscosity_cpu(self) -> np.ndarray:
        """Return the turbulent viscosities in m^2/s, shape ``(N,)``."""
        return self._transfers.download(self.eddy_viscosity, self.n_particles_total)

    def effective_viscosity_cpu(self) -> np.ndarray:
        """Return the sums of molecular and turbulent viscosity in m^2/s, shape ``(N,)``."""
        return self._transfers.download(self.effective_viscosity, self.n_particles_total)

    def group_id_cpu(self) -> np.ndarray:
        """Return the group labels, shape ``(N,)``."""
        return self._transfers.download(self.group_id, self.n_particles_total)

    def zone_id_cpu(self) -> np.ndarray:
        """Return the zone labels, shape ``(N,)``."""
        return self._transfers.download(self.zone_id, self.n_particles_total)

    def velocity_gradient_cpu(self) -> np.ndarray:
        """Return the velocity gradients ``du_i/dx_j`` in 1/s, shape ``(N, 3, 3)``."""
        return self._transfers.download(self.velocity_gradient, self.n_particles_total)

    def strain_rate_cpu(self) -> np.ndarray:
        """Return the strain-rate tensors in 1/s, shape ``(N, 3, 3)``."""
        return self._transfers.download(self.strain_rate, self.n_particles_total)

    @ti.kernel
    def _extract_velocity_curl(self, curl: ti.types.ndarray(), start: ti.i32, count: ti.i32):
        for i in range(count):
            gradient = self.velocity_gradient[start + i]
            curl[i, 0] = gradient[2, 1] - gradient[1, 2]
            curl[i, 1] = gradient[0, 2] - gradient[2, 0]
            curl[i, 2] = gradient[1, 0] - gradient[0, 1]

    def velocity_curl_cpu(self) -> np.ndarray:
        """Return the curl of the velocity from the stored gradients in 1/s, shape ``(N, 3)``.

        The device forms the curl, so that only three of the nine gradient entries move.
        """
        count = self.n_particles_total
        curl = np.empty((count, 3), dtype=self.np_dtype)
        buffer = self._transfers.buffer(self.velocity_gradient, "curl", (3,))
        for low in range(0, count, len(buffer)):
            size = min(len(buffer), count - low)
            self._extract_velocity_curl(buffer, low, size)
            ti.sync()
            curl[low : low + size] = buffer[:size]
        return curl

    def velocity_background_cpu(self) -> np.ndarray:
        """Return the background velocity in m/s, shape ``(3,)``."""
        return np.array(self.velocity_background[None], dtype=self.np_dtype)

    # Changes of single fields

    def set_freestream_velocity(self, velocity: Sequence[float] | np.ndarray) -> None:
        """Set the uniform background velocity, three components in m/s."""
        self.velocity_background[None] = [float(value) for value in velocity]

    def set_field(self, name: str, values: np.ndarray) -> None:
        """Replace the values of one field, named as in :data:`FIELD_SHAPES`."""
        if name not in FIELD_SHAPES:
            raise ValueError(f"unknown particle field {name!r}")
        shape = (self.n_particles_total, *FIELD_SHAPES[name])
        if values.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {values.shape}")
        self._transfers.upload(values, getattr(self, name))
        self.touch_state()

    @ti.kernel
    def _compute_strain_rate(self, count: ti.i32):
        for i in range(count):
            gradient = self.velocity_gradient[i]
            self.strain_rate[i] = 0.5 * (gradient + gradient.transpose())

    def update_strain_rate(self) -> None:
        """Set the strain rate to the symmetric part of the velocity gradient."""
        self._compute_strain_rate(self.n_particles_total)

    # Changes of the particle set

    def _complete_fields(self, fields: dict[str, np.ndarray | None]) -> dict[str, np.ndarray]:
        """Return every field of a set of particles after a check of the given ones.

        A missing optional field is zero. The vorticity is ``Gamma / V``.
        """
        given = {name: values for name, values in fields.items() if values is not None}
        unknown = given.keys() - (FIELD_SHAPES.keys() - DERIVED_FIELDS)
        missing = _REQUIRED_FIELDS - given.keys()
        if unknown or missing:
            raise ValueError(
                f"particle fields: unknown {sorted(unknown)}, missing {sorted(missing)}"
            )
        count = len(given["position"])
        complete = {}
        for name, entry_shape in FIELD_SHAPES.items():
            if name in DERIVED_FIELDS:
                continue
            shape = (count, *entry_shape)
            dtype = np.int32 if name in _LABEL_FIELDS else self.np_dtype
            if name not in given:
                complete[name] = np.zeros(shape, dtype=dtype)
                continue
            values = np.ascontiguousarray(given[name], dtype=dtype)
            if values.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {values.shape}")
            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"{name} contains {int(np.isnan(values).sum())} NaN and "
                    f"{int(np.isinf(values).sum())} infinite values"
                )
            complete[name] = values
        complete["vorticity"] = complete["vortex_strength"] / complete["particle_volume"][:, None]
        complete["effective_viscosity"] = (
            complete["kinematic_viscosity"] + complete["eddy_viscosity"]
        )
        return complete

    def _write_particles(self, fields: dict[str, np.ndarray | None], start: int) -> int:
        """Write a set of particles from entry ``start`` and make it the last; return its size."""
        complete = self._complete_fields(fields)
        count = len(complete["position"])
        self._check_capacity(start + count)
        for name, values in complete.items():
            self._transfers.upload(values, getattr(self, name), start=start)
        self.n_particles_total = start + count
        self.touch_state()
        return count

    def add(self, **fields: np.ndarray | None) -> None:
        """Append particles.

        Parameters
        ----------
        **fields : numpy.ndarray or None
            Values of the new particles by field name, one row per particle. ``position``,
            ``velocity``, ``vortex_strength``, ``core_radius``, ``particle_volume`` and
            ``kinematic_viscosity`` are required; the others are zero when missing.
        """
        self._log_added(self._write_particles(fields, self.n_particles_total))

    def replace(self, **fields: np.ndarray | None) -> None:
        """Replace all particles; the arguments are those of :meth:`add`."""
        previous = self.n_particles_total
        self._write_particles(fields, 0)
        self.log_replaced(previous)

    def remove_all(self) -> None:
        """Remove every particle."""
        self.n_particles_total = 0
        self.touch_state()

    def remove_by_bounds(self, bounds: Sequence[float], *, outside: bool = False) -> int:
        """Remove the particles inside a box and keep the order of the others.

        Parameters
        ----------
        bounds : sequence of float
            ``[xmin, xmax, ymin, ymax, zmin, zmax]`` in m; an infinite bound leaves its side open.
        outside : bool, default=False
            Remove the particles outside the box instead.

        Returns
        -------
        int
            Number of particles removed.
        """
        keep = inside_box(self.position_cpu(), bounds)
        if not outside:
            keep = ~keep
        removed = int(np.count_nonzero(~keep))
        if removed:
            count = self.n_particles_total
            self.replace(
                **{
                    name: self._transfers.download(getattr(self, name), count)[keep]
                    for name in FIELD_SHAPES
                    if name not in DERIVED_FIELDS
                }
            )
        return removed

    @ti.kernel
    def _copy_from_fields(
        self,
        start: ti.i32,
        count: ti.i32,
        position: ti.template(),
        velocity: ti.template(),
        vortex_strength: ti.template(),
        core_radius: ti.template(),
        particle_volume: ti.template(),
        group_id: ti.template(),
        kinematic_viscosity: float,
    ):
        for i in range(count):
            target = start + i
            self.position[target] = position[i]
            self.velocity[target] = velocity[i]
            self.vortex_strength[target] = vortex_strength[i]
            self.vorticity[target] = vortex_strength[i] / particle_volume[i]
            self.core_radius[target] = core_radius[i]
            self.particle_volume[target] = particle_volume[i]
            self.kinematic_viscosity[target] = kinematic_viscosity
            self.eddy_viscosity[target] = 0.0
            self.effective_viscosity[target] = kinematic_viscosity
            self.group_id[target] = group_id[i]
            self.zone_id[target] = 0
            self.velocity_gradient[target].fill(0.0)
            self.strain_rate[target].fill(0.0)

    def add_from_fields(
        self,
        count: int,
        *,
        position: TaichiField,
        velocity: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        particle_volume: TaichiField,
        group_id: TaichiField,
        kinematic_viscosity: float,
    ) -> None:
        """Append the first ``count`` entries of device fields as particles.

        The fields have the units of the attributes of this class; ``kinematic_viscosity`` in
        m^2/s applies to all new particles.
        """
        start = self.n_particles_total
        self._check_capacity(start + count)
        self._copy_from_fields(
            start,
            count,
            position,
            velocity,
            vortex_strength,
            core_radius,
            particle_volume,
            group_id,
            kinematic_viscosity,
        )
        self.n_particles_total = start + count
        self.touch_state()
        self._log_added(count)

    def _check_capacity(self, needed: int) -> None:
        """Raise when ``needed`` particles do not fit the allocated fields."""
        if needed > self.capacity:
            current = self.n_particles_total
            raise ValueError(
                f"{needed} particles exceed the capacity of {self.capacity} "
                f"(now {current} particles); increase max_n_particles"
            )

    # Reports

    def _log_count(self, change: log_style.Row) -> None:
        """Report the particle count after ``change``."""
        self._logger.section(
            "particles",
            change,
            ("count", self.n_particles_total),
            ("capacity", self.capacity),
            ("utilization", 100.0 * self.n_particles_total / self.capacity, "%"),
        )

    def _log_added(self, count: int) -> None:
        """Report the first particles, and warn once when the capacity is nearly used up."""
        total = self.n_particles_total
        if total >= _CAPACITY_WARNING * self.capacity and not self._capacity_warning_emitted:
            self._capacity_warning_emitted = True
            self._logger.warning(
                f"Particle capacity warning: active particle count={total}, "
                f"configured capacity={self.capacity}, threshold={_CAPACITY_WARNING:.0%}"
            )
        if total == count:
            self._log_count(("added", count))

    def log_replaced(self, previous: int) -> None:
        """Report the particle count after a replacement of ``previous`` particles."""
        self._log_count(("count, previous", previous))


__all__ = ["DERIVED_FIELDS", "FIELD_SHAPES", "Particles", "inside_box"]
