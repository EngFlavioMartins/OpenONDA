"""Device copies of the particles, to undo a provisional change of the particle state."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import taichi as ti

from ..runtime.device_fields import DeviceFields, TaichiDataType, TaichiField, copy_entries
from .container import DERIVED_FIELDS, FIELD_SHAPES

if TYPE_CHECKING:
    from .container import Particles

_COPIED_FIELDS = tuple(name for name in FIELD_SHAPES if name not in DERIVED_FIELDS)


@ti.kernel
def _count_nonfinite(field: ti.template(), scalar: ti.template(), count: ti.i32) -> ti.i32:
    """Return the number of entries with a NaN or infinite component."""
    total = 0
    for i in range(count):
        invalid = ti.math.isnan(field[i]) | ti.math.isinf(field[i])
        if ti.static(scalar):
            total += int(invalid != 0)
        else:
            total += int(invalid.any())
    return total


@ti.kernel
def _derive_fields(
    vortex_strength: ti.template(),
    particle_volume: ti.template(),
    kinematic_viscosity: ti.template(),
    eddy_viscosity: ti.template(),
    vorticity: ti.template(),
    effective_viscosity: ti.template(),
    count: ti.i32,
):
    for i in range(count):
        vorticity[i] = vortex_strength[i] / particle_volume[i]
        effective_viscosity[i] = kinematic_viscosity[i] + eddy_viscosity[i]


class ParticleSnapshotBuffer:
    """Device storage for one snapshot at a time."""

    def __init__(self, capacity: int, dtype: TaichiDataType) -> None:
        self.capacity = capacity
        # Number of snapshots taken; a handle of an earlier one is out of date
        self.generation = 0
        self._storage = DeviceFields()
        self.fields: dict[str, TaichiField] = {}
        for name in _COPIED_FIELDS:
            shape = FIELD_SHAPES[name]
            if len(shape) == 2:
                field = self._storage.matrix(*shape, dtype=dtype, shape=capacity)
            elif len(shape) == 1:
                field = self._storage.vector(*shape, dtype=dtype, shape=capacity)
            else:
                label = name.endswith("_id")
                field = self._storage.scalar(dtype=ti.i32 if label else dtype, shape=capacity)
            self.fields[name] = field
        self._storage.finalize()

    def capture(self, particles: "Particles") -> "ParticleSnapshot":
        """Copy the particles and return the handle that restores them."""
        count = len(particles)
        for name, field in self.fields.items():
            copy_entries(getattr(particles, name), field, count)
        self.generation += 1
        return ParticleSnapshot(self, self.generation, count)

    def destroy(self) -> None:
        """Release the device storage."""
        ti.sync()
        self._storage.destroy()
        self.generation += 1


@dataclass(frozen=True)
class ParticleSnapshot:
    """Particles of one instant; valid until its buffer takes the next snapshot."""

    buffer: ParticleSnapshotBuffer
    generation: int
    count: int

    def restore(self, particles: "Particles") -> None:
        """Write the copied particles back."""
        if self.generation != self.buffer.generation:
            raise RuntimeError("the particle snapshot has been replaced by a later one")
        fields = self.buffer.fields
        for name, field in fields.items():
            scalar = FIELD_SHAPES[name] == ()
            if not name.endswith("_id") and _count_nonfinite(field, scalar, self.count):
                raise ValueError(f"the particle snapshot holds non-finite values of {name}")
        previous = len(particles)
        for name, field in fields.items():
            copy_entries(field, getattr(particles, name), self.count)
        _derive_fields(
            fields["vortex_strength"],
            fields["particle_volume"],
            fields["kinematic_viscosity"],
            fields["eddy_viscosity"],
            particles.vorticity,
            particles.effective_viscosity,
            self.count,
        )
        particles.n_particles_total = self.count
        particles.touch_state()
        particles.log_replaced(previous)

    def strength_magnitude_and_volume(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``|Gamma|`` in m^3/s and the particle volume in m^3 of the copied particles."""
        strength = self.buffer.fields["vortex_strength"].to_numpy()[: self.count]
        volume = self.buffer.fields["particle_volume"].to_numpy()[: self.count]
        return np.linalg.norm(strength.astype(np.float64), axis=1), volume


__all__ = ["ParticleSnapshot", "ParticleSnapshotBuffer"]
