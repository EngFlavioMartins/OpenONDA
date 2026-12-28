"""Particle arrays of an initial condition, checked and read-only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int32]


def _read_only(array: np.ndarray, name: str) -> np.ndarray:
    """Return a finite array after making it read-only."""
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _vector_field(value: ArrayLike, name: str, count: int | None = None) -> FloatArray:
    """Return a read-only copy of a finite ``(N, 3)`` field."""
    array = np.array(value, dtype=np.float64, order="C")
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    if count is not None and len(array) != count:
        raise ValueError(f"{name} must contain {count} particles")
    return _read_only(array, name)


def _scalar_field(value: ArrayLike, name: str, count: int) -> FloatArray:
    """Return a read-only copy of a finite ``(N,)`` field."""
    array = np.array(value, dtype=np.float64, order="C")
    if array.shape != (count,):
        raise ValueError(f"{name} must have shape {(count,)}")
    return _read_only(array, name)


def _label_field(value: ArrayLike | None, name: str, count: int) -> IntArray | None:
    """Return a read-only int32 copy of a label field, rejecting fractional values."""
    if value is None:
        return None
    source = np.asarray(value)
    if source.shape != (count,):
        raise ValueError(f"{name} must have shape ({count},)")
    if not np.issubdtype(source.dtype, np.integer):
        if not np.issubdtype(source.dtype, np.floating) or not np.all(np.isfinite(source)):
            raise ValueError(f"{name} must contain integral values")
        if not np.all(source == np.floor(source)):
            raise ValueError(f"{name} must contain integral values")
    info = np.iinfo(np.int32)
    if np.any(source < info.min) or np.any(source > info.max):
        raise ValueError(f"{name} values must fit in int32")
    return _read_only(np.array(source, dtype=np.int32, order="C"), name)


@dataclass(frozen=True, slots=True)
class ParticleDistribution:
    """Particle positions, radii and volumes, without vorticity.

    A distribution builder returns it, and several flow initializers can share it.
    The inputs are copied to read-only float64 arrays.

    Parameters
    ----------
    position : array-like, shape (N, 3)
        Particle positions in m.
    core_radius : array-like, shape (N,)
        Core radii ``sigma`` in m, positive.
    particle_volume : array-like, shape (N,)
        Particle volumes in m^3, positive.
    spacing : float
        Nominal particle spacing ``h`` in m, positive.

    Raises
    ------
    ValueError
        If the shapes disagree, or a value is not finite or not positive.
    """

    position: FloatArray
    core_radius: FloatArray
    particle_volume: FloatArray
    spacing: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.spacing) or self.spacing <= 0.0:
            raise ValueError("spacing must be finite and positive")
        position = _vector_field(self.position, "position")
        count = len(position)
        core_radius = _scalar_field(self.core_radius, "core_radius", count)
        particle_volume = _scalar_field(self.particle_volume, "particle_volume", count)
        if np.any(core_radius <= 0.0):
            raise ValueError("core_radius must be positive")
        if np.any(particle_volume <= 0.0):
            raise ValueError("particle_volume must be positive")
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "core_radius", core_radius)
        object.__setattr__(self, "particle_volume", particle_volume)
        object.__setattr__(self, "spacing", float(self.spacing))

    def __len__(self) -> int:
        return len(self.position)

    @property
    def core_radius_ratio(self) -> float:
        """Mean core radius over the particle spacing."""
        return float(np.mean(self.core_radius) / self.spacing)


@dataclass(frozen=True, slots=True)
class VortexParticleSet:
    """Particles of an initial condition. The inputs are copied to read-only arrays.

    Parameters
    ----------
    position, velocity, vortex_strength : array-like, shape (N, 3)
        Position in m, velocity in m/s, and vortex strength, the vorticity
        times the particle volume, in m^3/s.
    core_radius, particle_volume, kinematic_viscosity : array-like, shape (N,)
        Core radius in m and particle volume in m^3, positive, and molecular
        viscosity in m^2/s, not negative.
    spacing : float
        Nominal particle spacing ``h`` in m, positive.
    group_id, zone_id : array-like of int, shape (N,), optional
        Labels, stored as int32.

    Raises
    ------
    ValueError
        If the shapes disagree, a value is not finite or out of range, or a
        label is not an int32 integer.
    """

    position: FloatArray
    velocity: FloatArray
    vortex_strength: FloatArray
    core_radius: FloatArray
    particle_volume: FloatArray
    kinematic_viscosity: FloatArray
    spacing: float
    group_id: IntArray | None = None
    zone_id: IntArray | None = None

    def __post_init__(self) -> None:
        geometry = ParticleDistribution(
            position=self.position,
            core_radius=self.core_radius,
            particle_volume=self.particle_volume,
            spacing=self.spacing,
        )
        count = len(geometry)
        velocity = _vector_field(self.velocity, "velocity", count)
        vortex_strength = _vector_field(self.vortex_strength, "vortex_strength", count)
        kinematic_viscosity = _scalar_field(self.kinematic_viscosity, "kinematic_viscosity", count)
        if np.any(kinematic_viscosity < 0.0):
            raise ValueError("kinematic_viscosity must be non-negative")
        object.__setattr__(self, "position", geometry.position)
        object.__setattr__(self, "core_radius", geometry.core_radius)
        object.__setattr__(self, "particle_volume", geometry.particle_volume)
        object.__setattr__(self, "spacing", geometry.spacing)
        object.__setattr__(self, "velocity", velocity)
        object.__setattr__(self, "vortex_strength", vortex_strength)
        object.__setattr__(self, "kinematic_viscosity", kinematic_viscosity)
        object.__setattr__(self, "group_id", _label_field(self.group_id, "group_id", count))
        object.__setattr__(self, "zone_id", _label_field(self.zone_id, "zone_id", count))

    def __len__(self) -> int:
        return len(self.position)

    @property
    def distribution(self) -> ParticleDistribution:
        """The particles without velocity, strength, viscosity and labels."""
        return ParticleDistribution(
            position=self.position,
            core_radius=self.core_radius,
            particle_volume=self.particle_volume,
            spacing=self.spacing,
        )


class InitialCondition(Protocol):
    """Entry of ``VPMCase.initial_conditions``; the solver builds it once, at the start."""

    def build(self) -> VortexParticleSet:
        """Return the particles of this initial condition."""
