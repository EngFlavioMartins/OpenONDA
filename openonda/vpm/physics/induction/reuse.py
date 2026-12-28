"""Reuse of the self-induced field of an unchanged accepted particle state.

A step ends with an evaluation of the induction at its final state, and the first stage of
the next step needs the same evaluation again unless an operator has changed the particles
in between. Every such change gives ``Particles.state_revision`` a new value, so a field
stored with its revision can be used again, bit for bit. Freestream, lifting-surface and
other external contributions are not stored.
"""

from dataclasses import dataclass

import taichi as ti

from openonda.core.cleanup import on_failure

from ...runtime.device_fields import DeviceFields, copy_entries, zero_vectors
from .base import InductionMethod, TaichiDataType, TaichiField


@dataclass
class InductionReuseStatistics:
    """Count backend evaluations and reused accepted-state fields."""

    evaluations: int = 0
    reuses: int = 0


class _InductionStorage:
    """Velocity, gradient and strength-rate fields in one disposable SNode tree."""

    def __init__(self, capacity: int, dtype: TaichiDataType) -> None:
        self.capacity = capacity
        self.dtype = dtype
        self._fields = DeviceFields()
        with on_failure(lambda _: self._fields.destroy()):
            self.velocity = self._fields.vector(3, dtype=dtype, shape=capacity)
            self.gradient = self._fields.matrix(3, 3, dtype=dtype, shape=capacity)
            self.strength_rate = self._fields.vector(3, dtype=dtype, shape=capacity)
            self._fields.finalize()

    def destroy(self) -> None:
        """Release the fields."""
        self._fields.destroy()


class AcceptedStateInduction:
    """Self-induced field of one accepted particle revision.

    A request is answered from the store when the backend, the revision, the particle count
    and every requested output match; otherwise it is evaluated and replaces the store. The
    backends return the same velocity with and without a gradient. The direct sum computes
    the velocity in one pass with the stretching rate or alone, which agree to rounding.
    """

    def __init__(self) -> None:
        self._storage: _InductionStorage | None = None
        self._backend: InductionMethod | None = None
        self._revision: int | None = None
        self._count = 0
        self._has_gradient = False
        self._has_strength_rate = False

    def invalidate(self) -> None:
        """Discard the stored field without releasing its device storage."""
        self._backend = None
        self._revision = None

    def close(self) -> None:
        """Release the device storage."""
        self.invalidate()
        storage, self._storage = self._storage, None
        if storage is not None:
            ti.sync()
            storage.destroy()

    def matches(
        self,
        backend: InductionMethod,
        revision: int,
        count: int,
        gradient: bool,
        strength_rate: bool,
    ) -> bool:
        """Whether the stored field answers this request exactly."""
        return (
            self._backend is backend
            and self._revision == revision
            and self._count == count
            and (self._has_gradient or not gradient)
            and (self._has_strength_rate or not strength_rate)
        )

    def _ensure_storage(self, capacity: int, dtype: TaichiDataType) -> _InductionStorage:
        """Allocate the stored fields when they are missing or too small."""
        # Storage spans the full output capacity: reallocating as the particle
        # count grows would compile new copy kernels for every new field.
        storage = self._storage
        if storage is None or storage.dtype != dtype or storage.capacity != capacity:
            self.close()
            storage = self._storage = _InductionStorage(capacity, dtype)
        return storage

    def evaluate(
        self,
        backend: InductionMethod,
        revision: int,
        *,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
        velocity_out: TaichiField,
        gradient: bool,
        strength_rate: bool,
    ) -> None:
        """Evaluate the requested outputs of one accepted state and store them."""
        self.invalidate()
        storage = self._ensure_storage(velocity_out.shape[0], velocity_out.dtype)
        backend.evaluate_stage(
            position=position,
            vortex_strength=vortex_strength,
            core_radius=core_radius,
            count=count,
            velocity_out=storage.velocity,
            vortex_strength_rate_out=storage.strength_rate,
            velocity_gradient_out=storage.gradient if gradient else None,
            strength_rate_enabled=strength_rate,
        )
        self._backend = backend
        self._revision = revision
        self._count = count
        self._has_gradient = gradient
        self._has_strength_rate = strength_rate

    def publish(
        self,
        *,
        velocity_out: TaichiField,
        vortex_strength_rate_out: TaichiField,
        velocity_gradient_out: TaichiField | None,
        strength_rate_enabled: bool,
    ) -> None:
        """Copy the stored outputs into the caller's fields."""
        storage, count = self._storage, self._count
        if storage is None:
            raise RuntimeError("no stored self-induced field to publish")
        copy_entries(storage.velocity, velocity_out, count)
        if velocity_gradient_out is not None:
            copy_entries(storage.gradient, velocity_gradient_out, count)
        if strength_rate_enabled:
            copy_entries(storage.strength_rate, vortex_strength_rate_out, count)
        else:
            zero_vectors(vortex_strength_rate_out, count)


__all__ = ["AcceptedStateInduction", "InductionReuseStatistics"]
