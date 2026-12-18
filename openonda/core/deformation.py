"""Prescribed deformation of a body, for deforming finite-volume meshes.

A deformation moves each material point of a body, labelled by its position
``X`` in the body (mesh) coordinates of the placed mesh, to ``X + d(X, t)``.
The rigid motion of :mod:`openonda.core.kinematics` then carries the deformed
body as a whole. A swimming fish, for example, takes its undulation from a
:class:`TravellingWaveDeformation` and its forward motion, if any, from a
:class:`~openonda.core.kinematics.RigidMotion`.

The deformation field is defined everywhere in space, not only on the body
surface: :class:`~openonda.fvm.motion.mesh_motion.MeshDeformation` blends it
to zero away from the body to move the cells around it.

The motion objects are immutable; their fields describe them in the run
metadata and the restart digest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike

from openonda.core.kinematics import finite_vector

__all__ = [
    "DeformationMotion",
    "FlappingWingDeformation",
    "FunctionDeformation",
    "PulsatingDeformation",
    "TravellingWaveDeformation",
]


def _finite(
    name: str, value: float, *, minimum: float | None = None, strict: bool = False
) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and (number <= minimum if strict else number < minimum):
        relation = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be {relation} {minimum}")
    return number


def _points(points: ArrayLike) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError("points must have shape (n, 3)")
    return array


def _ramp(time: float, ramp_time: float) -> tuple[float, float]:
    """Return the start-up factor ``r(t) = sin^2(pi t / 2 T)`` and its rate.

    The factor is zero before the start, one after ``ramp_time``, and its rate
    is continuous, so the body starts from rest without an impulse.
    """
    if ramp_time <= 0.0 or time >= ramp_time:
        return 1.0, 0.0
    if time <= 0.0:
        return 0.0, 0.0
    phase = 0.5 * math.pi * time / ramp_time
    return math.sin(phase) ** 2, 0.5 * math.pi / ramp_time * math.sin(2.0 * phase)


class DeformationMotion(ABC):
    """Prescribed deformation ``d(X, t)`` of a body in its body coordinates.

    ``X`` is the position of a material point in the placed mesh, before any
    rigid motion, in m. The deformation must vanish at the run start time of
    the mesh, which is the configuration the mesh was built in.
    """

    @abstractmethod
    def displacement(self, points: ArrayLike, time: float) -> np.ndarray:
        """Return the displacement ``d(X, t)`` in m, shape ``(n, 3)``."""

    @abstractmethod
    def velocity(self, points: ArrayLike, time: float) -> np.ndarray:
        """Return the rate ``dd/dt`` at fixed ``X`` in m/s, shape ``(n, 3)``."""


@dataclass(frozen=True, slots=True)
class TravellingWaveDeformation(DeformationMotion):
    """Lateral travelling wave of a swimming body (carangiform or anguilliform).

    With ``s = (X - head) . axis`` the distance from the head along the body
    and ``xi = s / length`` clipped to ``[0, 1]``, every point moves along
    ``lateral`` by

    ``h(xi, t) = r(t) A(xi) sin(2 pi (xi length / wavelength - f t) + phase)``

    with the envelope ``A(xi) = length (c0 + c1 xi + c2 xi^2)`` and the start-up
    factor ``r(t) = sin^2(pi t / 2 T)`` over ``ramp_time`` ``T``. The ramp
    starts the wave from the straight body the mesh was built for, so it must
    be positive; one or two tail-beat periods avoid a start-up impulse.

    Parameters
    ----------
    length : float
        Body length in m.
    amplitude_coefficients : tuple of three floats
        ``(c0, c1, c2)`` of the envelope, as fractions of ``length``. The
        carangiform envelope of Videler and Hess (1984) used by Borazjani and
        Sotiropoulos (2008) is ``(0.02, -0.0825, 0.1625)``, a tail amplitude of
        ``0.1 length``.
    wavelength : float
        Body wavelength in m.
    frequency : float
        Tail-beat frequency in Hz.
    ramp_time : float
        Duration in s of the start-up ramp, positive.
    head : array-like, shape (3,), default=(0, 0, 0)
        Head (nose) position in body coordinates in m.
    axis : array-like, shape (3,), default=(1, 0, 0)
        Direction from head to tail, normalized internally.
    lateral : array-like, shape (3,), default=(0, 1, 0)
        Direction of the lateral displacement; its component along ``axis`` is
        removed and the rest normalized.
    phase : float, default=0
        Phase in rad.
    """

    length: float
    amplitude_coefficients: tuple[float, float, float]
    wavelength: float
    frequency: float
    ramp_time: float
    head: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    lateral: tuple[float, float, float] = (0.0, 1.0, 0.0)
    phase: float = 0.0

    def __post_init__(self) -> None:
        name = "TravellingWaveDeformation"
        object.__setattr__(
            self, "length", _finite(f"{name}.length", self.length, minimum=0.0, strict=True)
        )
        coefficients = np.asarray(self.amplitude_coefficients, dtype=np.float64)
        if coefficients.shape != (3,) or not np.all(np.isfinite(coefficients)):
            raise ValueError(f"{name}.amplitude_coefficients must be three finite numbers")
        object.__setattr__(self, "amplitude_coefficients", tuple(float(c) for c in coefficients))
        object.__setattr__(
            self,
            "wavelength",
            _finite(f"{name}.wavelength", self.wavelength, minimum=0.0, strict=True),
        )
        object.__setattr__(
            self, "frequency", _finite(f"{name}.frequency", self.frequency, minimum=0.0)
        )
        object.__setattr__(self, "head", finite_vector(f"{name}.head", self.head))
        axis = np.array(finite_vector(f"{name}.axis", self.axis, unit=True))
        lateral = np.array(finite_vector(f"{name}.lateral", self.lateral))
        lateral = lateral - (lateral @ axis) * axis
        if np.linalg.norm(lateral) < 1.0e-12:
            raise ValueError(f"{name}.lateral must not be parallel to the axis")
        object.__setattr__(self, "axis", tuple(float(c) for c in axis))
        object.__setattr__(
            self, "lateral", tuple(float(c) for c in lateral / np.linalg.norm(lateral))
        )
        object.__setattr__(self, "phase", _finite(f"{name}.phase", self.phase))
        object.__setattr__(
            self,
            "ramp_time",
            _finite(f"{name}.ramp_time", self.ramp_time, minimum=0.0, strict=True),
        )

    def _shape(self, points: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Return the envelope ``A`` in m and the spatial phase of each point."""
        xi = np.clip(
            (_points(points) - np.array(self.head)) @ np.array(self.axis) / self.length, 0.0, 1.0
        )
        c0, c1, c2 = self.amplitude_coefficients
        envelope = self.length * (c0 + c1 * xi + c2 * xi * xi)
        spatial = 2.0 * math.pi * xi * self.length / self.wavelength + self.phase
        return envelope, spatial

    def displacement(self, points: ArrayLike, time: float) -> np.ndarray:
        """Return the lateral displacement in m."""
        envelope, spatial = self._shape(points)
        ramp, _ = _ramp(time, self.ramp_time)
        wave = np.sin(spatial - 2.0 * math.pi * self.frequency * time)
        return (ramp * envelope * wave)[:, np.newaxis] * np.array(self.lateral)

    def velocity(self, points: ArrayLike, time: float) -> np.ndarray:
        """Return the lateral velocity in m/s."""
        envelope, spatial = self._shape(points)
        ramp, ramp_rate = _ramp(time, self.ramp_time)
        omega = 2.0 * math.pi * self.frequency
        wave = np.sin(spatial - omega * time)
        rate = -omega * np.cos(spatial - omega * time)
        lateral_speed = envelope * (ramp_rate * wave + ramp * rate)
        return lateral_speed[:, np.newaxis] * np.array(self.lateral)


@dataclass(frozen=True, slots=True)
class PulsatingDeformation(DeformationMotion):
    """Uniform radial pulsation ``a r(t) sin(2 pi f t + phase)`` about an axis or a point.

    Every point moves by the same distance along its unit radial direction from
    ``centre``, measured normal to ``axis`` (a cylinder) or, with ``axis=None``,
    from the point itself (a sphere). A cylinder of radius ``R`` thus takes the
    radius ``R + a sin(2 pi f t + phase) - a sin(phase)``. It is a test case with
    a closed-form potential flow.

    Parameters
    ----------
    amplitude : float
        Radial amplitude in m.
    frequency : float
        Frequency in Hz.
    centre : array-like, shape (3,), default=(0, 0, 0)
        Centre in body coordinates in m.
    axis : array-like, shape (3,) or None, default=(0, 0, 1)
        Cylinder axis, normalized internally; ``None`` pulsates radially from
        ``centre`` in three dimensions.
    phase : float, default=0
        Phase in rad; the initial offset ``a sin(phase)`` is removed so the mesh
        starts undeformed.
    ramp_time : float, default=0
        Duration in s of a sin^2 start-up ramp.
    """

    amplitude: float
    frequency: float
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] | None = (0.0, 0.0, 1.0)
    phase: float = 0.0
    ramp_time: float = 0.0

    def __post_init__(self) -> None:
        name = "PulsatingDeformation"
        object.__setattr__(self, "amplitude", _finite(f"{name}.amplitude", self.amplitude))
        object.__setattr__(
            self, "frequency", _finite(f"{name}.frequency", self.frequency, minimum=0.0)
        )
        object.__setattr__(self, "centre", finite_vector(f"{name}.centre", self.centre))
        if self.axis is not None:
            object.__setattr__(self, "axis", finite_vector(f"{name}.axis", self.axis, unit=True))
        object.__setattr__(self, "phase", _finite(f"{name}.phase", self.phase))
        object.__setattr__(
            self, "ramp_time", _finite(f"{name}.ramp_time", self.ramp_time, minimum=0.0)
        )

    def _radial(self, points: ArrayLike) -> np.ndarray:
        arm = _points(points) - np.array(self.centre)
        if self.axis is not None:
            axis = np.array(self.axis)
            arm = arm - np.outer(arm @ axis, axis)
        norm = np.linalg.norm(arm, axis=1)
        return arm / np.maximum(norm, np.finfo(np.float64).tiny)[:, np.newaxis]

    def radius_change(self, time: float) -> float:
        """Return the radial displacement in m at ``time``."""
        ramp, _ = _ramp(time, self.ramp_time)
        omega = 2.0 * math.pi * self.frequency
        return ramp * self.amplitude * (math.sin(omega * time + self.phase) - math.sin(self.phase))

    def radius_rate(self, time: float) -> float:
        """Return the radial speed in m/s at ``time``."""
        ramp, ramp_rate = _ramp(time, self.ramp_time)
        omega = 2.0 * math.pi * self.frequency
        wave = math.sin(omega * time + self.phase) - math.sin(self.phase)
        return self.amplitude * (
            ramp_rate * wave + ramp * omega * math.cos(omega * time + self.phase)
        )

    def displacement(self, points: ArrayLike, time: float) -> np.ndarray:
        """Return the radial displacement in m."""
        return self.radius_change(time) * self._radial(points)

    def velocity(self, points: ArrayLike, time: float) -> np.ndarray:
        """Return the radial velocity in m/s."""
        return self.radius_rate(time) * self._radial(points)


def _smoothstep(value: np.ndarray) -> np.ndarray:
    """Return the quintic step from 0 at ``value <= 0`` to 1 at ``value >= 1``."""
    x = np.clip(value, 0.0, 1.0)
    return x**3 * (10.0 - 15.0 * x + 6.0 * x * x)


@dataclass(frozen=True, slots=True)
class FlappingWingDeformation(DeformationMotion):
    """Symmetric pair of wings that flap about a shoulder hinge, fold and twist.

    The symmetry plane is ``y = 0``; the right wing lies at ``y > 0`` and the
    left wing mirrors it. With ``a = |y| - hinge_offset`` the distance from the
    hinge along the span and ``u = a / span`` clipped to ``[0, 1]``, a point
    first twists about the pitch axis, then folds towards the hinge, then
    flaps about the hinge axis, which runs along ``x`` through
    ``(|y| = hinge_offset, z = hinge_height)``:

    ``twist``: rotation about the spanwise line through ``(x_axis + sweep a, z_axis)``
    by ``r(t) twist_amplitude u sin(2 pi f t + twist_phase)``, positive leading edge up.

    ``fold``: ``|y|`` decreases by ``r(t) fold a s(u) (1 + cos(2 pi f t + fold_phase)) / 2``,
    with ``s`` a quintic step that rises from 0 at ``u = fold_start`` to 1 at the tip.

    ``flap``: rotation of ``(a, z)`` about the hinge by
    ``r(t) flap_amplitude sin(2 pi f t + flap_phase) w(a)``, positive tip up,
    where ``w`` rises from 0 at the hinge to 1 over ``root_width``, so the body
    between the hinges stays at rest.

    ``r(t) = sin^2(pi t / 2 T)`` is the start-up ramp over ``ramp_time`` ``T``.
    The velocity is the time derivative at fixed material point, by a central
    difference of a millionth of a period.

    Parameters
    ----------
    frequency : float
        Wing-beat frequency in Hz.
    flap_amplitude : float
        Flap angle amplitude in rad.
    hinge_offset : float
        Distance in m of each shoulder hinge from the symmetry plane.
    hinge_height : float
        Height in m of the hinge axis.
    span : float
        Distance in m from the hinge to the wing tip.
    root_width : float
        Distance in m from the hinge over which the flap angle rises to its full value.
    ramp_time : float
        Duration in s of the start-up ramp, positive.
    flap_phase : float, default=0
        Flap phase in rad.
    fold : float, default=0
        Largest fold, the fraction of the span from the hinge by which the tip
        is drawn inwards, in ``[0, 0.6]``.
    fold_start : float, default=0.4
        Span fraction where the fold begins.
    fold_phase : float, default=0
        Phase in rad of the fold; the wing is fully extended at phase ``pi`` of the cycle
        and fully folded at phase 0.
    twist_amplitude : float, default=0
        Tip twist amplitude in rad.
    twist_phase : float, default=0
        Twist phase in rad.
    pitch_axis : tuple of float, default=(0, 0, 0)
        ``(x_axis, sweep, z_axis)``: the pitch axis passes through
        ``x = x_axis + sweep a`` at height ``z_axis``.
    """

    frequency: float
    flap_amplitude: float
    hinge_offset: float
    hinge_height: float
    span: float
    root_width: float
    ramp_time: float
    flap_phase: float = 0.0
    fold: float = 0.0
    fold_start: float = 0.4
    fold_phase: float = 0.0
    twist_amplitude: float = 0.0
    twist_phase: float = 0.0
    pitch_axis: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        name = "FlappingWingDeformation"
        object.__setattr__(
            self,
            "frequency",
            _finite(f"{name}.frequency", self.frequency, minimum=0.0, strict=True),
        )
        for field_name in ("flap_amplitude", "hinge_offset", "hinge_height", "flap_phase"):
            object.__setattr__(
                self, field_name, _finite(f"{name}.{field_name}", getattr(self, field_name))
            )
        for field_name in ("span", "root_width", "ramp_time"):
            object.__setattr__(
                self,
                field_name,
                _finite(
                    f"{name}.{field_name}", getattr(self, field_name), minimum=0.0, strict=True
                ),
            )
        fold = _finite(f"{name}.fold", self.fold, minimum=0.0)
        if fold > 0.6:
            raise ValueError(f"{name}.fold must not exceed 0.6 of the span")
        object.__setattr__(self, "fold", fold)
        start = _finite(f"{name}.fold_start", self.fold_start, minimum=0.0)
        if start >= 1.0:
            raise ValueError(f"{name}.fold_start must be below 1")
        object.__setattr__(self, "fold_start", start)
        for field_name in ("fold_phase", "twist_amplitude", "twist_phase"):
            object.__setattr__(
                self, field_name, _finite(f"{name}.{field_name}", getattr(self, field_name))
            )
        object.__setattr__(self, "pitch_axis", finite_vector(f"{name}.pitch_axis", self.pitch_axis))

    def _placed(self, points: np.ndarray, time: float) -> np.ndarray:
        """Return the points moved to ``time``."""
        ramp, _ = _ramp(time, self.ramp_time)
        phase = 2.0 * math.pi * self.frequency * time
        side = np.where(points[:, 1] < 0.0, -1.0, 1.0)
        a = np.abs(points[:, 1]) - self.hinge_offset
        u = np.clip(a / self.span, 0.0, 1.0)
        x, z = points[:, 0], points[:, 2]
        x_axis, sweep, z_axis = self.pitch_axis
        twist = ramp * self.twist_amplitude * u * math.sin(phase + self.twist_phase)
        dx = x - (x_axis + sweep * a)
        dz = z - z_axis
        x = x_axis + sweep * a + dx * np.cos(twist) + dz * np.sin(twist)
        z = z_axis - dx * np.sin(twist) + dz * np.cos(twist)
        pull = (
            ramp
            * self.fold
            * 0.5
            * (1.0 + math.cos(phase + self.fold_phase))
            * _smoothstep((u - self.fold_start) / (1.0 - self.fold_start))
        )
        a = a - pull * np.where(a > 0.0, a, 0.0)
        angle = (
            ramp
            * self.flap_amplitude
            * math.sin(phase + self.flap_phase)
            * _smoothstep(a / self.root_width)
        )
        z_rel = z - self.hinge_height
        moved_a = a * np.cos(angle) - z_rel * np.sin(angle)
        moved_z = self.hinge_height + a * np.sin(angle) + z_rel * np.cos(angle)
        return np.column_stack((x, side * (self.hinge_offset + moved_a), moved_z))

    def displacement(self, points: ArrayLike, time: float) -> np.ndarray:
        """Return the displacement in m."""
        array = _points(points)
        return self._placed(array, time) - array

    def velocity(self, points: ArrayLike, time: float) -> np.ndarray:
        """Return the velocity in m/s, a central difference of the placed points."""
        array = _points(points)
        step = 1.0e-6 / self.frequency
        return (self._placed(array, time + step) - self._placed(array, time - step)) / (2.0 * step)


@dataclass(frozen=True, slots=True)
class FunctionDeformation(DeformationMotion):
    """Deformation given by two functions of the body points and time.

    Parameters
    ----------
    displacement_function : callable
        ``f(points, time) -> (n, 3)`` displacement in m; zero at the start.
    velocity_function : callable
        ``g(points, time) -> (n, 3)``, the time derivative of ``f`` at fixed
        points, in m/s.

    Notes
    -----
    The restart digest identifies the functions by their qualified names, so a
    changed function body under the same name is not detected.
    """

    displacement_function: Callable[[np.ndarray, float], np.ndarray]
    velocity_function: Callable[[np.ndarray, float], np.ndarray]

    def __post_init__(self) -> None:
        if not callable(self.displacement_function) or not callable(self.velocity_function):
            raise TypeError("FunctionDeformation needs two callables")

    def displacement(self, points: ArrayLike, time: float) -> np.ndarray:
        """Return ``displacement_function(points, time)`` in m."""
        array = _points(points)
        return np.asarray(self.displacement_function(array, float(time)), dtype=np.float64).reshape(
            array.shape
        )

    def velocity(self, points: ArrayLike, time: float) -> np.ndarray:
        """Return ``velocity_function(points, time)`` in m/s."""
        array = _points(points)
        return np.asarray(self.velocity_function(array, float(time)), dtype=np.float64).reshape(
            array.shape
        )
