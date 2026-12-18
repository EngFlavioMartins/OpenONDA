"""Elastically mounted body: a rigid mesh driven by the fluid force on its walls.

The body translates on linear springs and dampers along chosen directions,

``m x'' + b x' + k x = F . d``

for each direction ``d``, with ``F`` the pressure and viscous force on the
mounted wall patches. The equation is integrated exactly over every interval
with the force held at its value at the last accepted FVM state (a staggered
scheme, first order in the force), so the increments over the FVM substeps of
a coupling interval compose to the increment over the whole interval.

The fluid force holds the added-mass reaction ``-m_a x''``. Lagged by one step,
it reverses and amplifies the acceleration of a light body: the staggered
scheme multiplies the acceleration by ``-m_a/m`` per step and diverges once
the added mass of the discrete flow exceeds the body mass. An estimate ``m_e``
of the added mass moves that reaction to the implicit side,

``(m + m_e) x'' + b x' + k x = F . d + m_e a``,

with ``a`` the body acceleration at the last accepted state. The two ``m_e``
terms cancel to first order in the step, and the factor per step becomes
``(m_e - m_a) / (m + m_e)``, below one in magnitude for any ``m_e >= (m_a - m) / 2``.

:class:`ElasticMount` is the immutable configuration, passed as the
``kinematics`` of :class:`~openonda.fvm.motion.MeshMotion`. The solver holds
the structural state in a :class:`MountedBody`, one per solver, which the
restart files save and restore.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.linalg import expm

from openonda.core.kinematics import RigidMotion, finite_vector

__all__ = ["ElasticMount", "MountedBody"]


def _per_direction(name: str, value: float | Sequence[float], n: int, *, minimum: float) -> tuple:
    """Return one finite coefficient per direction, all at least ``minimum``."""
    values = np.atleast_1d(np.asarray(value, dtype=np.float64))
    if values.shape == (1,):
        values = np.repeat(values, n)
    if values.shape != (n,) or not np.all(np.isfinite(values)) or np.any(values < minimum):
        raise ValueError(
            f"ElasticMount.{name} must be one finite value, or one per direction, >= {minimum}"
        )
    return tuple(float(item) for item in values)


@dataclass(frozen=True, slots=True)
class ElasticMount(RigidMotion):
    """Linear spring-damper mount of a rigid body, driven by the fluid force on its walls.

    Parameters
    ----------
    mass : float
        Positive body mass in kg (per modelled span for a planar case).
    stiffness : float or sequence of float
        Positive spring stiffness in N/m, one value or one per direction.
    damping : float or sequence of float, default=0
        Non-negative damping coefficient in N*s/m, one value or one per direction.
    directions : sequence of array-like, default=((1, 0, 0), (0, 1, 0))
        Orthogonal unit directions of the translational degrees of freedom; the
        body cannot move in any other direction.
    patch_names : sequence of str or None, default=None
        Wall patches whose force drives the body; ``None`` selects all walls.
    rotation_centre : array-like, shape (3,), default=(0, 0, 0)
        Reference point of the body in m; it translates with the body.
    initial_displacement, initial_velocity : sequence of float or None
        Spring extension in m and body velocity in m/s along the directions at
        the start. The mesh as constructed is the start configuration, so the
        spring equilibrium lies at ``-initial_displacement`` from it.
    added_mass : float or sequence of float, default=0
        Estimate in kg of the added mass along each direction, one value or one
        per direction, which stabilises the staggered force of a light body
        (see the module notes); the ideal value of a circular cylinder is
        ``rho pi D^2 L / 4``. Zero integrates the plain staggered equation.
    damping_schedule : sequence of (float, float, float), default=()
        Extra damping in time windows, each entry ``(start, end, ratio)`` with
        times in s and ``ratio`` the damping ratio ``b / (2 sqrt(k m))`` added
        to every direction for ``start <= t < end``. Overlapping windows add.
        The damping at the accepted time holds until the next accepted state.
        The schedule is not part of the restart digest, so a run continued
        from a backup may set or change it.

    Notes
    -----
    ``ElasticMount`` itself is a prescribed motion only in the trivial sense:
    its own velocity and increments give the free response from the initial
    state without any fluid force, with the constant ``damping``. The FVM
    solver replaces it by a :class:`MountedBody`, which carries the forced
    response.
    """

    mass: float
    stiffness: float | tuple[float, ...]
    damping: float | tuple[float, ...] = 0.0
    directions: tuple[tuple[float, float, float], ...] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    patch_names: tuple[str, ...] | None = None
    rotation_centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    initial_displacement: tuple[float, ...] | None = None
    initial_velocity: tuple[float, ...] | None = None
    added_mass: float | tuple[float, ...] = 0.0
    damping_schedule: tuple[tuple[float, float, float], ...] = field(
        default=(), metadata={"restart": False}
    )

    def __post_init__(self) -> None:
        mass = float(self.mass)
        if isinstance(self.mass, bool) or not math.isfinite(mass) or mass <= 0.0:
            raise ValueError("ElasticMount.mass must be finite and positive")
        object.__setattr__(self, "mass", mass)
        directions = tuple(
            finite_vector("ElasticMount.directions", item, unit=True)
            for item in np.atleast_2d(np.asarray(self.directions, dtype=np.float64))
        )
        if not 1 <= len(directions) <= 3:
            raise ValueError("ElasticMount.directions must hold one to three directions")
        matrix = np.array(directions)
        if not np.allclose(matrix @ matrix.T, np.eye(len(directions)), atol=1.0e-12):
            raise ValueError("ElasticMount.directions must be mutually orthogonal")
        object.__setattr__(self, "directions", directions)
        n = len(directions)
        object.__setattr__(
            self, "stiffness", _per_direction("stiffness", self.stiffness, n, minimum=0.0)
        )
        if any(value <= 0.0 for value in self.stiffness):
            raise ValueError("ElasticMount.stiffness must be positive")
        object.__setattr__(self, "damping", _per_direction("damping", self.damping, n, minimum=0.0))
        object.__setattr__(
            self, "added_mass", _per_direction("added_mass", self.added_mass, n, minimum=0.0)
        )
        windows = tuple(tuple(float(value) for value in window) for window in self.damping_schedule)
        if any(
            len(window) != 3
            or not all(math.isfinite(value) for value in window)
            or window[0] >= window[1]
            or window[2] < 0.0
            for window in windows
        ):
            raise ValueError(
                "ElasticMount.damping_schedule entries must be finite (start, end, ratio) "
                "with start < end and ratio >= 0"
            )
        object.__setattr__(self, "damping_schedule", windows)
        if self.patch_names is not None:
            names = tuple(self.patch_names)
            if not names or not all(isinstance(name, str) and name for name in names):
                raise ValueError("ElasticMount.patch_names must be None or non-empty patch names")
            object.__setattr__(self, "patch_names", names)
        object.__setattr__(
            self,
            "rotation_centre",
            finite_vector("ElasticMount.rotation_centre", self.rotation_centre),
        )
        for name in ("initial_displacement", "initial_velocity"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _per_direction(name, value, n, minimum=-math.inf))

    @property
    def n_degrees_of_freedom(self) -> int:
        """Number of translational degrees of freedom."""
        return len(self.directions)

    def direction_matrix(self) -> np.ndarray:
        """Unit directions as rows, shape ``(n, 3)``."""
        return np.array(self.directions, dtype=np.float64)

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Initial generalized displacement in m and velocity in m/s, shape ``(n,)`` each."""
        n = self.n_degrees_of_freedom
        displacement = (
            np.zeros(n)
            if self.initial_displacement is None
            else np.array(self.initial_displacement)
        )
        velocity = np.zeros(n) if self.initial_velocity is None else np.array(self.initial_velocity)
        return displacement, velocity

    def damping_at(self, time: float) -> np.ndarray:
        """Damping coefficient in N*s/m of each direction at ``time``, schedule included."""
        ratio = sum(window[2] for window in self.damping_schedule if window[0] <= time < window[1])
        critical = 2.0 * np.sqrt(np.array(self.stiffness) * self.mass)
        return np.array(self.damping) + ratio * critical

    def response(
        self,
        elapsed: float,
        displacement: np.ndarray,
        velocity: np.ndarray,
        force: np.ndarray,
        acceleration: np.ndarray | None = None,
        damping: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact state after ``elapsed`` seconds under a constant generalized force.

        Each degree of freedom is the linear system ``s' = A s + g`` with
        ``s = (x, v)``; its solution is ``exp(A t) s0 + A^-1 (exp(A t) - I) g``.
        With the accepted ``acceleration`` the mass is ``m + m_e`` and the force
        ``F + m_e a`` (module notes); without it the body has its own mass alone.
        ``damping`` in N*s/m, one value per direction, defaults to the constant ``damping``.
        """
        n = self.n_degrees_of_freedom
        damping = np.array(self.damping) if damping is None else damping
        if elapsed == 0.0:
            # The accepted state itself, bit for bit, as a restart needs it
            return np.array(displacement, dtype=np.float64), np.array(velocity, dtype=np.float64)
        new_displacement = np.empty(n)
        new_velocity = np.empty(n)
        for i in range(n):
            added = 0.0 if acceleration is None else self.added_mass[i]
            mass = self.mass + added
            load = force[i] + (0.0 if acceleration is None else added * acceleration[i])
            matrix = np.array([[0.0, 1.0], [-self.stiffness[i] / mass, -damping[i] / mass]])
            transition = expm(matrix * float(elapsed))
            forcing = np.array([0.0, load / mass])
            state = transition @ np.array([displacement[i], velocity[i]]) + np.linalg.solve(
                matrix, (transition - np.eye(2)) @ forcing
            )
            new_displacement[i], new_velocity[i] = state
        return new_displacement, new_velocity

    def acceleration(
        self,
        displacement: np.ndarray,
        velocity: np.ndarray,
        force: np.ndarray,
        acceleration: np.ndarray,
        damping: np.ndarray | None = None,
    ) -> np.ndarray:
        """Body acceleration in m/s^2 on the trajectory of :meth:`response` at a state."""
        stiffness, added = (np.array(value) for value in (self.stiffness, self.added_mass))
        damping = np.array(self.damping) if damping is None else damping
        return (force + added * acceleration - damping * velocity - stiffness * displacement) / (
            self.mass + added
        )

    def _free(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        displacement, velocity = self.initial_state()
        return self.response(time, displacement, velocity, np.zeros(self.n_degrees_of_freedom))

    def get_velocity(self, time: float) -> np.ndarray:
        """Velocity in m/s of the free response from the initial state, without fluid force."""
        return self.direction_matrix().T @ self._free(time)[1]

    def get_angular_velocity(self, time: float) -> np.ndarray:
        """Return zero angular velocity in rad/s; the mount does not rotate."""
        return np.zeros(3)

    def increment(self, time: float, time_step_size: float) -> tuple[np.ndarray, np.ndarray]:
        """Displacement of the free response over ``[t, t + dt]``, without fluid force."""
        displacement = self._free(time + time_step_size)[0] - self._free(time)[0]
        return np.eye(3), self.direction_matrix().T @ displacement


class MountedBody(RigidMotion):
    """The structural state of an :class:`ElasticMount` inside one solver.

    The accepted state (time, displacement, velocity, the generalized fluid
    force and the body acceleration at that time) defines the trajectory of
    every later time exactly, so the velocity and increments at any time are pure functions
    of the accepted state and compose over any splitting of an interval.

    Parameters
    ----------
    mount : ElasticMount
        The mount configuration.
    time : float
        Start time in s of the initial state.
    """

    def __init__(self, mount: ElasticMount, time: float) -> None:
        self.mount = mount
        self.rotation_centre = mount.rotation_centre
        self._directions = mount.direction_matrix()
        self.reset(time)

    def reset(self, time: float) -> None:
        """Return to the initial state of the mount at ``time``, without fluid force."""
        self.time = float(time)
        self.displacement, self.velocity = self.mount.initial_state()
        self.force = np.zeros(self.mount.n_degrees_of_freedom)
        self.acceleration = np.zeros(self.mount.n_degrees_of_freedom)

    def response(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Generalized displacement and velocity at ``time`` from the accepted state."""
        return self.mount.response(
            time - self.time,
            self.displacement,
            self.velocity,
            self.force,
            self.acceleration,
            self.mount.damping_at(self.time),
        )

    def get_velocity(self, time: float) -> np.ndarray:
        """Body velocity in m/s at ``time``."""
        return self._directions.T @ self.response(time)[1]

    def get_angular_velocity(self, time: float) -> np.ndarray:
        """Return zero angular velocity in rad/s; the body does not rotate."""
        return np.zeros(3)

    def increment(self, time: float, time_step_size: float) -> tuple[np.ndarray, np.ndarray]:
        """Body displacement over ``[t, t + dt]`` on the trajectory of the accepted state."""
        displacement = self.response(time + time_step_size)[0] - self.response(time)[0]
        return np.eye(3), self._directions.T @ displacement

    def accept(
        self, time: float, fluid_force: np.ndarray, placed_time: float | None = None
    ) -> None:
        """Commit the state at ``time`` with the fluid force in N of that state.

        ``placed_time`` is the time the mesh was placed at for the step, which
        a driver landing on an event time may round differently from the
        accepted ``time``; the state is the response at the placed time, so
        the mesh velocity of the step is kept exactly.
        """
        self.displacement, self.velocity = self.response(
            time if placed_time is None else placed_time
        )
        # The acceleration that ends the step, from the force that drove it
        self.acceleration = self.mount.acceleration(
            self.displacement,
            self.velocity,
            self.force,
            self.acceleration,
            self.mount.damping_at(self.time),
        )
        self.time = float(time)
        self.force = self._directions @ np.asarray(fluid_force, dtype=np.float64).reshape(3)

    def state_arrays(self) -> dict[str, np.ndarray]:
        """Copies of the accepted state arrays, keyed for a restart file."""
        return {
            "mesh_mount_displacement": np.array(self.displacement),
            "mesh_mount_velocity": np.array(self.velocity),
            "mesh_mount_force": np.array(self.force),
            "mesh_mount_acceleration": np.array(self.acceleration),
        }

    def restore(self, time: float, state: dict[str, np.ndarray]) -> None:
        """Place the accepted state at ``time`` from :meth:`state_arrays` data."""
        n = self.mount.n_degrees_of_freedom
        arrays = []
        for name in (
            "mesh_mount_displacement",
            "mesh_mount_velocity",
            "mesh_mount_force",
            "mesh_mount_acceleration",
        ):
            array = np.array(state[name], dtype=np.float64)
            if array.shape != (n,) or not np.all(np.isfinite(array)):
                raise ValueError(f"Restart state {name} must hold {n} finite values")
            arrays.append(array)
        self.time = float(time)
        self.displacement, self.velocity, self.force, self.acceleration = arrays
