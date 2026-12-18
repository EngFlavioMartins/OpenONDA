"""Damping schedule of the elastic mount: exact free decay, restart digest and restart state."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openonda.core.digest import configuration_digest
from openonda.fvm.motion import ElasticMount, MeshMotion
from openonda.fvm.motion.elastic import MountedBody
from openonda.fvm.motion.mesh_motion import mesh_motion_to_dict

MASS = 2.0  # kg
STIFFNESS = 1.6  # N/m
STEP = 0.0025  # s
Y_AXIS = ((0.0, 1.0, 0.0),)


def _mount(**options) -> ElasticMount:
    return ElasticMount(
        mass=MASS, stiffness=STIFFNESS, directions=Y_AXIS, initial_displacement=(1.0,), **options
    )


def _advance(body: MountedBody, steps: int, force=lambda time: 0.0) -> None:
    for _ in range(steps):
        time = body.time + STEP
        body.accept(time, np.array([0.0, force(time), 0.0]))


def _energy(body: MountedBody) -> float:
    return 0.5 * MASS * body.velocity[0] ** 2 + 0.5 * STIFFNESS * body.displacement[0] ** 2


def test_window_damping_is_a_ratio_of_critical_damping():
    mount = _mount(damping=0.1, damping_schedule=[(1.0, 2.0, 0.05), (1.5, 3.0, 0.02)])
    critical = 2.0 * math.sqrt(STIFFNESS * MASS)
    np.testing.assert_allclose(mount.damping_at(0.5), [0.1])
    np.testing.assert_allclose(mount.damping_at(1.0), [0.1 + 0.05 * critical])
    np.testing.assert_allclose(mount.damping_at(1.7), [0.1 + 0.07 * critical])
    np.testing.assert_allclose(mount.damping_at(2.0), [0.1 + 0.02 * critical])
    np.testing.assert_allclose(mount.damping_at(3.0), [0.1])


def test_free_decay_inside_a_window_is_exact():
    ratio = 0.05
    body = MountedBody(_mount(damping_schedule=[(0.0, 100.0, ratio)]), 0.0)
    steps = 800
    _advance(body, steps)
    omega = math.sqrt(STIFFNESS / MASS)
    omega_damped = omega * math.sqrt(1.0 - ratio**2)
    time = steps * STEP
    decay = math.exp(-ratio * omega * time)
    expected = decay * (
        math.cos(omega_damped * time) + ratio * omega / omega_damped * math.sin(omega_damped * time)
    )
    assert body.displacement[0] == pytest.approx(expected, abs=1.0e-12)


def test_energy_is_kept_after_the_window_ends():
    end = 1599.5 * STEP
    body = MountedBody(_mount(damping_schedule=[(0.0, end, 0.05)]), 0.0)
    _advance(body, 1600)
    kept = _energy(body)
    assert kept < 0.8 * _energy(MountedBody(_mount(), 0.0))
    _advance(body, 1200)
    assert _energy(body) == pytest.approx(kept, rel=1.0e-12)


def test_restart_continues_the_trajectory_with_the_schedule():
    mount = _mount(added_mass=1.5, damping_schedule=[(0.5, 1.5, 0.04)], initial_velocity=(0.1,))
    force = lambda time: 0.3 * math.sin(2.0 * time)  # noqa: E731
    whole = MountedBody(mount, 0.0)
    _advance(whole, 400, force)
    first = MountedBody(mount, 0.0)
    _advance(first, 150, force)
    second = MountedBody(mount, 0.0)
    second.restore(first.time, first.state_arrays())
    _advance(second, 250, force)
    np.testing.assert_array_equal(second.displacement, whole.displacement)
    np.testing.assert_array_equal(second.velocity, whole.velocity)


def test_schedule_stays_out_of_the_restart_digest():
    plain = MeshMotion(_mount(damping=0.1))
    scheduled = MeshMotion(_mount(damping=0.1, damping_schedule=[(1.0, 2.0, 0.05)]))
    assert mesh_motion_to_dict(plain) == mesh_motion_to_dict(scheduled)
    assert configuration_digest(mesh_motion_to_dict(plain)) == configuration_digest(
        mesh_motion_to_dict(scheduled)
    )
    assert mesh_motion_to_dict(plain) != mesh_motion_to_dict(MeshMotion(_mount(damping=0.2)))


@pytest.mark.parametrize(
    "window",
    [(2.0, 1.0, 0.05), (1.0, 1.0, 0.05), (0.0, 1.0, -0.01), (0.0, 1.0), (0.0, math.inf, 0.1)],
)
def test_invalid_windows_are_refused(window):
    with pytest.raises(ValueError, match="damping_schedule"):
        _mount(damping_schedule=[window])
