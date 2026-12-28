"""Amplitude, lift phase and energy balance of a body on a spring."""

import numpy as np
import pytest

from openonda.signals import upward_crossings
from openonda.vibration import cycle_amplitudes, cycle_energy, lift_phase

NATURAL_PERIOD = 7.0
MASS_RATIO = 2.0
DAMPING_RATIO = 0.05
AMPLITUDE = 0.6


def _response():
    """Harmonic motion at 1.2 times the natural frequency, with the lift that drives it."""
    time = np.linspace(0.0, 60.0, 12001)
    natural = 2.0 * np.pi / NATURAL_PERIOD
    omega = 1.2 * natural
    displacement = AMPLITUDE * np.sin(omega * time)
    velocity = AMPLITUDE * omega * np.cos(omega * time)
    mass = MASS_RATIO * np.pi / 2.0
    lift = mass * (
        (natural**2 - omega**2) * displacement + 2.0 * DAMPING_RATIO * natural * velocity
    )
    motion = np.rec.fromarrays(
        (time, displacement, velocity), names="time,displacement_y,velocity_y"
    )
    return motion, np.rec.fromarrays((time, lift), names="time,lift_coefficient"), omega


def test_the_response_of_a_driven_oscillator_is_recovered():
    motion, forces, omega = _response()
    time, displacement = motion["time"], motion["displacement_y"]
    edges = upward_crossings(time, displacement)
    np.testing.assert_allclose(
        cycle_amplitudes(time, displacement, edges), AMPLITUDE, rtol=1e-5, atol=0.0
    )
    phase = lift_phase(time, displacement, forces["lift_coefficient"], omega / (2.0 * np.pi))
    expected = np.degrees(np.arctan2(2.0 * DAMPING_RATIO * 1.2, 1.0 - 1.2**2))
    assert phase == pytest.approx(expected, abs=1e-6)
    energy = cycle_energy(
        motion,
        forces,
        edges,
        natural_period=NATURAL_PERIOD,
        mass_ratio=MASS_RATIO,
        damping_ratio=DAMPING_RATIO,
    )
    # The damper takes 2 pi zeta omega_n omega A^2 of the mass, the largest stored energy is
    # half of omega^2 A^2: their ratio is 4 pi zeta / 1.2
    np.testing.assert_allclose(energy[:, 0], 4.0 * np.pi * DAMPING_RATIO / 1.2, rtol=1e-4)
    np.testing.assert_allclose(energy[:, 1], 0.0, atol=1e-5)
