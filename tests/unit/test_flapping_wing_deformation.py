"""Properties of the flapping-wing deformation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openonda.core.deformation import FlappingWingDeformation

FREQUENCY = 4.0
AMPLITUDE = math.radians(30.0)
OFFSET = 0.2
HEIGHT = 0.05
SPAN = 1.0


def _wing(**overrides) -> FlappingWingDeformation:
    settings = {
        "frequency": FREQUENCY,
        "flap_amplitude": AMPLITUDE,
        "hinge_offset": OFFSET,
        "hinge_height": HEIGHT,
        "span": SPAN,
        "root_width": 0.1,
        "ramp_time": 0.25,
    }
    settings.update(overrides)
    return FlappingWingDeformation(**settings)


def _points() -> np.ndarray:
    rng = np.random.default_rng(5)
    points = rng.uniform(-1.5, 1.5, size=(60, 3))
    points[:, 1] *= 1.2
    return points


def test_still_at_time_zero():
    wing = _wing(fold=0.3, twist_amplitude=0.4)
    assert np.max(np.abs(wing.displacement(_points(), 0.0))) < 1e-15
    assert np.max(np.abs(wing.velocity(_points(), 0.0))) < 1e-5


def test_body_between_the_hinges_stays_at_rest():
    wing = _wing(fold=0.3, twist_amplitude=0.4)
    points = _points()
    points[:, 1] = np.linspace(-OFFSET, OFFSET, len(points))
    for time in (0.31, 0.43, 0.6):
        assert np.max(np.abs(wing.displacement(points, time))) < 1e-14
        assert np.max(np.abs(wing.velocity(points, time))) < 1e-6


def test_wings_mirror_each_other():
    wing = _wing(fold=0.3, twist_amplitude=0.4, flap_phase=0.7)
    points = _points()
    mirrored = points * np.array([1.0, -1.0, 1.0])
    right = wing.displacement(points, 0.47)
    left = wing.displacement(mirrored, 0.47)
    assert np.allclose(left, right * np.array([1.0, -1.0, 1.0]), atol=1e-14)


def test_pure_flap_turns_the_outer_wing_rigidly_about_the_hinge():
    wing = _wing(flap_phase=0.3)
    points = _points()
    points = points[np.abs(points[:, 1]) > OFFSET + 0.1]
    hinge = np.array([0.0, OFFSET, HEIGHT])
    side = np.sign(points[:, 1])
    moved = points + wing.displacement(points, 0.61)
    for before, after, sign in zip(points, moved, side, strict=True):
        pivot = hinge * np.array([1.0, sign, 1.0])
        assert np.linalg.norm(after - pivot) == pytest.approx(np.linalg.norm(before - pivot))
        assert after[0] == pytest.approx(before[0])


def test_flap_angle_of_the_tip():
    wing = _wing()
    time = 0.25 + 1.0 / (4.0 * FREQUENCY)
    tip = np.array([[0.1, OFFSET + SPAN, HEIGHT]])
    moved = tip + wing.displacement(tip, time)
    assert moved[0, 2] - HEIGHT == pytest.approx(SPAN * math.sin(AMPLITUDE), rel=1e-12)
    assert moved[0, 1] - OFFSET == pytest.approx(SPAN * math.cos(AMPLITUDE), rel=1e-12)


def test_velocity_is_the_time_derivative_of_the_displacement():
    wing = _wing(
        fold=0.4,
        twist_amplitude=0.5,
        fold_phase=0.9,
        twist_phase=-0.6,
        flap_phase=0.2,
        pitch_axis=(0.1, 0.2, 0.0),
    )
    points = _points()
    step = 1.0e-5
    for time in (0.1, 0.29, 0.52):
        reference = (
            wing.displacement(points, time + step) - wing.displacement(points, time - step)
        ) / (2.0 * step)
        assert np.allclose(wing.velocity(points, time), reference, atol=1e-5, rtol=1e-5)


def test_fold_draws_the_tip_inwards():
    wing = _wing(fold=0.4, fold_phase=0.0, flap_amplitude=0.0)
    tip = np.array([[0.0, OFFSET + SPAN, HEIGHT]])
    time = 0.5
    assert wing.displacement(tip, time)[0, 1] == pytest.approx(-0.4 * SPAN, rel=1e-12)
    half = 0.5 / FREQUENCY
    assert abs(wing.displacement(tip, time + half)[0, 1]) < 1e-12


def test_invalid_settings_are_refused():
    with pytest.raises(ValueError):
        _wing(fold=0.7)
    with pytest.raises(ValueError):
        _wing(fold_start=1.0)
    with pytest.raises(ValueError):
        _wing(span=0.0)
