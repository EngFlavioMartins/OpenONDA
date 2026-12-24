"""Flat wing surfaces of the vortex lattice: corners, reference values and the saved file."""

import numpy as np
import pytest

from openonda.vpm.vlm.geometry import load_surface, save_surface, trapezoidal_wing

SWEEP = 30.0  # degrees


def _wing(angle_of_attack_degrees: float = 0.0):
    return trapezoidal_wing(
        "wing",
        root_chord=2.0,
        tip_chord=1.0,
        half_span=3.0,
        n_chordwise_panels=4,
        n_spanwise_panels=6,
        sweep_degrees=SWEEP,
        angle_of_attack_degrees=angle_of_attack_degrees,
    )


def test_the_corners_follow_from_the_chords_the_span_and_the_sweep():
    corners = _wing().wings["main_wing"].segments["segment_0"].vertex_position
    tip = 3.0 * np.tan(np.radians(SWEEP))
    np.testing.assert_allclose(corners["a"], (0.0, 0.0, 0.0))
    np.testing.assert_allclose(corners["b"], (tip, 3.0, 0.0))
    np.testing.assert_allclose(corners["c"], (tip + 1.0, 3.0, 0.0))
    np.testing.assert_allclose(corners["d"], (2.0, 0.0, 0.0))


def test_a_positive_angle_of_attack_lowers_the_trailing_edge():
    corners = _wing(10.0).wings["main_wing"].segments["segment_0"].vertex_position
    angle = np.radians(10.0)
    np.testing.assert_allclose(corners["d"], (2.0 * np.cos(angle), 0.0, -2.0 * np.sin(angle)))


def test_the_reference_values_and_the_saved_file(tmp_path):
    wing = _wing()
    assert wing.refs["area"] == pytest.approx(9.0)  # both halves
    assert wing.refs["span"] == pytest.approx(6.0)
    path = tmp_path / "wing.json"
    save_surface(wing, path)
    first = path.read_bytes()
    save_surface(load_surface(path), path)
    assert path.read_bytes() == first
