"""Periods of sampled signals."""

import numpy as np
import pytest

from openonda.signals import upward_crossings


def test_crossings_give_the_period_of_a_signal_about_its_mean():
    period = 5.47  # s
    time = np.linspace(0.0, 4.0 * period, 401)
    crossings = upward_crossings(time, 1.5 + 0.3 * np.sin(2.0 * np.pi * (time / period - 0.25)))
    assert np.diff(crossings) == pytest.approx(period, rel=1e-4)
    assert crossings[0] == pytest.approx(0.25 * period, rel=1e-2)


def test_a_signal_that_only_falls_has_no_crossing():
    assert len(upward_crossings(np.arange(5.0), -np.arange(5.0))) == 0
