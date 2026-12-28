"""Sample histories and the periods of sampled signals."""

import numpy as np
import pytest

from openonda.signals import read_history, upward_crossings


def test_crossings_give_the_period_of_a_signal_about_its_mean():
    period = 5.47  # s
    time = np.linspace(0.0, 4.0 * period, 401)
    crossings = upward_crossings(time, 1.5 + 0.3 * np.sin(2.0 * np.pi * (time / period - 0.25)))
    assert np.diff(crossings) == pytest.approx(period, rel=1e-4)
    assert crossings[0] == pytest.approx(0.25 * period, rel=1e-2)


def test_a_signal_that_only_falls_has_no_crossing():
    assert len(upward_crossings(np.arange(5.0), -np.arange(5.0))) == 0


def test_a_start_up_does_not_shift_the_mean_or_add_crossings():
    period = 2.0  # s
    time = np.linspace(0.0, 10.0 * period, 1001)
    signal = np.sin(2.0 * np.pi * time / period) + 5.0 * (time < 4.0 * period)
    crossings = upward_crossings(time, signal, start=4.0 * period)
    assert np.diff(crossings) == pytest.approx(period, rel=1e-3)
    assert crossings[0] >= 4.0 * period - 0.02
    assert len(upward_crossings(time, signal, start=11.0 * period)) == 0


def test_a_history_with_one_row_reads(tmp_path):
    path = tmp_path / "forces_history.csv"
    path.write_text("time,patch,drag_coefficient\n0.0,a,1.0\n")
    assert read_history(path)["time"].tolist() == [0.0]


def test_a_history_keeps_the_later_row_of_a_repeated_time(tmp_path):
    path = tmp_path / "forces_history.csv"
    path.write_text("time,patch,drag_coefficient\n0.0,a,1.0\n0.1,a,2.0\n0.1,a,3.0\n")
    forces = read_history(path)
    assert forces["time"].tolist() == [0.0, 0.1]
    assert forces["drag_coefficient"].tolist() == [1.0, 3.0]


def test_a_history_of_several_patches_is_read_for_one_of_them(tmp_path):
    path = tmp_path / "forces_history.csv"
    path.write_text("time,patch,power\n0.0,a,1.0\n0.0,a/fin,2.0\n0.1,a,3.0\n0.1,a/fin,4.0\n")
    assert read_history(path, patch="a")["power"].tolist() == [1.0, 3.0]
    assert read_history(path, patch="a/fin")["power"].tolist() == [2.0, 4.0]
