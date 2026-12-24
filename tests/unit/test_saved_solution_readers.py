"""Matching of saved times, window averages and checks of the saved load histories."""

import h5py
import numpy as np
import pandas as pd
import pytest

from openonda.saved_times import match_saved_times
from openonda.validation import profile_error, time_mean
from openonda.vpm.io.ensemble import (
    field_ensemble,
    mean_standard_error,
    realization_metadata,
    table_ensemble,
)
from openonda.vpm.io.postprocess import (
    accepted_history,
    backup_frames,
    impulse_history,
    loading_window,
    profile_mean,
    saved_frame,
)


def test_match_keeps_only_common_times():
    match = match_saved_times([0.0, 0.1, 0.2, 0.3], [0.1 + 1e-13, 0.3], [0.05, 0.1, 0.3])
    assert match.times == (0.1, 0.3)
    assert match.indices == ((1, 3), (0, 1), (1, 2))
    assert match_saved_times([0.0], [1.0]).indices == ((), ())


@pytest.mark.parametrize("times", [[0.0, 0.0], [0.2, 0.1], [0.0, float("nan")], [-1.0]])
def test_match_rejects_invalid_times(times):
    with pytest.raises(ValueError, match="Saved times"):
        match_saved_times(times)


def test_time_mean_of_a_linear_history_is_exact():
    times = np.array([0.0, 0.3, 1.0, 1.7, 2.0])
    values = np.stack((times, 3.0 - 2.0 * times), axis=1)
    np.testing.assert_allclose(time_mean(times, values, 0.4, 1.8), [1.1, 0.8], rtol=1e-14)
    with pytest.raises(ValueError, match="cover"):
        time_mean(times, values, 0.4, 2.1)


def test_profile_error_uses_the_floor_for_small_references():
    assert profile_error([1.1, 0.01], [1.0, 0.0], 0.1) == pytest.approx(0.1)
    assert np.isnan(profile_error([np.nan], [1.0], 0.1))


def test_saved_frame_defaults_to_the_last():
    frames = [(1.0, "b"), (0.0, "a")]
    assert saved_frame(frames) == (1.0, "b")
    assert saved_frame(frames, 0.0) == (0.0, "a")
    with pytest.raises(ValueError, match="requested time"):
        saved_frame(frames, 0.5)


def test_history_is_cut_at_the_last_completed_step():
    metadata = {
        "state": {"time": 0.2},
        "configuration": {"numerics": {"time_step_size": 0.1}},
    }
    data = pd.DataFrame({"time": [0.0, 0.1, 0.2, 0.3], "value": range(4)})
    with pytest.warns(UserWarning, match="last completed step"):
        assert list(accepted_history(data, metadata)["value"]) == [0, 1, 2]


def test_backup_frames_follow_the_clock(tmp_path):
    backups = tmp_path / "vpm"
    backups.mkdir()
    for step in (1, 2):
        with h5py.File(backups / f"vpm_{step:06d}.h5", "w") as archive:
            solver = archive.create_group("solver")
            solver.attrs["step"], solver.attrs["time"] = step, 0.1 * step
    assert [time for time, _ in backup_frames(tmp_path)] == [0.1, 0.2]


def _load_histories(times, panels=2):
    span = pd.DataFrame(
        [(time, station) for time in times for station in range(3)], columns=["time", "station_id"]
    )
    chord = pd.DataFrame(
        [(t, s, panel) for t in times for s in range(3) for panel in range(panels)],
        columns=["time", "station_id", "chord_index"],
    )
    return span, chord


def test_loading_window_keeps_the_sample_before_its_start():
    span, chord = _load_histories(np.arange(6) * 0.1)
    span_window, chord_window, start, end = loading_window(
        span, chord, duration=0.25, expected_cadence=0.1, expected_chord_panels=(0, 1)
    )
    assert (start, end) == pytest.approx((0.25, 0.5))
    assert span_window.time.min() == pytest.approx(0.2)
    assert len(chord_window) == 2 * len(span_window)


def test_loading_window_rejects_missing_panels_and_gaps():
    span, chord = _load_histories([0.0, 0.1, 0.4])
    with pytest.raises(ValueError, match="gap"):
        loading_window(span, chord, duration=0.2, expected_cadence=0.1)
    with pytest.raises(ValueError, match="missing chordwise panels"):
        loading_window(span, chord.drop(index=3), duration=0.2)


def test_impulse_history_closes_for_a_constant_force():
    times = np.arange(11) * 0.1
    force = pd.DataFrame({"time": times})
    flow = pd.DataFrame({"time": times[::2]})
    for axis, value in zip("xyz", (1.0, -2.0, 0.5), strict=True):
        force[f"force_{axis}"] = value
        force[f"unsteady_force_{axis}"] = 0.25 * value
        flow[f"coupled_linear_impulse_{axis}"] = -value * flow["time"] / 2.0
        flow[f"pedrizzetti_cumulative_linear_impulse_transfer_{axis}"] = 0.0
    window, loads, fluid, relaxation = impulse_history(
        force,
        flow,
        density=2.0,
        time_step_size=0.1,
        flow_interval_steps=2,
        start_time=0.2,
        end_time=1.0,
    )
    np.testing.assert_allclose(window, times[2::2])
    np.testing.assert_allclose(loads, fluid, atol=1e-13)
    assert not relaxation.any()


def test_profile_mean_sorts_the_points():
    data = pd.DataFrame(
        {"time": [0, 0, 1, 1], "x": [1.0, 0.0, 0.0, 1.0], "u": [2.0, 4.0, 6.0, 0.0]}
    )
    positions, means = profile_mean(data, 0.0, 1.0, coordinates=["x"], fields=["u"])
    np.testing.assert_allclose(positions[:, 0], [0.0, 1.0])
    np.testing.assert_allclose(means[:, 0], [5.0, 1.0])


def test_ensemble_statistics():
    frames = [pd.DataFrame({"time": [0.0, 0.1], "energy": [1.0, value]}) for value in (2.0, 4.0)]
    clock, stacks = table_ensemble(frames)
    mean, error = mean_standard_error(stacks["energy"])
    np.testing.assert_allclose(clock["time"], [0.0, 0.1])
    np.testing.assert_allclose(mean, [1.0, 3.0])
    np.testing.assert_allclose(error, [0.0, 1.0])


def _run_record(name, seed, *, viscosity=0.01, step=20, compute_device="cpu"):
    """Return the part of the metadata of a run that an ensemble reads."""
    return {
        "schema_version": 3,
        "solver": "vpm",
        "case_name": name,
        "configuration": {
            "numerics": {
                "random_seed": seed,
                "compute_device": compute_device,
                "time_step_size": 0.1,
                "viscous": {"kinematic_viscosity": viscosity},
            },
            "initial_conditions": [],
        },
        "state": {"initial_step": 0, "initial_time": 0.0, "step": step, "time": 0.1 * step},
    }


def test_realizations_differ_only_in_name_seed_and_device():
    records = [_run_record("a", 1), _run_record("b", 2, compute_device="cuda")]
    assert realization_metadata(records) == tuple(records)


@pytest.mark.parametrize(
    ("other", "message"),
    [
        (_run_record("a", 2), "different names"),
        (_run_record("b", 1), "random seeds"),
        (_run_record("b", 2, viscosity=0.02), "different settings"),
        (_run_record("b", 2, step=19), "different times"),
    ],
)
def test_runs_that_are_no_realizations_of_one_case_are_refused(other, message):
    with pytest.raises(ValueError, match=message):
        realization_metadata([_run_record("a", 1), other])


def test_field_ensemble_stacks_the_runs():
    x = np.linspace(0.0, 1.0, 4)
    records = [
        {"step": 5, "time": 0.5, "x": x, "speed": run * x, "velocity": np.full((4, 3), run)}
        for run in (1.0, 2.0, 3.0)
    ]
    result = field_ensemble(records, coordinates=["x"], fields=["speed", "velocity"])
    assert (result["step"], result["time"]) == (5, 0.5)
    assert result["speed"].shape == (3, 4) and result["velocity"].shape == (3, 4, 3)
    mean, error = mean_standard_error(result["speed"])
    assert mean == pytest.approx(2.0 * x)
    assert error == pytest.approx(x / np.sqrt(3.0))

    shifted = {**records[1], "x": x + 0.1}
    with pytest.raises(ValueError, match="sample points"):
        field_ensemble([records[0], shifted], coordinates=["x"], fields=["speed"])
    later = {**records[1], "step": 6, "time": 0.6}
    with pytest.raises(ValueError, match="different times"):
        field_ensemble([records[0], later], coordinates=["x"], fields=["speed"])
