"""Interface measures and cost from the records of a coupled run."""

import json

import numpy as np
import pytest

from openonda.coupler.postprocess import (
    SIDES,
    coupled_wall_time,
    fvm_wall_time,
    interface_measures,
    read_forces,
    read_records,
    write_summary,
)


def _record(time: float, mismatch: float, ratio: float) -> dict:
    return {
        "time": time,
        "fvm_boundary_data": {
            **{f"rms_velocity_mismatch_{side}": mismatch for side in SIDES},
            "maximum_velocity_mismatch": 10.0 * mismatch,
        },
        "transfer": {
            "fvm_budget_relative_error": 0.1 * mismatch,
            "fvm_budget_wall_circulation_ratio": ratio,
        },
        "coupling_iteration": {"iterations": 2},
        "timing_seconds": {"vpm": 1.0, "fvm": 3.0, "evolution_total": 4.0},
    }


def test_the_window_leaves_out_the_start_but_not_from_the_largest_values():
    records = [_record(0.5, 0.4, 3.0), _record(1.0, 0.03, 0.9), _record(1.5, 0.04, 1.1)]
    measures = interface_measures(records, 1.0, 1.5, speed=2.0)
    assert measures["mismatch_rms_x+"] == pytest.approx(0.5 * np.sqrt((0.03**2 + 0.04**2) / 2))
    assert measures["mismatch_maximum"] == pytest.approx(2.0)
    assert measures["budget_error_max"] == pytest.approx(0.04)
    assert (measures["wall_ratio_min"], measures["wall_ratio_max"]) == (0.9, 1.1)
    assert measures["iterations_mean"] == 2.0
    assert coupled_wall_time(records) == pytest.approx(12.0 / 1.5)


def test_an_unfinished_line_is_left_out(tmp_path):
    path = tmp_path / "performance.jsonl"
    rows = [{"schema": "x"}, {"time": 0.5, "step_seconds": {"max": 2.0}}]
    path.write_text("\n".join(map(json.dumps, rows)) + '\n{"time": 1.0, "step_se')
    assert read_records(path) == rows
    assert fvm_wall_time(rows) == 4.0
    assert np.isnan(fvm_wall_time(read_records(tmp_path / "missing.jsonl")))


def test_a_force_history_needs_two_rows(tmp_path):
    path = tmp_path / "forces_history.csv"
    assert read_forces(path) is None
    path.write_text("time,drag_coefficient\n0.1,1.5\n")
    assert read_forces(path) is None
    path.write_text("time,drag_coefficient\n0.1,1.5\n0.2,1.25\n")
    np.testing.assert_array_equal(read_forces(path)["drag_coefficient"], [1.5, 1.25])


def test_the_summary_is_a_table_of_names_and_values(tmp_path):
    path = write_summary(tmp_path / "samples/summary.csv", {"drag_mean": 1.0 / 3.0, "count": 4})
    assert path.read_text().split() == ["quantity,value", "drag_mean,0.333333", "count,4"]
