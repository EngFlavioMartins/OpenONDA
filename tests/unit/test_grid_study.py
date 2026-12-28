"""Grid-convergence report of FVM runs."""

import csv
import json
import types

import numpy as np
import pytest

from openonda import fvm

SPACINGS = (0.4, 0.2, 0.1)
ORDER = 2.0
FREQUENCY = 0.5


def _write_run(root, name, spacing, end_time=20.0):
    """Write samples whose drag converges to 1 and whose profile converges to a parabola."""
    directory = root / name
    directory.mkdir(parents=True)
    run = {
        "case": name,
        "cell_size": spacing,
        "cell_count": round(1.0 / spacing**3),
        "end_time": end_time,
        "profiles": ["wake"],
    }
    (directory / "grid_run.json").write_text(json.dumps(run))
    time = np.linspace(0.0, end_time, 401)
    lift = np.sin(2.0 * np.pi * FREQUENCY * time)
    drag = np.full_like(time, 1.0 + 3.0 * spacing**ORDER)
    # An earlier attempt of the run, with other values, stands above it in the table.
    rows = [(value, 9.0, 9.0, 9.0) for value in time[:50]]
    rows += zip(time, drag, lift, np.zeros_like(time), strict=True)
    with (directory / "forces_history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time", "drag_coefficient", "lift_coefficient", "side_force_coefficient"))
        writer.writerows(rows)
    along = np.linspace(0.0, 1.0, round(2.0 / spacing) + 1)
    with (directory / "wake.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time", "position_x", "position_y", "position_z", "velocity_x"))
        for moment in (12.0, 16.0):
            writer.writerows((moment, 2.0, y, 0.0, 1.0 + spacing) for y in along)


@pytest.fixture
def samples(tmp_path):
    for index, spacing in enumerate(SPACINGS):
        _write_run(tmp_path / "samples", f"grid_{index}", spacing)
    return tmp_path / "samples"


def test_report_recovers_the_order_and_the_limit_of_the_drag(samples, tmp_path):
    report = fvm.analyse_grid_study(samples, tmp_path / "report")
    drag = report["convergence"]["mean_drag"]
    assert drag["monotone"] is True
    assert drag["observed_order"] == pytest.approx(ORDER)
    assert drag["richardson_extrapolated"] == pytest.approx(1.0)
    assert drag["fine_grid_gci"] == pytest.approx(1.25 * 0.03)
    assert report["grids"][0]["forces"]["lift_frequency"] == pytest.approx(FREQUENCY, rel=0.1)
    assert report["grids"][0]["forces"]["rms_lift"] == pytest.approx(0.5**0.5, rel=1.0e-2)
    assert report["profiles"]["wake"] == {
        "coarse_to_fine_l2": pytest.approx(0.3 / 1.1),
        "medium_to_fine_l2": pytest.approx(0.1 / 1.1),
    }
    names = {path.name for path in (tmp_path / "report").iterdir()}
    assert names == {f"grid_study.{kind}" for kind in ("json", "csv", "md", "png")}
    assert json.loads((tmp_path / "report" / "grid_study.json").read_text()) == report


def test_values_that_do_not_converge_have_no_order(samples, tmp_path):
    report = fvm.analyse_grid_study(samples, tmp_path / "report")
    side = report["convergence"]["rms_side"]
    assert (side["monotone"], side["observed_order"], side["fine_grid_gci"]) == (False, None, None)


def test_study_needs_three_runs_and_complete_samples(samples, tmp_path):
    (samples / "grid_2" / "wake.csv").write_text("time,position_x\n12.0,0.0\n")
    with pytest.raises(ValueError, match="has no column position_y, position_z, velocity_x"):
        fvm.analyse_grid_study(samples, tmp_path / "report")
    (samples / "grid_2" / "grid_run.json").unlink()
    with pytest.raises(ValueError, match="at least three"):
        fvm.analyse_grid_study(samples, tmp_path / "report")


def test_completed_run_joins_the_study_of_its_neighbours(samples, tmp_path):
    (samples / "grid_2" / "grid_run.json").unlink()
    solver = types.SimpleNamespace(
        flush_output=lambda: None,
        n_owned_cells=1000,
        parallel=types.SimpleNamespace(is_partitioned=False, is_root=True, comm=None),
        samples_dir=samples / "grid_2",
        solution_dir=tmp_path / "solution" / "grid_2",
        case=types.SimpleNamespace(name="grid_2"),
        time=20.0,
    )
    report = fvm.update_grid_study(solver, 0.1, profiles=("wake",))
    assert [grid["cell_count"] for grid in report["grids"]] == [16, 125, 1000]
    assert (tmp_path / "solution" / "grid_study.md").is_file()
