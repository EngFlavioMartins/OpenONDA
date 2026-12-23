"""Time steps to events, limits of the solved steps and the course of an FVM run."""

from dataclasses import replace
import json
import types

import numpy as np
import pytest

from openonda import fvm
from openonda.core.errors import NonFiniteSolutionError
from openonda.fvm.core.acceptance import StepAcceptance
from openonda.fvm.core.time_step import next_event_time, step_to_event
from openonda.fvm.diagnostics.step import StepDiagnostics
from openonda.fvm.mesher import box_mesh_3d

STEP = StepDiagnostics(
    step=1,
    time=0.1,
    time_step_size=0.1,
    residuals={"velocity": 1.0e-6, "kinematic_pressure": 1.0e-5},
    outer_correctors=(),
    linear_solves=(),
    max_continuity_error=1.0e-9,
    sum_absolute_continuity_error=1.0e-9,
    net_boundary_volumetric_flux=0.0,
    max_courant_number=0.5,
    min_velocity=(0.0, 0.0, 0.0),
    max_velocity=(1.0, 0.0, 0.0),
    min_kinematic_pressure=0.0,
    max_kinematic_pressure=1.0,
    n_nonfinite_values=0,
    total_kinetic_energy=1.0,
    total_enstrophy=1.0,
    max_velocity_magnitude=1.0,
    min_eddy_viscosity=None,
    max_eddy_viscosity=None,
)


# Limits
def test_step_is_refused_after_enough_steps_above_a_limit():
    limits = fvm.RunAcceptanceLimits(sustained_steps=3, max_courant_number_abort=0.4)
    acceptance = StepAcceptance(limits)
    for _ in range(2):
        acceptance.check(STEP)
        acceptance.accept()
    # A step that is solved again counts once.
    with pytest.raises(fvm.AcceptanceLimitError, match="for 3 consecutive"):
        acceptance.check(STEP)
    acceptance.check(replace(STEP, max_courant_number=0.3))
    acceptance.accept()
    assert acceptance.n_exceeding_steps["max_courant_number"] == 0


def test_counters_of_a_backup_continue():
    limits = fvm.RunAcceptanceLimits(sustained_steps=3, max_courant_number_abort=0.4)
    first, second = StepAcceptance(limits), StepAcceptance(limits)
    for _ in range(2):
        first.check(STEP)
        first.accept()
    second.restore(first.n_exceeding_steps)
    with pytest.raises(fvm.AcceptanceLimitError):
        second.check(STEP)


def test_warning_limits_are_listed_in_the_record():
    limits = fvm.RunAcceptanceLimits(
        max_equation_residual_warning=5.0e-6, max_velocity_magnitude_warning=2.0
    )
    (warning,) = StepAcceptance(limits).check(STEP).warnings
    assert warning == "max_equation_residual=1e-05 exceeds warning threshold 5e-06"


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"n_nonfinite_values": 2}, NonFiniteSolutionError),
        ({"linear_solves": (types.SimpleNamespace(converged=False),)}, RuntimeError),
        ({"min_eddy_viscosity": -1.0e-9}, FloatingPointError),
    ],
)
def test_failed_steps_are_refused_without_limits(change, error):
    with pytest.raises(error):
        StepAcceptance(fvm.RunAcceptanceLimits()).check(replace(STEP, **change))


# Events
def test_next_event_is_the_first_of_the_schedules_and_the_end():
    schedules = [fvm.EveryTime(0.5), fvm.EveryTime(0.3)]
    assert next_event_time(schedules, 0.4, 10.0) == 0.5
    assert next_event_time(schedules, 0.5, 10.0) == pytest.approx(0.6)
    assert next_event_time(schedules, 0.5, 0.55) == 0.55
    assert next_event_time([], 0.5, 0.5) is None


def test_fixed_steps_are_shortened_only_at_an_event():
    assert step_to_event(0.1, 0.0, 0.25, is_adaptive=False) == (0.1, None)
    size, event = step_to_event(0.1, 0.2, 0.25, is_adaptive=False)
    assert (size, event) == (pytest.approx(0.05), 0.25)
    assert step_to_event(0.1, 0.2, None, is_adaptive=False) == (0.1, None)


def test_adaptive_steps_divide_the_time_to_an_event_equally():
    time, sizes = 0.0, []
    event = None
    while event is None:
        size, event = step_to_event(0.1, time, 0.25, is_adaptive=True)
        time, sizes = time + size, [*sizes, size]
    np.testing.assert_allclose(sizes, 0.25 / 3.0)


# Settings
@pytest.mark.parametrize(
    ("linear", "execution", "message"),
    [
        (
            {"linear_solver": "spsolve"},
            {"linear_backend": "petsc", "parallel_mode": "petsc_replicated"},
            "iterative solvers",
        ),
        ({"pressure_nullspace_method": "petsc"}, {}, "requires execution.linear_backend"),
    ],
)
def test_linear_solvers_that_do_not_fit_the_backend_are_refused(
    tmp_path, linear, execution, message
):
    numerics = fvm.Numerics(
        linear=fvm.LinearSolverConfig(**linear), execution=fvm.ComputeConfig(**execution)
    )
    with pytest.raises(ValueError, match=message):
        fvm.FVMSolver(_case(tmp_path, numerics=numerics))


# Runs
def _case(directory, **changes) -> fvm.FVMCase:
    boundary = fvm.BoundaryConfig
    settings = {
        "numerics": fvm.Numerics(
            time_step_size=0.02,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
        ),
        "run": fvm.RunPlan(end_time=0.05, initial_output=False, final_output=False),
        **changes,
    }
    return fvm.FVMCase(
        name="duct",
        directory=directory,
        mesh=box_mesh_3d(*[np.linspace(0.0, 1.0, 4)] * 3),
        boundaries=(
            boundary.inlet("inlet", (1.0, 0.0, 0.0)),
            boundary.outlet("outlet"),
            *(boundary.wall(name) for name in ("ymin", "ymax", "zmin", "zmax")),
        ),
        logging=fvm.LoggingConfig(console=False),
        **settings,
    )


def _status(directory) -> str:
    return json.loads((directory / "solution" / "fvm_metadata.json").read_text())["run_status"][
        "status"
    ]


def test_run_ends_at_the_end_time_and_continues_from_its_backup(tmp_path):
    case = _case(tmp_path)
    solver = fvm.FVMSolver(case)
    solver.run()
    assert (solver.step, solver.time) == (3, 0.05)
    assert _status(tmp_path) == "completed"
    with pytest.raises(RuntimeError, match="only once"):
        solver.run()

    longer = replace(case, run=replace(case.run, end_time=0.09))
    continued = fvm.FVMSolver(longer)
    continued.run()
    assert (continued.step, continued.time) == (5, 0.09)
    assert _status(tmp_path) == "completed"


def test_failed_step_is_reported_and_recorded(tmp_path):
    limits = fvm.RunAcceptanceLimits(max_courant_number_abort=1.0e-3)
    numerics = replace(_case(tmp_path).numerics, acceptance=limits)
    solver = fvm.FVMSolver(_case(tmp_path, numerics=numerics))
    with pytest.raises(fvm.AcceptanceLimitError, match="max_courant_number"):
        solver.run()
    assert solver.run_status == "failed"
    assert _status(tmp_path) == "failed"


def test_initial_state_is_not_an_option_after_a_step(tmp_path):
    with fvm.FVMSolver(_case(tmp_path)) as solver:
        assert solver.start_from("latest") is False
        solver.advance()
        with pytest.raises(RuntimeError, match="requires a new FVM solver"):
            solver.start_from("initial")
