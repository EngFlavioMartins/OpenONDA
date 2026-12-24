"""Interval selection, records and log of a coupling step."""

from types import SimpleNamespace

import numpy as np
import pytest

from openonda.core.schedules import EveryTime
from openonda.coupler import reporting
from openonda.coupler.frame import MeshFrame, box_corners
from openonda.coupler.records import domain_records, json_value
from openonda.coupler.solver import CoupledSolver
from openonda.coupler.vorticity_transfer import _rows_near_lattice


class _Clock(CoupledSolver):
    """The clock and the interval selection of a coupled solver with one FVM domain."""

    def __init__(self, *, fvm_step=0.05, substeps=2, strain_rate=0.0, schedules=()):
        self._step, self._time, self._interval_end = 0, 0.0, None
        self.end_time, self.is_root = 1.0, True
        self.vpm_time_step_size = self.maximum_coupling_time_step_size = 0.2
        limits = SimpleNamespace(lagrangian_cfl=SimpleNamespace(maximum=0.5))
        self.vpm_solver = SimpleNamespace(
            state_limits=limits, last_strain_rate=strain_rate, time_step_size=None
        )
        self.domains = (
            SimpleNamespace(
                fvm_solver=SimpleNamespace(
                    courant_time_step_limit=lambda: fvm_step,
                    parallel=SimpleNamespace(bcast=lambda value: value),
                ),
                maximum_fvm_time_step_size=None,
                nominal_fvm_substeps_per_vpm_step=substeps,
                vorticity_transfer=SimpleNamespace(),
            ),
        )
        self._schedules = schedules

    def event_schedules(self):
        return self._schedules

    def accept(self):
        self._step, self._time, self._interval_end = self.step + 1, self._interval_end, None


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, 0.1),  # two FVM steps of 0.05 s
        ({"fvm_step": 1.0}, 0.2),  # the VPM step of the case
        ({"strain_rate": 9.0}, 0.05),  # nine tenths of the strain limit 0.5
    ],
)
def test_interval_is_the_smallest_of_its_limits(changes, expected):
    clock = _Clock(**changes)
    assert clock._select_coupling_interval() == pytest.approx(expected)
    assert clock.vpm_solver.time_step_size == clock.vpm_time_step_size
    assert clock.domains[0].vorticity_transfer.coupling_time_step_size == clock.vpm_time_step_size
    assert clock.coupling_time(1) == clock._interval_end


def test_intervals_land_exactly_on_output_times_and_on_the_end():
    clock = _Clock(schedules=(EveryTime(0.3),))
    times = []
    while not clock._has_ended():
        clock._select_coupling_interval()
        clock.accept()
        times.append(clock.time)
    assert {0.3, 0.6, 1.0} <= set(times)
    assert any(time == EveryTime(0.3).next_time_after(0.8) for time in times)
    assert np.diff([0.0, *times]).max() <= 0.1 * (1.0 + 1.0e-12)


def test_clock_knows_the_present_and_the_next_step_only():
    clock = _Clock()
    assert (clock.coupling_time(0), clock.coupling_time(1)) == (0.0, 0.2)
    with pytest.raises(ValueError, match="present and the next"):
        clock.coupling_time(2)


def test_records_are_converted_to_json_types():
    record = {"count": np.int64(3), "flag": np.bool_(True), "speed": np.float32(0.5), "none": None}
    converted = json_value(record | {"vector": np.arange(2.0), "pair": (1, "a")}, "record")
    assert converted == {
        "count": 3,
        "flag": True,
        "speed": 0.5,
        "none": None,
        "vector": [0.0, 1.0],
        "pair": [1, "a"],
    }
    assert [type(converted[name]) for name in ("count", "flag", "speed")] == [int, bool, float]


def test_record_errors_name_the_value():
    with pytest.raises(FloatingPointError, match=r"step\['load'\]\[1\]"):
        json_value({"load": [0.0, np.nan]}, "step")
    with pytest.raises(TypeError, match="set at step"):
        json_value({1.0}, "step")


def test_records_of_one_domain_stand_at_the_top_level():
    assert domain_records({"body": {"a": 1}}) == {"a": 1}
    assert domain_records({"body": {"a": 1}, "tail": {}}) == {
        "domains": {"body": {"a": 1}, "tail": {}}
    }


@pytest.fixture
def coupler_log(tmp_path):
    """The path of the coupler log while it is open."""
    path = tmp_path / "coupler.log"
    reporting.configure_coupler_logging(path)
    yield path
    reporting.close_coupler_logging()


def _coupler(time):
    """Return a coupled solver with one domain at the end of a step."""
    transfer = SimpleNamespace(
        n_particles_before=10,
        n_particles_after=12,
        input_vortex_strength_l1=1.0,
        particle_set_vortex_strength_l1=2.0,
    )
    fvm = SimpleNamespace(step=4, time=time, max_courant_number=0.5)
    domain = SimpleNamespace(name="body", fvm_solver=fvm, last_transfer_result=transfer)
    return SimpleNamespace(domains=(domain,), time=time, end_time=1.0)


def test_log_reports_accepted_steps_with_their_last_events(coupler_log):
    """A repeated topic keeps its last event, and only due steps and the last one are written."""
    for step, time in ((1, 0.1), (2, 0.2), (3, 1.0)):
        reporting.begin_coupling_step(step, time)
        for value in ("first", "second"):
            reporting.logger.info(reporting.format_coupler_log("residual", ("value", value)))
        assert f"TIME STEP {step}" not in coupler_log.read_text()
        reporting.finish_coupling_step(_coupler(time))
    text = coupler_log.read_text()
    assert "TIME STEP 1" in text and "TIME STEP 3" in text and "TIME STEP 2" not in text
    assert text.count("second") == 2 and "first" not in text


def test_log_writes_warnings_at_once(coupler_log):
    reporting.begin_coupling_step(1, 0.1)
    reporting.logger.warning("Mismatch")
    assert "Mismatch" in coupler_log.read_text()


def test_phase_seconds_are_summed_over_calls():
    seconds = reporting.PhaseSeconds()
    for _ in range(2):
        with seconds.phase("fvm"):
            pass
    assert list(seconds) == ["fvm"] and seconds["fvm"] > 0.0


@pytest.mark.parametrize("follows_mesh", [True, False])
def test_particles_near_the_lattice_are_found_at_the_mesh_pose(follows_mesh):
    """The bounds of the lattice turn with the mesh and move with it in the inertial frame."""
    angle = np.pi / 4.0
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0, 0, 1.0]]
    )
    pose = SimpleNamespace(rotation=rotation, translation=np.array([5.0, 0.0, 0.0]))
    kinematics = SimpleNamespace(rotation_centre=np.zeros(3))
    motion = SimpleNamespace(kinematics=kinematics, pose=pose)
    frame = MeshFrame(SimpleNamespace(mesh_motion=motion), follows_mesh=follows_mesh)
    frame.rotates, frame.translates = True, not follows_mesh
    lattice = SimpleNamespace(particle_spacing=0.1, origin=np.full(3, -1.0), shape=(21, 21, 21))
    corners = frame.from_body(0.99 * box_corners(np.array([-1.0, 1.0] * 3)))
    offset = 0.0 if follows_mesh else 5.0
    assert corners[:, 0].max() == pytest.approx(offset + 0.99 * np.sqrt(2.0))
    outside = corners + [4.0, 0.0, 0.0]
    rows = _rows_near_lattice(np.concatenate((outside, corners)), lattice, frame)
    np.testing.assert_array_equal(rows, np.arange(8, 16))
