"""Settings that a restart may change, and those that it refuses."""

from copy import deepcopy

import pytest

from openonda import vpm
from openonda.core.configuration_changes import (
    MISSING_CONFIGURATION_VALUE,
    check_configuration_changes,
)
from openonda.vpm.config.configuration_values import numerical_configuration
from openonda.vpm.config.restart_changes import validate_configuration_changes

CURRENT = {"seed": 1, "limits": {"cfl": 1.0, "growth": None}, "bounds": [0.0, 1.0]}


def stored(**changes):
    return deepcopy(CURRENT) | changes


def test_equal_configurations_need_no_permission():
    assert check_configuration_changes(CURRENT, stored()) == ()


def test_allowed_change_is_recorded():
    changes = check_configuration_changes(
        CURRENT, stored(seed=2), allowed_config_differences=["seed"]
    )
    assert changes == (
        {
            "path": "seed",
            "stored": {"present": True, "value": 2},
            "current": {"present": True, "value": 1},
        },
    )


@pytest.mark.parametrize(
    ("changes", "options", "message"),
    [
        ({"seed": 2}, {}, "mismatch at seed"),
        ({"seed": True}, {}, "mismatch at seed"),
        ({"bounds": [0.0, 2.0]}, {}, r"mismatch at bounds\[1\]"),
        ({"limits": {"cfl": 1.0}}, {}, "mismatch at limits.growth"),
        ({}, {"allowed_config_differences": ["seed"]}, "do not differ: seed"),
        ({}, {"allowed_config_differences": ["limits.*"]}, "without wildcards"),
        ({}, {"expected_config_differences": {"seed": (2, 1)}}, "only name allowed"),
        (
            {"limits": {"cfl": 1.0}},
            {"allowed_config_differences": ["limits.growth"]},
            "missing on one side",
        ),
        (
            {"seed": 2},
            {
                "allowed_config_differences": ["seed"],
                "expected_config_differences": {"seed": (3, 1)},
            },
            "not the expected ones",
        ),
    ],
)
def test_other_changes_are_refused(changes, options, message):
    with pytest.raises(ValueError, match=message):
        check_configuration_changes(CURRENT, stored(**changes), **options)


def test_missing_setting_needs_its_values():
    changes = check_configuration_changes(
        CURRENT,
        stored(limits={"cfl": 1.0}),
        allowed_config_differences=["limits.growth"],
        expected_config_differences={"limits.growth": (MISSING_CONFIGURATION_VALUE, None)},
    )
    assert changes[0]["stored"] == {"present": False}


def test_vpm_restart_may_change_capacity_and_device_only():
    def configuration(**options):
        numerics = {"time_step_size": 0.1, "max_n_particles": 100, "compute_device": "cpu"}
        return numerical_configuration(vpm.Numerics(**(numerics | options)))

    current = configuration()
    assert validate_configuration_changes(current, configuration(max_n_particles=50)) == ()
    assert validate_configuration_changes(current, configuration(compute_device="cuda")) == ()
    with pytest.raises(ValueError, match="max_n_particles"):
        validate_configuration_changes(current, configuration(max_n_particles=200))
    with pytest.raises(ValueError, match="time_step_size"):
        validate_configuration_changes(current, configuration(time_step_size=0.2))
    other_step = configuration(time_step_size=0.2)
    validate_configuration_changes(current, other_step, allow_time_step_size_mismatch=True)
