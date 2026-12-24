"""Checks of the cases and settings of a coupled run, before any solver is built."""

from dataclasses import replace
import logging

import numpy as np
import pytest

from openonda import coupler, fvm, vpm
from openonda.coupler.case_checks import (
    as_tuple,
    check_cases,
    check_particle_domain,
    nominal_fvm_substeps_per_vpm_step,
    projected_peak_particles,
)

SPACING = 0.1
BOX = np.array([-1.0, 1.0] * 3)


def _fvm_case(directory, name="body", **changes):
    settings = {
        "name": name,
        "directory": directory,
        "mesh": "mesh.npz",
        "boundaries": (fvm.BoundaryConfig.wall("body"),),
        "numerics": fvm.Numerics(
            time_step_size=0.01, transport=fvm.TransportConfig(kinematic_viscosity=0.01)
        ),
        "run": fvm.RunPlan(end_time=1.0),
    }
    return fvm.FVMCase(**(settings | changes))


def _viscous(**changes):
    settings = {
        "kinematic_viscosity": 0.01,
        "particle_spacing": SPACING,
        "threshold": 1.0e-6,
        "threshold_mode": "absolute",
    }
    return vpm.ViscousConfig.gbd(**(settings | changes))


def _vpm_case(directory, *, end_time=1.0, backup=None, **changes):
    settings = {
        "time_step_size": 0.02,
        "freestream_velocity": (1.0, 0.0, 0.0),
        "viscous": _viscous(),
    }
    return vpm.VPMCase(
        name="wake",
        directory=directory,
        numerics=vpm.Numerics(**(settings | changes)),
        run=vpm.RunPlan(end_time=end_time),
        backup=backup or vpm.Backup(),
    )


def test_one_case_or_a_sequence_gives_a_tuple(tmp_path):
    case = _fvm_case(tmp_path)
    assert as_tuple(case, fvm.FVMCase, "FVMCase") == as_tuple([case], fvm.FVMCase, "FVMCase")
    for value in ((), [case, 1.0]):
        with pytest.raises(TypeError, match="one FVMCase or a sequence"):
            as_tuple(value, fvm.FVMCase, "FVMCase")


def test_nominal_substeps_take_a_ratio_within_round_off_as_an_integer():
    assert nominal_fvm_substeps_per_vpm_step(0.3, 0.1) == 3
    assert nominal_fvm_substeps_per_vpm_step(0.31, 0.1) == 4
    assert nominal_fvm_substeps_per_vpm_step(0.01, 0.1) == 1


def test_matching_cases_are_accepted(tmp_path):
    check_cases((_fvm_case(tmp_path),), _vpm_case(tmp_path), (coupler.CouplerConfig(),))


@pytest.mark.parametrize(
    ("fvm_changes", "vpm_changes", "settings", "message"),
    [
        ({"run": fvm.RunPlan(end_time=2.0)}, {}, {}, "end time"),
        ({"run": fvm.RunPlan(start_time=0.5, end_time=1.0)}, {}, {}, "start at time zero"),
        ({"variant": "fine"}, {}, {}, "share their directory and variant"),
        ({"backup": fvm.Backup(fvm.EverySteps(5))}, {}, {}, "take no backup schedule"),
        ({}, {"backup": vpm.Backup(vpm.EverySteps(5))}, {}, "take no backup schedule"),
        ({}, {"viscous": vpm.ViscousConfig.cs(kinematic_viscosity=0.01)}, {}, "particle_spacing"),
        ({}, {"viscous": _viscous(threshold_mode="budget")}, {}, "'absolute'"),
        ({}, {"viscous": _viscous(threshold=1.0e-3)}, {}, "at least the GBD removal threshold"),
        ({}, {"viscous": _viscous(kinematic_viscosity=0.02)}, {}, "kinematic viscosity"),
        ({}, {"viscous": _viscous(remeshing_kernel="lagrange6")}, {}, "m4_prime"),
        ({}, {"freestream_velocity": (2.0, 0.0, 0.0)}, {}, "freestream velocity"),
        ({"output": fvm.Output(schedule=fvm.EverySteps(5))}, {}, {}, "use EveryTime"),
    ],
)
def test_contradicting_cases_are_refused(tmp_path, fvm_changes, vpm_changes, settings, message):
    with pytest.raises(ValueError, match=message):
        check_cases(
            (_fvm_case(tmp_path, **fvm_changes),),
            _vpm_case(tmp_path, **vpm_changes),
            (coupler.CouplerConfig(**settings),),
        )


def test_step_schedules_are_allowed_without_iterations_or_substeps(tmp_path):
    output = fvm.Output(schedule=fvm.EverySteps(5))
    once = coupler.CouplerConfig(max_coupling_iterations=1)
    check_cases((_fvm_case(tmp_path, output=output),), _vpm_case(tmp_path), (once,))
    one_step = _vpm_case(tmp_path, time_step_size=0.01)
    check_cases((_fvm_case(tmp_path, output=output),), one_step, (coupler.CouplerConfig(),))


def test_domains_need_their_own_names_and_folders(tmp_path):
    first = _fvm_case(tmp_path, "first", variant="first")
    second = _fvm_case(tmp_path, "second", variant="second")
    config, wake = coupler.CouplerConfig(), _vpm_case(tmp_path)
    check_cases((first, second), wake, (config, config))
    for cases, message in (
        ((first, replace(second, name="first")), "distinct case names"),
        ((first, replace(second, variant="first")), "distinct solution directories"),
        ((first, replace(second, variant=None)), "sub-directory"),
    ):
        with pytest.raises(ValueError, match=message):
            check_cases(cases, wake, (config, config))
    with pytest.raises(ValueError, match="one CouplerConfig per FVM domain"):
        check_cases((first, second), wake, (config,))
    with pytest.raises(ValueError, match="normal_velocity_tolerance"):
        check_cases((first, second), wake, (config, replace(config, normal_velocity_tolerance=1.0)))


def test_small_particle_capacity_is_reported(tmp_path, caplog):
    case = _vpm_case(tmp_path, domain_bounds=(-2.0, 2.0, -1.0, 1.0, -1.0, 1.0), max_n_particles=100)
    assert projected_peak_particles(case) == pytest.approx(0.4 * 40 * 20 * 20, abs=1)
    with caplog.at_level(logging.WARNING):
        check_cases((_fvm_case(tmp_path),), case, (coupler.CouplerConfig(),))
    assert "below the projected peak" in caplog.text


def test_particle_domain_holds_the_fvm_domain(tmp_path):
    config = coupler.CouplerConfig()
    check_particle_domain(
        _vpm_case(tmp_path, domain_bounds=(-1.0, 4.0) + (-1.0, 1.0) * 2), config, BOX
    )
    with pytest.raises(ValueError, match="does not contain the FVM domain"):
        check_particle_domain(
            _vpm_case(tmp_path, domain_bounds=(-0.9, 4.0) + (-1.0, 1.0) * 2), config, BOX
        )


@pytest.mark.parametrize(("start", "reaches"), [(3.0, False), (1.4, True)])
def test_outflow_fringe_stays_outside_the_fvm_domain(tmp_path, start, reaches):
    bounds = (-2.0, start, -2.0, 2.0, -2.0, 2.0)
    fringe = vpm.StabilizationConfig(
        remove_particles_by_bounds=bounds, outflow_fringe_depth=(0.0, 0.5, 0.0, 0.0, 0.0, 0.0)
    )
    case = _vpm_case(tmp_path, stabilization=fringe)
    if not reaches:
        check_particle_domain(case, coupler.CouplerConfig(), BOX)
        return
    with pytest.raises(ValueError, match="outflow fringes"):
        check_particle_domain(case, coupler.CouplerConfig(), BOX)


def test_slip_planes_bound_the_fvm_domain(tmp_path):
    slab = vpm.SlipSlabInduction(vpm.DirectInduction(), z_min=-1.0, z_max=1.0)
    case = _vpm_case(tmp_path, induction=slab)
    check_particle_domain(case, coupler.CouplerConfig(), BOX)
    with pytest.raises(ValueError, match="FVM domain z"):
        check_particle_domain(case, coupler.CouplerConfig(), 0.9 * BOX)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"freestream_velocity": (1.0, 0.0)}, "three-component"),
        ({"transfer_region_bounds": (0.0, 1.0, 0.0, 1.0, 1.0, 1.0)}, "upper bound"),
        ({"transfer_inset_spacings": -1.0}, "transfer_inset_spacings"),
        ({"band_blending_weight": 1.0}, r"\[0, 1\)"),
        ({"band_blending_weight": 0.5, "band_inset_spacings": 2.0}, "at least 3"),
        ({"blend_start_depth": 0.2, "blend_end_depth": 0.1}, "smaller than blend_end_depth"),
        ({"blend_start_depth": 0.2, "blend_end_depth": 0.0}, "must be zero"),
        ({"max_coupling_iterations": 0}, "positive integer"),
        ({"max_coupling_iterations": True}, "positive integer"),
        ({"boundary_data_extrapolation": "cubic"}, "'linear' or 'constant'"),
        ({"normal_gradient_tolerance": 0.0}, "normal_gradient_tolerance"),
        ({"max_moment_correction_fraction": 0.0}, r"\(0, 1\]"),
        ({"boundary_mismatch_rms_warning": 0.2}, "must not exceed boundary_mismatch_rms_limit"),
        ({"boundary_mismatch_warning": 2.0}, "must not exceed boundary_mismatch_limit"),
        ({"circulation_budget_limit": 0.0}, "or None"),
        ({"wall_circulation_ratio_bounds": (1.01, 1.03)}, "0 < lower < 1 < upper"),
    ],
)
def test_impossible_coupling_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        coupler.CouplerConfig(**settings)
