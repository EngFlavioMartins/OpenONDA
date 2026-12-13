"""One step and a restart of the FVM, VPM and coupled solvers on CPU."""

from __future__ import annotations

from openonda import verify_install


def test_fvm_step():
    result = verify_install._verify_native_fvm()
    assert result["n_linear_solves"] > 0


def test_vpm_step_output_and_restart():
    assert verify_install._verify_native_vpm()["restart_step"] == 2


def test_coupled_step_and_restart():
    result = verify_install._verify_native_coupled()
    assert (result["fvm_step"], result["vpm_step"]) == (4, 2)
