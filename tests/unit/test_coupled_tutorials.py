"""The coupled tutorials: their cases pass the checks of a run, and the bat's stroke means."""

import importlib
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from openonda import coupler, fvm
from openonda.coupler.case_checks import as_tuple, check_cases

TUTORIALS = Path(__file__).resolve().parents[2] / "tutorials/coupled_fvm_vpm"
CASES = sorted(path.parent.name for path in TUTORIALS.glob("*/setup.py"))


@pytest.fixture
def import_from(tmp_path, monkeypatch):
    """Return a function that imports a script from a copy of a tutorial's inputs.

    The setups write body surfaces beside themselves, which the copy keeps out of the repository.
    """
    before = set(sys.modules)

    def load(case, script):
        copy = shutil.copytree(
            TUTORIALS / case,
            tmp_path / case,
            ignore=shutil.ignore_patterns("solution", "samples", "mesh", "media"),
        )
        monkeypatch.syspath_prepend(copy)
        return importlib.import_module(script)

    yield load
    # Every tutorial calls its modules setup, geometry and postprocessing.
    for name in set(sys.modules) - before:
        if name.split(".")[0] in ("setup", "geometry", "postprocessing"):
            del sys.modules[name]


@pytest.mark.parametrize("case", CASES)
def test_a_coupled_tutorial_passes_the_checks_of_a_run(import_from, case):
    flows, particles, couplings = import_from(case, "setup").build_case()
    check_cases(
        as_tuple(flows, fvm.FVMCase, "FVMCase"),
        particles,
        as_tuple(couplings, coupler.CouplerConfig, "CouplerConfig"),
    )


def test_stroke_means_of_the_bat_leave_out_the_other_strokes(import_from):
    validate = import_from("08_flapping_bat", "postprocessing.validate")
    beats = np.linspace(2.0, 6.0, 40001)
    lift = 1.0 - np.cos(2.0 * np.pi * beats)
    # The cosine is on average -2 / pi over a downstroke and 2 / pi over an upstroke
    assert validate.stroke_mean(beats, lift, True) == pytest.approx(1 + 2 / np.pi, abs=1e-3)
    assert validate.stroke_mean(beats, lift, False) == pytest.approx(1 - 2 / np.pi, abs=1e-3)
