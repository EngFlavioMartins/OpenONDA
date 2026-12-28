"""The ``openonda`` command: package information, help on the API and the mesh motion check."""

import json
import sys

import pytest

import openonda
from openonda.cli import main

CASE = '''
"""Unit square whose lower wall bends sinusoidally in time."""
import numpy as np
from openonda import fvm


def bump(points):
    result = np.zeros_like(points)
    result[:, 1] = np.sin(np.pi * points[:, 0]) * (1.0 - points[:, 1])
    return result


def build_case(amplitude=0.0):
    axis = np.linspace(0.0, 1.0, 9)
    deformation = fvm.FunctionDeformation(
        lambda points, time: amplitude * np.sin(2.0 * np.pi * time) * bump(points),
        lambda points, time: amplitude * 2.0 * np.pi * np.cos(2.0 * np.pi * time) * bump(points),
    )
    case = fvm.FVMCase(
        name="bending",
        directory=".",
        numerics=fvm.Numerics(
            time_step_size=0.05,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
        ),
        initial_conditions=fvm.InitialFields(velocity=(1.0, 0.0, 0.0)),
        run=fvm.RunPlan(end_time=0.1),
        mesh=fvm.mesher.box_mesh_3d(axis, axis, np.array([0.0, 0.1])),
        boundaries=(
            fvm.BoundaryConfig.inlet("inlet", (1.0, 0.0, 0.0)),
            fvm.BoundaryConfig.outlet("outlet"),
            fvm.BoundaryConfig.slip("ymin"),
            fvm.BoundaryConfig.slip("ymax"),
            fvm.BoundaryConfig.empty("zmin"),
            fvm.BoundaryConfig.empty("zmax"),
        ),
        mesh_motion=fvm.MeshMotion(
            fvm.StaticMotion(),
            deformation=fvm.MeshDeformation(
                deformation, patches=("ymin",), rigid_distance=0.1, blend_distance=0.6
            ),
        ),
    )
    return "other output", case


def no_case():
    return None
'''


@pytest.fixture
def case_folder(tmp_path, monkeypatch):
    """Return a folder with the setup.py of a deforming mesh."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "setup.py").write_text(CASE)
    return tmp_path


def test_info_and_help_on_the_api(capsys):
    assert main(["info"]) == 0
    assert openonda.__version__ in capsys.readouterr().out
    assert main(["api", "vpm.DirectInduction"]) == 0
    assert "class DirectInduction" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["api", "vpm.Missing"])
    assert "Could not find public API object 'openonda.vpm.Missing'" in capsys.readouterr().err


def test_motion_check_passes_arguments_and_writes_its_report(case_folder):
    arguments = ["check-motion", str(case_folder), "--period", "1.0", "--samples", "8"]
    assert main([*arguments, "--set", "amplitude=0.02", "--json", "report.json"]) == 0
    assert json.loads((case_folder / "report.json").read_text())["status"] == "pass"
    assert main([*arguments, "--set", "amplitude=2.0"]) == 1
    travel = [*arguments, "--set", "amplitude=0.02", "--travel-limit", "1e-6"]
    assert main(travel) == 0
    assert main([*travel, "--strict"]) == 1


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["missing"], "does not exist"),
        ([".", "--set", "amplitude"], "--set expects NAME=VALUE"),
        ([".", "--builder", "missing"], "has no function 'missing'"),
        ([".", "--builder", "no_case"], "returned no FVMCase"),
    ],
)
def test_motion_check_names_a_wrong_argument(case_folder, capsys, arguments, message):
    with pytest.raises(SystemExit):
        main(["check-motion", *arguments])
    assert message in capsys.readouterr().err
