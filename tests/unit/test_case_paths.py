"""Where an FVM case stores its mesh."""

from __future__ import annotations

from openonda import fvm
from openonda.fvm.mesh import construction


def _case(directory, **kwargs):
    return fvm.FVMCase(
        name="body", directory=directory, run=fvm.RunPlan(end_time=1.0), mesh={}, **kwargs
    )


def test_mesh_goes_to_mesh_folder(tmp_path):
    assert _case(tmp_path).mesh_path == tmp_path / "mesh" / "body_mesh.npz"


def test_mesh_name_overrides_case_name(tmp_path):
    case = _case(tmp_path, mesh_name="body_coarse")
    assert case.mesh_path == tmp_path / "mesh" / "body_coarse_mesh.npz"


def test_mesh_stored_in_assets_is_found(tmp_path):
    legacy = tmp_path / "assets" / "body_mesh.npz"
    legacy.parent.mkdir()
    legacy.write_bytes(b"")
    assert _case(tmp_path).mesh_path == legacy


def test_mesh_folder_wins_over_assets(tmp_path):
    for folder in ("assets", "mesh"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "body_mesh.npz").write_bytes(b"")
    assert _case(tmp_path).mesh_path == tmp_path / "mesh" / "body_mesh.npz"


def test_stored_mesh_given_as_file_is_not_written_again(tmp_path, monkeypatch):
    monkeypatch.setattr(construction, "load_mesh_file", lambda path: {})
    stored = _case(tmp_path).mesh_path
    assert construction.build_or_load_mesh(stored, cache_path=stored) == ({}, True)
    other = tmp_path / "other_mesh.npz"
    assert construction.build_or_load_mesh(other, cache_path=stored) == ({}, False)
