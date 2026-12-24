"""STL files that the script of a case writes, whose bytes are part of the key of its mesh."""

import pytest

from openonda.fvm.mesh.cache import meshing_specification_hash
from openonda.fvm.mesh.cartesian.surface import box_triangles
import openonda.fvm.mesher as msh

BOX = msh.BoxDomain((-1.0, 1.0) * 3, msh.BoxPatches("x0", "x1", "y0", "y1", "z0", "z1"))


def _body(half_width=1.0 / 3.0):
    return box_triangles((-half_width, half_width) * 3).reshape(-1, 3, 3)


def _mesh_key(path):
    mesher = msh.CartesianMesher(
        domain=BOX, surfaces=(msh.STLSurface(path, patch="body"),), max_cell_size=0.25
    )
    return meshing_specification_hash(mesher)


@pytest.mark.parametrize("digits", [9, 12])
def test_round_off_of_another_processor_keeps_the_file_and_the_mesh_key(tmp_path, digits):
    path = msh.write_stl(tmp_path / "body.stl", _body(), digits=digits)
    text, key = path.read_text(), _mesh_key(path)
    other = _body() * (1.0 + 10.0**-digits)  # one unit of the last printed digit
    fresh = msh.write_stl(tmp_path / "fresh.stl", other, digits=digits)
    assert fresh.read_text() != text and _mesh_key(fresh) != key

    msh.write_stl(path, other, digits=digits)
    assert path.read_text() == text
    assert _mesh_key(path) == key


@pytest.mark.parametrize("triangles", [_body(0.3333334), _body()[:-2], _body() + 1e-7])
def test_another_surface_replaces_the_file(tmp_path, triangles):
    path = msh.write_stl(tmp_path / "body.stl", _body())
    before = path.read_text()
    msh.write_stl(path, triangles)
    assert path.read_text() != before
    assert path.read_text() == msh.write_stl(tmp_path / "fresh.stl", triangles).read_text()


@pytest.mark.parametrize("content", ["", "solid broken\nvertex 1 2\n", "not a surface \u00e9\n"])
def test_an_unreadable_file_is_replaced(tmp_path, content):
    path = tmp_path / "body.stl"
    path.write_text(content, encoding="utf-8")
    msh.write_stl(path, _body())
    assert path.read_text() == msh.write_stl(tmp_path / "fresh.stl", _body()).read_text()


def test_a_moved_surface_follows_the_same_rule(tmp_path):
    source = msh.write_stl(tmp_path / "body.stl", _body())
    path = msh.write_moved_stl(source, tmp_path / "moved.stl", shift=(0.0, 0.0, 0.1))
    text = path.read_text()
    msh.write_moved_stl(source, path, shift=(0.0, 0.0, 0.1 + 1e-12))
    assert path.read_text() == text
    msh.write_moved_stl(source, path, shift=(0.0, 0.0, 0.2))
    assert path.read_text() != text
