"""A patch refinement with a thickness keeps the wall cell size over a layer of that distance."""

from __future__ import annotations

import numpy as np
import pytest
import pyvista

from openonda.fvm.mesh.cache import meshing_specification_hash
import openonda.fvm.mesher as msh

RADIUS = 0.5
WALL_CELL = 0.05
THICKNESS = 0.3


@pytest.fixture(scope="module")
def sphere_stl(tmp_path_factory):
    path = tmp_path_factory.mktemp("surface") / "sphere.stl"
    pyvista.Sphere(radius=RADIUS, theta_resolution=40, phi_resolution=40).triangulate().save(path)
    return path


def _mesher(path, thickness):
    patches = msh.BoxPatches(
        xmin="outer", xmax="outer", ymin="outer", ymax="outer", zmin="outer", zmax="outer"
    )
    return msh.CartesianMesher(
        domain=msh.BoxDomain(bounds=(-1.6, 1.6, -1.6, 1.6, -1.6, 1.6), patches=patches),
        surfaces=(msh.STLSurface(path, patch="sphere"),),
        max_cell_size=0.4,
        cell_size_anchor=WALL_CELL,
        patch_refinements=(msh.PatchRefinement("sphere", WALL_CELL, thickness=thickness),),
    )


def _distances_and_sizes(mesh):
    centres = mesh["vertex_position"][mesh["cell_vertex_indices"]].mean(axis=1)
    return np.linalg.norm(centres, axis=1) - RADIUS, np.asarray(mesh["cell_sizes"])


def test_cells_inside_the_layer_have_the_wall_size(sphere_stl):
    mesh = _mesher(sphere_stl, THICKNESS).build(stop_after="templateGeneration")
    distance, size = _distances_and_sizes(mesh)
    inside = distance < THICKNESS - 0.01
    assert inside.sum() > 1000
    assert np.allclose(size[inside], WALL_CELL)
    assert size.max() > 2.0 * WALL_CELL
    assert mesh["mesh_generation"]["surface_patch_layer_thickness"] == {"sphere": THICKNESS}


def test_a_patch_without_thickness_grades_away_from_the_wall(sphere_stl):
    thin = _mesher(sphere_stl, 0.0).build(stop_after="templateGeneration")
    thick = _mesher(sphere_stl, THICKNESS).build(stop_after="templateGeneration")
    distance, size = _distances_and_sizes(thin)
    band = (distance > 0.2) & (distance < THICKNESS - 0.01)
    assert band.any() and size[band].max() > WALL_CELL
    assert thin["n_cells"] < thick["n_cells"]
    assert thin["mesh_generation"]["surface_patch_layer_thickness"] == {}


def test_thickness_is_validated():
    with pytest.raises(ValueError, match="thickness"):
        msh.PatchRefinement("wall", 0.1, thickness=-0.1)
    with pytest.raises(ValueError, match="thickness"):
        msh.PatchRefinement("wall", 0.1, thickness=float("nan"))


def test_the_specification_hash_ignores_a_zero_thickness_and_sees_a_layer(sphere_stl):
    default = _mesher(sphere_stl, 0.0)
    layered = _mesher(sphere_stl, THICKNESS)
    no_option = msh.CartesianMesher(
        domain=default.domain,
        surfaces=default.surfaces,
        max_cell_size=0.4,
        cell_size_anchor=WALL_CELL,
        patch_refinements=(msh.PatchRefinement("sphere", WALL_CELL),),
    )
    assert meshing_specification_hash(default) == meshing_specification_hash(no_option)
    assert meshing_specification_hash(default) != meshing_specification_hash(layered)
