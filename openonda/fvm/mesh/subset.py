"""Meshes made of some of the cells of a larger mesh."""

from __future__ import annotations

import numpy as np

from .data import FaceVertices, MeshData
from .topology import pack_face_nodes


def cells_incident_to_points(mesh_data: MeshData, points: np.ndarray) -> np.ndarray:
    """Return the cells, in ascending order, that have one of the ``points`` as a vertex.

    Raises
    ------
    ValueError
        If a point is not one of the mesh.
    """
    n_points, n_interior = len(mesh_data["vertex_position"]), mesh_data["n_interior_faces"]
    points = np.asarray(points, dtype=np.int64)
    if np.any((points < 0) | (points >= n_points)):
        raise ValueError("Point selection contains an id outside the mesh")
    is_selected = np.zeros(n_points, dtype=bool)
    is_selected[points] = True
    nodes, offsets = pack_face_nodes(mesh_data["faces"])
    is_touched = np.logical_or.reduceat(is_selected[nodes], offsets[:-1])
    return np.unique(
        np.concatenate(
            (
                np.asarray(mesh_data["owners"])[is_touched],
                np.asarray(mesh_data["neighbours"])[is_touched[:n_interior]],
            )
        )
    )


def select_faces(
    faces: FaceVertices, selected: np.ndarray, n_points: int, other_points: np.ndarray | None = None
) -> tuple[FaceVertices, np.ndarray, np.ndarray]:
    """Return some faces of a mesh with their vertices numbered from zero.

    Parameters
    ----------
    faces : numpy.ndarray or list of numpy.ndarray
        Vertices of each face of the mesh.
    selected : numpy.ndarray
        Faces to return, in this order.
    n_points : int
        Number of vertices of the mesh.
    other_points : numpy.ndarray, optional
        Vertices to keep beside those of the faces.

    Returns
    -------
    faces : numpy.ndarray or list of numpy.ndarray
        The selected faces, as a table when that of the mesh is one.
    points : numpy.ndarray
        The kept vertices in the numbering of the mesh, ascending.
    number : numpy.ndarray
        New number of each vertex of the mesh, ``-1`` for one that is not kept.
    """
    is_table = isinstance(faces, np.ndarray)
    chosen = faces[selected] if is_table else [faces[face] for face in selected]
    nodes, offsets = pack_face_nodes(chosen)
    number = np.full(n_points, -1, dtype=np.int32)
    number[nodes] = 0
    if other_points is not None:
        number[other_points] = 0
    points = np.flatnonzero(number == 0)
    number[points] = np.arange(len(points))
    compact = number[nodes]
    if is_table:
        return compact.reshape(len(selected), -1), points, number
    bounds = offsets.tolist()
    return (
        [compact[first:last] for first, last in zip(bounds[:-1], bounds[1:], strict=True)],
        points,
        number,
    )


def extract_cells(mesh_data: MeshData, cells: np.ndarray) -> tuple[MeshData, np.ndarray]:
    """Return a closed mesh of some cells and the vertices it uses.

    Parameters
    ----------
    mesh_data : MeshData
        Mesh that contains the cells.
    cells : numpy.ndarray
        Distinct cells to keep, in the order of the new mesh.

    Returns
    -------
    mesh : MeshData
        Mesh of the cells. Its only patch, ``cut``, holds the faces on the
        boundary of the mesh and those towards the other cells.
    points : numpy.ndarray
        Vertices of ``mesh_data`` that the new mesh keeps, in its order.

    Raises
    ------
    ValueError
        If ``cells`` is empty or names a cell outside the mesh.
    """
    cells = np.asarray(cells, dtype=np.int64)
    n_cells, n_interior = mesh_data["n_cells"], mesh_data["n_interior_faces"]
    if not len(cells):
        raise ValueError("Cell subset must contain at least one cell")
    if cells.min() < 0 or cells.max() >= n_cells:
        raise ValueError("Cell subset contains an id outside the mesh")
    new_cell = np.full(n_cells, -1, dtype=np.int32)
    new_cell[cells] = np.arange(len(cells))
    owner = new_cell[mesh_data["owners"]]
    neighbour = np.full(len(owner), -1, dtype=np.int32)
    neighbour[:n_interior] = new_cell[mesh_data["neighbours"]]

    interior = np.flatnonzero((owner >= 0) & (neighbour >= 0))
    outer = np.flatnonzero((owner >= 0) != (neighbour >= 0))
    faces, points, new_point = select_faces(
        mesh_data["faces"],
        np.concatenate((interior, outer)),
        len(mesh_data["vertex_position"]),
    )
    # The normal of a cut face points out of the cell that is kept.
    for face in len(interior) + np.flatnonzero(owner[outer] < 0):
        faces[face] = faces[face][::-1].copy()
    if len({len(face) for face in faces}) == 1:
        faces = np.ascontiguousarray(faces, dtype=np.int32)
    result: MeshData = {
        "vertex_position": np.asarray(mesh_data["vertex_position"])[points],
        "faces": faces,
        "owners": np.concatenate((owner[interior], np.maximum(owner[outer], neighbour[outer]))),
        "neighbours": neighbour[interior],
        "boundary": [
            {
                "name": "cut",
                "start_face": len(interior),
                "n_faces": len(outer),
                "type": "patch",
            }
        ],
        "n_cells": len(cells),
        "n_faces": len(faces),
        "n_interior_faces": len(interior),
        "n_points": len(points),
    }
    if "cell_vertex_indices" in mesh_data:
        result["cell_vertex_indices"] = new_point[mesh_data["cell_vertex_indices"][cells]]
    if "cell_type_code" in mesh_data:
        result["cell_type_code"] = np.asarray(mesh_data["cell_type_code"])[cells]
    return result, points
