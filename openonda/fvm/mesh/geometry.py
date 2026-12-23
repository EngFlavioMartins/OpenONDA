"""Centres, areas, volumes and interpolation weights of the faces and cells of a mesh."""

from __future__ import annotations

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from .data import GeometryData, MeshData
from .topology import build_cell_face_csr, pack_face_nodes

Vector = tuple[float, float, float]


@njit(cache=True)
def row(values: np.ndarray, i: int) -> Vector:
    """Return the vector in row ``i`` of an array."""
    return values[i, 0], values[i, 1], values[i, 2]


@njit(cache=True)
def dot(a: Vector, b: Vector) -> float:
    """Return the scalar product of two vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def dot_xzy(a: Vector, b: Vector) -> float:
    """Return the scalar product with the last digit of ``numpy.einsum``, which adds y last."""
    return a[0] * b[0] + a[2] * b[2] + a[1] * b[1]


@njit(cache=True)
def cross(a: Vector, b: Vector) -> Vector:
    """Return the vector product of two vectors."""
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


@njit(cache=True)
def plus(a: Vector, b: Vector) -> Vector:
    """Return the sum of two vectors."""
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


@njit(cache=True)
def minus(a: Vector, b: Vector) -> Vector:
    """Return the difference of two vectors."""
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


@njit(cache=True)
def along(start: Vector, direction: Vector, fraction: float) -> Vector:
    """Return the point at a fraction of a vector from ``start``."""
    return (
        start[0] + fraction * direction[0],
        start[1] + fraction * direction[1],
        start[2] + fraction * direction[2],
    )


@njit(cache=True)
def between(start: np.ndarray, i: int, end: np.ndarray, j: int) -> Vector:
    """Return the vector from row ``i`` of ``start`` to row ``j`` of ``end``."""
    return end[j, 0] - start[i, 0], end[j, 1] - start[i, 1], end[j, 2] - start[i, 2]


@njit(cache=True)
def compute_faces(
    selected: np.ndarray,
    nodes: np.ndarray,
    offsets: np.ndarray,
    points: np.ndarray,
    mean: np.ndarray,
    centre: np.ndarray,
    area_vector: np.ndarray,
    area: np.ndarray,
) -> None:
    """Write the vertex mean, centre, area vector and area of the ``selected`` faces.

    A face is the fan of triangles between its vertex mean and its edges. Its
    area is the sum of the triangle areas and its centre their weighted mean.
    ``nodes`` and ``offsets`` are the packed vertices of all faces.
    """
    for face in selected:
        first, last = offsets[face], offsets[face + 1]
        mean[face] = 0.0
        for position in range(first, last):
            for axis in range(3):
                mean[face, axis] += points[nodes[position], axis]
        for axis in range(3):
            mean[face, axis] /= last - first
        centre[face] = 0.0
        area_vector[face] = 0.0
        total = 0.0
        for position in range(first, last):
            start = nodes[position]
            end = nodes[first if position + 1 == last else position + 1]
            a, b = between(mean, face, points, start), between(mean, face, points, end)
            doubled = cross(a, b)
            triangle = 0.5 * doubled[0], 0.5 * doubled[1], 0.5 * doubled[2]
            size = np.sqrt(dot(triangle, triangle))
            for axis in range(3):
                middle = (mean[face, axis] + points[start, axis] + points[end, axis]) / 3.0
                centre[face, axis] += middle * size
                area_vector[face, axis] += triangle[axis]
            total += size
        if total > 0.0:
            for axis in range(3):
                centre[face, axis] /= total
        area[face] = total


@njit(cache=True)
def compute_cells(
    selected: np.ndarray,
    cell_faces: np.ndarray,
    cell_offset: np.ndarray,
    owners: np.ndarray,
    face_centre: np.ndarray,
    area_vector: np.ndarray,
    centre: np.ndarray,
    volume: np.ndarray,
) -> None:
    """Write the centre and volume of the ``selected`` cells.

    A cell is the sum of the pyramids between the mean of its face centres and
    its faces. ``cell_faces`` and ``cell_offset`` are the packed faces of all cells.
    """
    apex = np.empty((1, 3))
    for cell in selected:
        faces = cell_faces[cell_offset[cell] : cell_offset[cell + 1]]
        apex[0] = 0.0
        for face in faces:
            for axis in range(3):
                apex[0, axis] += face_centre[face, axis]
        for axis in range(3):
            apex[0, axis] /= len(faces)
        centre[cell] = 0.0
        total = 0.0
        for face in faces:
            height = between(apex, 0, face_centre, face)
            pyramid = dot(row(area_vector, face), height) / 3.0
            if owners[face] != cell:
                pyramid = -pyramid
            for axis in range(3):
                centre[cell, axis] += (
                    0.75 * face_centre[face, axis] + 0.25 * apex[0, axis]
                ) * pyramid
            total += pyramid
        if total != 0.0:
            for axis in range(3):
                centre[cell, axis] /= total
        volume[cell] = total


@njit(cache=True)
def compute_interpolation(
    selected: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    face_centre: np.ndarray,
    area_vector: np.ndarray,
    area: np.ndarray,
    cell_centre: np.ndarray,
    weight: np.ndarray,
    connection: np.ndarray,
    wall_distance: np.ndarray,
) -> None:
    """Write weight, connection vector and wall distance of the ``selected`` faces.

    The wall distance of a boundary face keeps its sign, so that a cell centre
    beyond the wall is found by the mesh checks.
    """
    for face in selected:
        owner = owners[face]
        normal = (
            area_vector[face, 0] / area[face],
            area_vector[face, 1] / area[face],
            area_vector[face, 2] / area[face],
        )
        to_face = between(cell_centre, owner, face_centre, face)
        distance = dot(to_face, normal)
        if face < len(neighbours):
            neighbour = neighbours[face]
            total = distance - dot(between(cell_centre, neighbour, face_centre, face), normal)
            weight[face] = distance / total if abs(total) >= 1e-20 else 0.5
            connection[face] = between(cell_centre, owner, cell_centre, neighbour)
        else:
            weight[face] = 1.0
            connection[face] = to_face
            wall_distance[face] = distance


def compute_mesh_geometry(mesh_data: MeshData) -> GeometryData:
    """Compute the geometry of the cells and faces of a mesh.

    Parameters
    ----------
    mesh_data : dict
        Face-based mesh. The packed faces of each cell are added when absent.

    Returns
    -------
    dict of str to numpy.ndarray
        ``face_centre`` and ``cell_centre`` in m, ``face_area_vector`` (out of
        the owner cell) and ``face_area`` in m^2, ``cell_volume`` in m^3,
        ``face_interpolation_weight`` of the neighbour value,
        ``cell_connection_vector`` in m from the owner centre to the neighbour
        centre, or to the face centre on a boundary face, and ``wall_distance``
        in m from the owner centre to a boundary face along its normal.
    """
    n_cells, n_faces = mesh_data["n_cells"], mesh_data["n_faces"]
    owners, neighbours = np.asarray(mesh_data["owners"]), np.asarray(mesh_data["neighbours"])
    if "cell_face_indices" not in mesh_data or "cell_face_offset" not in mesh_data:
        mesh_data["cell_face_indices"], mesh_data["cell_face_offset"] = build_cell_face_csr(
            owners, neighbours, n_cells, n_faces
        )
    geometry: GeometryData = {
        "face_centre": np.empty((n_faces, 3)),
        "face_area_vector": np.empty((n_faces, 3)),
        "face_area": np.empty(n_faces),
        "cell_centre": np.empty((n_cells, 3)),
        "cell_volume": np.empty(n_cells),
        "face_interpolation_weight": np.empty(n_faces),
        "cell_connection_vector": np.empty((n_faces, 3)),
        "wall_distance": np.zeros(n_faces),
    }
    faces = np.arange(n_faces)
    compute_faces(
        faces,
        *pack_face_nodes(mesh_data["faces"], np.int32),
        np.asarray(mesh_data["vertex_position"], dtype=np.float64),
        np.empty((n_faces, 3)),
        geometry["face_centre"],
        geometry["face_area_vector"],
        geometry["face_area"],
    )
    compute_cells(
        np.arange(n_cells),
        mesh_data["cell_face_indices"],
        mesh_data["cell_face_offset"],
        owners,
        geometry["face_centre"],
        geometry["face_area_vector"],
        geometry["cell_centre"],
        geometry["cell_volume"],
    )
    compute_interpolation(
        faces,
        owners,
        neighbours,
        geometry["face_centre"],
        geometry["face_area_vector"],
        geometry["face_area"],
        geometry["cell_centre"],
        geometry["face_interpolation_weight"],
        geometry["cell_connection_vector"],
        geometry["wall_distance"],
    )
    return geometry
