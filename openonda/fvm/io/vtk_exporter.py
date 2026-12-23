"""VTU files of FVM cell fields, with one cell of the grid per mesh cell."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
import vtk

from openonda.core._numba import cacheable_njit as njit
from openonda.core.vtk_output import write_vtk_dataset
from openonda.core.write_precision import cast_for_write

from ..config.output import Output
from ..mesh.data import HEXAHEDRON_CODE
from ..mesh.topology import build_cell_face_csr, pack_face_nodes

# VTK warns about every filter whose accelerated version does not support polyhedra.
vtk.vtkObject.GlobalWarningDisplayOff()

# Largest distance of a node from an edge that passes through it, relative to the edge length,
# and its lower limit in m.
_EDGE_TOLERANCE = 1.0e-10
_MINIMUM_EDGE_TOLERANCE = 1.0e-12


@njit(cache=True)
def _index_of(values: np.ndarray, count: int, value: int) -> int:
    """Return the position of ``value`` in the first ``count`` entries, or -1."""
    for index in range(count):
        if values[index] == value:
            return index
    return -1


@njit(cache=True)
def _reversed_entries(
    cell_faces: np.ndarray, cell_face_offset: np.ndarray, neighbours: np.ndarray
) -> np.ndarray:
    """Return for each face of each cell whether its normal points into the cell."""
    result = np.zeros(len(cell_faces), dtype=np.bool_)
    for cell in range(len(cell_face_offset) - 1):
        for entry in range(cell_face_offset[cell], cell_face_offset[cell + 1]):
            face = cell_faces[entry]
            result[entry] = face < len(neighbours) and neighbours[face] == cell
    return result


@njit(cache=True)
def _hexahedron_corners(faces: np.ndarray, corners: np.ndarray) -> bool:
    """Write the VTK corner order of a cell with six outward-oriented quad faces.

    The first face gives the base and the edges that leave it the top. Returns
    false, with ``corners`` undefined, unless the faces form a hexahedron.
    """
    nodes = np.empty(8, dtype=np.int64)
    n_nodes = 0
    for node in faces.ravel():
        if _index_of(nodes, n_nodes, node) < 0:
            if n_nodes == 8:
                return False
            nodes[n_nodes] = node
            n_nodes += 1
    if n_nodes != 8:
        return False

    base, opposite = faces[0], -1
    for local in range(5, 0, -1):
        n_shared = 0
        for node in faces[local]:
            n_shared += _index_of(base, 4, node) >= 0
        if n_shared == 0:
            opposite = local
    if opposite < 0:
        return False

    for corner in range(4):
        bottom, top = base[3 - corner], -1
        for local in range(6):
            for edge in range(4):
                first, second = faces[local, edge], faces[local, (edge + 1) % 4]
                if bottom not in (first, second):
                    continue
                adjacent = second if first == bottom else first
                if _index_of(base, 4, adjacent) >= 0:
                    continue
                if top not in (-1, adjacent):
                    return False
                top = adjacent
        if _index_of(faces[opposite], 4, top) < 0 or _index_of(corners[4:], corner, top) >= 0:
            return False
        corners[corner], corners[corner + 4] = bottom, top
    return True


@njit(cache=True)
def _hexahedra(
    face_nodes: np.ndarray,
    face_offsets: np.ndarray,
    cell_faces: np.ndarray,
    cell_face_offset: np.ndarray,
    is_reversed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the corners of every cell and whether the cell is a hexahedron.

    The eight corners of a cell that is none are undefined.
    """
    n_cells = len(cell_face_offset) - 1
    corners = np.empty((n_cells, 8), dtype=np.int64)
    is_hexahedron = np.zeros(n_cells, dtype=np.bool_)
    faces = np.empty((6, 4), dtype=np.int64)
    for cell in range(n_cells):
        start = cell_face_offset[cell]
        quads = cell_face_offset[cell + 1] - start == 6
        for local in range(6 if quads else 0):
            face = cell_faces[start + local]
            first = face_offsets[face]
            if face_offsets[face + 1] - first != 4:
                quads = False
                break
            for corner in range(4):
                faces[local, corner] = face_nodes[
                    first + (3 - corner if is_reversed[start + local] else corner)
                ]
        if quads:
            is_hexahedron[cell] = _hexahedron_corners(faces, corners[cell])
    return corners, is_hexahedron


@njit(cache=True)
def _nodes_on_edge(
    points: np.ndarray, candidates: np.ndarray, first: int, second: int
) -> np.ndarray:
    """Return the ``candidates`` strictly between two nodes, from the first to the second."""
    direction = points[second] - points[first]
    length_squared = np.sum(direction * direction)
    if length_squared <= np.finfo(np.float64).tiny:
        return candidates[:0]
    tolerance = max(_EDGE_TOLERANCE * np.sqrt(length_squared), _MINIMUM_EDGE_TOLERANCE)
    found = np.empty(len(candidates), dtype=np.int64)
    parameters = np.empty(len(candidates))
    count = 0
    for node in candidates:
        offset = points[node] - points[first]
        parameter = np.sum(offset * direction) / length_squared
        if not _EDGE_TOLERANCE < parameter < 1.0 - _EDGE_TOLERANCE:
            continue
        distance = offset - parameter * direction
        if np.sqrt(np.sum(distance * distance)) <= tolerance:
            found[count], parameters[count] = node, parameter
            count += 1
    return found[:count][np.argsort(parameters[:count])]


@njit(cache=True)
def _is_closed(first: np.ndarray, second: np.ndarray) -> bool:
    """Return whether every edge ``(first, second)`` occurs twice, in either direction."""
    for edge in range(len(first)):
        count = 0
        for other in range(len(first)):
            count += (first[other] == first[edge] and second[other] == second[edge]) or (
                first[other] == second[edge] and second[other] == first[edge]
            )
        if count != 2:
            return False
    return True


@njit(cache=True)
def _polyhedron_records(
    cells: np.ndarray,
    points: np.ndarray,
    face_nodes: np.ndarray,
    face_offsets: np.ndarray,
    cell_faces: np.ndarray,
    cell_face_offset: np.ndarray,
    is_reversed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the VTK face streams of ``cells``.

    A stream holds its own length, the number of faces, and per face the number
    of nodes and the nodes. A hanging node of a neighbour face is inserted into
    the edges through it, because VTK needs faces that share whole edges.

    Returns the streams, the length of each, and the first cell whose faces do
    not close, or -1.
    """
    stream = np.empty(64 * len(cells) + 64, dtype=np.int64)
    lengths = np.empty(len(cells), dtype=np.int64)
    position = 0
    for index, cell in enumerate(cells):
        entries = np.arange(cell_face_offset[cell], cell_face_offset[cell + 1])
        n_nodes = 0
        for entry in entries:
            n_nodes += face_offsets[cell_faces[entry] + 1] - face_offsets[cell_faces[entry]]
        nodes = np.empty(n_nodes, dtype=np.int64)
        n_nodes = 0
        for entry in entries:
            for node in face_nodes[
                face_offsets[cell_faces[entry]] : face_offsets[cell_faces[entry] + 1]
            ]:
                nodes[n_nodes] = node
                n_nodes += 1
        candidates = np.unique(nodes)

        start = position
        edge_first = np.empty(n_nodes * len(candidates), dtype=np.int64)
        edge_second = np.empty_like(edge_first)
        n_edges = 0
        while start + 2 + len(entries) + len(edge_first) > len(stream):
            stream = np.concatenate((stream, np.empty_like(stream)))
        position += 2
        for entry in entries:
            face = face_nodes[face_offsets[cell_faces[entry]] : face_offsets[cell_faces[entry] + 1]]
            if is_reversed[entry]:
                face = face[::-1]
            count_position = position
            position += 1
            for corner in range(len(face)):
                stream[position] = face[corner]
                position += 1
                for node in _nodes_on_edge(
                    points, candidates, face[corner], face[(corner + 1) % len(face)]
                ):
                    stream[position] = node
                    position += 1
            count = position - count_position - 1
            stream[count_position] = count
            for corner in range(count):
                edge_first[n_edges] = stream[count_position + 1 + corner]
                edge_second[n_edges] = stream[count_position + 1 + (corner + 1) % count]
                n_edges += 1
        if not _is_closed(edge_first[:n_edges], edge_second[:n_edges]):
            return stream, lengths, cell
        stream[start] = position - start - 1
        stream[start + 1] = len(entries)
        lengths[index] = position - start
    return stream[:position], lengths, -1


def build_grid(mesh_data: dict[str, Any]) -> pv.UnstructuredGrid:
    """Return the cells of a mesh as a VTK grid in the order of the mesh.

    A cell with six quad faces that join eight nodes is a hexahedron, every
    other cell a polyhedron.

    Raises
    ------
    ValueError
        If the faces of a cell do not close.
    """
    points = mesh_data["vertex_position"]
    n_cells = mesh_data["n_cells"]
    corners = mesh_data.get("cell_vertex_indices")
    cell_types = mesh_data.get("cell_type_code")
    if (
        corners is not None
        and cell_types is not None
        and np.shape(corners) == (n_cells, 8)
        and np.all(np.asarray(cell_types) == HEXAHEDRON_CODE)
    ):
        cells = np.insert(np.asarray(corners, dtype=np.int64), 0, 8, axis=1)
        types = np.full(n_cells, pv.CellType.HEXAHEDRON, dtype=np.uint8)
        return pv.UnstructuredGrid(cells.ravel(), types, points)

    if mesh_data.get("cell_face_indices") is None or mesh_data.get("cell_face_offset") is None:
        mesh_data["cell_face_indices"], mesh_data["cell_face_offset"] = build_cell_face_csr(
            mesh_data["owners"], mesh_data["neighbours"], n_cells, mesh_data["n_faces"]
        )
    cell_faces = np.asarray(mesh_data["cell_face_indices"], dtype=np.int64)
    cell_face_offset = np.asarray(mesh_data["cell_face_offset"], dtype=np.int64)
    is_reversed = mesh_data.get("cell_face_reversed")
    if is_reversed is None:
        is_reversed = _reversed_entries(
            cell_faces, cell_face_offset, np.asarray(mesh_data["neighbours"], dtype=np.int64)
        )
    connectivity = (
        *pack_face_nodes(mesh_data["faces"]),
        cell_faces,
        cell_face_offset,
        np.asarray(is_reversed, dtype=np.bool_),
    )
    corners, is_hexahedron = _hexahedra(*connectivity)
    hexahedra, polyhedra = np.flatnonzero(is_hexahedron), np.flatnonzero(~is_hexahedron)
    records, record_lengths, open_cell = _polyhedron_records(
        polyhedra, np.ascontiguousarray(points, dtype=np.float64), *connectivity
    )
    if open_cell >= 0:
        raise ValueError(f"The faces of cell {open_cell} do not close, so VTK cannot show it")

    lengths = np.full(n_cells, 9, dtype=np.int64)
    lengths[polyhedra] = record_lengths
    starts = np.cumsum(lengths) - lengths
    cells = np.empty(int(lengths.sum()), dtype=np.int64)
    cells[starts[hexahedra]] = 8
    cells[starts[hexahedra, np.newaxis] + np.arange(1, 9)] = corners[hexahedra]
    in_polyhedron = np.repeat(~is_hexahedron, lengths)
    cells[in_polyhedron] = records
    types = np.where(is_hexahedron, pv.CellType.HEXAHEDRON, pv.CellType.POLYHEDRON)
    return pv.UnstructuredGrid(cells, types.astype(np.uint8), points)


def mesh_cell_fields(
    mesh_data: Mapping[str, Any], cell_volume: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Return the cell fields that describe the mesh itself.

    ``cell_size`` is the edge in m of the octree cell before the projection
    onto the surface, ``cell_volume`` the volume in m^3 and
    ``cell_equivalent_size`` its cube root in m. A mesh whose geometry has not
    been computed yet is written without the last two.
    """
    fields = {
        output_name: np.asarray(mesh_data[name])
        for name, output_name in (
            ("cell_sizes", "cell_size"),
            ("cell_levels", "refinement_level"),
            ("boundary_layer_index", "boundary_layer_index"),
        )
        if mesh_data.get(name) is not None
    }
    if cell_volume is not None:
        fields["cell_volume"] = np.asarray(cell_volume)
        fields["cell_equivalent_size"] = np.cbrt(cell_volume)
    return fields


class VTKExporter:
    """Write cell fields of one mesh as VTU files.

    The grid is built once; each file takes the vertex positions of its time.

    Parameters
    ----------
    mesh_data : dict
        Mesh of the solver; see :class:`~openonda.fvm.mesh.data.MeshData`.
    output : Output, optional
        Precision and compression of the files.
    """

    def __init__(self, mesh_data: dict[str, Any], output: Output | None = None) -> None:
        self.mesh_data = mesh_data
        self.output = output or Output()
        self._grid = build_grid(mesh_data)

    def export(
        self,
        filename: str | Path,
        fields: Mapping[str, np.ndarray],
        *,
        point_fields: Mapping[str, np.ndarray] | None = None,
        vertex_position: np.ndarray | None = None,
    ) -> None:
        """Write one VTU file.

        Parameters
        ----------
        filename : str or pathlib.Path
            File to write.
        fields : mapping
            Cell fields; the values of boundary faces after the cells are left out.
        point_fields : mapping, optional
            Fields with one value per mesh vertex.
        vertex_position : numpy.ndarray, optional
            Vertex positions in m; those of the mesh when omitted.

        Raises
        ------
        ValueError
            If the length of a field fits neither the cells nor the vertices.
        """
        mesh, grid = self.mesh_data, self._grid
        points = mesh["vertex_position"] if vertex_position is None else vertex_position
        if not np.array_equal(grid.points, points):
            grid.points = np.array(points, dtype=np.float64)

        n_cells = mesh["n_cells"]
        n_with_boundary = n_cells + mesh["n_faces"] - mesh["n_interior_faces"]
        grid.cell_data.clear()
        for name, values in fields.items():
            if len(values) not in (n_cells, n_with_boundary):
                raise ValueError(
                    f"VTK field {name!r} has {len(values)} rows; expected {n_cells} cells "
                    f"or {n_with_boundary} cells and boundary faces"
                )
            grid.cell_data[name] = cast_for_write(values[:n_cells], self.output.precision)
        grid.point_data.clear()
        for name, values in (point_fields or {}).items():
            if len(values) != grid.n_points:
                raise ValueError(
                    f"VTK point field {name!r} has {len(values)} rows; expected {grid.n_points}"
                )
            grid.point_data[name] = cast_for_write(values, self.output.precision)
        write_vtk_dataset(grid, filename, compression=self.output.compression, uint64_header=True)
