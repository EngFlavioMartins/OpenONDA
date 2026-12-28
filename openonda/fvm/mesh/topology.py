"""Connectivity of cells, faces and vertices as packed arrays."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from openonda.core._numba import cacheable_njit as njit


@njit(cache=True)
def _fill_cell_face_indices(
    owners: np.ndarray, neighbours: np.ndarray, offsets: np.ndarray, n_interior: int, n_faces: int
) -> np.ndarray:
    """Return the faces of each cell in ascending order, cell after cell."""
    result = np.empty(offsets[-1], dtype=np.int32)
    cursor = offsets[:-1].copy()
    for face in range(n_faces):
        owner = owners[face]
        result[cursor[owner]] = face
        cursor[owner] += 1
        if face < n_interior:
            neighbour = neighbours[face]
            result[cursor[neighbour]] = face
            cursor[neighbour] += 1
    return result


def unpaired_boundary_cells(n_faces: int) -> np.ndarray:
    """Return ``boundary_neighbour_cell`` of a mesh without cyclic pairing: ``-1`` on every face."""
    return np.full(n_faces, -1, dtype=np.int32)


def build_cell_face_csr(
    owners: np.ndarray, neighbours: np.ndarray, n_cells: int, n_faces: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the faces of all cells in one array and the position of each cell in it.

    Parameters
    ----------
    owners : numpy.ndarray
        Owner cell of every face.
    neighbours : numpy.ndarray
        Neighbour cell of the interior faces, which come first.
    n_cells, n_faces : int
        Numbers of cells and faces.

    Returns
    -------
    faces : numpy.ndarray
        Faces of cell 0, then of cell 1, and so on, ``int32``.
    offsets : numpy.ndarray
        ``faces[offsets[c] : offsets[c + 1]]`` are the faces of cell ``c``, ``int32``.

    Raises
    ------
    OverflowError
        If the mesh has more cell faces than 32-bit integers can number.
    """
    owners = np.ascontiguousarray(owners, dtype=np.int32)
    neighbours = np.ascontiguousarray(neighbours, dtype=np.int32)
    n_interior = len(neighbours)
    counts = np.bincount(owners, minlength=n_cells)
    counts += np.bincount(neighbours, minlength=n_cells)
    if int(counts.sum()) > np.iinfo(np.int32).max:
        raise OverflowError("FVM cell-face topology exceeds 32-bit addressing")
    offsets = np.empty(n_cells + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return _fill_cell_face_indices(owners, neighbours, offsets, n_interior, n_faces), offsets


def pack_face_nodes(
    faces: Sequence[np.ndarray] | np.ndarray, dtype: type[np.integer] = np.int64
) -> tuple[np.ndarray, np.ndarray]:
    """Return the vertices of all faces in one array and the position of each face in it.

    Parameters
    ----------
    faces : numpy.ndarray or sequence of numpy.ndarray
        Vertices of each face, as a table when all faces have equally many.
    dtype : type, default=numpy.int64
        Integer type of the vertices.

    Returns
    -------
    nodes : numpy.ndarray
        Vertices of face 0, then of face 1, and so on.
    offsets : numpy.ndarray
        ``nodes[offsets[f] : offsets[f + 1]]`` are the vertices of face ``f``, ``int64``.
    """
    if isinstance(faces, np.ndarray) and faces.ndim == 2:
        offsets = np.arange(len(faces) + 1, dtype=np.int64) * faces.shape[1]
        return np.ascontiguousarray(faces, dtype=dtype).reshape(-1), offsets
    offsets = np.zeros(len(faces) + 1, dtype=np.int64)
    np.cumsum(np.fromiter(map(len, faces), dtype=np.int64, count=len(faces)), out=offsets[1:])
    nodes = np.concatenate(faces) if len(faces) else np.empty(0)
    return np.ascontiguousarray(nodes, dtype=dtype), offsets


def packed_entries(offsets: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return where the entries of some rows of a packed array are.

    Parameters
    ----------
    offsets : numpy.ndarray
        Position of each row in the packed array, one more than there are rows.
    rows : numpy.ndarray
        Rows to select.

    Returns
    -------
    entries : numpy.ndarray
        Positions of the entries of ``rows[0]``, then of ``rows[1]``, and so on.
    selected_offsets : numpy.ndarray
        Position of each selected row in ``entries``.
    """
    starts = np.asarray(offsets[rows], dtype=np.int64)
    lengths = offsets[np.asarray(rows) + 1] - starts
    selected_offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
    entries = np.arange(selected_offsets[-1]) + np.repeat(starts - selected_offsets[:-1], lengths)
    return entries, selected_offsets


def unpack_faces(nodes: np.ndarray, offsets: np.ndarray) -> np.ndarray | list[np.ndarray]:
    """Return packed faces as a table if all have equally many vertices, else as a list."""
    lengths = np.diff(offsets)
    if len(lengths) and np.all(lengths == lengths[0]):
        return nodes.reshape(-1, lengths[0])
    stops = offsets.tolist()
    return [nodes[start:stop] for start, stop in zip(stops[:-1], stops[1:], strict=True)]


def pack_rows(rows: np.ndarray, values: np.ndarray, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Collect ``values`` by their row, in the order in which they are given.

    Returns
    -------
    packed : numpy.ndarray
        Values of row 0, then of row 1, and so on.
    offsets : numpy.ndarray
        Position of each row in ``packed``, one more than there are rows.
    """
    counts = np.bincount(rows, minlength=n_rows)
    return values[np.argsort(rows, kind="stable")], np.concatenate(([0], np.cumsum(counts)))
