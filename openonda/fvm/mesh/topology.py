"""Connectivity of cells, faces and vertices as packed arrays."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import chain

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


def sorted_vertex_keys(nodes: np.ndarray, offsets: np.ndarray, width: int) -> np.ndarray:
    """Return a sortable key per packed face: its sorted vertices, padded with -1 to ``width``.

    Two faces have equal keys exactly when they have the same vertices.
    """
    lengths = np.diff(offsets)
    face_ids = np.repeat(np.arange(len(lengths)), lengths)
    order = np.lexsort((nodes, face_ids))
    rows = np.full((len(lengths), width), -1, dtype=np.int64)
    rows[face_ids[order], np.arange(len(nodes)) - offsets[face_ids[order]]] = nodes[order]
    key = np.dtype([(f"vertex_{index}", np.int64) for index in range(width)])
    return np.ascontiguousarray(rows).view(key).reshape(-1)


def face_vertex_keys(faces: list[np.ndarray] | np.ndarray, width: int | None = None) -> np.ndarray:
    """Return :func:`sorted_vertex_keys` of faces, padded to the widest face by default."""
    nodes, offsets = pack_face_nodes(faces)
    if width is None:
        width = int(np.diff(offsets).max(initial=0))
    return sorted_vertex_keys(nodes, offsets, width)


def last_key_matches(keys: np.ndarray, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the index of the last key equal to each query and whether there is one."""
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    positions = np.searchsorted(ordered, queries, side="right") - 1
    if not len(ordered):
        return np.zeros(len(queries), dtype=np.int64), np.zeros(len(queries), dtype=bool)
    clipped = np.maximum(positions, 0)
    return order[clipped], (positions >= 0) & (ordered[clipped] == queries)


def renumbered_rows(rows: Sequence[Sequence[int]], new_ids: np.ndarray) -> list[list[int]]:
    """Return rows of ids in which each id is replaced by ``new_ids[id]``."""
    counts = [len(row) for row in rows]
    flat = np.fromiter(chain.from_iterable(rows), dtype=np.int64, count=sum(counts))
    renumbered = new_ids[flat].tolist()
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64))).tolist()
    return [renumbered[start:stop] for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]
