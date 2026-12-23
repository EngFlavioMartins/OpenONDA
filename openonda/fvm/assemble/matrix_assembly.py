"""Sparse matrix and right-hand side of finite-volume face coefficients.

A face with the flux ``owner * x_P + neighbour * x_N + explicit`` adds this
flux to the balance of its owner cell ``P`` and subtracts it from that of its
neighbour cell ``N``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from openonda.core._numba import cacheable_njit as njit

from ..mesh.data import MeshData


@dataclass(frozen=True)
class _CSRPattern:
    """Sparsity pattern of a mesh and the matrix entries that its faces write to.

    ``diagonal_slots`` has one entry per cell. ``offdiagonal_slots`` holds the
    owner rows of the interior faces, then their neighbour rows, then the owner
    rows of the cyclic faces.
    """

    indices: np.ndarray
    indptr: np.ndarray
    diagonal_slots: np.ndarray
    offdiagonal_slots: np.ndarray


class MatrixAssemblyWorkspace:
    """One reusable sparse matrix with the pattern of a mesh.

    Every assembly overwrites the values of the same matrix; copy the matrix to
    keep its coefficients. The linear solvers store the factorization and the
    multigrid hierarchy that belong to the matrix here.

    Parameters
    ----------
    mesh_data : MeshData
        Mesh whose topology, including the cyclic pairs, gives the pattern.

    Attributes
    ----------
    matrix : scipy.sparse.csr_matrix, shape (n_cells, n_cells)
        Matrix of the last assembly.
    diagonal_slots : numpy.ndarray, shape (n_cells,)
        Position of each diagonal entry in ``matrix.data`` and in the data of its copies.
    direct_factorization, amg_hierarchy : object or None
        Data that :mod:`openonda.fvm.solve.linear_interface` keeps between solves.
    """

    def __init__(self, mesh_data: MeshData) -> None:
        pattern = _csr_pattern(mesh_data)
        n_cells = mesh_data["n_cells"]
        self.matrix = csr_matrix(
            (np.zeros(len(pattern.indices)), pattern.indices, pattern.indptr),
            shape=(n_cells, n_cells),
            copy=False,
        )
        self.diagonal_slots = pattern.diagonal_slots
        self.direct_factorization: object | None = None
        self.amg_hierarchy: tuple[object, np.ndarray] | None = None
        self._mesh_data = mesh_data
        self._offdiagonal_slots = pattern.offdiagonal_slots

    def assemble(self, owner: np.ndarray, neighbour: np.ndarray) -> csr_matrix:
        """Overwrite the matrix with the implicit face coefficients and return it.

        Parameters
        ----------
        owner, neighbour : numpy.ndarray, shape (n_faces,)
            Coefficients of the owner and neighbour value in each face flux.
        """
        mesh_data = self._mesh_data
        _fill_matrix(
            self.matrix.data,
            self.diagonal_slots,
            self._offdiagonal_slots,
            owner,
            neighbour,
            mesh_data["owners"],
            mesh_data["neighbours"],
            mesh_data["boundary_neighbour_cell"],
            mesh_data["n_interior_faces"],
        )
        return self.matrix


def _csr_pattern(mesh_data: MeshData) -> _CSRPattern:
    """Return the sparsity pattern of a mesh, built once and kept in ``mesh_data``."""
    pattern = mesh_data.get("_fvm_csr_pattern")
    if pattern is None:
        arrays = _build_csr_pattern(
            mesh_data["owners"],
            mesh_data["neighbours"],
            mesh_data["boundary_neighbour_cell"],
            mesh_data["n_cells"],
            mesh_data["n_interior_faces"],
        )
        for array in arrays:
            array.setflags(write=False)
        pattern = mesh_data["_fvm_csr_pattern"] = _CSRPattern(*arrays)
    return pattern


def copy_values(matrix: csr_matrix) -> csr_matrix:
    """Return a matrix with its own values that shares the sparsity pattern of ``matrix``."""
    return csr_matrix(
        (matrix.data.copy(), matrix.indices, matrix.indptr), shape=matrix.shape, copy=False
    )


def prepare_matrix_assembly(mesh_data: MeshData) -> None:
    """Build the sparsity pattern of a mesh and keep it in ``mesh_data``."""
    _csr_pattern(mesh_data)


@njit(cache=True)
def _cell_rows(
    owners: np.ndarray, neighbours: np.ndarray, paired: np.ndarray, n_cells: int, n_interior: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the columns of each matrix row, unsorted and with duplicates, and the row offsets."""
    lengths = np.ones(n_cells, dtype=np.int64)
    for face in range(len(owners)):
        if face < n_interior:
            lengths[owners[face]] += 1
            lengths[neighbours[face]] += 1
        elif paired[face] >= 0:
            lengths[owners[face]] += 1
    if lengths.sum() > 2_147_483_647:
        raise OverflowError("the matrix of this mesh has too many entries for 32-bit indices")

    offsets = np.empty(n_cells + 1, dtype=np.int32)
    offsets[0] = 0
    for row in range(n_cells):
        offsets[row + 1] = offsets[row] + lengths[row]
    columns = np.empty(offsets[-1], dtype=np.int32)
    cursor = offsets[:-1].copy()
    for row in range(n_cells):
        columns[cursor[row]] = row
        cursor[row] += 1
    for face in range(len(owners)):
        owner = owners[face]
        other = neighbours[face] if face < n_interior else paired[face]
        if other >= 0:
            columns[cursor[owner]] = other
            cursor[owner] += 1
            if face < n_interior:
                columns[cursor[other]] = owner
                cursor[other] += 1
    return columns, offsets


@njit(cache=True)
def _sort_unique_rows(columns: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the matrix pattern with sorted, distinct columns; ``columns`` is sorted in place.

    Rows hold a few entries, so insertion sort needs no work arrays.
    """
    n_rows = len(offsets) - 1
    indptr = np.empty(n_rows + 1, dtype=np.int32)
    indptr[0] = 0
    for row in range(n_rows):
        start, stop = offsets[row], offsets[row + 1]
        for position in range(start + 1, stop):
            value = columns[position]
            previous = position - 1
            while previous >= start and columns[previous] > value:
                columns[previous + 1] = columns[previous]
                previous -= 1
            columns[previous + 1] = value
        n_distinct = 1
        for position in range(start + 1, stop):
            n_distinct += columns[position] != columns[position - 1]
        indptr[row + 1] = indptr[row] + n_distinct

    indices = np.empty(indptr[-1], dtype=np.int32)
    destination = 0
    for row in range(n_rows):
        for position in range(offsets[row], offsets[row + 1]):
            if position == offsets[row] or columns[position] != columns[position - 1]:
                indices[destination] = columns[position]
                destination += 1
    return indices, indptr


@njit(cache=True)
def _entry(indices: np.ndarray, indptr: np.ndarray, row: int, column: int) -> int:
    """Return the position of ``(row, column)`` in the sorted matrix data."""
    position = indptr[row]
    while indices[position] != column:
        position += 1
    return position


@njit(cache=True)
def _build_csr_pattern(
    owners: np.ndarray, neighbours: np.ndarray, paired: np.ndarray, n_cells: int, n_interior: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the fields of :class:`_CSRPattern` for one mesh.

    ``paired`` holds the paired cell of each cyclic face and -1 on other faces.
    """
    indices, indptr = _sort_unique_rows(
        *_cell_rows(owners, neighbours, paired, n_cells, n_interior)
    )
    diagonal_slots = np.empty(n_cells, dtype=np.int32)
    for cell in range(n_cells):
        diagonal_slots[cell] = _entry(indices, indptr, cell, cell)
    n_paired = 0
    for face in range(n_interior, len(owners)):
        n_paired += paired[face] >= 0
    offdiagonal_slots = np.empty(2 * n_interior + n_paired, dtype=np.int32)
    for face in range(n_interior):
        owner, neighbour = owners[face], neighbours[face]
        offdiagonal_slots[face] = _entry(indices, indptr, owner, neighbour)
        offdiagonal_slots[n_interior + face] = _entry(indices, indptr, neighbour, owner)
    slot = 2 * n_interior
    for face in range(n_interior, len(owners)):
        if paired[face] >= 0:
            offdiagonal_slots[slot] = _entry(indices, indptr, owners[face], paired[face])
            slot += 1
    return indices, indptr, diagonal_slots, offdiagonal_slots


@njit(cache=True)
def _fill_matrix(
    data: np.ndarray,
    diagonal_slots: np.ndarray,
    offdiagonal_slots: np.ndarray,
    owner_coefficient: np.ndarray,
    neighbour_coefficient: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    paired: np.ndarray,
    n_interior: int,
) -> None:
    """Overwrite the matrix data with the sums of the face coefficients."""
    data[:] = 0.0
    for face in range(n_interior):
        data[diagonal_slots[owners[face]]] += owner_coefficient[face]
        data[offdiagonal_slots[face]] += neighbour_coefficient[face]
        data[offdiagonal_slots[n_interior + face]] -= owner_coefficient[face]
        data[diagonal_slots[neighbours[face]]] -= neighbour_coefficient[face]
    slot = 2 * n_interior
    for face in range(n_interior, len(owners)):
        data[diagonal_slots[owners[face]]] += owner_coefficient[face]
        if paired[face] >= 0:
            data[offdiagonal_slots[slot]] += neighbour_coefficient[face]
            slot += 1


@njit(cache=True)
def _net_inflow(
    flux: np.ndarray, owners: np.ndarray, neighbours: np.ndarray, n_cells: int, n_interior: int
) -> np.ndarray:
    """Return the net flux into each cell of every column of ``flux``."""
    result = np.zeros((n_cells, flux.shape[1]))
    for face in range(len(owners)):
        for column in range(flux.shape[1]):
            result[owners[face], column] -= flux[face, column]
            if face < n_interior:
                result[neighbours[face], column] += flux[face, column]
    return result


def assemble_rhs(explicit: np.ndarray, mesh_data: MeshData) -> np.ndarray:
    """Return the right-hand side of the explicit face fluxes: their net flux into each cell.

    Parameters
    ----------
    explicit : numpy.ndarray, shape (n_faces,) or (n_faces, n_components)
        Face fluxes, positive from owner to neighbour and out of the domain.
    mesh_data : MeshData
        Mesh topology.

    Returns
    -------
    numpy.ndarray, shape (n_cells,) or (n_cells, n_components)
    """
    flux = explicit if explicit.ndim == 2 else explicit[:, np.newaxis]
    result = _net_inflow(
        flux,
        mesh_data["owners"],
        mesh_data["neighbours"],
        mesh_data["n_cells"],
        mesh_data["n_interior_faces"],
    )
    return result if explicit.ndim == 2 else result[:, 0]
