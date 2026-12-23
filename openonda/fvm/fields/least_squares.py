"""Inverse-distance least-squares gradients.

The gradient ``G`` of a cell ``c`` minimises
``sum_k w_k (phi_k - phi_c - d_k . G)^2`` over its neighbours ``k``, which are
cells, periodic partners and boundary faces at the displacement ``d_k``, with
the weight ``w_k = 1 / |d_k|^2``. Hence
``G = M^-1 sum_k w_k d_k (phi_k - phi_c)`` with ``M = sum_k w_k d_k d_k``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ..mesh.data import GeometryData, MeshData, patch_slices
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy

# Largest condition number of the moment whose inverse comes from a QR factorization.
QR_CONDITION_LIMIT = 1.0e8


def _neighbour_pairs(
    mesh_data: MeshData,
    geo_data: GeometryData,
    selected: np.ndarray,
    *,
    boundary_values: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the cell, the field index of the neighbour and the displacement of each pair.

    ``selected`` is the mask of the cells whose pairs are listed. Boundary faces
    of ``empty`` patches are no neighbours; the other faces without a periodic
    partner are left out unless ``boundary_values`` is set.
    """
    n_cells, n_interior = mesh_data["n_cells"], mesh_data["n_interior_faces"]
    owners = mesh_data["owners"]
    neighbours = mesh_data["neighbours"][:n_interior]
    paired = mesh_data["boundary_neighbour_cell"]
    centres = geo_data["cell_centre"]
    parts = []
    for cells, others in ((owners[:n_interior], neighbours), (neighbours, owners[:n_interior])):
        used = selected[cells]
        cells, others = cells[used], others[used]
        parts.append((cells, others, centres[others] - centres[cells]))
    for patch in mesh_data["boundary"]:
        if boundary_strategy(patch["velocity_type"], "velocity") is BoundaryStrategy.EMPTY:
            continue
        patch_faces, _ = patch_slices(patch, mesh_data)
        faces = np.arange(patch_faces.start, patch_faces.stop)
        periodic = paired[faces] >= 0
        used = selected[owners[faces]] & (boundary_values | periodic)
        faces, periodic = faces[used], periodic[used]
        others = np.where(periodic, paired[faces], n_cells + faces - n_interior)
        parts.append((owners[faces], others, geo_data["cell_connection_vector"][faces]))
    cells, others, displacement = zip(*parts, strict=True)
    return np.concatenate(cells), np.concatenate(others), np.concatenate(displacement)


def _moments(
    rows: np.ndarray, displacement: np.ndarray, weight: np.ndarray, n_rows: int
) -> np.ndarray:
    """Return ``sum_k w_k d_k d_k`` of each row, shape ``(n_rows, 3, 3)``."""
    moment = np.empty((n_rows, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            products = weight * displacement[:, i] * displacement[:, j]
            moment[:, i, j] = np.bincount(rows, weights=products, minlength=n_rows)
            moment[:, j, i] = moment[:, i, j]
    return moment


def _inverse_square(displacement: np.ndarray) -> np.ndarray:
    """Return the weight ``1 / |d|^2`` of each pair."""
    return 1.0 / np.einsum("ki,ki->k", displacement, displacement)


def least_squares_geometry(mesh_data: MeshData, geo_data: GeometryData) -> dict[str, object]:
    """Build the gradient operator of a mesh whose boundary conditions are set.

    A moment that is singular, as in a layer one cell thick, or has a condition
    number above ``QR_CONDITION_LIMIT`` gets its pseudoinverse, so the
    gradient is zero along the directions the neighbours do not resolve.

    Parameters
    ----------
    mesh_data, geo_data : dict
        Mesh topology and geometry.

    Returns
    -------
    dict
        Entries of the geometry dictionary:
        ``least_squares_gradient_operator``, a sparse matrix in 1/m of shape
        ``(3 * n_owned_cells, n_cells + n_boundary_faces)`` with one row per
        cell and direction, and the condition number ``lsq_condition`` and the
        rank ``lsq_rank`` of the moment of each owned cell.
    """
    n_cells = mesh_data["n_cells"]
    n_owned = mesh_data.get("_n_owned", n_cells)
    cells, others, displacement = _neighbour_pairs(
        mesh_data, geo_data, np.arange(n_cells) < n_owned, boundary_values=True
    )
    weight = _inverse_square(displacement)
    moment = _moments(cells, displacement, weight, n_owned)

    singular_values = np.linalg.svd(moment, compute_uv=False, hermitian=True)
    tolerance = 3.0 * np.finfo(np.float64).eps * singular_values[:, :1]
    rank = np.sum(singular_values > tolerance, axis=1).astype(np.int8)
    smallest = singular_values[:, 2]
    condition = np.full(n_owned, np.inf)
    np.divide(singular_values[:, 0], smallest, out=condition, where=smallest > 0.0)

    regular = (rank == 3) & (condition <= QR_CONDITION_LIMIT)
    inverse = np.empty_like(moment)
    q, r = np.linalg.qr(moment[regular])
    inverse[regular] = np.linalg.solve(r, np.swapaxes(q, 1, 2))
    inverse[~regular] = np.linalg.pinv(moment[~regular])

    coefficient = np.einsum("kij,kj->ki", inverse[cells], weight[:, np.newaxis] * displacement)
    coefficient = coefficient.ravel()
    rows = (3 * cells[:, np.newaxis] + np.arange(3)).ravel()
    operator = sparse.csr_matrix(
        (
            np.concatenate([coefficient, -coefficient]),
            (np.tile(rows, 2), np.repeat(np.concatenate([others, cells]), 3)),
        ),
        shape=(3 * n_owned, n_cells + mesh_data["n_faces"] - mesh_data["n_interior_faces"]),
    )
    return {
        "least_squares_gradient_operator": operator,
        "lsq_condition": condition,
        "lsq_rank": rank,
    }


@dataclass(frozen=True)
class BoundaryStencil:
    """Least-squares gradients of the cells behind selected boundary faces.

    Attributes
    ----------
    face_rows : numpy.ndarray, shape (n_selected_faces,)
        Row of the owner cell of each selected face.
    cells, neighbours : numpy.ndarray, shape (n_pairs,)
        Field indices of the two values of each pair.
    reduction : scipy.sparse.csr_matrix, shape (3 * n_rows, n_pairs)
        Gradient in 1/m from the differences of the pairs.
    projector : numpy.ndarray, shape (n_rows, 3, 3)
        Projector onto the directions that the neighbours resolve.
    """

    face_rows: np.ndarray
    cells: np.ndarray
    neighbours: np.ndarray
    reduction: sparse.csr_matrix
    projector: np.ndarray

    def increment(self, values: np.ndarray, displacement: np.ndarray) -> np.ndarray:
        """Return the change of a vector field over a displacement from the owner cell of each face.

        A component of the displacement that the neighbours do not resolve
        contributes nothing; see :meth:`unresolved`.
        """
        differences = values[self.neighbours] - values[self.cells]
        gradient = (self.reduction @ differences).reshape(-1, 3, values.shape[1])
        return np.einsum("fi,fic->fc", displacement, gradient[self.face_rows])

    def unresolved(self, displacement: np.ndarray) -> np.ndarray:
        """Return the part of a displacement per face that the neighbours do not resolve, in m."""
        rest = displacement - np.einsum("fij,fj->fi", self.projector[self.face_rows], displacement)
        limit = 1e-8 * np.linalg.norm(displacement, axis=1) + 1e-13
        rest[np.linalg.norm(rest, axis=1) <= limit] = 0.0
        return rest


def boundary_stencil(
    mesh_data: MeshData,
    geo_data: GeometryData,
    faces: np.ndarray,
    *,
    boundary_values: bool = False,
) -> BoundaryStencil:
    """Return the least-squares stencil of the owner cells of boundary faces.

    Without ``boundary_values`` the neighbours are cells only, so the gradient
    does not depend on the order in which the boundary conditions are applied.
    The halo values of the field must be current; nothing is communicated here.
    Stencils are kept in the geometry until the mesh moves.
    """
    stencils = geo_data.setdefault("_boundary_stencils", {})
    key = (faces.tobytes(), boundary_values)
    if key not in stencils:
        stencils[key] = _build_boundary_stencil(mesh_data, geo_data, faces, boundary_values)
    return stencils[key]


def _build_boundary_stencil(
    mesh_data: MeshData, geo_data: GeometryData, faces: np.ndarray, boundary_values: bool
) -> BoundaryStencil:
    """Build the stencil that :func:`boundary_stencil` keeps."""
    owner_cells, face_rows = np.unique(mesh_data["owners"][faces], return_inverse=True)
    row_of_cell = np.full(mesh_data["n_cells"], -1)
    row_of_cell[owner_cells] = np.arange(len(owner_cells))
    cells, neighbours, displacement = _neighbour_pairs(
        mesh_data, geo_data, row_of_cell >= 0, boundary_values=boundary_values
    )
    rows = row_of_cell[cells]
    weight = _inverse_square(displacement)
    moment = _moments(rows, displacement, weight, len(owner_cells))
    inverse = np.linalg.pinv(moment, rcond=1e-10, hermitian=True)
    coefficient = np.einsum("kij,kj->ki", inverse[rows], weight[:, np.newaxis] * displacement)
    reduction = sparse.csr_matrix(
        (
            coefficient.ravel(),
            (
                (3 * rows[:, np.newaxis] + np.arange(3)).ravel(),
                np.repeat(np.arange(len(rows)), 3),
            ),
        ),
        shape=(3 * len(owner_cells), len(rows)),
    )
    return BoundaryStencil(face_rows, cells, neighbours, reduction, inverse @ moment)
