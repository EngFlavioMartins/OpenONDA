"""Gauss and inverse-distance least-squares gradients."""

import numpy as np
from scipy import sparse

from openonda.core._numba import cacheable_njit as njit

from ..mesh.data import BoundaryPatchData, GeometryData, LeastSquaresGeometry, MeshData
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy

_LSQ_QR_CONDITION_LIMIT = 1.0e8

GAUSS_SKEW_CORRECTIONS = 2
"""Fixed-point passes that move Gauss face values to the face centroids.

On Kuhn tetrahedra the gradient error after two passes differs from the
converged value by less than 1 %."""


def _is_empty_boundary(boundary: BoundaryPatchData, *, allow_source_type: bool = False) -> bool:
    type_u = boundary.get("velocity_type")
    if type_u is not None:
        strategy = boundary_strategy(type_u, "velocity")
    elif boundary.get("boundary_condition_type") is None and allow_source_type:
        return boundary.get("type") == "empty"
    else:
        strategy = boundary_strategy(boundary.get("boundary_condition_type"), "scalar")
    return strategy is BoundaryStrategy.EMPTY


def _correct_boundary_gradient(
    field_gradient: np.ndarray,
    field_values: np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
) -> np.ndarray:
    """Replace the wall-normal part of a boundary gradient with the exact snGrad.

    The boundary-gradient correction - which *both* the
    Gauss and least-squares schemes call at the end of ``calcGrad`` - overwrites
    the normal component of the patch gradient with the boundary condition's own
    surface-normal derivative::

        gGrad_b += n * (snGrad_b - (n & gGrad_b))

    Extrapolating the owner-cell gradient instead leaves the normal component
    reconstructed from a one-sided stencil that never saw the boundary value.
    At a no-slip wall, where ``velocity`` goes to zero over half a cell, that is the
    dominant part of the tensor, so anything consuming a boundary-face gradient
    (the viscous stress, wall traction, Rhie-Chow) starts from the wrong number.

    ``snGrad`` is taken from the face value the boundary conditions already
    wrote, subtracting the owner gradient's tangential-displacement increment
    before dividing by ``n . (Cf - CP)``. Without that skew correction, even
    exact affine face values introduce a false normal derivative. Coupled (cyclic) and empty patches
    are skipped, exactly as the ``!coupled()`` guard does upstream.
    """
    n_cells = mesh_data["n_cells"]
    n_interior = mesh_data["n_interior_faces"]
    n_faces = mesh_data["n_faces"]
    if n_faces == n_interior:
        return field_gradient

    owners = mesh_data["owners"]
    face_area_vector = geo_data["face_area_vector"]
    cell_connection_vector = geo_data.get("cell_connection_vector")
    face_centre = geo_data.get("face_centre")
    cell_centre = geo_data.get("cell_centre")
    boundary_neighbour_cell = mesh_data["boundary_neighbour_cell"]

    for boundary in mesh_data["boundary"]:
        if _is_empty_boundary(boundary, allow_source_type=True):
            continue
        start = boundary["start_face"]
        n_patch_faces = boundary["n_faces"]
        faces = np.arange(start, start + n_patch_faces)
        if np.any(boundary_neighbour_cell[faces] >= 0):
            continue  # coupled patch: leave the gradient untouched

        ghosts = n_cells + (faces - n_interior)
        owner_cells = owners[faces]
        sf = face_area_vector[faces]
        area = np.linalg.norm(sf, axis=1)
        normals = sf / np.maximum(area, 1e-300)[:, np.newaxis]

        # deltaCoeffs = 1 / (n . (Cf - CP)); guard a degenerate normal distance.
        if cell_connection_vector is not None:
            owner_to_face = cell_connection_vector[faces]
        elif face_centre is not None and cell_centre is not None:
            owner_to_face = face_centre[faces] - cell_centre[owner_cells]
        else:
            raise KeyError(
                "Boundary-gradient correction requires cell_connection_vector or both "
                "face_centre and cell_centre"
            )
        normal_distance = np.sum(normals * owner_to_face, axis=1)
        delta_coeffs = 1.0 / np.where(np.abs(normal_distance) < 1e-300, 1e-300, normal_distance)

        # sn_grad[face, component]; field_gradient is (n_total, 3, n_components).
        sn_grad = (field_values[ghosts] - field_values[owner_cells]) * delta_coeffs[:, np.newaxis]
        tangent_displacement = owner_to_face - normal_distance[:, np.newaxis] * normals
        skew = np.linalg.norm(tangent_displacement, axis=1) > (
            1.0e-12 * np.linalg.norm(owner_to_face, axis=1)
        )
        if np.any(skew):
            skew_increment = np.einsum(
                "fd,fdc->fc", tangent_displacement[skew], field_gradient[owner_cells[skew]]
            )
            sn_grad[skew] -= skew_increment * delta_coeffs[skew, np.newaxis]
        patch_grad = field_gradient[ghosts]
        normal_part = np.einsum("fd,fdc->fc", normals, patch_grad)
        field_gradient[ghosts] += (
            normals[:, :, np.newaxis] * (sn_grad - normal_part)[:, np.newaxis, :]
        )

    return field_gradient


@njit(cache=True)
def _accumulate_gauss_interior(
    values: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    weights: np.ndarray,
    areas: np.ndarray,
    n_faces: int,
    result: np.ndarray,
) -> None:
    for face in range(n_faces):
        owner, neighbour = owners[face], neighbours[face]
        weight = weights[face]
        for component in range(values.shape[1]):
            value = weight * values[neighbour, component] + (1 - weight) * values[owner, component]
            for axis in range(3):
                contribution = value * areas[face, axis]
                result[owner, axis, component] += contribution
                result[neighbour, axis, component] -= contribution


@njit(cache=True)
def _accumulate_gauss_boundary(
    values: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    weights: np.ndarray,
    areas: np.ndarray,
    n_cells: int,
    n_interior: int,
    start: int,
    end: int,
    result: np.ndarray,
) -> None:
    for face in range(start, end):
        owner = owners[face]
        neighbour = neighbours[face]
        for component in range(values.shape[1]):
            value = values[n_cells + face - n_interior, component]
            if neighbour >= 0:
                weight = weights[face]
                value = (
                    weight * values[neighbour, component] + (1 - weight) * values[owner, component]
                )
            for axis in range(3):
                result[owner, axis, component] += value * areas[face, axis]


def _compute_gauss_gradient_compiled(
    field_values: np.ndarray, mesh_data: MeshData, geo_data: GeometryData
) -> np.ndarray:
    n_cells = mesh_data["n_cells"]
    n_interior = mesh_data["n_interior_faces"]
    owners = mesh_data["owners"]
    weights = geo_data["face_interpolation_weight"]
    areas = geo_data["face_area_vector"]
    result = np.zeros((len(field_values), 3, field_values.shape[1]))
    _accumulate_gauss_interior(
        field_values, owners, mesh_data["neighbours"], weights, areas, n_interior, result
    )
    neighbours = mesh_data["boundary_neighbour_cell"]
    for boundary in mesh_data["boundary"]:
        if not _is_empty_boundary(boundary):
            start = boundary["start_face"]
            _accumulate_gauss_boundary(
                field_values,
                owners,
                neighbours,
                weights,
                areas,
                n_cells,
                n_interior,
                start,
                start + boundary["n_faces"],
                result,
            )
    result[:n_cells] /= geo_data["cell_volume"][:, None, None]
    return _finish_gauss_gradient(result, field_values, mesh_data, geo_data)


def compute_gauss_gradient(
    field_values: np.ndarray, mesh_data: MeshData, geo_data: GeometryData
) -> np.ndarray:
    """Compute cell gradients with the linear Gauss theorem.

    Uses compiled face accumulation with linear face interpolation, skewness
    correction (:func:`_correct_gauss_skewness`) and boundary-normal
    correction.

    Parameters
    ----------
    field_values : numpy.ndarray
        Cell/ghost values with shape ``(n_total,)`` for a scalar or
        ``(n_total, n_components)`` for a vector of components. Values may
        carry arbitrary physical units; the returned gradient is per metre.
    mesh_data : dict
        Native mesh topology with cell/face counts, owner/neighbour indices,
        boundary patches, and optional coupled-face metadata.
    geo_data : dict
        Geometry arrays including face area vectors (m^2), interpolation
        weights, and cell volumes (m^3).

    Returns
    -------
    numpy.ndarray
        Gradient field with shape ``(n_total, 3, n_components)``. The second
        axis is the spatial derivative direction and the third axis is the
        field component.

    Notes
    -----
    Boundary ghost values are copied/interpolated according to patch metadata,
    processor halos are exchanged when partitioned, and boundary-normal
    components are corrected using the patch ``snGrad`` values.
    """

    # Determine field type
    if field_values.ndim == 1:
        field_values = field_values.reshape(-1, 1)
    return _compute_gauss_gradient_compiled(field_values, mesh_data, geo_data)


@njit(cache=True)
def _skew_correction_pass(
    field_gradient: np.ndarray,
    uncorrected: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    paired: np.ndarray,
    weights: np.ndarray,
    connections: np.ndarray,
    face_centres: np.ndarray,
    cell_centres: np.ndarray,
    areas: np.ndarray,
    volumes: np.ndarray,
    n_cells: int,
    n_interior: int,
) -> None:
    """One fixed-point pass of :func:`_correct_gauss_skewness`, in compiled code.

    ``field_gradient[:n_cells]`` is replaced by ``uncorrected`` plus the
    face-centroid increments of the current ``field_gradient``, divided by the
    cell volume. Interior faces add to the owner and subtract from the
    neighbour; a cyclic face (``paired >= 0`` on a boundary face) adds to the
    owner only. Faces whose centroid offset is below ``1e-12`` of the cell
    distance carry no correction.
    """
    n_components = field_gradient.shape[2]
    correction = np.zeros((n_cells, 3, n_components))
    increment = np.empty(n_components)
    delta = np.empty(3)
    n_faces = len(owners)
    for face in range(n_faces):
        if face < n_interior:
            other = neighbours[face]
        else:
            other = paired[face - n_interior]
            if other < 0:
                continue
        owner = owners[face]
        weight = weights[face]
        offset_squared = 0.0
        connection_squared = 0.0
        for axis in range(3):
            delta[axis] = (
                face_centres[face, axis]
                - cell_centres[owner, axis]
                - weight * connections[face, axis]
            )
            offset_squared += delta[axis] * delta[axis]
            connection_squared += connections[face, axis] * connections[face, axis]
        if np.sqrt(offset_squared) <= 1e-12 * np.sqrt(connection_squared):
            continue
        for component in range(n_components):
            value = 0.0
            for axis in range(3):
                value += delta[axis] * (
                    weight * field_gradient[other, axis, component]
                    + (1.0 - weight) * field_gradient[owner, axis, component]
                )
            increment[component] = value
        for axis in range(3):
            for component in range(n_components):
                contribution = increment[component] * areas[face, axis]
                correction[owner, axis, component] += contribution
                if face < n_interior:
                    correction[other, axis, component] -= contribution
    for cell in range(n_cells):
        for axis in range(3):
            for component in range(n_components):
                field_gradient[cell, axis, component] = (
                    uncorrected[cell, axis, component]
                    + correction[cell, axis, component] / volumes[cell]
                )


@njit(cache=True)
def _has_skewed_face(
    owners: np.ndarray,
    paired: np.ndarray,
    weights: np.ndarray,
    connections: np.ndarray,
    face_centres: np.ndarray,
    cell_centres: np.ndarray,
    n_interior: int,
) -> bool:
    """Return whether any face would get a correction in :func:`_skew_correction_pass`."""
    for face in range(len(owners)):
        if face >= n_interior and paired[face - n_interior] < 0:
            continue
        owner = owners[face]
        weight = weights[face]
        offset_squared = 0.0
        connection_squared = 0.0
        for axis in range(3):
            delta = (
                face_centres[face, axis]
                - cell_centres[owner, axis]
                - weight * connections[face, axis]
            )
            offset_squared += delta * delta
            connection_squared += connections[face, axis] * connections[face, axis]
        if np.sqrt(offset_squared) > 1e-12 * np.sqrt(connection_squared):
            return True
    return False


def _correct_gauss_skewness(
    field_gradient: np.ndarray, mesh_data: MeshData, geo_data: GeometryData
) -> None:
    """Move the Gauss face values from the owner-neighbour line to the face centroid.

       Linear interpolation gives the value where the line between the two cell
       centres crosses the face plane.  On a skewed face that point is offset by
       ``delta = x_f - x_P - w d`` from the face centroid, and the Gauss sum is not
       exact even for a linear field.  Each pass adds ``(grad phi)_f * delta`` to the face
       value, with ``(grad phi)_f`` interpolated from the current cell gradients, and
       recomputes the cell gradients from the uncorrected sum plus this
       increment.  Interior and cyclic faces are corrected; a plain boundary face
       already uses its face-centre value.  ``field_gradient[:n_cells]`` is updated
    in place.
    """
    n_cells = mesh_data["n_cells"]
    n_interior = mesh_data["n_interior_faces"]
    n_faces = mesh_data["n_faces"]
    paired_boundary = mesh_data["boundary_neighbour_cell"][n_interior:n_faces]
    parallel = mesh_data.get("_parallel_context")
    partitioned = parallel is not None and parallel.is_partitioned
    # On a mesh without skewed faces both passes change nothing. The check runs on
    # every call because a deforming mesh can become skewed; all ranks must agree
    # before the halo exchanges are skipped.
    skewed = _has_skewed_face(
        mesh_data["owners"][:n_faces],
        paired_boundary,
        geo_data["face_interpolation_weight"],
        geo_data["cell_connection_vector"],
        geo_data["face_centre"],
        geo_data["cell_centre"],
        n_interior,
    )
    if partitioned:
        skewed = parallel.global_max(1.0 if skewed else 0.0) > 0.0
    if not skewed:
        return
    uncorrected = field_gradient[:n_cells].copy()
    for _ in range(GAUSS_SKEW_CORRECTIONS):
        if partitioned:
            parallel.exchange_halo(field_gradient[:n_cells])
        _skew_correction_pass(
            field_gradient,
            uncorrected,
            mesh_data["owners"][:n_faces],
            mesh_data["neighbours"],
            paired_boundary,
            geo_data["face_interpolation_weight"],
            geo_data["cell_connection_vector"],
            geo_data["face_centre"],
            geo_data["cell_centre"],
            geo_data["face_area_vector"],
            geo_data["cell_volume"],
            n_cells,
            n_interior,
        )


def _finish_gauss_gradient(
    field_gradient: np.ndarray,
    field_values: np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
) -> np.ndarray:
    _correct_gauss_skewness(field_gradient, mesh_data, geo_data)
    n_cells = mesh_data["n_cells"]
    n_interior_faces = mesh_data["n_interior_faces"]
    n_faces = mesh_data["n_faces"]
    n_boundary_faces = n_faces - n_interior_faces
    owners = mesh_data["owners"]
    # A localized rank contains every face needed for its owned cells, but
    # only a partial stencil for halo cells. Face schemes such as
    # linearUpwind and corrected laplacians interpolate gradients on both
    # sides of a processor face. Replace those partial halo gradients with
    # the complete values computed by their owning ranks, matching
    # Processor-patch gradient exchange.
    parallel = mesh_data.get("_parallel_context")
    if parallel is not None and parallel.is_partitioned:
        parallel.exchange_halo(field_gradient[:n_cells])

    # --- Boundary Gradients ---
    # Element gradients at boundaries equal to owner cell gradients
    # This provides a zero-gradient condition for the gradient field,
    # ensuring continuity for extrapolation/interpolation (e.g. in Rhie-Chow)
    # We apply this to ALL boundary faces, including 'empty' ones.
    i_boundary_elements = np.arange(n_cells, n_cells + n_boundary_faces)
    boundary_neighbour_cell = mesh_data["boundary_neighbour_cell"][n_interior_faces:n_faces]
    gradient_owners = np.where(
        boundary_neighbour_cell >= 0, boundary_neighbour_cell, owners[n_interior_faces:n_faces]
    )
    field_gradient[i_boundary_elements, :, :] = field_gradient[gradient_owners, :, :]
    _correct_boundary_gradient(field_gradient, field_values, mesh_data, geo_data)

    return field_gradient


def compute_lsq_geometry(mesh_data: MeshData, geo_data: GeometryData) -> LeastSquaresGeometry:
    """Precompute inverse-distance LSQ stencils and 3x3 inverses.

    Distances are in metres. ``least_squares_neighbour_weighted_displacement``
    therefore has units 1/m and ``least_squares_normal_matrix_inverse`` has
    units m^2. Rank-deficient stencils use a pseudoinverse.

    Parameters
    ----------
    mesh_data, geo_data : dict
        Native topology and computed geometry. Boundary/coupled neighbors are
        included in each owner-cell stencil.

    Returns
    -------
    LeastSquaresGeometry
        Reusable stencil indices, weighted displacements, inverse normal
        matrices, rank/condition diagnostics, and the ``"lsq"`` scheme tag.
    """
    n_cells = mesh_data["n_cells"]
    n_interior = mesh_data["n_interior_faces"]
    owners = mesh_data["owners"]
    neighbours = mesh_data["neighbours"]
    boundary = mesh_data["boundary"]
    cell_c = geo_data["cell_centre"]
    face_c = geo_data["face_centre"]

    owners_i = np.asarray(owners[:n_interior], dtype=np.int32)
    neighbours_i = np.asarray(neighbours[:n_interior], dtype=np.int32)
    dr_i = cell_c[neighbours_i] - cell_c[owners_i]

    owner_parts = [owners_i, neighbours_i]
    neighbour_parts = [neighbours_i, owners_i]
    displacement_parts = [dr_i, -dr_i]
    boundary_neighbour_cell = mesh_data["boundary_neighbour_cell"]

    for patch in boundary:
        if _is_empty_boundary(patch, allow_source_type=True):
            continue
        start = patch["start_face"]
        faces = np.arange(start, start + patch["n_faces"], dtype=np.int64)
        patch_owners = np.asarray(owners[faces], dtype=np.int32)
        paired = boundary_neighbour_cell[faces]
        coupled = paired >= 0
        neighbour_indices = np.empty(len(faces), dtype=np.int32)
        displacements = np.empty((len(faces), 3), dtype=np.float64)
        neighbour_indices[coupled] = paired[coupled]
        displacements[coupled] = geo_data["cell_connection_vector"][faces[coupled]]
        uncoupled = ~coupled
        neighbour_indices[uncoupled] = n_cells + faces[uncoupled] - n_interior
        displacements[uncoupled] = face_c[faces[uncoupled]] - cell_c[patch_owners[uncoupled]]
        owner_parts.append(patch_owners)
        neighbour_parts.append(neighbour_indices)
        displacement_parts.append(displacements)

    owner_cell = np.concatenate(owner_parts)
    nei_phi_idx = np.concatenate(neighbour_parts)
    dr = np.concatenate(displacement_parts)
    distance_squared = np.einsum("ij,ij->i", dr, dr)
    w2 = 1.0 / np.maximum(distance_squared, 1e-60)
    nei_w2_dr = w2[:, np.newaxis] * dr

    moment = np.empty((n_cells, 3, 3), dtype=np.float64)
    for row in range(3):
        for column in range(row, 3):
            values = np.bincount(
                owner_cell,
                weights=w2 * dr[:, row] * dr[:, column],
                minlength=n_cells,
            )
            moment[:, row, column] = values
            moment[:, column, row] = values

    singular_values = np.linalg.svd(moment, compute_uv=False, hermitian=True)
    tolerance = 3.0 * np.finfo(np.float64).eps * singular_values[:, 0]
    lsq_rank = np.sum(singular_values > tolerance[:, np.newaxis], axis=1).astype(np.int8)
    with np.errstate(divide="ignore", invalid="ignore"):
        lsq_condition = singular_values[:, 0] / singular_values[:, -1]
    lsq_condition[singular_values[:, -1] == 0.0] = np.inf

    well_conditioned = (lsq_rank == 3) & (lsq_condition <= _LSQ_QR_CONDITION_LIMIT)
    M_inv = np.empty_like(moment)
    if np.any(well_conditioned):
        q, r = np.linalg.qr(moment[well_conditioned])
        M_inv[well_conditioned] = np.linalg.solve(r, np.swapaxes(q, 1, 2))
    if np.any(~well_conditioned):
        M_inv[~well_conditioned] = np.linalg.pinv(moment[~well_conditioned])
    lsq_solver_method = np.where(well_conditioned, "qr", "svd")

    # grad(c) = sum_k M^-1 w^2 dr_k (phi_n - phi_c): one sparse row per owned
    # cell and spatial direction, applied to all field components at once.
    n_owned = int(mesh_data.get("_n_owned", n_cells))
    owned = owner_cell < n_owned
    stencil_owner = owner_cell[owned]
    coefficient = np.einsum("kde,ke->kd", M_inv[stencil_owner], nei_w2_dr[owned]).ravel()
    rows = np.repeat(3 * stencil_owner, 3) + np.tile(np.arange(3), stencil_owner.size)
    columns = np.concatenate([np.repeat(nei_phi_idx[owned], 3), np.repeat(stencil_owner, 3)])
    gradient_operator = sparse.csr_matrix(
        (np.concatenate([coefficient, -coefficient]), (np.concatenate([rows, rows]), columns)),
        shape=(3 * n_owned, n_cells + mesh_data["n_faces"] - n_interior),
    )

    return {
        "least_squares_neighbour_field_index": nei_phi_idx,
        "least_squares_owner_cell": owner_cell,
        "least_squares_neighbour_weighted_displacement": nei_w2_dr,
        "least_squares_normal_matrix_inverse": M_inv,
        "least_squares_gradient_operator": gradient_operator,
        "lsq_condition": lsq_condition,
        "lsq_rank": lsq_rank,
        "lsq_solver_method": lsq_solver_method,
        "gradient_scheme": "lsq",
    }


def add_lsq_geometry(mesh_data: MeshData, geo_data: GeometryData) -> None:
    """Store the least-squares stencils of :func:`compute_lsq_geometry` in ``geo_data``."""
    lsq = compute_lsq_geometry(mesh_data, geo_data)
    geo_data["least_squares_neighbour_field_index"] = lsq["least_squares_neighbour_field_index"]
    geo_data["least_squares_owner_cell"] = lsq["least_squares_owner_cell"]
    geo_data["least_squares_neighbour_weighted_displacement"] = lsq[
        "least_squares_neighbour_weighted_displacement"
    ]
    geo_data["least_squares_normal_matrix_inverse"] = lsq["least_squares_normal_matrix_inverse"]
    geo_data["least_squares_gradient_operator"] = lsq["least_squares_gradient_operator"]
    geo_data["lsq_condition"] = lsq["lsq_condition"]
    geo_data["lsq_rank"] = lsq["lsq_rank"]
    geo_data["lsq_solver_method"] = lsq["lsq_solver_method"]
    geo_data["gradient_scheme"] = lsq["gradient_scheme"]


def compute_lsq_gradient(
    field_values: np.ndarray, mesh_data: MeshData, geo_data: GeometryData
) -> np.ndarray:
    """Compute the inverse-distance-weighted least-squares gradient.

    For each cell minimises  Sigma w^2(phi_n - phi_c - grad phi*dr)^2.

    Parameters
    ----------
    field_values : numpy.ndarray
        Values with shape ``(n_total,)`` or ``(n_total, n_components)``.
    mesh_data, geo_data : dict
        Native topology and the result of :func:`compute_lsq_geometry`.

    Returns
    -------
    numpy.ndarray
        Gradient with shape ``(n_total, 3, n_components)``; spatial units are
        the input field units divided by metres.

    Notes
    -----
    Well-conditioned 3-D normal matrices use batched QR solves. Rank-deficient
    or ill-conditioned cells use a pseudoinverse and expose rank/condition
    diagnostics in ``geo_data``.
    """
    if field_values.ndim == 1:
        field_values = field_values.reshape(-1, 1)

    n_total = field_values.shape[0]
    n_components = field_values.shape[1]
    n_cells = mesh_data["n_cells"]
    n_owned = int(mesh_data.get("_n_owned", n_cells))
    n_interior = mesh_data["n_interior_faces"]
    n_faces = mesh_data["n_faces"]
    n_boundary = n_faces - n_interior

    gradient_operator = geo_data["least_squares_gradient_operator"]

    grad = np.zeros((n_total, 3, n_components), dtype=np.float64)
    grad[:n_owned] = (gradient_operator @ field_values[: gradient_operator.shape[1]]).reshape(
        n_owned, 3, n_components
    )

    parallel = mesh_data.get("_parallel_context")
    if parallel is not None and parallel.is_partitioned:
        parallel.exchange_halo(grad[:n_cells])

    # Boundary ghost cells copy the owner gradient, as the Gauss scheme does.
    owners_b = mesh_data["owners"][n_interior:n_faces]
    i_boundary = np.arange(n_cells, n_cells + n_boundary)
    boundary_neighbour_cell = mesh_data["boundary_neighbour_cell"][n_interior:n_faces]
    gradient_owners = np.where(boundary_neighbour_cell >= 0, boundary_neighbour_cell, owners_b)
    grad[i_boundary, :, :] = grad[gradient_owners, :, :]
    _correct_boundary_gradient(grad, field_values, mesh_data, geo_data)

    return grad


def gradient(field_values: np.ndarray, mesh_data: MeshData, geo_data: GeometryData) -> np.ndarray:
    """Return the cell gradient of a scalar or vector field.

    ``geo_data["gradient_scheme"]`` selects least squares (``"lsq"``) or Gauss
    linear (any other value). The result covers interior and boundary cells:
    ``(n, 3)`` for a scalar field and ``(n, 3, 3)`` for a vector field, where
    ``result[i, j, k]`` is ``d(field_k)/d(x_j)``.
    """
    if geo_data.get("gradient_scheme") == "lsq":
        result = compute_lsq_gradient(field_values, mesh_data, geo_data)
    else:
        result = compute_gauss_gradient(field_values, mesh_data, geo_data)
    return result[..., 0] if np.ndim(field_values) == 1 else result
