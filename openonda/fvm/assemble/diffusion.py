"""Diffusion term assembly for the FVM solver.

Interior faces split the face area vector into an implicit part along the
cell connection and an explicit non-orthogonal correction, using the
over-relaxed decomposition. Adapted from uFVM's cfdAssembleDiffusionTerm.
"""

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..fields.mixed_velocity_boundary import boundary_skew_velocity_increment
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy
from ..utils.vector_algebra import vector_dot, vector_magnitude


@njit(cache=True)
def _diffusion_interior_compiled(
    field: np.ndarray,
    gradient: np.ndarray,
    diffusivity: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    areas: np.ndarray,
    connections: np.ndarray,
    weights: np.ndarray,
    cf: np.ndarray,
    ff: np.ndarray,
    vf: np.ndarray,
    tf: np.ndarray,
) -> None:
    for face in range(len(cf)):
        owner, neighbour = owners[face], neighbours[face]
        distance = np.sqrt(
            connections[face, 0] ** 2 + connections[face, 1] ** 2 + connections[face, 2] ** 2
        )
        dot = 0.0
        area_squared = 0.0
        for axis in range(3):
            dot += areas[face, axis] * connections[face, axis] / distance
            area_squared += areas[face, axis] ** 2
        if abs(dot) < 1e-30:
            dot = 1e-30
        orthogonal_area = area_squared / dot
        weight = weights[face]
        diffusion = (
            diffusivity[0]
            if len(diffusivity) == 1
            else (weight * diffusivity[neighbour] + (1 - weight) * diffusivity[owner])
        )
        coefficient = diffusion * orthogonal_area / distance
        correction = 0.0
        for axis in range(3):
            nonorthogonal = areas[face, axis] - orthogonal_area * connections[face, axis] / distance
            face_gradient = (
                weight * gradient[neighbour, axis] + (1 - weight) * gradient[owner, axis]
            )
            correction += face_gradient * nonorthogonal
        correction *= -diffusion
        cf[face], ff[face], vf[face] = coefficient, -coefficient, correction
        if len(tf):
            tf[face] = coefficient * field[owner] - coefficient * field[neighbour] + correction


@njit(cache=True)
def _diffusion_interior_vector_compiled(
    gradient: np.ndarray,
    diffusivity: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    areas: np.ndarray,
    connections: np.ndarray,
    weights: np.ndarray,
    cf: np.ndarray,
    ff: np.ndarray,
    vf: np.ndarray,
) -> None:
    """Interior diffusion of every component of a vector field in one face pass.

    The implicit coefficients and the non-orthogonal vector do not depend on
    the component, so each face computes them once. ``gradient`` is
    ``(n, 3, n_components)`` and ``vf`` is ``(n_interior, n_components)``.
    """
    n_components = gradient.shape[2]
    nonorthogonal = np.empty(3)
    for face in range(len(cf)):
        owner, neighbour = owners[face], neighbours[face]
        distance = np.sqrt(
            connections[face, 0] ** 2 + connections[face, 1] ** 2 + connections[face, 2] ** 2
        )
        dot = 0.0
        area_squared = 0.0
        for axis in range(3):
            dot += areas[face, axis] * connections[face, axis] / distance
            area_squared += areas[face, axis] ** 2
        if abs(dot) < 1e-30:
            dot = 1e-30
        orthogonal_area = area_squared / dot
        weight = weights[face]
        diffusion = (
            diffusivity[0]
            if len(diffusivity) == 1
            else (weight * diffusivity[neighbour] + (1 - weight) * diffusivity[owner])
        )
        coefficient = diffusion * orthogonal_area / distance
        for axis in range(3):
            nonorthogonal[axis] = (
                areas[face, axis] - orthogonal_area * connections[face, axis] / distance
            )
        for component in range(n_components):
            correction = 0.0
            for axis in range(3):
                face_gradient = (
                    weight * gradient[neighbour, axis, component]
                    + (1 - weight) * gradient[owner, axis, component]
                )
                correction += face_gradient * nonorthogonal[axis]
            vf[face, component] = correction * -diffusion
        cf[face], ff[face] = coefficient, -coefficient


def assemble_diffusion_term_interior_vector(
    gradient: np.ndarray,
    diffusivity: float | np.ndarray,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
) -> dict[str, np.ndarray]:
    """Assemble the interior-face diffusion of all components of a vector field.

    Same discretization as :func:`assemble_diffusion_term_interior`, with the
    face geometry evaluated once for all components.

    Args:
        gradient: Field gradient ``(n, 3, n_components)``, ``gradient[c, i, k]``
            being ``d(field_k)/d(x_i)``
        diffusivity: Diffusion coefficient, scalar or ``(n_cells,)``
        mesh_data: Mesh connectivity
        geo_data: Geometric data

    Returns:
        dict: ``flux_cf`` and ``flux_ff`` of shape ``(n_interior_faces,)``, shared
        by every component, and ``flux_vf`` of shape ``(n_interior_faces, n_components)``.
    """
    n_interior_faces = mesh_data["n_interior_faces"]
    flux_cf = np.empty(n_interior_faces, dtype=np.float64)
    flux_ff = np.empty(n_interior_faces, dtype=np.float64)
    flux_vf = np.empty((n_interior_faces, gradient.shape[2]), dtype=np.float64)
    _diffusion_interior_vector_compiled(
        gradient,
        np.atleast_1d(diffusivity),
        mesh_data["owners"],
        mesh_data["neighbours"],
        geo_data["face_area_vector"],
        geo_data["cell_connection_vector"],
        geo_data["face_interpolation_weight"],
        flux_cf,
        flux_ff,
        flux_vf,
    )
    return {"flux_cf": flux_cf, "flux_ff": flux_ff, "flux_vf": flux_vf}


def assemble_diffusion_term_interior(
    scalar_field: np.ndarray,
    scalar_field_gradient: np.ndarray,
    diffusivity: float | np.ndarray,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    *,
    include_total_flux: bool = True,
) -> dict[str, object]:
    """
    Assemble diffusion term for interior faces.

    Discretization: div (gammagrad phi) ~ Sigma_faces gamma_f (grad phi)_f * S_f

    Uses the over-relaxed orthogonal/non-orthogonal decomposition:
    - Sf = Ef + Tf
    - Ef = (|Sf|^2 / (Sf * e)) e (implicit, along the cell connection e)
    - Tf = Sf - Ef (explicit non-orthogonal correction)

    Args:
        scalar_field: Field values (n_cells,)
        scalar_field_gradient: Field gradient (n_cells, 3)
        diffusivity: Diffusion coefficient (n_cells,)
        mesh_data: Mesh connectivity
        geo_data: Geometric data

    Returns:
        dict: Flux coefficients
            - flux_cf: Owner coefficient (n_interior_faces,)
            - flux_ff: Neighbour coefficient (n_interior_faces,)
            - flux_vf: Explicit correction (n_interior_faces,)
            - flux_tf: Total flux (n_interior_faces,)
    """

    n_interior_faces = mesh_data["n_interior_faces"]
    owners_all = mesh_data["owners"]
    neighbours_all = mesh_data["neighbours"]
    flux_cf = np.empty(n_interior_faces, dtype=np.float64)
    flux_ff = np.empty(n_interior_faces, dtype=np.float64)
    flux_vf = np.empty(n_interior_faces, dtype=np.float64)
    flux_tf = np.empty(n_interior_faces, dtype=np.float64) if include_total_flux else None
    _diffusion_interior_compiled(
        scalar_field,
        scalar_field_gradient,
        np.atleast_1d(diffusivity),
        owners_all,
        neighbours_all,
        geo_data["face_area_vector"],
        geo_data["cell_connection_vector"],
        geo_data["face_interpolation_weight"],
        flux_cf,
        flux_ff,
        flux_vf,
        np.empty(0) if flux_tf is None else flux_tf,
    )
    result = {"flux_cf": flux_cf, "flux_ff": flux_ff, "flux_vf": flux_vf}
    if flux_tf is not None:
        result["flux_tf"] = flux_tf
    return result


def assemble_diffusion_term_boundary_fixed_value(
    scalar_field: np.ndarray,
    scalar_field_gradient: np.ndarray,
    diffusivity: float | np.ndarray,
    boundary_patch: dict[str, object],
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    *,
    include_total_flux: bool = True,
) -> dict[str, object]:
    """
    Assemble diffusion term for boundary faces with fixed value BC.

    For Dirichlet BC: phi_boundary = phi_prescribed.  The face-normal derivative
    is ``(phi_b - phi_P - grad phi_P*r_t) / d_n``: ``d_n`` is the normal distance from
    the owner centre to the face and ``r_t`` the tangential offset of the
    owner centre from the face normal through the face centre.  The explicit
    term removes the tangential variation that ``phi_b - phi_P`` carries on a
    skewed boundary cell, as the mixed velocity boundary and the boundary
    gradient do.

    Args:
        scalar_field: Field values including boundary elements
        scalar_field_gradient: Owner-cell gradient, ``(n, 3)``
        diffusivity: Diffusion coefficient
        boundary_patch: Dict with patch info (start_face, n_faces, value)
        mesh_data: Mesh connectivity
        geo_data: Geometric data

    Returns:
        dict: Flux coefficients for this boundary patch
    """

    n_interior_faces = mesh_data["n_interior_faces"]
    n_cells = mesh_data["n_cells"]

    start_face = boundary_patch["start_face"]
    n_faces = boundary_patch["n_faces"]
    end_face = start_face + n_faces

    # Boundary face indices
    b_face_indices = np.arange(start_face, end_face)

    # Owner cells for these boundary faces
    owners_b = mesh_data["owners"][b_face_indices]

    # Boundary element indices
    # In uFVM: boundary elements are stored after interior elements
    # Element index = n_cells + (face_index - n_interior_faces)
    b_elem_start = start_face - n_interior_faces
    b_elem_indices = np.arange(n_cells + b_elem_start, n_cells + b_elem_start + n_faces)

    sf_b = geo_data["face_area_vector"][b_face_indices]
    wall_distance = geo_data["wall_distance"][b_face_indices]

    # Interpolate diffusivity to boundary
    boundary_diffusivity = (
        float(np.asarray(diffusivity).item()) if np.isscalar(diffusivity) else diffusivity[owners_b]
    )

    # Geometric diffusion for boundary: |Sf| / wall_distance
    mag_sf_b = np.linalg.norm(sf_b, axis=1)
    geo_diff_b = mag_sf_b / wall_distance

    scalar_field_b = scalar_field[b_elem_indices]
    scalar_field_c = scalar_field[owners_b]

    # Linear flux coefficients
    # For Dirichlet BC: flux = diffusivity * (scalar_field_b - scalar_field_c) / dist
    # Matrix: A[owner, owner] += diffusivity * geo_diff
    # RHS: b[owner] -= diffusivity * geo_diff * scalar_field_b (known boundary value)
    flux_cf = boundary_diffusivity * geo_diff_b
    flux_ff = np.zeros_like(flux_cf)  # No neighbour contribution (BC is fixed)

    # Explicit correction: contribution from known boundary value
    # This goes to RHS: b[owner] -= flux_vf
    # So flux_vf = -diffusivity * geo_diff * scalar_field_b
    flux_vf = -boundary_diffusivity * geo_diff_b * scalar_field_b

    # Skew correction: the owner centre is offset by r_t from the face normal
    # through the face centre.
    normals = sf_b / mag_sf_b[:, np.newaxis]
    owner_to_face = geo_data["cell_connection_vector"][b_face_indices]
    tangential_offset = owner_to_face - wall_distance[:, np.newaxis] * normals
    gradient = scalar_field_gradient
    flux_vf = flux_vf + boundary_diffusivity * geo_diff_b * np.einsum(
        "ij,ij->i", gradient[owners_b], tangential_offset
    )

    # Total flux (for reference)
    result = {
        "flux_cf": flux_cf,
        "flux_ff": flux_ff,
        "flux_vf": flux_vf,
        "face_indices": b_face_indices,
    }
    if include_total_flux:
        result["flux_tf"] = flux_cf * scalar_field_c + flux_vf
    return result


def _cyclic_diffusion_fluxes(
    boundary: dict,
    scalar_field: np.ndarray,
    scalar_field_gradient: np.ndarray,
    diffusivity: float | np.ndarray,
    mesh_data: dict,
    geo_data: dict,
    flux_cf: np.ndarray,
    flux_ff: np.ndarray,
    flux_vf: np.ndarray,
    flux_tf: np.ndarray | None,
) -> None:
    """Write the paired-owner diffusion fluxes of one cyclic patch in place."""
    start = boundary["start_face"]
    indices = np.arange(start, start + boundary["n_faces"])
    owners_b = mesh_data["owners"][indices]
    neighbours_b = mesh_data["boundary_neighbour_cell"][indices]
    if np.any(neighbours_b < 0):
        raise ValueError("Cyclic diffusion faces are missing paired owner cells")
    sf = geo_data["face_area_vector"][indices]
    cf_vector = geo_data["cell_connection_vector"][indices]
    mag_cf = vector_magnitude(cf_vector)
    e = cf_vector / mag_cf[:, None]
    sf_dot_e = vector_dot(sf, e)
    sf_dot_e = np.where(np.abs(sf_dot_e) < 1e-30, 1e-30, sf_dot_e)
    ef_mag = vector_dot(sf, sf) / sf_dot_e
    tf = sf - ef_mag[:, None] * e
    weights = geo_data["face_interpolation_weight"][indices]
    face_diffusivity = (
        float(np.asarray(diffusivity).item())
        if np.isscalar(diffusivity)
        else weights * diffusivity[neighbours_b] + (1.0 - weights) * diffusivity[owners_b]
    )
    grad = scalar_field_gradient
    grad_f = weights[:, None] * grad[neighbours_b] + (1.0 - weights[:, None]) * grad[owners_b]
    coefficient = face_diffusivity * ef_mag / mag_cf
    flux_cf[indices] = coefficient
    flux_ff[indices] = -coefficient
    flux_vf[indices] = -face_diffusivity * vector_dot(grad_f, tf)
    if flux_tf is not None:
        flux_tf[indices] = (
            coefficient * scalar_field[owners_b]
            - coefficient * scalar_field[neighbours_b]
            + flux_vf[indices]
        )


def _mixed_velocity_diffusion_fluxes(
    boundary: dict,
    scalar_field: np.ndarray,
    vector_field: np.ndarray | None,
    component: int | None,
    diffusivity: float | np.ndarray,
    mesh_data: dict,
    geo_data: dict,
    flux_cf: np.ndarray,
    flux_ff: np.ndarray,
    flux_vf: np.ndarray,
    flux_tf: np.ndarray | None,
) -> None:
    """Write the mixed normal-value, tangential-gradient velocity fluxes of one patch in place."""
    if vector_field is None or component not in (0, 1, 2):
        raise ValueError(
            "mixed_velocity diffusion requires the full velocity field and a component index"
        )
    start = int(boundary["start_face"])
    n_patch_faces = int(boundary["n_faces"])
    indices = np.arange(start, start + n_patch_faces)
    owners_b = mesh_data["owners"][indices]
    sf = np.asarray(geo_data["face_area_vector"], dtype=np.float64)[indices]
    area = np.linalg.norm(sf, axis=1)
    if np.any(area <= 1.0e-14):
        raise ValueError("Mixed diffusion boundary contains a degenerate face")
    normals = sf / area[:, np.newaxis]
    owner_to_face = np.asarray(geo_data["cell_connection_vector"], dtype=np.float64)[indices]
    distance = np.einsum("ij,ij->i", owner_to_face, normals)
    if np.any(distance <= 1.0e-14):
        raise ValueError("Mixed diffusion boundary requires positive normal distance")

    boundary_diffusivity = (
        float(np.asarray(diffusivity).item())
        if np.isscalar(diffusivity)
        else np.asarray(diffusivity, dtype=np.float64)[owners_b]
    )
    diffusivity_area = boundary_diffusivity * area
    coefficient = diffusivity_area / distance
    n_i = normals[:, component]
    owner_velocity = np.asarray(vector_field, dtype=np.float64)[owners_b]
    owner_normal = np.einsum("ij,ij->i", owner_velocity, normals)
    cross_normal = owner_normal - n_i * owner_velocity[:, component]
    prescribed_normal = np.asarray(boundary["normal_velocity_field"], dtype=np.float64)
    prescribed_gradient = np.asarray(
        boundary["tangential_velocity_normal_gradient_field"], dtype=np.float64
    )[:, component]

    # F_i = D n_i (n*velocity_owner + n*J_owner r_t - velocity_normal)
    #       - kinematic_viscosity A g_t,i. The owner-component
    # part is implicit; cross-components remain explicit and converge
    # through the existing PIMPLE outer iterations on non-axis-aligned
    # interfaces.
    flux_cf[indices] = coefficient * n_i * n_i
    flux_ff[indices] = 0.0
    flux_vf[indices] = (
        coefficient * n_i * (cross_normal - prescribed_normal)
        - diffusivity_area * prescribed_gradient
    )
    skew_increment = boundary_skew_velocity_increment(
        vector_field, mesh_data, geo_data, indices, normals, owner_to_face
    )
    if skew_increment is not None:
        normal_increment = np.einsum("ij,ij->i", skew_increment, normals)
        flux_vf[indices] += coefficient * n_i * normal_increment
    if flux_tf is not None:
        flux_tf[indices] = flux_cf[indices] * scalar_field[owners_b] + flux_vf[indices]


def assemble_diffusion_term(
    scalar_field: np.ndarray,
    scalar_field_gradient: np.ndarray,
    diffusivity: float | np.ndarray,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    boundaries: list[dict],
    volumetric_face_flux: np.ndarray | None = None,
    vector_field: np.ndarray | None = None,
    component: int | None = None,
    *,
    include_total_flux: bool = True,
    separate_slip_diagonal: bool = False,
    interior_fluxes: dict[str, np.ndarray] | None = None,
    coefficients: bool = True,
) -> dict[str, object]:
    """
    Assemble complete diffusion term for all faces.

    Args:
        scalar_field: Field values (n_cells + n_boundary_faces,)
        scalar_field_gradient: Field gradient (n_cells, 3)
        diffusivity: Diffusion coefficient (n_cells,)
        mesh_data: Mesh connectivity
        geo_data: Geometric data
        boundaries: List of boundary patch dictionaries.
        volumetric_face_flux: Optional signed face flux.  Required to distinguish the
            inflow (Dirichlet) and outflow (zero-gradient) portions of an
            ``inlet_outlet`` patch.
        vector_field: Full vector velocity field, required by the directional
            mixed velocity condition.
        component: Component assembled from ``vector_field`` (0, 1, or 2).
        separate_slip_diagonal: Return the implicit slip wall
            coefficient as ``slip_diagonal`` (one value per cell) instead of
            adding it to ``flux_cf``, so that components without a wall-normal
            part can share one matrix.
        interior_fluxes: ``flux_cf``, ``flux_ff`` and ``flux_vf`` of the interior
            faces for this component, already assembled (for example by
            :func:`assemble_diffusion_term_interior_vector`). ``None`` assembles
            them here. Requires ``include_total_flux=False``. With
            ``coefficients=False`` only ``flux_vf`` is read.
        coefficients: ``False`` assembles and returns only ``flux_vf`` (and the
            slip diagonal), for a component whose matrix is shared with another.

    Slip planes carry no diffusive flux of the tangential
    velocity. The ghost holds the tangential part of the owner velocity, so
    the normal component has the wall-normal gradient ``-(u_P . n) n / d``
    and component ``i`` the flux ``-nu A n_i (u_P . n) / d``. Its own
    component is implicit; the other components are lagged.

    Returns:
        dict: Complete flux data for all faces
    """

    n_faces = mesh_data["n_faces"]

    if interior_fluxes is not None and include_total_flux:
        raise ValueError("Supplied interior_fluxes carry no total flux")
    if include_total_flux and not coefficients:
        raise ValueError("The total flux needs the implicit coefficients")
    # Untouched zero pages cost nothing, so a component without coefficients
    # allocates the arrays that the patch branches write into but never fills
    # or returns the interior part.
    flux_cf = np.zeros(n_faces)
    flux_ff = np.zeros(n_faces)
    flux_vf = np.zeros(n_faces)
    flux_tf = np.zeros(n_faces) if include_total_flux else None
    slip_diagonal = np.zeros(mesh_data["n_cells"]) if separate_slip_diagonal else None

    # Assemble interior faces
    if interior_fluxes is None:
        interior_fluxes = assemble_diffusion_term_interior(
            scalar_field,
            scalar_field_gradient,
            diffusivity,
            mesh_data,
            geo_data,
            include_total_flux=include_total_flux,
        )

    n_interior = mesh_data["n_interior_faces"]
    if coefficients:
        flux_cf[:n_interior] = interior_fluxes["flux_cf"]
        flux_ff[:n_interior] = interior_fluxes["flux_ff"]
    flux_vf[:n_interior] = interior_fluxes["flux_vf"]
    if flux_tf is not None:
        flux_tf[:n_interior] = interior_fluxes["flux_tf"]

    # Assemble boundary faces
    for boundary in boundaries:
        boundary_condition_type = boundary.get("boundary_condition_type")
        if boundary.get("velocity_type") is not None:
            strategy = boundary_strategy(boundary["velocity_type"], "velocity")
        else:
            strategy = boundary_strategy(boundary_condition_type, "scalar")
        if strategy is BoundaryStrategy.EMPTY:
            continue

        elif strategy is BoundaryStrategy.SLIP:
            if vector_field is None or component not in (0, 1, 2):
                # A scalar has zero normal gradient at the plane.
                continue
            indices, owners_b, coefficient, normals = _boundary_normal_coefficients(
                boundary, diffusivity, mesh_data, geo_data
            )
            n_i = normals[:, component]
            owner_velocity = np.asarray(vector_field, dtype=np.float64)[owners_b]
            owner_normal = np.einsum("ij,ij->i", owner_velocity, normals)
            implicit = coefficient * n_i * n_i
            flux_vf[indices] = (
                coefficient * n_i * (owner_normal - n_i * owner_velocity[:, component])
            )
            if slip_diagonal is not None:
                slip_diagonal += np.bincount(
                    owners_b, weights=implicit, minlength=len(slip_diagonal)
                )
                flux_cf[indices] = 0.0
            else:
                flux_cf[indices] = implicit
            flux_ff[indices] = 0.0
            if flux_tf is not None:
                flux_tf[indices] = implicit * scalar_field[owners_b] + flux_vf[indices]

        elif strategy is BoundaryStrategy.CYCLIC:
            _cyclic_diffusion_fluxes(
                boundary,
                scalar_field,
                scalar_field_gradient,
                diffusivity,
                mesh_data,
                geo_data,
                flux_cf,
                flux_ff,
                flux_vf,
                flux_tf,
            )

        elif strategy is BoundaryStrategy.FIXED_VALUE:
            b_fluxes = assemble_diffusion_term_boundary_fixed_value(
                scalar_field,
                scalar_field_gradient,
                diffusivity,
                boundary,
                mesh_data,
                geo_data,
                include_total_flux=include_total_flux,
            )

            indices = b_fluxes["face_indices"]
            flux_cf[indices] = b_fluxes["flux_cf"]
            flux_ff[indices] = b_fluxes["flux_ff"]
            flux_vf[indices] = b_fluxes["flux_vf"]
            if flux_tf is not None:
                flux_tf[indices] = b_fluxes["flux_tf"]

        elif strategy in (BoundaryStrategy.INLET_OUTLET, BoundaryStrategy.FREESTREAM):
            # Diffusion is Dirichlet only on reverse-flow/inflow faces; it is
            # zero-gradient on outflow.  Without a signed face flux, retain the
            # conservative zero-gradient behavior.
            if volumetric_face_flux is None:
                continue
            b_fluxes = assemble_diffusion_term_boundary_fixed_value(
                scalar_field,
                scalar_field_gradient,
                diffusivity,
                boundary,
                mesh_data,
                geo_data,
                include_total_flux=include_total_flux,
            )
            indices = b_fluxes["face_indices"]
            mask = (
                boundary.get("_freestream_outflow")
                if strategy is BoundaryStrategy.FREESTREAM
                else None
            )
            inflow = (
                ~np.asarray(mask, dtype=bool)
                if mask is not None
                else np.asarray(volumetric_face_flux)[indices] < 0.0
            )
            flux_cf[indices] = np.where(inflow, b_fluxes["flux_cf"], 0.0)
            flux_ff[indices] = 0.0
            flux_vf[indices] = np.where(inflow, b_fluxes["flux_vf"], 0.0)
            if flux_tf is not None:
                flux_tf[indices] = np.where(inflow, b_fluxes["flux_tf"], 0.0)

        elif strategy is BoundaryStrategy.MIXED_VELOCITY:
            _mixed_velocity_diffusion_fluxes(
                boundary,
                scalar_field,
                vector_field,
                component,
                diffusivity,
                mesh_data,
                geo_data,
                flux_cf,
                flux_ff,
                flux_vf,
                flux_tf,
            )

        elif strategy is BoundaryStrategy.ZERO_GRADIENT:
            # Zero gradient: no flux contribution
            continue

        else:
            raise RuntimeError(f"Unhandled diffusion boundary strategy {strategy!r}")

    result = {"flux_vf": flux_vf}
    if coefficients:
        result["flux_cf"] = flux_cf
        result["flux_ff"] = flux_ff
    if flux_tf is not None:
        result["flux_tf"] = flux_tf
    if slip_diagonal is not None:
        result["slip_diagonal"] = slip_diagonal
    return result


def _boundary_normal_coefficients(
    boundary: dict[str, object],
    diffusivity: float,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Faces, owners, ``diffusivity * |S| / d_n`` and unit normals of a patch."""
    start = int(boundary["start_face"])
    indices = np.arange(start, start + int(boundary["n_faces"]))
    owners_b = mesh_data["owners"][indices]
    sf = np.asarray(geo_data["face_area_vector"], dtype=np.float64)[indices]
    area = np.linalg.norm(sf, axis=1)
    if np.any(area <= 1.0e-14):
        raise ValueError(f"Boundary patch {boundary.get('name')!r} contains a degenerate face")
    normals = sf / area[:, np.newaxis]
    distance = np.asarray(geo_data["wall_distance"], dtype=np.float64)[indices]
    if np.any(distance <= 1.0e-14):
        raise ValueError(f"Boundary patch {boundary.get('name')!r} needs positive normal distance")
    boundary_diffusivity = (
        float(np.asarray(diffusivity).item())
        if np.ndim(diffusivity) == 0
        else np.asarray(diffusivity, dtype=np.float64)[owners_b]
    )
    return indices, owners_b, boundary_diffusivity * area / distance, normals
