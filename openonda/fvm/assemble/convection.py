"""
Convection Term Assembly for OpenONDA FVM Solver

Implements convection term discretization:
- Upwind scheme (first-order, stable)
- Central differencing (second-order, may oscillate)
- Deferred correction approach

Converted from uFVM cfdAssembleConvectionTerm.m
"""

import numpy as np

from openonda.core._numba import cacheable_njit as njit
from openonda.core.errors import NonFiniteSolutionError

from ..schemes.boundaries import BoundaryStrategy, boundary_strategy
from ..schemes.limiters import apply_limiter, is_limited_scheme
from ..utils.vector_algebra import gathered_vector_dot


def _convection_boundary_strategy(boundary_patch: dict[str, object]) -> "BoundaryStrategy":
    """Resolve velocity/scalar boundary behavior without an implicit fallback."""
    type_u = boundary_patch.get("velocity_type")
    if type_u is not None:
        return boundary_strategy(type_u, "velocity")
    boundary_condition_type = boundary_patch.get("boundary_condition_type")
    return boundary_strategy(boundary_condition_type, "scalar")


def assemble_convection_term_upwind(
    scalar_field: np.ndarray,
    advective_face_flux: np.ndarray,
    mesh_data: dict[str, object],
    *,
    include_total_flux: bool = True,
) -> dict[str, object]:
    """
    Assemble convection term using upwind scheme.

    Upwind: phi_f = phi_upwind (first-order, stable)

    Args:
        scalar_field: Field values (n_cells + n_boundary,)
        advective_face_flux: Volumetric face flux [m^3/s], shape (n_faces,)
        mesh_data: Mesh connectivity

    Returns:
        dict: Flux coefficients
    """

    n_interior_faces = mesh_data["n_interior_faces"]
    owners = mesh_data["owners"][:n_interior_faces]
    neighbours = mesh_data["neighbours"][:n_interior_faces]

    interior_advective_face_flux = advective_face_flux[:n_interior_faces]

    # The upwind scheme takes the upstream value.
    # If advective_face_flux > 0: flow from owner to neighbour, use owner value
    # If advective_face_flux < 0: flow from neighbour to owner, use neighbour value

    flux_cf = np.maximum(interior_advective_face_flux, 0.0)  # Owner contribution
    flux_ff = np.minimum(interior_advective_face_flux, 0.0)  # Neighbour contribution

    # No explicit correction for upwind
    flux_vf = np.zeros_like(interior_advective_face_flux)

    # Total flux
    result = {"flux_cf": flux_cf, "flux_ff": flux_ff, "flux_vf": flux_vf}
    if include_total_flux:
        result["flux_tf"] = flux_cf * scalar_field[owners] + flux_ff * scalar_field[neighbours]
    return result


def assemble_convection_term_central(
    scalar_field: np.ndarray,
    advective_face_flux: np.ndarray,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    *,
    include_total_flux: bool = True,
) -> dict[str, object]:
    """
    Assemble convection term using central differencing.

    Central: phi_f = w*phi_neighbour + (1-w)*phi_owner (second-order)

    Args:
        scalar_field: Field values
        advective_face_flux: Volumetric face flux [m^3/s]
        mesh_data: Mesh connectivity
        geo_data: Geometric data (for weights)

    Returns:
        dict: Flux coefficients
    """

    n_interior_faces = mesh_data["n_interior_faces"]
    owners = mesh_data["owners"][:n_interior_faces]
    neighbours = mesh_data["neighbours"][:n_interior_faces]

    interior_advective_face_flux = advective_face_flux[:n_interior_faces]
    weights = geo_data["face_interpolation_weight"][:n_interior_faces]

    # Central differencing coefficients
    flux_cf = (1 - weights) * interior_advective_face_flux
    flux_ff = weights * interior_advective_face_flux

    # No explicit correction for pure central
    flux_vf = np.zeros_like(interior_advective_face_flux)

    # Total flux
    result = {"flux_cf": flux_cf, "flux_ff": flux_ff, "flux_vf": flux_vf}
    if include_total_flux:
        result["flux_tf"] = flux_cf * scalar_field[owners] + flux_ff * scalar_field[neighbours]
    return result


def _tvd_face_psi(
    scalar_field: np.ndarray,
    interior_advective_face_flux: np.ndarray,
    scalar_field_gradient: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    cf_vector: np.ndarray,
    limiter: str,
) -> np.ndarray:
    """Per-face standard TVD limiter psi in [0, 2].

    r = 2 (d * grad phi_upwind) / (phi_N - phi_P) - 1,  d = c_N - c_C (owner->neighbour).
    Extrema (phi_N ~ phi_P) are handled by saturating r so the limiter -> upwind.
    """
    if scalar_field_gradient is None:
        raise ValueError(
            "Limited convection schemes require scalar_field_gradient (cell gradient)."
        )
    if not np.all(np.isfinite(scalar_field)) or not np.all(np.isfinite(scalar_field_gradient)):
        raise NonFiniteSolutionError("TVD convection received a non-finite field or gradient")

    scalar_field_p = scalar_field[owners]
    scalar_field_n = scalar_field[neighbours]
    gradf = scalar_field_n - scalar_field_p

    upwind = np.where(interior_advective_face_flux >= 0.0, owners, neighbours)
    grad_cf = gathered_vector_dot(scalar_field_gradient, upwind, cf_vector)

    small = np.abs(gradf) < 1e-30 * np.maximum(np.abs(grad_cf), 1.0)
    r = np.full_like(gradf, -1.0, dtype=np.float64)
    np.divide(2.0 * grad_cf, gradf, out=r, where=~small)
    r[~small] -= 1.0
    # At an extremum (gradf->0) force upwind (r large negative -> psi=0) unless the
    # upwind gradient agrees in sign (smooth plateau -> keep some blend).
    r = np.where(small, np.where(np.sign(grad_cf) == np.sign(gradf), 1000.0, -1.0), r)
    return apply_limiter(limiter, r)


def assemble_convection_term_limited(
    scalar_field: np.ndarray,
    advective_face_flux: np.ndarray,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    scalar_field_gradient: np.ndarray,
    limiter: str,
    *,
    include_total_flux: bool = True,
) -> dict[str, np.ndarray]:
    """High-resolution TVD convection in deferred-correction form.

    Implicit part = upwind (bounded, diagonally dominant); explicit correction =
    ``psi * advective_face_flux * (phi_linear - phi_upwind)`` where psi comes from the TVD limiter.
    psi = 1 => pure central, psi = 0 => upwind.
    """
    n_interior_faces = mesh_data["n_interior_faces"]
    owners = mesh_data["owners"][:n_interior_faces]
    neighbours = mesh_data["neighbours"][:n_interior_faces]
    interior_advective_face_flux = advective_face_flux[:n_interior_faces]
    weights = geo_data["face_interpolation_weight"][:n_interior_faces]
    cf_vector = geo_data["cell_connection_vector"][:n_interior_faces]

    psi = _tvd_face_psi(
        scalar_field,
        interior_advective_face_flux,
        scalar_field_gradient,
        owners,
        neighbours,
        cf_vector,
        limiter,
    )

    # Implicit upwind coefficients.
    flux_cf = np.maximum(interior_advective_face_flux, 0.0)
    flux_ff = np.minimum(interior_advective_face_flux, 0.0)

    # The deferred high-resolution correction is psi*advective_face_flux*(phi_linear - phi_upwind).
    scalar_field_upwind = np.where(
        interior_advective_face_flux >= 0.0, scalar_field[owners], scalar_field[neighbours]
    )
    scalar_field_linear = (
        weights * scalar_field[neighbours] + (1.0 - weights) * scalar_field[owners]
    )
    flux_vf = psi * interior_advective_face_flux * (scalar_field_linear - scalar_field_upwind)

    result = {"flux_cf": flux_cf, "flux_ff": flux_ff, "flux_vf": flux_vf}
    if include_total_flux:
        result["flux_tf"] = (
            flux_cf * scalar_field[owners] + flux_ff * scalar_field[neighbours] + flux_vf
        )
    return result


def assemble_convection_term_boundary(
    scalar_field: np.ndarray,
    advective_face_flux: np.ndarray,
    boundary_patch: dict[str, object],
    mesh_data: dict[str, object],
    geo_data: dict[str, object] = None,
    scheme: str = "upwind",
    scalar_field_gradient: np.ndarray | None = None,
    *,
    include_total_flux: bool = True,
    component: int | None = None,
) -> dict[str, object] | None:
    """
    Assemble convection term for boundary faces (1st-order upwind).

    Physical boundary values follow their mathematical condition directly.
    Cyclic faces use the selected interior scheme and a true paired-cell column.

    Args:
        scalar_field: Field values including boundary elements
        advective_face_flux: Volumetric face flux [m^3/s]
        boundary_patch: Boundary patch info
        mesh_data: Mesh connectivity
        component: Velocity component index for a directional mixed boundary.

    Returns:
        dict: Flux coefficients for boundary
    """

    n_interior_faces = mesh_data["n_interior_faces"]
    n_cells = mesh_data["n_cells"]

    start_face = boundary_patch["start_face"]
    n_faces = boundary_patch["n_faces"]
    end_face = start_face + n_faces

    b_face_indices = np.arange(start_face, end_face)
    owners_b = mesh_data["owners"][b_face_indices]

    boundary_advective_face_flux = advective_face_flux[b_face_indices]

    strategy = _convection_boundary_strategy(boundary_patch)
    if strategy is BoundaryStrategy.CYCLIC:
        if geo_data is None:
            raise ValueError("Cyclic convection requires geometric interpolation data")
        neighbours_b = mesh_data["boundary_neighbour_cell"][b_face_indices]
        if np.any(neighbours_b < 0):
            raise ValueError("Cyclic boundary faces are missing paired owner cells")
        weights = geo_data["face_interpolation_weight"][b_face_indices]
        scheme_name = str(scheme)
        flux_cf_upwind = np.maximum(boundary_advective_face_flux, 0.0)
        flux_ff_upwind = np.minimum(boundary_advective_face_flux, 0.0)
        if scheme_name == "upwind":
            flux_cf = flux_cf_upwind
            flux_ff = flux_ff_upwind
            flux_vf = np.zeros_like(boundary_advective_face_flux)
        elif scheme_name == "central":
            flux_cf = (1.0 - weights) * boundary_advective_face_flux
            flux_ff = weights * boundary_advective_face_flux
            flux_vf = np.zeros_like(boundary_advective_face_flux)
        else:
            scalar_field_upwind = np.where(
                boundary_advective_face_flux >= 0.0,
                scalar_field[owners_b],
                scalar_field[neighbours_b],
            )
            scalar_field_linear = (1.0 - weights) * scalar_field[owners_b] + weights * scalar_field[
                neighbours_b
            ]
            if scheme_name in ("lust", "linear_upwind"):
                # Same linear-upwind target as interior faces. The paired cell
                # is a translated image, so its offset to the face is the
                # owner offset minus the owner-to-neighbour connection.
                if scalar_field_gradient is None:
                    raise ValueError("linear_upwind/lust convection requires scalar_field_gradient")
                gradient = scalar_field_gradient
                owner_to_face = (
                    geo_data["face_centre"][b_face_indices] - geo_data["cell_centre"][owners_b]
                )
                upwind_is_owner = boundary_advective_face_flux >= 0.0
                upwind_cells = np.where(upwind_is_owner, owners_b, neighbours_b)
                to_face = np.where(
                    upwind_is_owner[:, np.newaxis],
                    owner_to_face,
                    owner_to_face - geo_data["cell_connection_vector"][b_face_indices],
                )
                scalar_field_linear_upwind = scalar_field_upwind + np.sum(
                    gradient[upwind_cells] * to_face, axis=1
                )
                linear_blend = 0.75 if scheme_name == "lust" else 0.0
                target = (
                    linear_blend * scalar_field_linear
                    + (1.0 - linear_blend) * scalar_field_linear_upwind
                )
                flux_vf = boundary_advective_face_flux * (target - scalar_field_upwind)
                psi = None
            elif is_limited_scheme(scheme_name):
                psi = _tvd_face_psi(
                    scalar_field,
                    boundary_advective_face_flux,
                    scalar_field_gradient,
                    owners_b,
                    neighbours_b,
                    geo_data["cell_connection_vector"][b_face_indices],
                    scheme_name,
                )
            else:
                raise ValueError(f"Unknown scheme: {scheme}")
            flux_cf = flux_cf_upwind
            flux_ff = flux_ff_upwind
            if psi is not None:
                flux_vf = (
                    psi * boundary_advective_face_flux * (scalar_field_linear - scalar_field_upwind)
                )
        result = {
            "flux_cf": flux_cf,
            "flux_ff": flux_ff,
            "flux_vf": flux_vf,
            "face_indices": b_face_indices,
        }
        if include_total_flux:
            result["flux_tf"] = (
                flux_cf * scalar_field[owners_b] + flux_ff * scalar_field[neighbours_b] + flux_vf
            )
        return result

    # Boundary element indices
    b_elem_start = start_face - n_interior_faces
    b_elem_indices = np.arange(n_cells + b_elem_start, n_cells + b_elem_start + n_faces)

    if strategy is BoundaryStrategy.MIXED_VELOCITY:
        if geo_data is None or component not in (0, 1, 2):
            raise ValueError(
                "mixed_velocity convection requires geometry and a velocity component index"
            )
        sf = np.asarray(geo_data["face_area_vector"])[b_face_indices]
        area = np.linalg.norm(sf, axis=1)
        if np.any(area <= 1.0e-14):
            raise ValueError("Mixed convection boundary contains a degenerate face")
        normal_component = sf[:, component] / area
        # U_b = (I - nn^T) U_owner + n U_normal + d g_t. For a
        # segregated component solve, retain the diagonal of the tangential
        # projector implicitly; cross-components remain in the explicit term.
        # Treating the complete reconstructed value as Dirichlet instead lags
        # this owner dependence and gives the pressure correction a different
        # momentum diagonal. The flux at the assembly state is unchanged.
        flux_cf = boundary_advective_face_flux * (1.0 - normal_component**2)
        flux_ff = np.zeros_like(flux_cf)
        flux_vf = (
            boundary_advective_face_flux * scalar_field[b_elem_indices]
            - flux_cf * scalar_field[owners_b]
        )
        result = {
            "flux_cf": flux_cf,
            "flux_ff": flux_ff,
            "flux_vf": flux_vf,
            "face_indices": b_face_indices,
        }
        if include_total_flux:
            result["flux_tf"] = flux_cf * scalar_field[owners_b] + flux_vf
        return result

    if strategy is BoundaryStrategy.FIXED_VALUE:
        # A Dirichlet face value is specified for either flow direction.
        flux_cf = np.zeros_like(boundary_advective_face_flux)
        flux_ff_val = boundary_advective_face_flux
    else:
        # Extrapolating conditions use the owner on outflow and the boundary
        # ghost value on reverse flow, as OpenFOAM's inlet_outlet condition does.
        flux_cf = np.maximum(boundary_advective_face_flux, 0.0)
        flux_ff_val = np.minimum(boundary_advective_face_flux, 0.0)

    # Set flux_ff to 0 for matrix assembly (no neighbour column for boundary)
    flux_ff = np.zeros_like(boundary_advective_face_flux)

    # The explicit correction carries the known boundary value.
    # The face equation is flux_cf * scalar_field_c + flux_ff_val * scalar_field_b = source
    # Matrix: A[c,c] * scalar_field_c = ... - flux_ff_val * scalar_field_b
    # The RHS assembly subtracts flux_vf from b.
    # So we need flux_vf = flux_ff_val * scalar_field_b

    scalar_field_c = scalar_field[owners_b]
    scalar_field_b = scalar_field[b_elem_indices]

    flux_vf = flux_ff_val * scalar_field_b

    result = {
        "flux_cf": flux_cf,
        "flux_ff": flux_ff,
        "flux_vf": flux_vf,
        "face_indices": b_face_indices,
    }
    if include_total_flux:
        result["flux_tf"] = flux_cf * scalar_field_c + flux_vf
    return result


def assemble_convection_term_gradient_upwind(
    scalar_field: np.ndarray,
    advective_face_flux: np.ndarray,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    scalar_field_gradient: np.ndarray,
    linear_blend: float,
    *,
    include_total_flux: bool = True,
) -> dict[str, object]:
    """Linear-upwind/LUST interpolation in deferred-correction form.

    The face target is ``linear_blend * phi_linear + (1 - linear_blend) *
    phi_linearUpwind`` with ``phi_linearUpwind = phi_up + (grad phi)_up * (x_f - x_up)``
    - a second-order upwind-biased value; ``linear_blend = 0.75`` gives the
    standard LUST blend.

    The implicit part stays first-order upwind (bounded, diagonally
    dominant); the explicit correction carries the difference to the target.
    Blending toward first-order upwind instead (a constant psi on the
    central-vs-upwind correction) adds ``(1-blend)*|velocity|h/2`` of numerical
    viscosity, which in a bluff-body wake is several times the physical nu
    and suppresses vortex shedding entirely.
    """
    if scalar_field_gradient is None:
        raise ValueError(
            "linearUpwind/LUST convection requires scalar_field_gradient (cell gradient)"
        )

    n_interior_faces = mesh_data["n_interior_faces"]
    owners_all = mesh_data["owners"]
    neighbours_all = mesh_data["neighbours"]
    flux_cf = np.empty(n_interior_faces, dtype=np.float64)
    flux_ff = np.empty(n_interior_faces, dtype=np.float64)
    flux_vf = np.empty(n_interior_faces, dtype=np.float64)
    flux_tf = np.empty(n_interior_faces, dtype=np.float64) if include_total_flux else None

    chunk_size = 250_000
    for start in range(0, n_interior_faces, chunk_size):
        stop = min(start + chunk_size, n_interior_faces)
        face_slice = slice(start, stop)
        owners = owners_all[face_slice]
        neighbours = neighbours_all[face_slice]
        interior_advective_face_flux = advective_face_flux[face_slice]
        weights = geo_data["face_interpolation_weight"][face_slice]
        upwind = np.where(interior_advective_face_flux >= 0.0, owners, neighbours)
        to_face = geo_data["face_centre"][face_slice] - geo_data["cell_centre"][upwind]
        scalar_field_upwind = scalar_field[upwind]
        scalar_field_linear_upwind = scalar_field_upwind + np.sum(
            scalar_field_gradient[upwind] * to_face, axis=1
        )
        scalar_field_linear = (
            weights * scalar_field[neighbours] + (1.0 - weights) * scalar_field[owners]
        )
        scalar_field_target = (
            linear_blend * scalar_field_linear + (1.0 - linear_blend) * scalar_field_linear_upwind
        )
        cf = np.maximum(interior_advective_face_flux, 0.0)
        ff = np.minimum(interior_advective_face_flux, 0.0)
        vf = interior_advective_face_flux * (scalar_field_target - scalar_field_upwind)
        flux_cf[face_slice] = cf
        flux_ff[face_slice] = ff
        flux_vf[face_slice] = vf
        if flux_tf is not None:
            flux_tf[face_slice] = cf * scalar_field[owners] + ff * scalar_field[neighbours] + vf
    result = {"flux_cf": flux_cf, "flux_ff": flux_ff, "flux_vf": flux_vf}
    if flux_tf is not None:
        result["flux_tf"] = flux_tf
    return result


@njit(cache=True)
def _convection_interior_vector_compiled(
    field: np.ndarray,
    gradient: np.ndarray,
    advective_face_flux: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    weights: np.ndarray,
    face_centres: np.ndarray,
    cell_centres: np.ndarray,
    scheme: int,
    linear_blend: float,
    cf: np.ndarray,
    ff: np.ndarray,
    vf: np.ndarray,
) -> None:
    """Interior convection of every component of a vector field in one face pass.

    ``scheme`` is 0 for upwind, 1 for central and 2 for the gradient-corrected
    linear-upwind family with weight ``linear_blend`` on the linear value.
    ``field`` is ``(n, n_components)``, ``gradient`` ``(n, 3, n_components)``
    and ``vf`` ``(n_interior, n_components)``.
    """
    n_components = field.shape[1]
    for face in range(len(cf)):
        flux = advective_face_flux[face]
        weight = weights[face]
        if scheme == 1:
            cf[face] = (1 - weight) * flux
            ff[face] = weight * flux
        else:
            cf[face] = max(flux, 0.0)
            ff[face] = min(flux, 0.0)
        if scheme != 2:
            for component in range(n_components):
                vf[face, component] = 0.0
            continue
        owner, neighbour = owners[face], neighbours[face]
        upwind = owner if flux >= 0.0 else neighbour
        for component in range(n_components):
            field_upwind = field[upwind, component]
            offset = 0.0
            for axis in range(3):
                offset += gradient[upwind, axis, component] * (
                    face_centres[face, axis] - cell_centres[upwind, axis]
                )
            field_linear_upwind = field_upwind + offset
            field_linear = (
                weight * field[neighbour, component] + (1.0 - weight) * field[owner, component]
            )
            target = linear_blend * field_linear + (1.0 - linear_blend) * field_linear_upwind
            vf[face, component] = flux * (target - field_upwind)


def assemble_convection_term_interior_vector(
    field: np.ndarray,
    advective_face_flux: np.ndarray,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    gradient: np.ndarray,
    scheme: str,
) -> dict[str, np.ndarray] | None:
    """Assemble the interior-face convection of every component in one face pass.

    Same discretization as the scalar interior assemblies of ``upwind``,
    ``central``, ``lust`` and ``linear_upwind``; the implicit coefficients and
    the upwind selection are evaluated once for all components.

    Args:
        field: Vector field ``(n, n_components)``
        advective_face_flux: Volumetric face flux [m^3/s], ``(n_faces,)``
        mesh_data: Mesh connectivity
        geo_data: Geometric data
        gradient: Field gradient ``(n, 3, n_components)``, used by the
            gradient-corrected schemes
        scheme: Convection scheme name

    Returns:
        dict or None: ``flux_cf`` and ``flux_ff`` of shape ``(n_interior_faces,)``
        and ``flux_vf`` of shape ``(n_interior_faces, n_components)``; ``None`` for a
        scheme without a vector kernel (the TVD-limited ones), which the caller
        assembles one component at a time.
    """
    codes = {"upwind": (0, 0.0), "central": (1, 0.0), "lust": (2, 0.75), "linear_upwind": (2, 0.0)}
    if scheme not in codes:
        return None
    code, linear_blend = codes[scheme]
    n_interior_faces = mesh_data["n_interior_faces"]
    flux_cf = np.empty(n_interior_faces, dtype=np.float64)
    flux_ff = np.empty(n_interior_faces, dtype=np.float64)
    flux_vf = np.empty((n_interior_faces, field.shape[1]), dtype=np.float64)
    _convection_interior_vector_compiled(
        field,
        gradient,
        advective_face_flux,
        mesh_data["owners"],
        mesh_data["neighbours"],
        geo_data["face_interpolation_weight"],
        geo_data["face_centre"],
        geo_data["cell_centre"],
        code,
        linear_blend,
        flux_cf,
        flux_ff,
        flux_vf,
    )
    return {"flux_cf": flux_cf, "flux_ff": flux_ff, "flux_vf": flux_vf}


def assemble_convection_term(
    scalar_field: np.ndarray,
    advective_face_flux: np.ndarray,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    boundaries: list[dict],
    scheme: str,
    scalar_field_gradient: np.ndarray = None,
    *,
    include_total_flux: bool = True,
    component: int | None = None,
    interior_fluxes: dict[str, np.ndarray] | None = None,
    coefficients: bool = True,
) -> dict[str, object]:
    """
    Assemble complete convection term.

    Args:
        scalar_field: Field values
        advective_face_flux: Volumetric face flux [m^3/s]
        mesh_data: Mesh connectivity
        geo_data: Geometric data
        boundaries: Boundary patch list
        scheme: Convection scheme. First-order: ``'upwind'``.  Second-order
            (unbounded, energy-conserving): ``'central'``.  Gradient-corrected:
            ``'linear_upwind'`` and ``'lust'`` (0.75 central + 0.25 linear
            upwind).  Bounded TVD (require ``scalar_field_gradient``):
            ``'limited_linear'``.
        scalar_field_gradient: Cell gradient of ``scalar_field`` (n_total, 3), required by the TVD
            schemes; ignored by the others.
        component: Velocity component index (0, 1, or 2), required by the
            directional mixed velocity boundary to linearize its owner dependence.
        interior_fluxes: ``flux_cf``, ``flux_ff`` and ``flux_vf`` of the interior
            faces for this component, already assembled (for example by
            :func:`assemble_convection_term_interior_vector`). ``None`` assembles
            them here. Requires ``include_total_flux=False``. With
            ``coefficients=False`` only ``flux_vf`` is read.
        coefficients: ``False`` returns only ``flux_vf``, for a component whose
            matrix is shared with another.

    Returns:
        dict: Complete flux data
    """

    n_faces = mesh_data["n_faces"]
    n_interior = mesh_data["n_interior_faces"]

    if interior_fluxes is not None and include_total_flux:
        raise ValueError("Supplied interior_fluxes carry no total flux")
    if include_total_flux and not coefficients:
        raise ValueError("The total flux needs the implicit coefficients")
    flux_cf = np.zeros(n_faces)
    flux_ff = np.zeros(n_faces)
    flux_vf = np.zeros(n_faces)
    flux_tf = np.zeros(n_faces) if include_total_flux else None

    # Interior faces
    s = str(scheme)
    if interior_fluxes is not None:
        pass
    elif s == "upwind":
        interior_fluxes = assemble_convection_term_upwind(
            scalar_field, advective_face_flux, mesh_data, include_total_flux=include_total_flux
        )
    elif s == "central":
        interior_fluxes = assemble_convection_term_central(
            scalar_field,
            advective_face_flux,
            mesh_data,
            geo_data,
            include_total_flux=include_total_flux,
        )
    elif s == "lust":
        # LUST: 0.75 linear + 0.25 linearUpwind.
        # (second-order, gradient-corrected - NOT first-order upwind).
        interior_fluxes = assemble_convection_term_gradient_upwind(
            scalar_field,
            advective_face_flux,
            mesh_data,
            geo_data,
            scalar_field_gradient,
            linear_blend=0.75,
            include_total_flux=include_total_flux,
        )
    elif s == "linear_upwind":
        # Linear upwind is a second-order upwind-biased interpolation.
        interior_fluxes = assemble_convection_term_gradient_upwind(
            scalar_field,
            advective_face_flux,
            mesh_data,
            geo_data,
            scalar_field_gradient,
            linear_blend=0.0,
            include_total_flux=include_total_flux,
        )
    elif is_limited_scheme(s):
        interior_fluxes = assemble_convection_term_limited(
            scalar_field,
            advective_face_flux,
            mesh_data,
            geo_data,
            scalar_field_gradient,
            limiter=s,
            include_total_flux=include_total_flux,
        )
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    if coefficients:
        flux_cf[:n_interior] = interior_fluxes["flux_cf"]
        flux_ff[:n_interior] = interior_fluxes["flux_ff"]
    flux_vf[:n_interior] = interior_fluxes["flux_vf"]
    if flux_tf is not None:
        flux_tf[:n_interior] = interior_fluxes["flux_tf"]

    # Boundary faces
    for boundary in boundaries:
        strategy = _convection_boundary_strategy(boundary)
        if strategy in (
            BoundaryStrategy.EMPTY,
            BoundaryStrategy.SLIP,
        ):
            # No convective flux through an impermeable plane.
            continue

        b_fluxes = assemble_convection_term_boundary(
            scalar_field,
            advective_face_flux,
            boundary,
            mesh_data,
            geo_data,
            scheme=scheme,
            scalar_field_gradient=scalar_field_gradient,
            include_total_flux=include_total_flux,
            component=component,
        )

        indices = b_fluxes["face_indices"]
        flux_cf[indices] = b_fluxes["flux_cf"]
        flux_ff[indices] = b_fluxes["flux_ff"]
        flux_vf[indices] = b_fluxes["flux_vf"]
        if flux_tf is not None:
            flux_tf[indices] = b_fluxes["flux_tf"]

    result = {"flux_vf": flux_vf}
    if coefficients:
        result["flux_cf"] = flux_cf
        result["flux_ff"] = flux_ff
    if flux_tf is not None:
        result["flux_tf"] = flux_tf
    return result


def compute_volumetric_face_flux(
    velocity: np.ndarray, mesh_data: dict[str, object], geo_data: dict[str, object]
) -> np.ndarray:
    """Compute volumetric face flux through faces: ``volumetric_face_flux = velocity * Sf``.

    Density is absent; callers that need mass flux must multiply
    ``volumetric_face_flux`` by face-interpolated density.

    Args:
        velocity: Cell and boundary-ghost velocity [m/s], shape
            ``(n_cells_with_ghosts, 3)``.
        mesh_data: Mesh connectivity
        geo_data: Geometric data

    Returns:
        numpy.ndarray: Volumetric face flux [m^3/s], shape ``(n_faces,)``;
        positive from owner to neighbour on interior faces.
    """

    n_faces = mesh_data["n_faces"]
    n_interior = mesh_data["n_interior_faces"]

    owners = mesh_data["owners"]
    neighbours = mesh_data["neighbours"]
    face_area_vector = geo_data["face_area_vector"]
    face_interpolation_weight = geo_data["face_interpolation_weight"]

    volumetric_face_flux = np.zeros(n_faces)

    # Interpolate/dot in blocks instead of retaining a face-vector field.
    chunk_size = 250_000
    for start in range(0, n_interior, chunk_size):
        stop = min(start + chunk_size, n_interior)
        face_slice = slice(start, stop)
        w = face_interpolation_weight[face_slice, np.newaxis]
        u_face = w * velocity[neighbours[face_slice]] + (1.0 - w) * velocity[owners[face_slice]]
        volumetric_face_flux[face_slice] = np.sum(u_face * face_area_vector[face_slice], axis=1)

    # Boundary faces take the boundary velocity.
    n_cells = mesh_data["n_cells"]

    # Vectorized boundary processing
    b_face_indices = np.arange(n_interior, n_faces)
    b_elem_indices = n_cells + (b_face_indices - n_interior)

    u_face_b = velocity[b_elem_indices]
    volumetric_face_flux[n_interior:] = np.sum(u_face_b * face_area_vector[n_interior:], axis=1)

    boundary_neighbour_cell = mesh_data["boundary_neighbour_cell"]
    coupled = np.flatnonzero(boundary_neighbour_cell >= 0)
    if coupled.size:
        weights_b = face_interpolation_weight[coupled, np.newaxis]
        u_face_coupled = (
            weights_b * velocity[boundary_neighbour_cell[coupled]]
            + (1.0 - weights_b) * velocity[owners[coupled]]
        )
        volumetric_face_flux[coupled] = np.sum(u_face_coupled * face_area_vector[coupled], axis=1)

    return volumetric_face_flux
