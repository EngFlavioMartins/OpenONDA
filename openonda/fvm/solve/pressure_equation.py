"""Pressure equation of the PIMPLE algorithm and the corrections that follow its solution.

The equation is the Rhie--Chow form for kinematic pressure: face conductance
from the momentum diagonal, the interior and boundary face kernels, assembly
into the sparse matrix with the pressure constraint, and the correction of cell
velocity and face flux by the solved pressure.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse

from openonda.core._numba import cacheable_njit as njit

from ..assemble import matrix_assembly
from ..fields import gradients
from ..fields.boundary_values import (
    fixed_flux_pressure_face_drive,
    freestream_pressure_outflow,
    update_fixed_flux_pressure_boundaries,
    update_scalar_boundaries,
    update_velocity_boundaries,
)
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy
from ..utils.vector_algebra import vector_dot, vector_magnitude
from .pressure_reference import fix_pressure_reference

if TYPE_CHECKING:
    from ..assemble.matrix_assembly import MatrixAssemblyWorkspace


@dataclass(frozen=True)
class PressureBoundaryLayout:
    """Immutable boundary-face indexing used by pressure assembly.

    Patch values are excluded: coupling and freestream updates
    may change them between correctors.  The layout only captures topology and
    resolved boundary behaviour, which are stable for an algorithm instance.
    """

    signature: tuple[tuple[int, int, str], ...]
    face_indices: np.ndarray
    type_codes: np.ndarray


@dataclass(frozen=True)
class PressureCorrectionWorkspace:
    """Dynamic Rhie-Chow data shared by pressure assembly and velocity correction.

    ``pressure_velocity_coefficient`` (the inverse diagonal of the momentum matrix at each cell) and
    ``face_conductance`` (the interpolated face flux coefficient) are
    computed once per PIMPLE corrector and reused by both the pressure
    Poisson assembly and the subsequent face-flux and velocity correction.

    Attributes
    ----------
    pressure_velocity_coefficient : np.ndarray
        Inverse of the momentum matrix diagonal. The production momentum
        path stores the shared scalar diagonal as ``(n_cells,)``. Anisotropic
        operators may supply component diagonals as ``(n_cells, 3)``.
    face_conductance : np.ndarray
        Interpolated face flux coefficient, shape ``(n_faces,)``.
    matrix : Any or None
        Pressure operator assembled from ``face_conductance``. It is reusable
        for every pressure/non-orthogonal correction belonging to the same
        momentum predictor because ``momentum_diagonal`` is unchanged within that loop.
    velocity_h_over_a : np.ndarray or None
        Pressure-free velocity reconstructed for this momentum predictor.
        All PISO/non-orthogonal corrections keep this field frozen while its
        explicit pressure-gradient contribution is iterated.
    pressure_free_boundary_flux : np.ndarray or None
        Boundary face flux extrapolated from the same frozen predictor. It is
        refreshed only when a new momentum predictor replaces ``H/A``.
    """

    pressure_velocity_coefficient: np.ndarray
    face_conductance: np.ndarray
    matrix: Any | None = None
    velocity_h_over_a: np.ndarray | None = None
    pressure_free_boundary_flux: np.ndarray | None = None


def _resolve_pressure_constraint(params: dict[str, object]) -> str:
    """Select the configured all-Neumann pressure treatment for this backend."""
    # The configuration and ``FVMSolver`` have validated the method and backend.
    if params["pressure_nullspace_method"] == "reference" or params["_linear_backend"] != "petsc":
        return "reference"
    return "nullspace"


def _pressure_requires_constraint(
    boundaries: list[dict],
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
) -> bool:
    """Return whether the assembled pressure operator has a constant null space."""
    for boundary in boundaries:
        boundary_condition_type = boundary.get("pressure_type")
        strategy = boundary_strategy(boundary_condition_type, "kinematic_pressure")
        if strategy is BoundaryStrategy.FIXED_VALUE or (
            strategy is BoundaryStrategy.FREESTREAM
            and np.any(freestream_pressure_outflow(boundary, geo_data))
        ):
            local_requires_constraint = False
            break
    else:
        local_requires_constraint = True
    parallel = mesh_data.get("_parallel_context")
    if parallel is not None and parallel.is_partitioned:
        return parallel.global_all(local_requires_constraint)
    return local_requires_constraint


def _compute_rhie_chow_coefficients(
    volumes: np.ndarray, momentum_diagonal: np.ndarray
) -> np.ndarray:
    """Compute the pressure_velocity_coefficient coefficients for Rhie-Chow interpolation.

    ``pressure_velocity_coefficient = V / momentum_diagonal`` converts pressure-gradient cell values to velocity
    corrections: ``dvelocity = -pressure_velocity_coefficient * grad kinematic_pressure'``.

    Args:
        volumes: Cell volumes ``(n_cells,)``.
        momentum_diagonal:     Diagonal coefficients from the momentum equation
                 ``(n_cells, 3)`` (per component).

    Returns:
        pressure_velocity_coefficient array, ``(n_cells,)`` or ``(n_cells, 3)``.

    Raises:
        ValueError: If a diagonal coefficient is not finite and positive.
    """
    diagonal = np.asarray(momentum_diagonal, dtype=np.float64)
    if not np.all(np.isfinite(diagonal)) or np.any(diagonal <= 0.0):
        raise ValueError("Rhie-Chow coefficients require a finite positive momentum diagonal")
    if diagonal.ndim == 1:
        return volumes / diagonal
    return volumes[:, np.newaxis] / diagonal


def _validate_reference_density(density: float) -> float:
    """Validate the scalar reference density used for dimensional forces.

    Constant density cancels from the kinematic-pressure flow equations, but
    remains part of the public setup because dimensional forces scale with it.
    """
    density = np.asarray(density, dtype=np.float64)
    if density.ndim != 0:
        raise ValueError("constant-density FVM requires density to be a scalar")
    value = float(density.item())
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("density must be finite and positive")
    return value


def _compute_pressure_face_conductance(
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    pressure_velocity_coefficient: np.ndarray,
) -> np.ndarray:
    """Return the geometric Rhie--Chow conductance for every face.

    The pressure matrix and the post-solve flux correction must use exactly
    the same conductance.  Keeping this calculation in one function keeps
    the assembly and the correction on the same non-orthogonal geometry.

    ``pressure_velocity_coefficient`` is the cell-centred diagonal pressure-to-velocity coefficient.  It
    is linearly interpolated on interior faces and taken from the owner on
    boundary faces. Because pressure is kinematic and ``volumetric_face_flux`` is volumetric
    flux, density does not enter this conductance.

    The face area vector is split as the momentum Laplacian splits it, in the
    over-relaxed form: the implicit part ``E = |S|^2 / (S . e)`` along the unit
    owner-to-neighbour vector ``e`` and the explicit remainder ``S - E e``,
    which the flux kernels evaluate with the interpolated pressure gradient.
    """
    n_faces = mesh_data["n_faces"]
    coefficient = np.ascontiguousarray(pressure_velocity_coefficient, dtype=np.float64)
    if coefficient.ndim == 1:
        coefficient = coefficient[:, np.newaxis]
    conductance, bad_geometry = _pressure_face_conductance_kernel(
        mesh_data["owners"],
        mesh_data["neighbours"],
        mesh_data["boundary_neighbour_cell"],
        geo_data["face_area_vector"],
        geo_data["cell_connection_vector"],
        geo_data["face_interpolation_weight"],
        coefficient,
        int(mesh_data["n_interior_faces"]),
        int(n_faces),
    )
    if bad_geometry:
        raise ValueError("Pressure conductance requires non-zero face area and cell distance")
    if np.any(conductance < -1e-14):
        raise ValueError(
            "Negative pressure-face conductance; check face orientation and mesh geometry"
        )
    return np.maximum(conductance, 0.0)


@njit(cache=True)
def _pressure_face_conductance_kernel(
    owners: np.ndarray,
    neighbours: np.ndarray,
    boundary_neighbour_cell: np.ndarray,
    face_area_vector: np.ndarray,
    connection: np.ndarray,
    weights: np.ndarray,
    coefficient: np.ndarray,
    n_interior: int,
    n_faces: int,
) -> tuple[np.ndarray, bool]:
    """One pass of :func:`_compute_pressure_face_conductance` over the faces.

    ``coefficient`` has one column (scalar diagonal) or three (one per velocity
    component, projected on the face normal). The geometry is read on every
    call, so moving and deforming meshes need no cache invalidation.
    """
    conductance = np.empty(n_faces)
    vector_coefficient = coefficient.shape[1] == 3
    for face in range(n_faces):
        owner = owners[face]
        other = neighbours[face] if face < n_interior else boundary_neighbour_cell[face]
        mag_sf_squared = 0.0
        mag_cf_squared = 0.0
        sf_dot_cf = 0.0
        for axis in range(3):
            mag_sf_squared += face_area_vector[face, axis] * face_area_vector[face, axis]
            mag_cf_squared += connection[face, axis] * connection[face, axis]
            sf_dot_cf += face_area_vector[face, axis] * connection[face, axis]
        mag_sf = np.sqrt(mag_sf_squared)
        mag_cf = np.sqrt(mag_cf_squared)
        if mag_sf <= 1e-30 or mag_cf <= 1e-30:
            return conductance, True
        w = weights[face]
        if vector_coefficient:
            value = 0.0
            for axis in range(3):
                d = coefficient[owner, axis]
                if other >= 0:
                    d = w * coefficient[other, axis] + (1.0 - w) * coefficient[owner, axis]
                normal = face_area_vector[face, axis] / mag_sf
                value += normal * normal * d
        else:
            value = coefficient[owner, 0]
            if other >= 0:
                value = w * coefficient[other, 0] + (1.0 - w) * coefficient[owner, 0]
        # |S|^2 / (S . e) / |d| with e = d / |d|.
        orthogonal_area = mag_sf * mag_sf * mag_cf / sf_dot_cf
        conductance[face] = value * orthogonal_area / mag_cf
    return conductance, False


@njit(cache=True)
def _process_boundary_faces_jit(
    n_interior: int,
    n_cells: int,
    owners: np.ndarray,
    face_area_vector: np.ndarray,
    cell_connection_vector: np.ndarray,
    velocity_star: np.ndarray,
    pressure_velocity_coefficient_x: np.ndarray,
    pressure_velocity_coefficient_y: np.ndarray,
    pressure_velocity_coefficient_z: np.ndarray,
    kinematic_pressure_gradient: np.ndarray,
    kinematic_pressure: np.ndarray,
    bc_type_codes: np.ndarray,
    kinematic_pressure_boundary_values: np.ndarray,
    boundary_face_indices: np.ndarray,
    face_conductance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numba-JITted boundary-face processing for Rhie-Chow assembly.

    Vectorised over all boundary faces using integer-coded BC types.
    Significantly faster than looping per patch in pure Python.

    Args:
        n_interior:           Number of interior faces.
        n_cells:           Number of interior cells.
        owners:               Owner index array.
        face_area_vector:              Face area vectors ``(n_faces, 3)``.
        cell_connection_vector:       Centre-to-centre vectors ``(n_faces, 3)``.
        velocity_star:               Predicted velocity ``(n_total, 3)``.
        pressure_velocity_coefficient_x, pressure_velocity_coefficient_y, pressure_velocity_coefficient_z:       Component views of the Rhie-Chow coefficients.
                              For a scalar momentum diagonal all three
                              arguments are the same one-dimensional array.
        kinematic_pressure_gradient:               Pressure gradient ``(n_total, 3)``.
        kinematic_pressure:                    Pressure field ``(n_total,)``.
        bc_type_codes:        Integer-coded BC: 0=zero_gradient, 1=fixed_value, 2=empty,
                              3=freestream (fixed_value on outflow, zero_gradient on inflow).
        kinematic_pressure_boundary_values:    Fixed pressure values for fixed_value patches.
        boundary_face_indices: Global face index for each boundary face.

    Returns:
        Tuple ``(flux_cf_out, flux_ff_out, flux_vf_out)`` - coefficient
        arrays for all boundary faces.
    """
    n_total_boundary = len(boundary_face_indices)
    flux_cf_out = np.zeros(n_total_boundary, dtype=np.float64)
    flux_ff_out = np.zeros(n_total_boundary, dtype=np.float64)
    flux_vf_out = np.zeros(n_total_boundary, dtype=np.float64)

    for i in range(n_total_boundary):
        i_face = boundary_face_indices[i]
        own = owners[i_face]

        Sf0, Sf1, Sf2 = (
            face_area_vector[i_face, 0],
            face_area_vector[i_face, 1],
            face_area_vector[i_face, 2],
        )

        bc_code = bc_type_codes[i]

        b_elem_idx = n_cells + (i_face - n_interior)
        Ub0, Ub1, Ub2 = (
            velocity_star[b_elem_idx, 0],
            velocity_star[b_elem_idx, 1],
            velocity_star[b_elem_idx, 2],
        )

        # zero_gradient pressure, including the inflow side of freestream
        if bc_code == 0:
            flux_vf_out[i] = Ub0 * Sf0 + Ub1 * Sf1 + Ub2 * Sf2
            continue

        # fixed_value pressure, including the outflow side of freestream
        if bc_code == 1:
            CF0, CF1, CF2 = (
                cell_connection_vector[i_face, 0],
                cell_connection_vector[i_face, 1],
                cell_connection_vector[i_face, 2],
            )
            mag_CF = (CF0 * CF0 + CF1 * CF1 + CF2 * CF2) ** 0.5

            e0 = CF0 / mag_CF
            e1 = CF1 / mag_CF
            e2 = CF2 / mag_CF

            (
                owner_pressure_velocity_coefficient_x,
                owner_pressure_velocity_coefficient_y,
                owner_pressure_velocity_coefficient_z,
            ) = (
                pressure_velocity_coefficient_x[own],
                pressure_velocity_coefficient_y[own],
                pressure_velocity_coefficient_z[own],
            )
            gp0, gp1, gp2 = (
                kinematic_pressure_gradient[own, 0],
                kinematic_pressure_gradient[own, 1],
                kinematic_pressure_gradient[own, 2],
            )

            # Base velocity flux
            flux_vf = Ub0 * Sf0 + Ub1 * Sf1 + Ub2 * Sf2

            # Geometric diffusion.  This value is shared with pressure-matrix
            # assembly and post-solve flux correction.
            mag_Sf = (Sf0 * Sf0 + Sf1 * Sf1 + Sf2 * Sf2) ** 0.5
            if mag_Sf < 1e-30:
                continue
            orthogonal_area = mag_Sf * mag_Sf / (Sf0 * e0 + Sf1 * e1 + Sf2 * e2)
            geoDiff = face_conductance[i_face]

            if geoDiff > 0:
                cf = geoDiff
                ff = -geoDiff

                # Interpolated gradient flux
                term_interp = (
                    owner_pressure_velocity_coefficient_x * gp0 * Sf0
                    + owner_pressure_velocity_coefficient_y * gp1 * Sf1
                    + owner_pressure_velocity_coefficient_z * gp2 * Sf2
                )

                # Compact pressure drive
                val = kinematic_pressure_boundary_values[i]
                term_compact = cf * kinematic_pressure[own] + ff * val

                # Non-orthogonal correction
                k0 = Sf0 - orthogonal_area * e0
                k1 = Sf1 - orthogonal_area * e1
                k2 = Sf2 - orthogonal_area * e2
                flux_nonortho = -(
                    k0 * owner_pressure_velocity_coefficient_x * gp0
                    + k1 * owner_pressure_velocity_coefficient_y * gp1
                    + k2 * owner_pressure_velocity_coefficient_z * gp2
                )

                flux_vf = flux_vf + term_interp + term_compact + flux_nonortho
                flux_cf_out[i] = cf
                flux_ff_out[i] = ff

            flux_vf_out[i] = flux_vf
            continue

        # bc_code == 2 (empty): nothing to do - already zero-initialized
    return flux_cf_out, flux_ff_out, flux_vf_out


def _pressure_boundary_signature(
    boundaries: list[dict],
) -> tuple[tuple[int, int, str], ...]:
    """Return the structural part of the pressure-boundary configuration."""
    signature = []
    for boundary in boundaries:
        strategy = boundary_strategy(boundary.get("pressure_type"), "kinematic_pressure")
        signature.append((int(boundary["start_face"]), int(boundary["n_faces"]), strategy.name))
    return tuple(signature)


def build_pressure_boundary_layout(
    boundaries: list[dict], n_interior: int, n_faces: int
) -> PressureBoundaryLayout:
    """Build immutable, vectorized pressure boundary-face metadata."""
    n_bnd = n_faces - n_interior
    codes = np.empty(n_bnd, dtype=np.int32)
    face_indices = np.arange(n_interior, n_faces, dtype=np.int32)
    for boundary in boundaries:
        start = int(boundary["start_face"])
        nf = int(boundary["n_faces"])
        local = slice(start - n_interior, start - n_interior + nf)
        strategy = boundary_strategy(boundary.get("pressure_type"), "kinematic_pressure")
        if strategy is BoundaryStrategy.FIXED_VALUE:
            code = 1
        elif strategy is BoundaryStrategy.EMPTY:
            code = 2
        elif strategy is BoundaryStrategy.FREESTREAM:
            code = 3
        elif strategy in (
            BoundaryStrategy.ZERO_GRADIENT,
            BoundaryStrategy.FIXED_FLUX_PRESSURE,
            BoundaryStrategy.CYCLIC,
        ):
            code = 0
        else:
            raise RuntimeError(f"Unhandled pressure boundary strategy {strategy!r}")
        codes[local] = code
    return PressureBoundaryLayout(_pressure_boundary_signature(boundaries), face_indices, codes)


def _pressure_boundary_values(boundaries: list[dict], n_interior: int, n_faces: int) -> np.ndarray:
    """Read kinematic-pressure values without rebuilding face topology."""
    values = np.zeros(n_faces - n_interior, dtype=np.float64)
    for boundary in boundaries:
        start = int(boundary["start_face"])
        nf = int(boundary["n_faces"])
        local = slice(start - n_interior, start - n_interior + nf)
        field = boundary.get("kinematic_pressure_value_field")
        if field is not None:
            field_values = np.asarray(field, dtype=np.float64)
            if field_values.shape != (nf,):
                raise ValueError(
                    f"Per-face pressure value for patch {boundary.get('name')!r} "
                    f"must have shape ({nf},), got {field_values.shape}"
                )
            values[local] = field_values
        else:
            val = boundary.get("kinematic_pressure_value", 0.0)
            if val is not None:
                values[local] = val
    return values


def _build_boundary_face_arrays(
    boundaries: list[dict],
    n_interior: int,
    n_faces: int,
    geo_data: dict[str, object],
    layout: "PressureBoundaryLayout | None" = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the standard pressure boundary arrays.

    Returns
    -------
    bc_type_codes : ndarray
        0=zero_gradient, 1=fixed_value, 2=empty; a freestream face is 0 on
        inflow and 1 on outflow
    kinematic_pressure_boundary_values : ndarray
        Fixed pressure value (or 0.0 if not applicable)
    boundary_face_indices : ndarray
        Global face index for each boundary face
    """
    signature = _pressure_boundary_signature(boundaries)
    if layout is None or layout.signature != signature:
        layout = build_pressure_boundary_layout(boundaries, n_interior, n_faces)
    codes = layout.type_codes.copy()
    for boundary in boundaries:
        if boundary.get("pressure_type") == "freestream":
            start = int(boundary["start_face"]) - n_interior
            stop = start + int(boundary["n_faces"])
            codes[start:stop] = np.where(freestream_pressure_outflow(boundary, geo_data), 1, 0)
    return (
        codes,
        _pressure_boundary_values(boundaries, n_interior, n_faces),
        layout.face_indices,
    )


def adjust_boundary_flux_for_continuity(
    volumetric_face_flux: np.ndarray,
    boundaries: list[dict],
    mesh_data: dict[str, object],
    n_interior: int,
    n_faces: int,
    mesh_face_flux: np.ndarray | None = None,
    deforming_face_area: np.ndarray | None = None,
) -> np.ndarray:
    """Rescale adjustable outflow boundary fluxes so the net is zero.

    An incompressible domain requires ``oint volumetric_face_flux*dS = 0``; otherwise the pressure
    Poisson problem is incompatible
    and the solver leaves a residual divergence (a checkerboard, typically at
    the outflow).  Faces whose velocity is *fixed* (``fixed_value`` inlet
    or wall) carry a prescribed flux and cannot absorb the mismatch;
    faces whose velocity *floats* (``freestream``, ``zero_gradient``,
    ``inlet_outlet``) can.  The net imbalance is removed by a single
    multiplicative scaling of the floating **outflow** faces, exactly matching
    the mass the fixed faces validate.

    The pressure assembly calls this only for an all-Neumann pressure problem.
    With a fixed pressure on any face, that face's flux correction absorbs the
    imbalance, and rescaling its predicted flux would shift the imposed
    pressure.  The reduction is global so a partitioned coupling patch spread
    over several ranks is balanced once, not per rank.

    On a moving mesh the outflow and its scaling refer to the flux relative to
    the moving faces, ``volumetric_face_flux - mesh_face_flux``; a rigid mesh
    sweeps no net volume through its closed boundary.

    A deforming mesh does sweep a net volume, the rate of change of the body
    volume, so with ``deforming`` the balance is that of the absolute flux,
    ``oint volumetric_face_flux*dS = 0``. Without enough floating outflow, the
    remaining imbalance then goes to the mixed-velocity faces of a coupling
    patch as one uniform normal velocity: the particle data of the patch are
    balanced against the body volume rate only at the ends of a coupling
    interval.

    ``volumetric_face_flux`` is mutated in place.
    """
    floating = (
        BoundaryStrategy.FREESTREAM,
        BoundaryStrategy.ZERO_GRADIENT,
        BoundaryStrategy.INLET_OUTLET,
    )
    boundary_neighbour_cell = mesh_data["boundary_neighbour_cell"]

    net_local = 0.0
    outflow_local = 0.0
    adjustable_slices: list[tuple[int, int, np.ndarray]] = []
    mixed_slices: list[tuple[int, int]] = []
    mixed_area_local = 0.0
    face_area = deforming_face_area
    deforming = face_area is not None
    for boundary in boundaries:
        start = int(boundary["start_face"])
        nf = int(boundary["n_faces"])
        if nf == 0:
            continue
        patch_flux = volumetric_face_flux[start : start + nf]
        if deforming:
            net_patch_flux = patch_flux
        if mesh_face_flux is not None:
            patch_flux = patch_flux - mesh_face_flux[start : start + nf]
        # Cyclic faces pair internally and never carry net domain flux.
        if np.any(boundary_neighbour_cell[start : start + nf] >= 0):
            continue
        net_local += float(np.sum(net_patch_flux if deforming else patch_flux))
        strategy = boundary_strategy(boundary.get("velocity_type"), "velocity")
        if deforming and strategy == BoundaryStrategy.MIXED_VELOCITY:
            mixed_slices.append((start, nf))
            mixed_area_local += float(np.sum(face_area[start : start + nf]))
        if strategy in floating:
            # Scale exactly the faces the pressure matrix treats as
            # adjustable: the assembly's own classification when present.
            mask = boundary.get("_freestream_outflow")
            outflow = (patch_flux > 0.0) if mask is None else mask & (patch_flux > 0.0)
            outflow_local += float(np.sum(patch_flux[outflow]))
            adjustable_slices.append((start, nf, outflow))

    parallel = mesh_data.get("_parallel_context")
    if parallel is not None and parallel.is_partitioned:
        net = float(parallel.global_sum(net_local))
        outflow_total = float(parallel.global_sum(outflow_local))
        mixed_area = float(parallel.global_sum(mixed_area_local)) if deforming else 0.0
    else:
        net, outflow_total, mixed_area = net_local, outflow_local, mixed_area_local

    if deforming and outflow_total <= abs(net) and mixed_area > 0.0:
        for start, nf in mixed_slices:
            volumetric_face_flux[start : start + nf] -= (
                net / mixed_area * face_area[start : start + nf]
            )
        return volumetric_face_flux

    # Already balanced (relative test, dimensionless): nothing to do.
    if abs(net) <= 1e-11 * outflow_total:
        return volumetric_face_flux
    # Not enough floating outflow to absorb the imbalance without reversing a
    # face; leave it for the pressure solve rather than manufacture backflow.
    if outflow_total <= abs(net):
        return volumetric_face_flux

    # Scale the floating outflow faces so their total drops by exactly `net`.
    scale = (outflow_total - net) / outflow_total
    for start, nf, outflow in adjustable_slices:
        patch = volumetric_face_flux[start : start + nf]
        if mesh_face_flux is None:
            patch[outflow] *= scale
        else:
            moving = mesh_face_flux[start : start + nf]
            patch[outflow] = moving[outflow] + scale * (patch[outflow] - moving[outflow])
        volumetric_face_flux[start : start + nf] = patch
    return volumetric_face_flux


@njit(cache=True)
def _pressure_interior_flux(
    owners: np.ndarray,
    neighbours: np.ndarray,
    weights: np.ndarray,
    face_area_vector: np.ndarray,
    cell_connection_vector: np.ndarray,
    pressure_velocity_coefficient: np.ndarray,
    velocity_h_over_a: np.ndarray,
    kinematic_pressure_gradient: np.ndarray,
    kinematic_pressure: np.ndarray,
    face_conductance: np.ndarray,
    ddt_flux_correction: np.ndarray,
    flux_vf: np.ndarray,
) -> None:
    """Fuse the Rhie--Chow interior-face work without large temporaries.

    ``pressure_velocity_coefficient`` is a scalar diagonal ``(n_cells,)`` or a
    component diagonal ``(n_cells, 3)``; Numba compiles one kernel for each and
    drops the branch that does not apply.
    """
    scalar_diagonal = pressure_velocity_coefficient.ndim == 1
    use_ddt = len(ddt_flux_correction) != 0
    for face in range(len(neighbours)):
        own = owners[face]
        nei = neighbours[face]
        weight = weights[face]
        owner_weight = 1.0 - weight

        cf0 = cell_connection_vector[face, 0]
        cf1 = cell_connection_vector[face, 1]
        cf2 = cell_connection_vector[face, 2]
        mag_cf = np.sqrt(cf0 * cf0 + cf1 * cf1 + cf2 * cf2)
        edge0 = cf0 / mag_cf
        edge1 = cf1 / mag_cf
        edge2 = cf2 / mag_cf
        sf0 = face_area_vector[face, 0]
        sf1 = face_area_vector[face, 1]
        sf2 = face_area_vector[face, 2]
        orthogonal_area = (sf0 * sf0 + sf1 * sf1 + sf2 * sf2) / (
            sf0 * edge0 + sf1 * edge1 + sf2 * edge2
        )

        grad0 = (
            weight * kinematic_pressure_gradient[nei, 0]
            + owner_weight * kinematic_pressure_gradient[own, 0]
        )
        grad1 = (
            weight * kinematic_pressure_gradient[nei, 1]
            + owner_weight * kinematic_pressure_gradient[own, 1]
        )
        grad2 = (
            weight * kinematic_pressure_gradient[nei, 2]
            + owner_weight * kinematic_pressure_gradient[own, 2]
        )
        if scalar_diagonal:
            face_coefficient = (
                weight * pressure_velocity_coefficient[nei]
                + owner_weight * pressure_velocity_coefficient[own]
            )
            nonorthogonal_flux = -face_coefficient * (
                (sf0 - orthogonal_area * edge0) * grad0
                + (sf1 - orthogonal_area * edge1) * grad1
                + (sf2 - orthogonal_area * edge2) * grad2
            )
        else:
            coefficient_x = (
                weight * pressure_velocity_coefficient[nei, 0]
                + owner_weight * pressure_velocity_coefficient[own, 0]
            )
            coefficient_y = (
                weight * pressure_velocity_coefficient[nei, 1]
                + owner_weight * pressure_velocity_coefficient[own, 1]
            )
            coefficient_z = (
                weight * pressure_velocity_coefficient[nei, 2]
                + owner_weight * pressure_velocity_coefficient[own, 2]
            )
            nonorthogonal_flux = -(
                (sf0 - orthogonal_area * edge0) * coefficient_x * grad0
                + (sf1 - orthogonal_area * edge1) * coefficient_y * grad1
                + (sf2 - orthogonal_area * edge2) * coefficient_z * grad2
            )
        velocity_h_over_a_face_flux = (
            (weight * velocity_h_over_a[nei, 0] + owner_weight * velocity_h_over_a[own, 0]) * sf0
            + (weight * velocity_h_over_a[nei, 1] + owner_weight * velocity_h_over_a[own, 1]) * sf1
            + (weight * velocity_h_over_a[nei, 2] + owner_weight * velocity_h_over_a[own, 2]) * sf2
        )
        if use_ddt:
            if scalar_diagonal:
                velocity_h_over_a_face_flux += face_coefficient * ddt_flux_correction[face]
            else:
                area_squared = sf0 * sf0 + sf1 * sf1 + sf2 * sf2
                velocity_h_over_a_face_flux += (
                    (
                        sf0 * sf0 * coefficient_x
                        + sf1 * sf1 * coefficient_y
                        + sf2 * sf2 * coefficient_z
                    )
                    / area_squared
                ) * ddt_flux_correction[face]
        conductance = face_conductance[face]
        flux_vf[face] = (
            velocity_h_over_a_face_flux
            + conductance * (kinematic_pressure[own] - kinematic_pressure[nei])
            + nonorthogonal_flux
        )


def _cyclic_face_fluxes(
    cyclic_faces: np.ndarray,
    owners: np.ndarray,
    boundary_neighbour_cell: np.ndarray,
    geo_data: dict,
    pressure_velocity_coefficient: np.ndarray,
    scalar_diagonal: bool,
    velocity_h_over_a: np.ndarray,
    kinematic_pressure: np.ndarray,
    kinematic_pressure_gradient: np.ndarray,
    face_conductance: np.ndarray,
    ddt_values: np.ndarray,
    flux_cf: np.ndarray | None,
    flux_ff: np.ndarray | None,
    flux_vf: np.ndarray,
    reuse_matrix: bool,
) -> None:
    """Write the Rhie-Chow fluxes and matrix coefficients of cyclic boundary faces in place."""
    own_b = owners[cyclic_faces]
    nei_b = boundary_neighbour_cell[cyclic_faces]
    weight_b_scalar = geo_data["face_interpolation_weight"][cyclic_faces]
    weight_b = weight_b_scalar[:, np.newaxis]
    sf_b = geo_data["face_area_vector"][cyclic_faces]
    cf_b = geo_data["cell_connection_vector"][cyclic_faces]
    mag_cf_b = vector_magnitude(cf_b)
    edge_b = cf_b / mag_cf_b[:, np.newaxis]
    if scalar_diagonal:
        boundary_pressure_velocity_coefficient = (
            weight_b_scalar * pressure_velocity_coefficient[nei_b]
            + (1.0 - weight_b_scalar) * pressure_velocity_coefficient[own_b]
        )
    else:
        boundary_pressure_velocity_coefficient = (
            weight_b * pressure_velocity_coefficient[nei_b]
            + (1.0 - weight_b) * pressure_velocity_coefficient[own_b]
        )
    hbya_b = weight_b * velocity_h_over_a[nei_b] + (1.0 - weight_b) * velocity_h_over_a[own_b]
    grad_b = (
        weight_b * kinematic_pressure_gradient[nei_b]
        + (1.0 - weight_b) * kinematic_pressure_gradient[own_b]
    )
    orthogonal_area = vector_dot(sf_b, sf_b) / vector_dot(sf_b, edge_b)
    nonorthogonal = sf_b - orthogonal_area[:, np.newaxis] * edge_b
    conductance_b = face_conductance[cyclic_faces]
    if not reuse_matrix:
        assert flux_cf is not None and flux_ff is not None
        flux_cf[cyclic_faces] = conductance_b
        flux_ff[cyclic_faces] = -conductance_b
    velocity_h_over_a_face_flux = vector_dot(hbya_b, sf_b)
    if ddt_values.size:
        normal_coefficient = (
            boundary_pressure_velocity_coefficient
            if scalar_diagonal
            else vector_dot(sf_b * sf_b, boundary_pressure_velocity_coefficient)
            / vector_dot(sf_b, sf_b)
        )
        velocity_h_over_a_face_flux = (
            velocity_h_over_a_face_flux + normal_coefficient * ddt_values[cyclic_faces]
        )
    compact = conductance_b * (kinematic_pressure[own_b] - kinematic_pressure[nei_b])
    if scalar_diagonal:
        nonorthogonal_flux = -boundary_pressure_velocity_coefficient * vector_dot(
            nonorthogonal, grad_b
        )
    else:
        nonorthogonal_flux = -vector_dot(
            nonorthogonal * boundary_pressure_velocity_coefficient, grad_b
        )
    flux_vf[cyclic_faces] = velocity_h_over_a_face_flux + compact + nonorthogonal_flux


def _constrain_all_neumann_pressure(
    pressure_matrix,
    pressure_right_hand_side: np.ndarray,
    mesh_data: dict,
    pressure_constraint: str,
    reuse_matrix: bool,
):
    """Fix the pressure level of an all-Neumann problem by a reference cell or a null space."""
    if pressure_constraint == "reference":
        if reuse_matrix:
            # The stored matrix already carries the constraint.
            pressure_right_hand_side[0] = 0.0
        else:
            pressure_matrix, pressure_right_hand_side = fix_pressure_reference(
                pressure_matrix, pressure_right_hand_side
            )
    elif pressure_constraint == "nullspace":
        # A finite-volume all-Neumann RHS should already be compatible;
        # remove only accumulated roundoff before the backend projection.
        parallel = mesh_data.get("_parallel_context")
        if parallel is not None and parallel.is_partitioned:
            n_owned = parallel.n_owned
            global_sum = parallel.global_sum(float(np.sum(pressure_right_hand_side[:n_owned])))
            pressure_right_hand_side = (
                pressure_right_hand_side - global_sum / parallel.partition.n_global_cells
            )
        else:
            pressure_right_hand_side = pressure_right_hand_side - np.mean(pressure_right_hand_side)
    else:
        raise ValueError(
            "All-Neumann pressure requires pressure_constraint='reference' or 'nullspace'"
        )
    return pressure_matrix, pressure_right_hand_side


def _pressure_boundary_fluxes(
    n_faces,
    n_interior,
    boundaries,
    geo_data,
    boundary_layout,
    pressure_velocity_coefficient,
    scalar_diagonal,
    n_cells,
    owners,
    velocity_star,
    kinematic_pressure_gradient,
    kinematic_pressure,
    face_conductance,
    reuse_matrix,
    flux_cf,
    flux_ff,
    flux_vf,
    mesh_data,
    velocity_h_over_a,
    ddt_values,
):
    """Add the boundary-face contributions to the pressure-correction fluxes."""
    n_boundary_faces = n_faces - n_interior
    if n_boundary_faces > 0:
        bc_codes, p_vals, bnd_face_idx = _build_boundary_face_arrays(
            boundaries, n_interior, n_faces, geo_data, layout=boundary_layout
        )

        pressure_velocity_coefficient_components = (
            (
                pressure_velocity_coefficient,
                pressure_velocity_coefficient,
                pressure_velocity_coefficient,
            )
            if scalar_diagonal
            else (
                pressure_velocity_coefficient[:, 0],
                pressure_velocity_coefficient[:, 1],
                pressure_velocity_coefficient[:, 2],
            )
        )
        cf_b, ff_b, vf_b = _process_boundary_faces_jit(
            n_interior,
            n_cells,
            owners,
            geo_data["face_area_vector"],
            geo_data["cell_connection_vector"],
            velocity_star,
            *pressure_velocity_coefficient_components,
            kinematic_pressure_gradient,
            kinematic_pressure,
            bc_codes,
            p_vals,
            bnd_face_idx,
            face_conductance,
        )
        if not reuse_matrix:
            assert flux_cf is not None and flux_ff is not None
            flux_cf[bnd_face_idx] = cf_b
            flux_ff[bnd_face_idx] = ff_b
        flux_vf[bnd_face_idx] = vf_b

        boundary_neighbour_cell = mesh_data["boundary_neighbour_cell"]
        cyclic_faces = np.flatnonzero(boundary_neighbour_cell >= 0)
        if cyclic_faces.size:
            _cyclic_face_fluxes(
                cyclic_faces,
                owners,
                boundary_neighbour_cell,
                geo_data,
                pressure_velocity_coefficient,
                scalar_diagonal,
                velocity_h_over_a,
                kinematic_pressure,
                kinematic_pressure_gradient,
                face_conductance,
                ddt_values,
                flux_cf,
                flux_ff,
                flux_vf,
                reuse_matrix,
            )


def _refresh_pressure_ghosts(
    boundaries, geo_data, kinematic_pressure_gradient, kinematic_pressure, n_cells, mesh_data
):
    """Refresh the pressure ghost values and check that a frozen matrix still matches them."""
    for boundary in boundaries:
        if boundary.get("pressure_type") == "freestream":
            boundary["_freestream_pressure_outflow"] = freestream_pressure_outflow(
                boundary, geo_data
            )
    ghost_pressure_before = (
        None if kinematic_pressure_gradient is None else kinematic_pressure[n_cells:].copy()
    )
    update_scalar_boundaries(
        kinematic_pressure, mesh_data, boundaries, field_name="kinematic_pressure"
    )
    if ghost_pressure_before is not None and not np.array_equal(
        ghost_pressure_before, kinematic_pressure[n_cells:]
    ):
        kinematic_pressure_gradient = None
    return (kinematic_pressure_gradient,)


def assemble_pressure_correction_equation_rhie_chow(
    velocity_star: np.ndarray,
    momentum_diagonal: np.ndarray,
    kinematic_pressure: np.ndarray,
    density: float,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    boundaries: list | list[dict[str, object]],
    velocity_relaxation: float = 1.0,
    pressure_constraint: str = "reference",
    matrix_workspace: "MatrixAssemblyWorkspace | None" = None,
    boundary_layout: "PressureBoundaryLayout | None" = None,
    ddt_flux_correction: np.ndarray | None = None,
    correction_workspace: "PressureCorrectionWorkspace | None" = None,
    reuse_matrix: bool = False,
    frozen_velocity_h_over_a: np.ndarray | None = None,
    mesh_face_flux: np.ndarray | None = None,
    kinematic_pressure_gradient: np.ndarray | None = None,
    pressure_requires_constraint: bool | None = None,
) -> "tuple[sparse.spmatrix, np.ndarray, np.ndarray, PressureCorrectionWorkspace]":
    """Assemble the Rhie--Chow pressure-correction equation for one PIMPLE pass.

    The H-by-A form first reconstructs pressure-free cell velocity, interpolates
    it to faces, and adds a compact pressure-gradient drive. The returned face
    flux is therefore the corrected volumetric flux used by the continuity
    equation, rather than a face velocity in m/s.

    Parameters
    ----------
    velocity_star : ndarray, shape (n_cells, 3)
        Current relaxed predictor velocity in m/s, cell-centred.
    momentum_diagonal : ndarray, shape (n_cells,)
        Relaxed diagonal of the momentum equations in the solver's assembled
        coefficient units. It must be positive wherever a cell is active.
    kinematic_pressure : ndarray, shape (n_cells,)
        Current cell-centred ``p/rho`` field in m^2/s^2.
    density : float
        Positive reference density in kg/m^3. It is validated for API
        compatibility; the kinematic pressure equation itself is density-free.
    mesh_data : Mapping[str, object]
        Face-based topology with owner/neighbour indexing and boundary ranges.
    geo_data : Mapping[str, object]
        Cell/face geometry, including volumes, face centres, and oriented area
        vectors in SI units.
    boundaries : Sequence[BoundaryConfig]
        Resolved FVM patch conditions used for boundary flux coefficients.
    velocity_relaxation : float, default=1.0
        Momentum relaxation factor used to recover the physical H-by-A drive.
    pressure_constraint: str, default='reference'
        Pressure null-space treatment, such as a reference cell or mean-zero
        constraint.
    matrix_workspace : MatrixAssemblyWorkspace or None, optional
        Reusable CSR structure for the pressure matrix.
    boundary_layout, ddt_flux_correction, correction_workspace : optional
        Precomputed topology/time-integration data. ``None`` requests local
        construction; supplied arrays must use the current mesh row order.
    reuse_matrix : bool, default=False
        Reuse coefficient storage when ``matrix_workspace`` permits it.
    frozen_velocity_h_over_a : ndarray, shape (n_cells, 3) or None, optional
        Previously assembled pressure-free velocity for a repeated corrector.
    mesh_face_flux : ndarray, shape (n_faces,) or None, optional
        Face flux swept by a moving mesh, used to balance boundary outflow
        relative to the moving faces.
    kinematic_pressure_gradient : ndarray, shape (n_cells + n_boundary, 3) or None, optional
        Gradient of ``kinematic_pressure`` that the caller computed from the
        array passed here, for example in the momentum assembly just before the
        first pressure assembly of an outer iteration. It is used only if the
        boundary update at the start of this call leaves the field unchanged;
        ``None`` computes the gradient here.
    pressure_requires_constraint: bool or None, optional
        Result of :func:`_pressure_requires_constraint` for the current
        boundaries, evaluated once per step by the caller. ``None`` evaluates it
        here. In a partitioned run every rank must pass the same value, as the
        test is a collective reduction.

    Returns
    -------
    tuple
        ``(A_p, b_p, phi_star, workspace)``. ``A_p`` is the sparse
        pressure-correction matrix, ``b_p`` its RHS, and ``phi_star`` has shape
        ``(n_faces,)`` in m^3/s with positive owner-to-neighbour orientation.
        ``workspace`` is the :class:`PressureCorrectionWorkspace` that a
        subsequent corrector reuses.

    Raises
    ------
    ValueError
        If density, relaxation, topology, boundary data, or array shapes
        violate the pressure-assembly requirements.

    Notes
    -----
    This function assembles a candidate equation only; it does not solve the
    matrix, mutate the accepted pressure field, or advance time. The caller
    applies the pressure correction and commits it through the solver run.
    """
    n_cells = mesh_data["n_cells"]
    n_interior = mesh_data["n_interior_faces"]
    n_faces = mesh_data["n_faces"]
    owners = mesh_data["owners"]
    neighbours = mesh_data["neighbours"]
    _validate_reference_density(density)

    (kinematic_pressure_gradient,) = _refresh_pressure_ghosts(
        boundaries, geo_data, kinematic_pressure_gradient, kinematic_pressure, n_cells, mesh_data
    )

    # 1. Compute pressure_velocity_coefficient and kinematic_pressure_gradient. The momentum diagonal is fixed for all
    # pressure/non-orthogonal corrections in one PIMPLE outer iteration, so
    # retain its inverse and face conductance instead of rebuilding two
    # full-mesh arrays on every inner solve.
    volumes = geo_data["cell_volume"]
    if correction_workspace is None:
        # Restore physical momentum_diagonal from relaxed momentum_diagonal for Rhie-Chow D-coefficients
        physical_momentum_diagonal = momentum_diagonal * velocity_relaxation
        pressure_velocity_coefficient = _compute_rhie_chow_coefficients(
            volumes, physical_momentum_diagonal
        )
        face_conductance = _compute_pressure_face_conductance(
            mesh_data, geo_data, pressure_velocity_coefficient
        )
    else:
        pressure_velocity_coefficient = correction_workspace.pressure_velocity_coefficient
        face_conductance = correction_workspace.face_conductance
    if reuse_matrix and (correction_workspace is None or correction_workspace.matrix is None):
        raise ValueError("reuse_matrix requires an assembled pressure-correction workspace")

    if kinematic_pressure_gradient is None:
        kinematic_pressure_gradient = gradients.gradient(kinematic_pressure, mesh_data, geo_data)
    scalar_diagonal = np.asarray(pressure_velocity_coefficient).ndim == 1
    pressure_velocity_coefficient_vector = (
        pressure_velocity_coefficient[:, np.newaxis]
        if scalar_diagonal
        else pressure_velocity_coefficient
    )
    if frozen_velocity_h_over_a is None:
        # Freeze the predictor before updating its pressure ghosts. Rebuilding
        # H/A from the refreshed gradient would change the momentum source.
        velocity_h_over_a = (
            velocity_star[:n_cells]
            + pressure_velocity_coefficient_vector * kinematic_pressure_gradient[:n_cells]
        )
    else:
        velocity_h_over_a = np.asarray(frozen_velocity_h_over_a, dtype=np.float64)
        if velocity_h_over_a.shape != (n_cells, 3):
            raise ValueError(
                "frozen_velocity_h_over_a must have shape "
                f"({n_cells}, 3), got {velocity_h_over_a.shape}"
            )
    if (
        correction_workspace is not None
        and correction_workspace.velocity_h_over_a is velocity_h_over_a
        and correction_workspace.pressure_free_boundary_flux is not None
    ):
        pressure_free_boundary_flux = correction_workspace.pressure_free_boundary_flux
    else:
        pressure_free_boundary_flux = fixed_flux_pressure_face_drive(
            velocity_h_over_a,
            mesh_data,
            geo_data,
            boundaries,
            velocity_star=velocity_star,
            pressure_velocity_coefficient=pressure_velocity_coefficient,
            predictor_pressure_gradient=kinematic_pressure_gradient,
        )
    kinematic_pressure_gradient = update_fixed_flux_pressure_boundaries(
        kinematic_pressure,
        velocity_star,
        pressure_velocity_coefficient,
        mesh_data,
        geo_data,
        boundaries,
        kinematic_pressure_gradient=kinematic_pressure_gradient,
        pressure_free_face_flux=pressure_free_boundary_flux,
    )
    assert kinematic_pressure_gradient is not None

    # Pre-allocate flux arrays
    flux_cf = None if reuse_matrix else np.zeros(n_faces)
    flux_ff = None if reuse_matrix else np.zeros(n_faces)
    flux_vf = np.zeros(n_faces)

    # Rhie-Chow face flux: interpolate H/A = U* + D grad(p) and add the
    # compact pressure drive, U_f = interp(H/A) - D_f grad_f(p).  D is the
    # unrelaxed V / a_P, so U* + D grad(p) is the exact H/A only for an
    # unrelaxed predictor; under velocity relaxation it approximates H/A in
    # the outer iterations, and the final, unrelaxed outer iteration commits
    # the exact form.
    # Fuse the interior-face interpolation and non-orthogonal correction in a
    # compiled loop. Besides being faster than eight chains of NumPy advanced
    # indexing per PIMPLE step, this avoids retaining pressure_velocity_coefficient, velocity_h_over_a, edge,
    # non-orthogonal, and gradient temporaries at the same time.
    grad_p_interior = kinematic_pressure_gradient[:n_cells]
    if not reuse_matrix:
        assert flux_cf is not None and flux_ff is not None
        flux_cf[:n_interior] = face_conductance[:n_interior]
        np.negative(face_conductance[:n_interior], out=flux_ff[:n_interior])
    ddt_values = (
        np.empty(0, dtype=np.float64)
        if ddt_flux_correction is None
        else np.asarray(ddt_flux_correction, dtype=np.float64)
    )
    _pressure_interior_flux(
        owners[:n_interior],
        neighbours[:n_interior],
        geo_data["face_interpolation_weight"][:n_interior],
        geo_data["face_area_vector"][:n_interior],
        geo_data["cell_connection_vector"][:n_interior],
        pressure_velocity_coefficient,
        velocity_h_over_a,
        grad_p_interior,
        kinematic_pressure,
        face_conductance,
        ddt_values,
        flux_vf,
    )

    # 3. Boundary Faces (Numba JIT)
    _pressure_boundary_fluxes(
        n_faces,
        n_interior,
        boundaries,
        geo_data,
        boundary_layout,
        pressure_velocity_coefficient,
        scalar_diagonal,
        n_cells,
        owners,
        velocity_star,
        kinematic_pressure_gradient,
        kinematic_pressure,
        face_conductance,
        reuse_matrix,
        flux_cf,
        flux_ff,
        flux_vf,
        mesh_data,
        velocity_h_over_a,
        ddt_values,
    )

    # 3b. An all-Neumann pressure problem is compatible only when the predicted
    # boundary flux balances, so that flux is balanced first (adjustPhi).  A
    # fixed pressure on any face absorbs the imbalance through its own flux
    # correction; rescaling there would shift the imposed pressure.  The
    # constraint test and adjustPhi are global reductions that every partition
    # enters, including interior-only partitions with no physical boundary
    # faces; skipping them locally deadlocks the next PETSc collective.
    if pressure_requires_constraint is None:
        pressure_requires_constraint = _pressure_requires_constraint(
            boundaries, mesh_data, geo_data
        )
    if pressure_requires_constraint:
        adjust_boundary_flux_for_continuity(
            flux_vf,
            boundaries,
            mesh_data,
            n_interior,
            n_faces,
            mesh_face_flux=mesh_face_flux,
            deforming_face_area=geo_data["face_area"] if "_cell_volume_old" in geo_data else None,
        )

    # 4. Assemble Matrix and RHS
    flux_data = {"flux_vf": flux_vf}
    if reuse_matrix:
        assert correction_workspace is not None
        assert correction_workspace.matrix is not None
        pressure_matrix = correction_workspace.matrix
    else:
        assert flux_cf is not None and flux_ff is not None
        flux_data.update({"flux_cf": flux_cf, "flux_ff": flux_ff})
        pressure_matrix = matrix_assembly.assemble_matrix(
            flux_data, mesh_data, workspace=matrix_workspace
        )
    pressure_right_hand_side = matrix_assembly.assemble_rhs(flux_data, mesh_data)

    # 5. Fix Pressure Reference only for an all-Neumann pressure problem.
    if pressure_requires_constraint:
        pressure_matrix, pressure_right_hand_side = _constrain_all_neumann_pressure(
            pressure_matrix,
            pressure_right_hand_side,
            mesh_data,
            pressure_constraint,
            reuse_matrix,
        )

    if (
        correction_workspace is None
        or correction_workspace.velocity_h_over_a is not velocity_h_over_a
    ):
        # A later PISO corrector brings a new H/A but reuses the matrix
        # assembled for this momentum predictor.
        correction_workspace = PressureCorrectionWorkspace(
            pressure_velocity_coefficient,
            face_conductance,
            correction_workspace.matrix if reuse_matrix else pressure_matrix,
            velocity_h_over_a,
            pressure_free_boundary_flux,
        )
    return pressure_matrix, pressure_right_hand_side, flux_vf, correction_workspace


def _extend_kinematic_pressure_correction_bcs(
    kinematic_pressure_correction: np.ndarray,
    mesh_data: dict[str, object],
    boundaries: list[dict],
) -> np.ndarray:
    """Extend the pressure-correction array with ghost-cell values.

    For ``fixed_value`` pressure boundaries, the ghost value is set to
    zero (``kinematic_pressure' = 0`` at a fixed-pressure face).  For all other types,
    the ghost cell inherits the owner cell value (zero-gradient).

    Args:
        kinematic_pressure_correction:    Pressure correction for interior cells ``(n_cells,)``.
        mesh_data:  Mesh dictionary.
        boundaries: List of boundary patch dictionaries.

    Returns:
        Extended ``kinematic_pressure_correction`` array ``(n_cells + n_boundary_faces,)``.
    """
    n_cells = mesh_data["n_cells"]
    n_interior = mesh_data["n_interior_faces"]
    n_faces = mesh_data["n_faces"]
    owners = mesh_data["owners"]
    kinematic_pressure_correction_extended = np.zeros(n_cells + (n_faces - n_interior))
    kinematic_pressure_correction_extended[:n_cells] = kinematic_pressure_correction
    for boundary in boundaries:
        start = boundary["start_face"]
        nf = boundary["n_faces"]
        idx = n_cells + (start - n_interior)
        own = owners[start : start + nf]
        pressure_type = boundary.get("pressure_type")
        strategy = boundary_strategy(pressure_type, "kinematic_pressure")
        if strategy is BoundaryStrategy.FIXED_VALUE:
            kinematic_pressure_correction_extended[idx : idx + nf] = 0.0
        elif strategy is BoundaryStrategy.CYCLIC:
            paired = mesh_data["boundary_neighbour_cell"][start : start + nf]
            kinematic_pressure_correction_extended[idx : idx + nf] = kinematic_pressure_correction[
                paired
            ]
        elif strategy is BoundaryStrategy.FREESTREAM:
            kinematic_pressure_correction_extended[idx : idx + nf] = np.where(
                boundary["_freestream_pressure_outflow"], 0.0, kinematic_pressure_correction[own]
            )
        elif strategy in (
            BoundaryStrategy.ZERO_GRADIENT,
            BoundaryStrategy.FIXED_FLUX_PRESSURE,
            BoundaryStrategy.EMPTY,
        ):
            kinematic_pressure_correction_extended[idx : idx + nf] = kinematic_pressure_correction[
                own
            ]
        else:
            raise RuntimeError(f"Unhandled pressure ghost strategy {strategy!r}")
    return kinematic_pressure_correction_extended


def _correct_interior_fluxes(
    volumetric_face_flux: np.ndarray,
    kinematic_pressure_correction: np.ndarray,
    mesh_data: dict[str, object],
    face_conductance: np.ndarray,
) -> None:
    """Correct interior face fluxes with the Rhie-Chow pressure correction.

    Applies the volumetric-flux correction ``Deltaphi = g*(kinematic_pressure'_P - kinematic_pressure'_N)`` where *g* is
    the geometric diffusion coefficient based on the interpolated pressure_velocity_coefficient and
    face-normal projection.

    Args:
        volumetric_face_flux:      Face flux array ``(n_faces,)`` (mutated in place).
        kinematic_pressure_correction:  Pressure correction ``(n_cells,)``.
        mesh_data: Mesh dictionary.
        face_conductance: Shared pressure-face conductance array.
    """
    n_interior = mesh_data["n_interior_faces"]
    owners = mesh_data["owners"]
    neighbours = mesh_data["neighbours"]
    geo_diff = face_conductance[:n_interior]
    volumetric_face_flux[:n_interior] += geo_diff * (
        kinematic_pressure_correction[owners[:n_interior]]
        - kinematic_pressure_correction[neighbours[:n_interior]]
    )


def _correct_boundary_fluxes(
    volumetric_face_flux: np.ndarray,
    kinematic_pressure_correction: np.ndarray,
    boundaries: list[dict],
    owners: np.ndarray,
    face_conductance: np.ndarray,
) -> None:
    """Correct boundary-face fluxes for ``fixed_value`` pressure boundaries.

    Only patches whose pressure BC type is ``fixed_value`` receive a
    correction, computed from the geometric diffusion and wall distance.

    Args:
        volumetric_face_flux:        Face flux array ``(n_faces,)`` (mutated in place).
        kinematic_pressure_correction:    Pressure correction ``(n_cells,)``.
        boundaries: List of boundary patch dictionaries.
        owners:     Owner index array.
        face_conductance: Shared pressure-face conductance array.
    """
    for boundary in boundaries:
        start = boundary["start_face"]
        nf = boundary["n_faces"]
        idx = np.arange(start, start + nf)
        own = owners[idx]
        geo_diff_b = face_conductance[idx]
        boundary_condition_type = boundary.get("pressure_type")
        strategy = boundary_strategy(boundary_condition_type, "kinematic_pressure")
        if strategy is BoundaryStrategy.FIXED_VALUE:
            volumetric_face_flux[idx] += geo_diff_b * kinematic_pressure_correction[own]
        elif strategy is BoundaryStrategy.CYCLIC:
            paired = boundary.get("_paired_cells")
            if paired is None:
                # Cyclic setup stores the paired-cell view on each patch.
                raise ValueError(f"Cyclic patch {boundary.get('name')!r} lacks paired cells")
            volumetric_face_flux[idx] += geo_diff_b * (
                kinematic_pressure_correction[own] - kinematic_pressure_correction[paired]
            )
        elif strategy is BoundaryStrategy.FREESTREAM:
            volumetric_face_flux[idx] += np.where(
                boundary["_freestream_pressure_outflow"],
                geo_diff_b * kinematic_pressure_correction[own],
                0.0,
            )
        elif strategy not in (
            BoundaryStrategy.ZERO_GRADIENT,
            BoundaryStrategy.FIXED_FLUX_PRESSURE,
            BoundaryStrategy.EMPTY,
        ):
            raise RuntimeError(f"Unhandled pressure flux strategy {strategy!r}")


def correct_velocity_and_flux(
    velocity: np.ndarray,
    volumetric_face_flux: np.ndarray,
    kinematic_pressure_correction: np.ndarray,
    momentum_diagonal: np.ndarray,
    mesh_data: dict[str, object],
    geo_data: dict[str, object],
    boundaries: list[dict],
    density: float = 1.0,
    velocity_relaxation: float = 1.0,
    pressure_relaxation: float = 1.0,
    workspace: PressureCorrectionWorkspace | None = None,
    velocity_kinematic_pressure_correction: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply pressure correction to velocity and persistent flux.

    velocity = velocity* - pressure_relaxation * pressure_velocity_coefficient
    * grad(kinematic_pressure')
    volumetric_face_flux = volumetric_face_flux* - DU_f * (grad(kinematic_pressure') . S)

    Uses the unrelaxed diagonal for pressure-velocity-coefficient consistency:
    pressure_velocity_coefficient = cell_volume /
    (momentum_diagonal * velocity_relaxation).
    This matches the Rhie-Chow assembly which also uses the un-relaxed momentum_diagonal.

    ``pressure_relaxation`` scales the **cell-velocity** correction only, never the face
    flux. The pressure equation corrects ``volumetric_face_flux`` with the full flux correction
    (so mass conservation never depends on a relaxation factor), then rebuilds
    the cell velocity from the relaxed pressure. Passing the full
    correction to ``velocity`` while the caller stores only
    ``pressure_relaxation * kinematic_pressure_correction``
    leaves velocity and pressure describing different states, and the outer
    loop then converges to a fixed point that depends on ``pressure_relaxation`` instead of
    the pressure-relaxation-independent solution.
    """
    n_cells = mesh_data["n_cells"]
    owners = mesh_data["owners"]
    _validate_reference_density(density)

    if workspace is None:
        volumes = geo_data["cell_volume"]
        # Restore un-relaxed diagonal for pressure_velocity_coefficient consistency.
        physical_momentum_diagonal = momentum_diagonal * velocity_relaxation
        pressure_velocity_coefficient = _compute_rhie_chow_coefficients(
            volumes, physical_momentum_diagonal
        )
        face_conductance = _compute_pressure_face_conductance(
            mesh_data, geo_data, pressure_velocity_coefficient
        )
    else:
        pressure_velocity_coefficient = workspace.pressure_velocity_coefficient
        face_conductance = workspace.face_conductance

    # A non-orthogonal sweep can accumulate several pressure increments while
    # only its final increment belongs to the final predicted face flux.  In
    # that case the cell velocity needs the accumulated correction and the
    # face flux needs only the final increment.
    velocity_pressure_correction = (
        kinematic_pressure_correction
        if velocity_kinematic_pressure_correction is None
        else np.asarray(velocity_kinematic_pressure_correction, dtype=np.float64)
    )
    if velocity_pressure_correction.shape != (n_cells,):
        raise ValueError(
            "velocity_kinematic_pressure_correction must have shape "
            f"({n_cells},), got {velocity_pressure_correction.shape}"
        )

    # 1. Correct Cell Velocity
    kinematic_pressure_correction_extended = _extend_kinematic_pressure_correction_bcs(
        velocity_pressure_correction,
        mesh_data,
        boundaries,
    )
    kinematic_pressure_correction_gradient = gradients.gradient(
        kinematic_pressure_correction_extended, mesh_data, geo_data
    )
    pressure_velocity_coefficient_vector = (
        pressure_velocity_coefficient[:, np.newaxis]
        if np.asarray(pressure_velocity_coefficient).ndim == 1
        else pressure_velocity_coefficient
    )
    velocity[:n_cells] -= (
        pressure_relaxation
        * pressure_velocity_coefficient_vector
        * kinematic_pressure_correction_gradient[:n_cells]
    )

    # 2. Correct Face Fluxes
    _correct_interior_fluxes(
        volumetric_face_flux, kinematic_pressure_correction, mesh_data, face_conductance
    )
    _correct_boundary_fluxes(
        volumetric_face_flux, kinematic_pressure_correction, boundaries, owners, face_conductance
    )

    # 3. Update Velocity BCs
    update_velocity_boundaries(velocity, volumetric_face_flux, boundaries, mesh_data, geo_data)

    return velocity, volumetric_face_flux
