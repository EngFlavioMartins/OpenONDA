"""Equation of the kinematic pressure in the PIMPLE algorithm.

The equation makes the Rhie-Chow face flux divergence free. That flux is the
interpolated pressure-free velocity ``H/A`` minus ``D grad(p)`` at the face,
with ``D = V / a_P`` from the diagonal ``a_P`` of the momentum equation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.sparse import csr_matrix

from openonda.core._numba import cacheable_njit as njit

from ..assemble.matrix_assembly import MatrixAssemblyWorkspace, assemble_rhs, copy_values
from ..fields import gradients
from ..fields.boundary_values import freestream_pressure_outflow, update_pressure_boundaries
from ..fields.fixed_flux_pressure import pressure_free_boundary_flux, update_fixed_flux_pressure
from ..mesh.data import BoundaryPatchData, GeometryData, MeshData, patch_slices
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy

if TYPE_CHECKING:
    from ..core.parallel import ParallelContext

# Velocity conditions whose outflow may be rescaled to balance the boundary flux.
_FLOATING_VELOCITY = (
    BoundaryStrategy.FREESTREAM,
    BoundaryStrategy.ZERO_GRADIENT,
    BoundaryStrategy.INLET_OUTLET,
)


def fixed_pressure_faces(
    mesh_data: MeshData, geo_data: GeometryData, boundaries: list[BoundaryPatchData]
) -> np.ndarray:
    """Return the mask over all faces of those with a prescribed pressure."""
    fixed = np.zeros(mesh_data["n_faces"], dtype=bool)
    for boundary in boundaries:
        strategy = boundary_strategy(boundary["pressure_type"], "kinematic_pressure")
        faces, _ = patch_slices(boundary, mesh_data)
        if strategy is BoundaryStrategy.FIXED_VALUE:
            fixed[faces] = True
        elif strategy is BoundaryStrategy.FREESTREAM:
            fixed[faces] = freestream_pressure_outflow(boundary, geo_data)
    return fixed


@njit(cache=True)
def _face_conductance(
    coefficient: np.ndarray,
    fixed_pressure: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    paired: np.ndarray,
    weights: np.ndarray,
    connections: np.ndarray,
    areas: np.ndarray,
    n_interior: int,
) -> tuple[np.ndarray, int]:
    """Return the flux per unit pressure difference of every face, and an invalid face or -1.

    The area vector ``S`` is split in the over-relaxed form: ``|S|^2 / (S . d) d``
    along the vector ``d`` between the cell centres is implicit and enters here,
    the rest is explicit. Faces with a zero normal pressure gradient get zero.
    """
    conductance = np.zeros(len(owners))
    last = coefficient.shape[1] - 1
    for face in range(len(owners)):
        owner = owners[face]
        other = neighbours[face] if face < n_interior else paired[face]
        weight = weights[face]
        if other < 0:
            if not fixed_pressure[face]:
                continue
            other, weight = owner, 0.0
        projection = 0.0
        weighted_area = 0.0
        for axis in range(3):
            area = areas[face, axis]
            column = min(axis, last)
            projection += area * connections[face, axis]
            weighted_area += (
                area
                * area
                * (
                    weight * coefficient[other, column]
                    + (1.0 - weight) * coefficient[owner, column]
                )
            )
        if projection <= 0.0 or weighted_area <= 0.0:
            return conductance, face
        conductance[face] = weighted_area / projection
    return conductance, -1


@njit(cache=True)
def _rhie_chow_flux(
    h_over_a: np.ndarray,
    velocity: np.ndarray,
    kinematic_pressure: np.ndarray,
    pressure_gradient: np.ndarray,
    coefficient: np.ndarray,
    conductance: np.ndarray,
    flux_correction: np.ndarray,
    fixed_pressure: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    paired: np.ndarray,
    weights: np.ndarray,
    connections: np.ndarray,
    areas: np.ndarray,
    n_cells: int,
    n_interior: int,
) -> np.ndarray:
    """Return the volumetric flux of every face for the current pressure in m^3/s.

    Between two cells it interpolates ``H/A`` and adds the old-flux correction.
    On a boundary face it takes the boundary velocity and, where the pressure
    is prescribed, replaces the owner pressure gradient by the difference to the
    face value.
    """
    flux = np.empty(len(owners))
    last = coefficient.shape[1] - 1
    for face in range(len(owners)):
        owner = owners[face]
        other = neighbours[face] if face < n_interior else paired[face]
        weight = weights[face]
        coupled = other >= 0
        total = 0.0
        if coupled:
            other_pressure = kinematic_pressure[other]
        else:
            ghost = n_cells + face - n_interior
            for axis in range(3):
                total += velocity[ghost, axis] * areas[face, axis]
            if not fixed_pressure[face]:
                flux[face] = total
                continue
            other, weight = owner, 0.0
            other_pressure = kinematic_pressure[ghost]
        projection = 0.0
        area_squared = 0.0
        for axis in range(3):
            projection += areas[face, axis] * connections[face, axis]
            area_squared += areas[face, axis] * areas[face, axis]
        normal_coefficient = 0.0
        for axis in range(3):
            area = areas[face, axis]
            column = min(axis, last)
            face_coefficient = (
                weight * coefficient[other, column] + (1.0 - weight) * coefficient[owner, column]
            )
            gradient_flux = face_coefficient * (
                weight * pressure_gradient[other, axis]
                + (1.0 - weight) * pressure_gradient[owner, axis]
            )
            total -= (area - area_squared / projection * connections[face, axis]) * gradient_flux
            if coupled:
                total += area * (
                    weight * h_over_a[other, axis] + (1.0 - weight) * h_over_a[owner, axis]
                )
                normal_coefficient += area * area * face_coefficient
            else:
                total += area * gradient_flux
        total += normal_coefficient / area_squared * flux_correction[face]
        flux[face] = total + conductance[face] * (kinematic_pressure[owner] - other_pressure)
    return flux


@njit(cache=True)
def _add_pressure_flux(
    face_flux: np.ndarray,
    conductance: np.ndarray,
    pressure_change: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    paired: np.ndarray,
    n_interior: int,
) -> None:
    """Add the flux of a pressure change, which is zero on the fixed-pressure faces."""
    for face in range(len(owners)):
        difference = pressure_change[owners[face]]
        other = neighbours[face] if face < n_interior else paired[face]
        if other >= 0:
            difference -= pressure_change[other]
        face_flux[face] += conductance[face] * difference


def balance_boundary_flux(
    face_flux: np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
    boundaries: list[BoundaryPatchData],
    mesh_face_flux: np.ndarray | None = None,
) -> None:
    """Rescale the outflow in place so that the net flux through the boundary is zero.

    Without a prescribed pressure the pressure equation has a solution only for
    a zero net flux. Faces with a prescribed velocity keep their flux; the
    outflow faces of ``freestream``, ``zero_gradient`` and ``inlet_outlet``
    patches are scaled by one factor. If their outflow is smaller than the
    imbalance the flux stays as it is, so that no face reverses.

    A rigidly moving mesh is balanced in the flux relative to its faces. A
    deforming mesh sweeps the change of the body volume, so there the absolute
    flux is balanced, and an imbalance larger than the outflow goes to the
    ``mixed_velocity`` faces of a coupling patch as one uniform normal velocity.

    Parameters
    ----------
    face_flux : numpy.ndarray, shape (n_faces,)
        Volumetric face flux in m^3/s, changed in place.
    mesh_data, geo_data : dict
        Mesh topology and geometry.
    boundaries : list of dict
        Boundary patches with their velocity conditions.
    mesh_face_flux : numpy.ndarray, shape (n_faces,), optional
        Flux swept by the moving faces in m^3/s.
    """
    deforming = "_cell_volume_old" in geo_data
    relative_flux = face_flux if mesh_face_flux is None else face_flux - mesh_face_flux
    balanced_flux = face_flux if deforming else relative_flux
    net, outflow, mixed_area = 0.0, 0.0, 0.0
    outflow_faces, mixed_faces = [], []
    for boundary in boundaries:
        strategy = boundary_strategy(boundary["velocity_type"], "velocity")
        faces, _ = patch_slices(boundary, mesh_data)
        if strategy is BoundaryStrategy.CYCLIC:
            continue
        net += float(np.sum(balanced_flux[faces]))
        if strategy is BoundaryStrategy.MIXED_VELOCITY and deforming:
            mixed_faces.append(faces)
            mixed_area += float(np.sum(geo_data["face_area"][faces]))
        elif strategy in _FLOATING_VELOCITY:
            leaving = relative_flux[faces] > 0.0
            if "_freestream_outflow" in boundary:
                leaving &= boundary["_freestream_outflow"]
            selected = faces.start + np.flatnonzero(leaving)
            outflow_faces.append(selected)
            outflow += float(np.sum(relative_flux[selected]))

    parallel = mesh_data.get("_parallel_context")
    if parallel is not None and parallel.is_partitioned:
        net = parallel.global_sum(net)
        outflow = parallel.global_sum(outflow)
        mixed_area = parallel.global_sum(mixed_area)
    if outflow <= abs(net):
        if mixed_area > 0.0:
            for faces in mixed_faces:
                face_flux[faces] -= net / mixed_area * geo_data["face_area"][faces]
        return
    if abs(net) <= 1e-11 * outflow:
        return
    scale = (outflow - net) / outflow
    for selected in outflow_faces:
        if mesh_face_flux is None:
            face_flux[selected] *= scale
        else:
            moving = mesh_face_flux[selected]
            face_flux[selected] = moving + scale * (face_flux[selected] - moving)


def _with_reference_cell(matrix: csr_matrix) -> csr_matrix:
    """Return a copy of an all-Neumann matrix that fixes the first unknown at zero.

    Row and column are cleared, so the matrix stays symmetric, and the sparsity
    pattern is kept. The copy stays valid when the next assembly overwrites the
    workspace matrix, which the multigrid hierarchy relies on.
    """
    constrained = copy_values(matrix)
    constrained.data[constrained.indices == 0] = 0.0
    row = slice(constrained.indptr[0], constrained.indptr[1])
    constrained.data[row] = np.where(constrained.indices[row] == 0, 1.0, 0.0)
    return constrained


class PressureEquation:
    """Pressure equation of one momentum predictor.

    The momentum diagonal does not change while the pressure is corrected, so
    the coefficient ``D``, the face conductance and the matrix are computed once
    and serve every pressure corrector of the predictor.

    Parameters
    ----------
    mesh_data, geo_data : dict
        Mesh topology and geometry.
    boundaries : list of dict
        Boundary patches with their velocity and pressure conditions.
    workspace : MatrixAssemblyWorkspace
        Matrix storage, overwritten by :meth:`assemble`.
    momentum_diagonal : numpy.ndarray, shape (n_cells, 1) or (n_cells, 3)
        Unrelaxed diagonal of the momentum equation in m^3/s, one column for
        each velocity component if they differ.
    flux_correction : numpy.ndarray, shape (n_faces,)
        Result of :func:`~openonda.fvm.assemble.time_integration.face_flux_correction`.
    fixed_pressure : numpy.ndarray of bool, shape (n_faces,)
        Result of :func:`fixed_pressure_faces`.
    constraint : {'reference', 'nullspace'} or None
        How the pressure level is fixed if no face of any rank prescribes it:
        zero correction in the first cell, or a right-hand side with zero mean
        for a solver that removes the constant null space.
    mesh_face_flux : numpy.ndarray, shape (n_faces,), optional
        Flux swept by the moving faces in m^3/s.

    Attributes
    ----------
    h_over_a : numpy.ndarray, shape (n_cells, 3), or None
        Pressure-free velocity ``u + D grad(p)`` of the predictor in m/s, set by
        the first :meth:`assemble`. It is exact for an unrelaxed predictor,
        hence in the last outer corrector.
    matrix : scipy.sparse.csr_matrix or None
        Pressure matrix, set by the first :meth:`assemble`.
    constraint : {'reference', 'nullspace'} or None
        As passed.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        geo_data: GeometryData,
        boundaries: list[BoundaryPatchData],
        workspace: MatrixAssemblyWorkspace,
        *,
        momentum_diagonal: np.ndarray,
        flux_correction: np.ndarray,
        fixed_pressure: np.ndarray,
        constraint: Literal["reference", "nullspace"] | None,
        mesh_face_flux: np.ndarray | None = None,
    ) -> None:
        """Compute the face conductance of the momentum diagonal."""
        if not np.all(np.isfinite(momentum_diagonal) & (momentum_diagonal > 0.0)):
            raise ValueError("The pressure equation needs a finite positive momentum diagonal")
        self._mesh_data = mesh_data
        self._geo_data = geo_data
        self._boundaries = boundaries
        self._workspace = workspace
        self._flux_correction = flux_correction
        self._fixed_pressure = fixed_pressure
        self.constraint = constraint
        self._mesh_face_flux = mesh_face_flux
        self._coefficient = geo_data["cell_volume"][:, np.newaxis] / momentum_diagonal
        self._conductance, invalid = _face_conductance(
            self._coefficient,
            fixed_pressure,
            mesh_data["owners"],
            mesh_data["neighbours"],
            mesh_data["boundary_neighbour_cell"],
            geo_data["face_interpolation_weight"],
            geo_data["cell_connection_vector"],
            geo_data["face_area_vector"],
            mesh_data["n_interior_faces"],
        )
        if invalid >= 0:
            raise ValueError(
                f"The area vector of face {invalid} is zero or does not point away from its owner"
            )
        self._pressure_free_flux: np.ndarray | None = None
        self.h_over_a: np.ndarray | None = None
        self.matrix: csr_matrix | None = None

    def advance(self, h_over_a_change: np.ndarray) -> None:
        """Add the change of ``H/A`` that a velocity correction causes."""
        self.h_over_a += h_over_a_change
        self._pressure_free_flux = None

    def assemble(
        self,
        velocity: np.ndarray,
        kinematic_pressure: np.ndarray,
        pressure_gradient: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Assemble the equation of the pressure change.

        Parameters
        ----------
        velocity : numpy.ndarray, shape (n_cells + n_boundary_faces, 3)
            Predicted velocity in m/s.
        kinematic_pressure : numpy.ndarray, shape (n_cells + n_boundary_faces,)
            Current pressure in m^2/s^2; its ghost values are refreshed in place.
        pressure_gradient : numpy.ndarray, optional
            Gradient of ``kinematic_pressure`` as passed, if already computed.

        Returns
        -------
        tuple of numpy.ndarray
            Right-hand side per cell and flux per face of the current pressure,
            both in m^3/s.
        """
        mesh_data, geo_data = self._mesh_data, self._geo_data
        n_cells = mesh_data["n_cells"]
        gradient = self._refresh_pressure_gradient(kinematic_pressure, pressure_gradient)
        if self.h_over_a is None:
            self.h_over_a = velocity[:n_cells] + self._coefficient * gradient[:n_cells]
        if self._pressure_free_flux is None:
            self._pressure_free_flux = pressure_free_boundary_flux(
                self.h_over_a,
                velocity,
                gradient,
                self._coefficient,
                mesh_data,
                geo_data,
                self._boundaries,
            )
        gradient = update_fixed_flux_pressure(
            kinematic_pressure,
            gradient,
            velocity,
            self._coefficient,
            self._pressure_free_flux,
            mesh_data,
            geo_data,
            self._boundaries,
        )
        face_flux = _rhie_chow_flux(
            self.h_over_a,
            velocity,
            kinematic_pressure,
            gradient,
            self._coefficient,
            self._conductance,
            self._flux_correction,
            self._fixed_pressure,
            mesh_data["owners"],
            mesh_data["neighbours"],
            mesh_data["boundary_neighbour_cell"],
            geo_data["face_interpolation_weight"],
            geo_data["cell_connection_vector"],
            geo_data["face_area_vector"],
            n_cells,
            mesh_data["n_interior_faces"],
        )
        if self.constraint is not None:
            balance_boundary_flux(
                face_flux, mesh_data, geo_data, self._boundaries, self._mesh_face_flux
            )
        if self.matrix is None:
            self.matrix = self._workspace.assemble(self._conductance, -self._conductance)
            if self.constraint == "reference":
                self.matrix = _with_reference_cell(self.matrix)
        right_hand_side = assemble_rhs(face_flux, mesh_data)
        if self.constraint == "reference":
            right_hand_side[0] = 0.0
        elif self.constraint == "nullspace":
            right_hand_side -= self._mean(right_hand_side)
        return right_hand_side, face_flux

    def _refresh_pressure_gradient(
        self, kinematic_pressure: np.ndarray, gradient: np.ndarray | None
    ) -> np.ndarray:
        """Refresh the ghost pressure in place and return the gradient that belongs to it."""
        mesh_data, geo_data = self._mesh_data, self._geo_data
        ghosts = slice(mesh_data["n_cells"], None)
        before = kinematic_pressure[ghosts].copy()
        update_pressure_boundaries(kinematic_pressure, mesh_data, geo_data, self._boundaries)
        reusable = gradient is not None and np.array_equal(before, kinematic_pressure[ghosts])
        parallel = mesh_data.get("_parallel_context")
        if parallel is not None:
            # The gradient exchanges halo values, so all ranks reuse it or none does.
            reusable = parallel.global_all(reusable)
        if reusable:
            return gradient
        return gradients.gradient(kinematic_pressure, mesh_data, geo_data)

    def _mean(self, values: np.ndarray) -> float:
        """Return the mean of a cell field over all ranks."""
        parallel: ParallelContext | None = self._mesh_data.get("_parallel_context")
        if parallel is None or not parallel.is_partitioned:
            return float(np.mean(values))
        total = parallel.global_sum(float(np.sum(values[: parallel.n_owned])))
        return total / parallel.partition.n_global_cells

    def correct_flux(self, face_flux: np.ndarray, pressure_change: np.ndarray) -> None:
        """Add the flux of the solved pressure change in place.

        The flux takes the whole change whatever the pressure relaxation, so
        continuity holds in every corrector.
        """
        mesh_data = self._mesh_data
        _add_pressure_flux(
            face_flux,
            self._conductance,
            pressure_change,
            mesh_data["owners"],
            mesh_data["neighbours"],
            mesh_data["boundary_neighbour_cell"],
            mesh_data["n_interior_faces"],
        )

    def correct_velocity(self, velocity: np.ndarray, pressure_change: np.ndarray) -> None:
        """Subtract ``D grad(pressure_change)`` from the cell velocity in place.

        ``pressure_change`` is the change of the stored pressure, hence after
        relaxation; otherwise velocity and pressure describe different states and
        the outer correctors converge to a result that depends on the relaxation.
        """
        mesh_data = self._mesh_data
        n_cells = mesh_data["n_cells"]
        boundary = slice(mesh_data["n_interior_faces"], None)
        paired = mesh_data["boundary_neighbour_cell"][boundary]
        ghosts = pressure_change[np.where(paired >= 0, paired, mesh_data["owners"][boundary])]
        ghosts[self._fixed_pressure[boundary]] = 0.0
        gradient = gradients.gradient(
            np.concatenate([pressure_change, ghosts]), mesh_data, self._geo_data
        )
        velocity[:n_cells] -= self._coefficient * gradient[:n_cells]
