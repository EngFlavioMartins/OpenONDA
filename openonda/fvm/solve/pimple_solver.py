"""PIMPLE algorithm for the transient incompressible Navier-Stokes equations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from ..assemble.matrix_assembly import MatrixAssemblyWorkspace, copy_values
from ..assemble.momentum import assemble_momentum_equation
from ..assemble.time_integration import TimeLevels, face_flux_correction
from ..diagnostics.fields import compute_continuity_error
from ..diagnostics.step import OuterCorrectorDiagnostics
from ..fields import gradients
from ..fields.boundary_values import (
    select_outflow_faces,
    update_pressure_boundaries,
    update_velocity_boundaries,
)
from ..mesh.data import BoundaryPatchData, GeometryData, MeshData
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy
from .linear_interface import LinearSolveResult, LinearSolveSettings, solve_linear_system
from .pressure_equation import PressureEquation, fixed_pressure_faces

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

    from openonda.core.profiling import Profiler

    from ..config.numerics import Numerics
    from ..core.parallel import ParallelContext
    from .petsc_partitioned import PartitionedLinearWorkspace

_Equation = Literal["momentum", "kinematic_pressure"]


class PIMPLESolver:
    """Advance velocity, kinematic pressure and face flux by one time step at a time.

    Each outer corrector solves the momentum equation with the current pressure
    and then corrects velocity and pressure ``n_correctors`` times (PISO, Issa
    1986), so that a step can be larger than with PISO alone.

    Parameters
    ----------
    mesh_data, geo_data : dict
        Mesh topology and geometry; a moving mesh changes them in place.
    boundaries : list of dict
        Boundary patches with their velocity and pressure conditions.
    numerics : Numerics
        Schemes, corrector counts, linear solvers and compute settings.
    parallel : ParallelContext
        Ranks of the solver.
    profiler : Profiler
        Timer of the solution phases.

    Attributes
    ----------
    last_linear_results : tuple of LinearSolveResult
        Every linear solve of the last step, in order.
    last_outer_diagnostics : tuple of OuterCorrectorDiagnostics
        Convergence of each outer corrector of the last step.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        geo_data: GeometryData,
        boundaries: list[BoundaryPatchData],
        numerics: Numerics,
        parallel: ParallelContext,
        profiler: Profiler,
    ) -> None:
        """Allocate the matrix, which the momentum and pressure equations share."""
        self.mesh_data = mesh_data
        self.geo_data = geo_data
        self.boundaries = boundaries
        self._numerics = numerics
        self._parallel = parallel
        self._profiler = profiler
        self._workspace = MatrixAssemblyWorkspace(mesh_data)
        self._petsc_workspaces: dict[_Equation, PartitionedLinearWorkspace] = {}
        self._n_owned = parallel.n_owned if parallel.is_partitioned else mesh_data["n_cells"]
        # One rank may hold faces of the empty planes only, so all ranks decide together.
        periodic = (BoundaryStrategy.CYCLIC, BoundaryStrategy.EMPTY)
        self._fully_periodic = parallel.global_all(
            all(
                boundary_strategy(patch["velocity_type"], "velocity") in periodic
                for patch in boundaries
            )
        )
        self.last_linear_results: tuple[LinearSolveResult, ...] = ()
        self.last_outer_diagnostics: tuple[OuterCorrectorDiagnostics, ...] = ()

    def rebuild_preconditioners(self) -> None:
        """Rebuild the reused SciPy and PETSc preconditioners at the next solves."""
        for workspace in self._petsc_workspaces.values():
            workspace.rebuild_preconditioner()
        self._workspace.amg_hierarchy = None

    def close(self) -> None:
        """Release the PETSc objects and preconditioners; collective on a partitioned mesh."""
        for workspace in self._petsc_workspaces.values():
            workspace.close()
        self._petsc_workspaces.clear()
        self._workspace.amg_hierarchy = None
        self._workspace.direct_factorization = None

    def _solve(
        self,
        matrix: csr_matrix,
        right_hand_side: np.ndarray,
        equation: _Equation,
        *,
        final: bool,
        x0: np.ndarray | None = None,
        constant_nullspace: bool = False,
        matrix_values_unchanged: bool = False,
    ) -> np.ndarray:
        """Solve one linear system and record its convergence.

        A final solve of the step ignores the relative tolerance.
        """
        linear = self._numerics.linear
        if equation == "momentum":
            method = linear.linear_solver
            tolerance = linear.momentum_tolerance
            relative_tolerance = linear.momentum_relative_tolerance
            max_iterations = linear.momentum_max_iterations
        else:
            method = linear.pressure_solver or linear.linear_solver
            tolerance = linear.pressure_tolerance
            relative_tolerance = linear.pressure_relative_tolerance
            max_iterations = linear.pressure_max_iterations
        solution, result = solve_linear_system(
            matrix,
            right_hand_side,
            equation=equation,
            settings=LinearSolveSettings(
                method, tolerance, 0.0 if final else relative_tolerance, max_iterations
            ),
            workspace=self._workspace,
            x0=x0,
            backend=self._numerics.execution.linear_backend,
            parallel=self._parallel,
            partitioned_workspace=self._petsc_workspace(equation),
            constant_nullspace=constant_nullspace,
            matrix_values_unchanged=matrix_values_unchanged,
        )
        self._linear_results.append(result)
        return solution

    def _petsc_workspace(self, equation: _Equation) -> PartitionedLinearWorkspace | None:
        """Return the PETSc objects of an equation on a partitioned mesh.

        Each equation has its own, so its preconditioner survives the solves of
        the other one.
        """
        if not self._parallel.is_partitioned:
            return None
        if equation not in self._petsc_workspaces:
            from .petsc_partitioned import PartitionedLinearWorkspace

            self._petsc_workspaces[equation] = PartitionedLinearWorkspace(self._parallel, equation)
        return self._petsc_workspaces[equation]

    def step(
        self,
        velocity: np.ndarray,
        kinematic_pressure: np.ndarray,
        face_flux: np.ndarray,
        kinematic_viscosity: float | np.ndarray,
        time_levels: TimeLevels,
        mesh_face_flux: np.ndarray | None = None,
        velocity_gradient: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Advance the fields by one time step.

        Parameters
        ----------
        velocity : numpy.ndarray, shape (n_cells + n_boundary_faces, 3)
            Cell and boundary velocity in m/s, advanced in place.
        kinematic_pressure : numpy.ndarray, shape (n_cells + n_boundary_faces,)
            Kinematic pressure ``p / rho`` in m^2/s^2, advanced in place.
        face_flux : numpy.ndarray, shape (n_faces,)
            Volumetric face flux ``u . S`` in m^3/s.
        kinematic_viscosity : float or numpy.ndarray, shape (n_cells,)
            Molecular plus eddy viscosity in m^2/s.
        time_levels : TimeLevels
            Earlier time levels and the step size.
        mesh_face_flux : numpy.ndarray, shape (n_faces,), optional
            Flux swept by the faces of a moving mesh, on the geometry at the end
            of the step, in m^3/s. Momentum is convected with the relative flux
            ``face_flux - mesh_face_flux``, which also selects the outflow faces;
            continuity holds for the absolute flux.
        velocity_gradient : numpy.ndarray, optional
            Gradient of ``velocity`` as passed, if already computed for the eddy
            viscosity.

        Returns
        -------
        face_flux : numpy.ndarray, shape (n_faces,)
            Volumetric face flux at the end of the step.
        residuals : dict of str to float
            Residuals and relative changes of the step.
        """
        mesh_data, geo_data, boundaries = self.mesh_data, self.geo_data, self.boundaries
        pimple = self._numerics.pimple
        n_cells = mesh_data["n_cells"]
        ghosts = velocity[n_cells:].copy()
        select_outflow_faces(
            velocity,
            kinematic_pressure,
            face_flux,
            mesh_data,
            geo_data,
            boundaries,
            mesh_face_flux,
        )
        # The gradient exchanges halo values, so all ranks reuse it or none does.
        if not self._parallel.global_all(
            velocity_gradient is not None and np.array_equal(ghosts, velocity[n_cells:])
        ):
            velocity_gradient = None
        update_pressure_boundaries(kinematic_pressure, mesh_data, geo_data, boundaries)
        # In a fully periodic domain the difference between face flux and interpolated
        # velocity accumulates from step to step and spoils the velocity.
        flux_correction = (
            np.zeros(mesh_data["n_faces"])
            if self._fully_periodic
            else face_flux_correction(time_levels, mesh_data, geo_data, mesh_face_flux)
        )
        fixed_pressure = fixed_pressure_faces(mesh_data, geo_data, boundaries)
        constraint = None
        if self._parallel.global_all(not np.any(fixed_pressure)):
            constraint = self._pressure_constraint()

        self._linear_results: list[LinearSolveResult] = []
        outer_diagnostics = []
        for outer in range(pimple.n_outer_correctors):
            # The last corrector is not relaxed: the relaxation term would damp the
            # unsteady flow.
            final = outer == pimple.n_outer_correctors - 1
            velocity_relaxation = 1.0 if final else pimple.velocity_relaxation
            previous = velocity[: self._n_owned].copy(), kinematic_pressure[: self._n_owned].copy()

            with self._profiler.section("momentum predictor"):
                pressure_gradient = gradients.gradient(kinematic_pressure, mesh_data, geo_data)
                if velocity_gradient is None:
                    velocity_gradient = gradients.gradient(velocity, mesh_data, geo_data)
                equation = assemble_momentum_equation(
                    velocity,
                    velocity_gradient,
                    pressure_gradient,
                    face_flux if mesh_face_flux is None else face_flux - mesh_face_flux,
                    kinematic_viscosity,
                    time_levels,
                    mesh_data,
                    geo_data,
                    boundaries,
                    self._numerics.schemes.convection_scheme,
                    self._workspace,
                )
                velocity_gradient = None  # belongs to the velocity before the predictor
                equation.relax(velocity_relaxation, velocity)
                momentum_residuals = []
                for component in range(3):
                    velocity[:n_cells, component] = self._solve(
                        equation.matrices[component],
                        np.ascontiguousarray(equation.right_hand_side[:, component]),
                        "momentum",
                        final=final,
                        x0=time_levels.velocity_old[:n_cells, component],
                    )
                    momentum_residuals.append(self._linear_results[-1].final_residual)
                update_velocity_boundaries(velocity, face_flux, boundaries, mesh_data, geo_data)
                pressure_equation = PressureEquation(
                    mesh_data,
                    geo_data,
                    boundaries,
                    self._workspace,
                    momentum_diagonal=self._shared_diagonal(equation.diagonal),
                    flux_correction=flux_correction,
                    fixed_pressure=fixed_pressure,
                    constraint=constraint,
                    mesh_face_flux=mesh_face_flux,
                )
                # The pressure equation overwrites the workspace matrix, which
                # the later pressure correctors still need.
                matrices = _own_copies(equation.matrices) if pimple.n_correctors > 1 else None
                del equation

            face_flux = self._correct_pressure(
                pressure_equation,
                matrices,
                velocity,
                kinematic_pressure,
                pressure_gradient,
                velocity_relaxation,
                1.0 if final else pimple.pressure_relaxation,
            )
            self._parallel.exchange_halo(velocity[:n_cells])
            outer_diagnostics.append(
                OuterCorrectorDiagnostics(
                    index=outer,
                    velocity_residual=max(momentum_residuals),
                    kinematic_pressure_residual=self._linear_results[-1].final_residual,
                    max_continuity_error=self._max_continuity_error(face_flux),
                    state_update=self._state_update(velocity, kinematic_pressure, *previous),
                )
            )

        self.last_linear_results = tuple(self._linear_results)
        self.last_outer_diagnostics = tuple(outer_diagnostics)
        residuals = {
            "kinematic_pressure": self._linear_results[-1].final_residual,
            "velocity": max(momentum_residuals),
            "initial_kinematic_pressure": self._linear_results[-1].initial_residual,
            "velocity_increment": self._velocity_increment(velocity, time_levels.velocity_old),
            "nonlinear_state_update": outer_diagnostics[-1].state_update,
            **{f"velocity_{name}": momentum_residuals[i] for i, name in enumerate("xyz")},
        }
        return face_flux, residuals

    def _pressure_constraint(self) -> Literal["reference", "nullspace"]:
        """Return how the pressure level is fixed if no boundary prescribes it."""
        if (
            self._numerics.linear.pressure_nullspace_method == "reference"
            or self._numerics.execution.linear_backend != "petsc"
        ):
            return "reference"
        return "nullspace"

    def _shared_diagonal(self, diagonal: np.ndarray) -> np.ndarray:
        """Return the momentum diagonal with halo rows and the same number of columns on all ranks.

        Only ranks with slip or mixed-velocity faces assemble one diagonal per component.
        """
        n_columns = self._parallel.global_max(diagonal.shape[1])
        diagonal = np.repeat(diagonal, n_columns // diagonal.shape[1], axis=1)
        self._parallel.exchange_halo(diagonal)
        return diagonal

    def _correct_pressure(
        self,
        equation: PressureEquation,
        matrices: tuple[csr_matrix, csr_matrix, csr_matrix] | None,
        velocity: np.ndarray,
        kinematic_pressure: np.ndarray,
        pressure_gradient: np.ndarray,
        velocity_relaxation: float,
        pressure_relaxation: float,
    ) -> np.ndarray:
        """Run the pressure correctors of one outer corrector and return the corrected flux.

        ``velocity`` and ``kinematic_pressure`` are corrected in place. ``matrices``
        are the relaxed momentum matrices and ``pressure_gradient`` belongs to the
        pressure as passed.
        """
        mesh_data, geo_data, boundaries = self.mesh_data, self.geo_data, self.boundaries
        pimple = self._numerics.pimple
        n_cells = mesh_data["n_cells"]
        predicted = velocity[:n_cells].copy()
        for corrector in range(pimple.n_correctors):
            if corrector > 0:
                # The off-diagonal momentum coefficients carry the velocity change
                # of the last corrector into H/A.
                corrected = velocity[:n_cells].copy()
                change = self._h_over_a_change(matrices, corrected - predicted, velocity_relaxation)
                equation.advance(change)
                velocity[:n_cells] += change
                predicted = corrected
            start_pressure = kinematic_pressure[:n_cells].copy()
            for sweep in range(pimple.n_nonorthogonal_correctors + 1):
                last_sweep = sweep == pimple.n_nonorthogonal_correctors
                matrix_unchanged = equation.matrix is not None
                with self._profiler.section("pressure assembly"):
                    right_hand_side, face_flux = equation.assemble(
                        velocity, kinematic_pressure, pressure_gradient
                    )
                    pressure_gradient = None
                with self._profiler.section("pressure solve"):
                    pressure_change = self._solve(
                        equation.matrix,
                        right_hand_side,
                        "kinematic_pressure",
                        final=last_sweep and corrector == pimple.n_correctors - 1,
                        constant_nullspace=equation.constraint == "nullspace",
                        matrix_values_unchanged=matrix_unchanged,
                    )
                if last_sweep:
                    # Only the last change belongs to the flux just assembled; the
                    # velocity still lacks the changes of all sweeps.
                    with self._profiler.section("velocity correction"):
                        total_change = pressure_relaxation * (
                            kinematic_pressure[:n_cells] - start_pressure + pressure_change
                        )
                        equation.correct_velocity(velocity, total_change)
                        equation.correct_flux(face_flux, pressure_change)
                        update_velocity_boundaries(
                            velocity, face_flux, boundaries, mesh_data, geo_data
                        )
                        kinematic_pressure[:n_cells] = start_pressure + total_change
                else:
                    kinematic_pressure[:n_cells] += pressure_change
                update_pressure_boundaries(kinematic_pressure, mesh_data, geo_data, boundaries)
                self._parallel.exchange_halo(kinematic_pressure[:n_cells])
        return face_flux

    def _h_over_a_change(
        self,
        matrices: tuple[csr_matrix, csr_matrix, csr_matrix],
        velocity_change: np.ndarray,
        velocity_relaxation: float,
    ) -> np.ndarray:
        """Return the change of ``H/A`` that a cell velocity change causes, shape ``(n_cells, 3)``.

        With the relaxed matrix ``A = diag(a_P / alpha) + N``, ``H/a_P`` changes by
        ``-N du / a_P = (du - A du / (a_P / alpha)) / alpha``.
        """
        n_owned = self._n_owned
        self._parallel.exchange_halo(velocity_change)
        result = np.empty_like(velocity_change)
        if matrices[0] is matrices[1]:
            groups = [(matrices[0], slice(None))]
        else:
            groups = [(matrix, slice(i, i + 1)) for i, matrix in enumerate(matrices)]
        for matrix, columns in groups:
            diagonal = matrix.diagonal()[:n_owned, np.newaxis]
            applied = matrix[:n_owned] @ velocity_change[:, columns]
            result[:n_owned, columns] = (
                velocity_change[:n_owned, columns] - applied / diagonal
            ) / velocity_relaxation
        self._parallel.exchange_halo(result)
        return result

    def _max_continuity_error(self, face_flux: np.ndarray) -> float:
        """Return the largest net volume flux out of a cell per unit volume, over all ranks, in 1/s."""
        owned = slice(self._n_owned)
        error = compute_continuity_error(face_flux, self.mesh_data)[owned]
        return float(
            self._parallel.global_max(
                float(np.max(np.abs(error) / self.geo_data["cell_volume"][owned], initial=0.0))
            )
        )

    def _state_update(
        self,
        velocity: np.ndarray,
        kinematic_pressure: np.ndarray,
        previous_velocity: np.ndarray,
        previous_pressure: np.ndarray,
    ) -> float:
        """Return the largest relative change of the velocity or pressure of any cell."""
        largest = 0.0
        for current, previous in (
            (velocity[: self._n_owned], previous_velocity),
            (kinematic_pressure[: self._n_owned, np.newaxis], previous_pressure[:, np.newaxis]),
        ):
            scale = np.maximum(np.linalg.norm(current, axis=1), np.linalg.norm(previous, axis=1))
            change = np.linalg.norm(current - previous, axis=1) / np.maximum(scale, 1.0e-12)
            largest = max(largest, float(np.max(change, initial=0.0)))
        return float(self._parallel.global_max(largest))

    def _velocity_increment(self, velocity: np.ndarray, velocity_old: np.ndarray) -> float:
        """Return the root-mean-square velocity change of the step over the rms velocity."""
        owned = slice(self._n_owned)
        change = float(np.sum((velocity[owned] - velocity_old[owned]) ** 2))
        total = float(np.sum(velocity[owned] ** 2))
        if self._parallel.is_partitioned:
            change = self._parallel.global_sum(change)
            total = self._parallel.global_sum(total)
        return float(np.sqrt(change) / (np.sqrt(total) + 1e-10))


def _own_copies(
    matrices: tuple[csr_matrix, csr_matrix, csr_matrix],
) -> tuple[csr_matrix, csr_matrix, csr_matrix]:
    """Copy the momentum matrices if they are the shared workspace matrix."""
    if matrices[0] is matrices[1]:
        copy = copy_values(matrices[0])
        return copy, copy, copy
    return matrices
