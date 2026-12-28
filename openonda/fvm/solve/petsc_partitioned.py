"""Owned-row PETSc assembly for partitioned sparse systems."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from openonda.core._numba import cacheable_njit as njit
from openonda.core.profiling import Stopwatch

from .linear_interface import (
    LINEAR_RESIDUAL_FLOOR,
    LINEAR_ROUNDOFF_RESIDUAL,
    LINEAR_VERIFICATION_FACTOR,
    LinearSolveError,
    LinearSolveResult,
    petsc_options_prefix,
)

if TYPE_CHECKING:
    from ..core.parallel import ParallelContext
    from ..mesh.partition import CellPartition


@njit(cache=True)
def _petsc_row_preallocation(
    indptr: np.ndarray, indices: np.ndarray, row_start: int, row_end: int
) -> tuple[np.ndarray, np.ndarray]:
    """Count the entries of each row in the owned columns and outside them."""
    n_rows = len(indptr) - 1
    diagonal = np.empty(n_rows, dtype=np.int32)
    off_diagonal = np.empty(n_rows, dtype=np.int32)
    for row in range(n_rows):
        local_count = 0
        for position in range(indptr[row], indptr[row + 1]):
            column = indices[position]
            if row_start <= column < row_end:
                local_count += 1
        diagonal[row] = local_count
        off_diagonal[row] = indptr[row + 1] - indptr[row] - local_count
    return diagonal, off_diagonal


@njit(cache=True)
def _maximum_relative_row_change(
    indptr: np.ndarray, data: np.ndarray, previous: np.ndarray
) -> float:
    """Return the largest change of a row, relative to the sum of its earlier magnitudes."""
    maximum = 0.0
    for row in range(len(indptr) - 1):
        difference = 0.0
        norm = 0.0
        for position in range(indptr[row], indptr[row + 1]):
            reference = previous[position]
            difference += abs(data[position] - reference)
            norm += abs(reference)
        relative = difference / max(norm, 1e-300)
        if not np.isfinite(relative):
            return np.inf
        maximum = max(maximum, relative)
    return maximum


@dataclass(frozen=True)
class OwnedRowsCSR:
    """Rows of a global CSR matrix that one rank owns, with their right-hand side.

    Every rank owns a contiguous range of global rows. The column indices are
    global cell indices, as PETSc expects them.

    Attributes
    ----------
    global_size : int
        Total number of rows in the unpartitioned matrix.
    row_start : int
        First owned row index (global, inclusive).
    row_end : int
        One past the last owned row index (global, exclusive).
    indptr : np.ndarray
        CSR row pointers for the local block, shape ``(n_local_rows + 1,)``.
    indices : np.ndarray
        CSR column indices (global IDs), shape ``(n_nonzeros,)``.
    data : np.ndarray
        CSR coefficient values, shape ``(n_nonzeros,)``.
    rhs : np.ndarray
        Local right-hand side values, shape ``(n_local_rows,)``.
    """

    global_size: int
    row_start: int
    row_end: int
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    rhs: np.ndarray

    @classmethod
    def from_local(
        cls, matrix: sparse.spmatrix, rhs: np.ndarray, partition: CellPartition
    ) -> OwnedRowsCSR:
        """Return the owned rows of a matrix in local numbering, with global columns.

        Parameters
        ----------
        matrix : sparse.spmatrix
            Matrix over the owned cells, which come first, and the halo cells.
        rhs : np.ndarray
            Right-hand side with one value per local cell.
        partition : CellPartition
            Global indices of the local cells.

        Returns
        -------
        OwnedRowsCSR
            The rows of the owned cells.

        Raises
        ------
        ValueError
            If the matrix or the right-hand side does not fit the partition, or
            the owned cells are not contiguous.
        """
        matrix = matrix.tocsr()
        n_local = len(partition.local_global_ids)
        n_owned = len(partition.owned_global_ids)
        if matrix.shape != (n_local, n_local) or np.asarray(rhs).shape != (n_local,):
            raise ValueError("Local matrix/RHS does not match the partition field layout")
        owned = partition.owned_global_ids
        if n_owned and not np.array_equal(owned, np.arange(owned[0], owned[0] + n_owned)):
            raise ValueError("PETSc owned rows must be contiguous global cell IDs")
        start = int(owned[0]) if n_owned else int(partition.n_global_cells)
        end = start + n_owned
        # Views of the first rows; PETSc makes its own copy of the coefficients.
        owned_nnz = int(matrix.indptr[n_owned])
        local_indices = matrix.indices[:owned_nnz]
        global_indices = np.asarray(partition.local_global_ids[local_indices], dtype=np.int32)
        return cls(
            global_size=partition.n_global_cells,
            row_start=start,
            row_end=end,
            indptr=np.asarray(matrix.indptr[: n_owned + 1], dtype=np.int32),
            indices=global_indices,
            data=np.asarray(matrix.data[:owned_nnz], dtype=np.float64),
            rhs=np.asarray(rhs[:n_owned], dtype=np.float64),
        )

    def validate(self) -> None:
        """Check that the row range, the CSR arrays and the right-hand side fit together.

        Raises
        ------
        ValueError
            If a size, a row pointer or a column index is wrong.
        """
        local_rows = self.row_end - self.row_start
        if not 0 <= self.row_start <= self.row_end <= self.global_size:
            raise ValueError("Invalid owned row range")
        if self.indptr.shape != (local_rows + 1,) or self.rhs.shape != (local_rows,):
            raise ValueError("Owned CSR row pointers or RHS have an invalid shape")
        if self.indptr[0] != 0 or self.indptr[-1] != len(self.indices):
            raise ValueError("Owned CSR row pointers do not cover all entries")
        if len(self.indices) != len(self.data):
            raise ValueError("Owned CSR indices and data lengths differ")
        if np.any(self.indices < 0) or np.any(self.indices >= self.global_size):
            raise ValueError("Owned CSR contains an out-of-range global column")


class PartitionedLinearWorkspace:
    """PETSc objects that the solves of one partitioned equation share.

    Every solve replaces the coefficients and the right-hand side. The objects
    are built again only when the row range, the number of entries, the method
    or the null space changes. An older preconditioner may serve a changed
    matrix; the equation and its tolerances stay the same, and the
    preconditioner is built again when the solve does not converge with it.
    """

    def __init__(self, context: ParallelContext, equation_type: str) -> None:
        """Prepare a workspace; the first solve builds its PETSc objects.

        Parameters
        ----------
        context : ParallelContext
            Communicator and partition of the run.
        equation_type : str
            ``"momentum"`` or ``"kinematic_pressure"``, which selects the
            prefix of the PETSc options.
        """
        self.context = context
        self.options_prefix = petsc_options_prefix(equation_type)
        self.matrix = None
        self.rhs = None
        self.solution = None
        self.residual = None
        self._operator_guess = None
        self._reference = None
        self._uniform = None
        self.ksp = None
        self.pc = None
        self.nullspace = None
        self._signature = None
        self._preconditioner_data = None

    def _destroy_objects(self) -> None:
        """Destroy the PETSc objects and forget the matrix of the preconditioner."""
        for name in (
            "pc",
            "ksp",
            "residual",
            "_operator_guess",
            "_reference",
            "_uniform",
            "solution",
            "rhs",
            "matrix",
            "nullspace",
        ):
            value = getattr(self, name)
            if value is not None:
                value.destroy()
                setattr(self, name, None)
        self._signature = None
        self._preconditioner_data = None

    def _can_reuse_preconditioner(self, system: OwnedRowsCSR, tolerance: float | None) -> bool:
        """Return whether no row differs more than ``tolerance`` from the preconditioner's matrix.

        Comparing with the matrix of the preceding solve would let small changes
        add up. All ranks take the same decision, also those without rows.
        """
        previous = self._preconditioner_data
        if tolerance is None or previous is None:
            return False
        local_change = _maximum_relative_row_change(system.indptr, system.data, previous)
        change = self.context.global_max(float(local_change))
        return bool(np.isfinite(change) and change <= tolerance)

    def rebuild_preconditioner(self) -> None:
        """Build the preconditioner again from the next matrix, as a restart does."""
        self._preconditioner_data = None
        self._signature = None

    def _remember_preconditioner_matrix(self, system: OwnedRowsCSR) -> None:
        """Keep the coefficients from which the preconditioner was built."""
        self._preconditioner_data = system.data.copy()

    def close(self) -> None:
        """Destroy the PETSc objects; every rank has to call this."""
        self._destroy_objects()

    def _build(
        self, system: OwnedRowsCSR, method: str, constant_nullspace: bool, PETSc: ModuleType
    ) -> bool:
        """Build the PETSc objects when the solve needs others; return whether it did."""
        # The mesh of a workspace never changes, so sizes identify its topology.
        signature = (
            system.global_size,
            system.row_start,
            system.row_end,
            len(system.indptr),
            len(system.indices),
            method,
            constant_nullspace,
        )
        if self._signature == signature:
            return False
        self._destroy_objects()
        diagonal_nnz, off_diagonal_nnz = _petsc_row_preallocation(
            np.asarray(system.indptr, dtype=np.int32),
            np.asarray(system.indices, dtype=np.int32),
            system.row_start,
            system.row_end,
        )
        matrix = PETSc.Mat().createAIJ(
            size=(system.global_size, system.global_size),
            nnz=(diagonal_nnz, off_diagonal_nnz),
            comm=PETSc.COMM_WORLD,
        )
        matrix.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
        actual_start, actual_end = matrix.getOwnershipRange()
        if (actual_start, actual_end) != (system.row_start, system.row_end):
            matrix.destroy()
            raise RuntimeError(
                f"PETSc owns rows {(actual_start, actual_end)}, supplied "
                f"{(system.row_start, system.row_end)}"
            )
        self.matrix = matrix
        self.rhs = PETSc.Vec().createMPI(system.global_size, comm=PETSc.COMM_WORLD)
        self.solution = self.rhs.duplicate()
        self.residual = self.rhs.duplicate()
        self._operator_guess = self.rhs.duplicate()
        self._reference = self.rhs.duplicate()
        self._uniform = self.rhs.duplicate()
        if constant_nullspace:
            self.nullspace = PETSc.NullSpace().create(constant=True, comm=PETSc.COMM_WORLD)
            matrix.setNullSpace(self.nullspace)
            matrix.setNearNullSpace(self.nullspace)
        ksp = PETSc.KSP().create(comm=PETSc.COMM_WORLD)
        self.ksp = ksp
        ksp.setOperators(matrix)
        self.pc = ksp.getPC()
        methods = {
            "bicgstab": PETSc.KSP.Type.BCGS,
        }
        if method == "amg":
            ksp.setType(PETSc.KSP.Type.CG)
            self.pc.setType(PETSc.PC.Type.GAMG)
        else:
            try:
                ksp.setType(methods[method])
            except KeyError as error:
                self._destroy_objects()
                raise ValueError(f"Unsupported partitioned PETSc method {method!r}") from error
            self.pc.setType(PETSc.PC.Type.JACOBI if constant_nullspace else PETSc.PC.Type.BJACOBI)
        ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
        # Each equation has its own prefix, so options for one leave the other unchanged.
        ksp.setOptionsPrefix(self.options_prefix)
        ksp.setFromOptions()
        self.ksp = ksp
        self._signature = signature
        return True

    def solve(
        self,
        system: OwnedRowsCSR,
        *,
        method: str,
        tolerance: float,
        relative_tolerance: float = 0.0,
        max_iterations: int,
        constant_nullspace: bool,
        initial_guess: np.ndarray | None,
        matrix_values_unchanged: bool = False,
        preconditioner_reuse_tolerance: float | None = None,
    ) -> tuple[np.ndarray, LinearSolveResult]:
        """Solve one system with the retained PETSc objects.

        Parameters
        ----------
        system : OwnedRowsCSR
            Rows and right-hand side of this rank.
        method : {'bicgstab', 'amg'}
            BiCGStab, or conjugate gradients with algebraic multigrid.
        tolerance, relative_tolerance : float
            Largest scaled residual, and largest ratio to the residual of the
            initial guess. The larger of the two limits applies.
        max_iterations : int
            Largest number of iterations.
        constant_nullspace : bool
            Whether the solution is determined up to a constant.
        initial_guess : np.ndarray or None
            One value per owned row.
        matrix_values_unchanged : bool
            Whether the matrix equals that of the preceding solve.
        preconditioner_reuse_tolerance : float or None
            Largest relative change of a row for which the preconditioner is
            kept; None builds it for every changed matrix.

        Returns
        -------
        tuple[np.ndarray, LinearSolveResult]
            The solution in the owned rows and the record of the solve.

        Raises
        ------
        RuntimeError
            If petsc4py is missing or its communicator differs from that of the run.
        LinearSolveError
            If the solve does not reach its tolerance.
        """
        try:
            from petsc4py import PETSc
        except ImportError as error:
            raise RuntimeError("Owned-row solves require petsc4py") from error
        system.validate()
        if self.context.size != PETSc.COMM_WORLD.getSize():
            raise RuntimeError("mpi4py and PETSc communicator sizes differ")
        setup_start = Stopwatch()
        objects_rebuilt = self._build(system, method, constant_nullspace, PETSc)
        assert self.matrix is not None
        assert self.rhs is not None
        assert self.solution is not None
        assert self.residual is not None
        assert self.ksp is not None

        matrix_unchanged = bool(matrix_values_unchanged and not objects_rebuilt)
        reuse_preconditioner = matrix_unchanged or self._can_reuse_preconditioner(
            system, preconditioner_reuse_tolerance
        )
        # The matrix is updated also when the preconditioner stays.
        if not matrix_unchanged:
            self.matrix.zeroEntries()
            self.matrix.setValuesCSR(
                np.asarray(system.indptr, dtype=PETSc.IntType),
                np.asarray(system.indices, dtype=PETSc.IntType),
                system.data,
            )
            self.matrix.assemblyBegin()
            self.matrix.assemblyEnd()

        self.rhs.set(0.0)
        rows = np.arange(system.row_start, system.row_end, dtype=PETSc.IntType)
        if system.row_end > system.row_start:
            self.rhs.setValues(rows, system.rhs)
        self.rhs.assemblyBegin()
        self.rhs.assemblyEnd()
        if self.nullspace is not None:
            self.nullspace.remove(self.rhs)

        self.solution.set(0.0)
        if initial_guess is not None:
            guess = np.asarray(initial_guess, dtype=np.float64)
            if guess.shape != system.rhs.shape:
                raise ValueError("Partitioned initial guess must contain one value per owned row")
            if system.row_end > system.row_start:
                self.solution.setValues(rows, guess)
        self.solution.assemblyBegin()
        self.solution.assemblyEnd()
        self.ksp.setOperators(self.matrix)
        self.pc.setReusePreconditioner(reuse_preconditioner)
        # PETSc scales the residual with ||b||, in which the mean of the solution (the free
        # stream) hides the flow near walls. The tolerances here refer to a norm of the
        # deviation from the mean, and are converted to PETSc's norm below.
        rhs_norm_pre = max(float(self.rhs.norm()), 1e-30)
        initial_residual_norm = rhs_norm_pre
        norm_factor = rhs_norm_pre
        algebraic_norm = rhs_norm_pre
        if initial_guess is not None:
            # One product A x0 serves the residual norm and the deviation norm.
            operator_guess = self._operator_guess
            reference = self._reference
            uniform = self._uniform
            assert operator_guess is not None and reference is not None and uniform is not None
            self.matrix.mult(self.solution, operator_guess)
            operator_guess.copy(self.residual)
            self.residual.axpy(-1.0, self.rhs)
            initial_residual_norm = float(self.residual.norm())
            algebraic_norm = max(rhs_norm_pre, float(operator_guess.norm()))
            n_global = float(system.global_size)
            x_mean = float(self.solution.sum()) / max(n_global, 1.0)
            uniform.set(x_mean)
            self.matrix.mult(uniform, reference)
            reference_norm = float(reference.norm())
            operator_guess.copy(self.residual)
            self.residual.axpy(-1.0, reference)
            deviation = float(self.residual.norm())
            reference.aypx(-1.0, self.rhs)  # reference := b - A(x_mean)
            # As deviation_norm_factor of the serial solver. The lower bound keeps the ratio
            # of two round-off residuals of a constant solution small.
            norm_factor = max(
                deviation + float(reference.norm()),
                1e-12 * max(rhs_norm_pre, reference_norm),
                np.finfo(np.float64).tiny,
            )
        initial_residual = initial_residual_norm / norm_factor
        residual_target = max(
            float(tolerance),
            float(relative_tolerance) * initial_residual,
            LINEAR_ROUNDOFF_RESIDUAL * algebraic_norm / norm_factor,
        )
        rtol_eff = float(
            np.clip(
                residual_target * norm_factor / rhs_norm_pre,
                1e-14,
                0.99,
            )
        )
        self.ksp.setTolerances(rtol=rtol_eff, max_it=max_iterations)
        self.ksp.setInitialGuessNonzero(initial_guess is not None)
        setup_seconds = setup_start.seconds

        solve_start = Stopwatch()
        self.ksp.solve(self.rhs, self.solution)
        solve_seconds = solve_start.seconds
        reason_code = int(self.ksp.getConvergedReason())
        self.matrix.mult(self.solution, self.residual)
        self.residual.axpy(-1.0, self.rhs)
        residual_norm = float(self.residual.norm())
        relative_residual = residual_norm / norm_factor
        result = LinearSolveResult(
            backend="petsc-partitioned",
            method=method,
            preconditioner=str(self.pc.getType()),
            nullspace="constant" if constant_nullspace else None,
            converged=(
                reason_code > 0
                and np.isfinite(relative_residual)
                and relative_residual
                <= max(
                    LINEAR_VERIFICATION_FACTOR * residual_target,
                    LINEAR_RESIDUAL_FLOOR,
                )
            ),
            reason=str(self.ksp.getConvergedReason()),
            iterations=int(self.ksp.getIterationNumber()),
            initial_residual=initial_residual,
            final_residual=relative_residual,
            setup_seconds=setup_seconds,
            solve_seconds=solve_seconds,
            preconditioner_rebuilt=not reuse_preconditioner,
        )
        if not result.converged:
            if reuse_preconditioner:
                # Repeat the solve once with a preconditioner of the present matrix.
                solution, retry = self.solve(
                    system,
                    method=method,
                    tolerance=tolerance,
                    relative_tolerance=relative_tolerance,
                    max_iterations=max_iterations,
                    constant_nullspace=constant_nullspace,
                    initial_guess=initial_guess,
                )
                if preconditioner_reuse_tolerance is not None:
                    self._remember_preconditioner_matrix(system)
                return solution, replace(
                    retry,
                    setup_seconds=result.setup_seconds + retry.setup_seconds,
                    solve_seconds=result.solve_seconds + retry.solve_seconds,
                    iterations=result.iterations + retry.iterations,
                )
            raise LinearSolveError(
                f"Partitioned PETSc {method} failed after {result.iterations} iterations: "
                f"{result.reason}"
            )
        if not reuse_preconditioner:
            if preconditioner_reuse_tolerance is not None:
                self._remember_preconditioner_matrix(system)
            else:
                self._preconditioner_data = None
        return self.solution.getArray(readonly=True).copy(), result


def solve_local_partitioned_system(
    matrix: sparse.spmatrix,
    rhs: np.ndarray,
    context: ParallelContext,
    *,
    method: str,
    tolerance: float,
    relative_tolerance: float = 0.0,
    max_iterations: int,
    constant_nullspace: bool,
    initial_guess: np.ndarray | None = None,
    workspace: PartitionedLinearWorkspace,
    matrix_values_unchanged: bool = False,
    preconditioner_reuse_tolerance: float | None = None,
) -> tuple[np.ndarray, LinearSolveResult]:
    """Solve a system in local numbering and return its solution in owned and halo cells.

    Parameters
    ----------
    matrix : sparse.spmatrix
        Matrix over the owned cells, which come first, and the halo cells.
    rhs : np.ndarray
        Right-hand side with one value per local cell.
    context : ParallelContext
        Communicator and partition of the run.
    initial_guess : np.ndarray or None
        One value per local cell; the halo values are not used.
    workspace : PartitionedLinearWorkspace
        PETSc objects of this equation.
    method, tolerance, relative_tolerance, max_iterations, constant_nullspace
        See :meth:`PartitionedLinearWorkspace.solve`.
    matrix_values_unchanged, preconditioner_reuse_tolerance
        See :meth:`PartitionedLinearWorkspace.solve`.

    Returns
    -------
    tuple[np.ndarray, LinearSolveResult]
        The solution, with mean zero if it is determined up to a constant, and
        the record of the solve.

    Raises
    ------
    RuntimeError
        If the run is not partitioned.
    LinearSolveError
        If the solve does not reach its tolerance.
    """
    if context.partition is None:
        raise RuntimeError("Partitioned PETSc solve requires partition metadata")
    system = OwnedRowsCSR.from_local(matrix, rhs, context.partition)
    n_owned = len(context.partition.owned_global_ids)
    guess = None if initial_guess is None else np.asarray(initial_guess)[:n_owned]
    owned, result = workspace.solve(
        system,
        method=method,
        tolerance=tolerance,
        relative_tolerance=relative_tolerance,
        max_iterations=max_iterations,
        constant_nullspace=constant_nullspace,
        initial_guess=guess,
        matrix_values_unchanged=matrix_values_unchanged,
        preconditioner_reuse_tolerance=preconditioner_reuse_tolerance,
    )
    local = np.empty(len(context.partition.local_global_ids), dtype=np.float64)
    local[:n_owned] = owned
    context.exchange_halo(local)
    if constant_nullspace:
        local -= context.global_sum(float(np.sum(local[:n_owned]))) / system.global_size
    return local, result
