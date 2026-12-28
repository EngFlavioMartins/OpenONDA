"""Sparse linear solves of the momentum and pressure equations.

Every backend reports the algebraic residual ``||b - A x||`` divided by the
factor of :func:`deviation_norm_factor`. A solution is accepted up to ten times
above the requested residual, because SciPy and PETSc stop on slightly different
norms; the reported ``final_residual`` is always recomputed from the solution.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, bicgstab, cg, splu

from openonda.core._numba import cacheable_njit as njit
from openonda.core.profiling import Stopwatch

if TYPE_CHECKING:
    from ..assemble.matrix_assembly import MatrixAssemblyWorkspace
    from ..core.parallel import ParallelContext
    from .petsc_partitioned import PartitionedLinearWorkspace

_AMG_BUILD_SEED = 0
# Relative diagonal change above which a cached AMG hierarchy is rebuilt.
AMG_REUSE_TOLERANCE = 0.05
LINEAR_VERIFICATION_FACTOR = 10.0
LINEAR_RESIDUAL_FLOOR = 1.0e-12
# Smallest residual double precision resolves, relative to max(||b||, ||A x0||).
LINEAR_ROUNDOFF_RESIDUAL = 1.0e-13


class LinearSolveError(RuntimeError):
    """Raised when a linear solve does not reach the requested residual."""


@dataclass(frozen=True)
class LinearSolveSettings:
    """Method and stopping criterion of one linear solve.

    Attributes
    ----------
    method : {'bicgstab', 'amg', 'spsolve'}
        Preconditioned BiCGSTAB, conjugate gradients with algebraic multigrid
        (pressure only) or a direct solve (SciPy backend only).
    tolerance : float
        Largest normalised residual.
    relative_tolerance : float
        The solve also stops when the residual has fallen by this factor.
    max_iterations : int
        Iteration limit; reaching it raises :class:`LinearSolveError`.
    """

    method: Literal["bicgstab", "amg", "spsolve"]
    tolerance: float
    relative_tolerance: float
    max_iterations: int


@dataclass(frozen=True)
class LinearSolveResult:
    """Convergence record of one linear solve, the same for every backend.

    Attributes
    ----------
    backend : str
        Linear-algebra backend used (``"scipy"`` or ``"petsc"``).
    method : str
        Solver method (e.g. ``"bicgstab"`` or ``"cg+gamg"``).
    preconditioner : str or None
        Preconditioner name, if one was applied.
    nullspace : str or None
        Null-space strategy (e.g. ``"constant"`` for pressure).
    converged : bool
        Whether the tolerance was met.
    reason : str
        Why the solve stopped.
    iterations : int
        Number of iterations; 1 for a direct solve.
    initial_residual : float
        Normalised residual of the initial guess.
    final_residual : float
        Normalised residual of the solution.
    setup_seconds : float
        Wall time of the preconditioner or factorization in s.
    solve_seconds : float
        Wall time of the solve in s.
    preconditioner_rebuilt : bool or None
        Whether the preconditioner was rebuilt for this solve; ``None`` for a
        direct solve.
    equation : str or None
        Equation of the solve, ``"momentum"`` or ``"kinematic_pressure"``.
    """

    backend: str
    method: str
    preconditioner: str | None
    nullspace: str | None
    converged: bool
    reason: str
    iterations: int
    initial_residual: float
    final_residual: float
    setup_seconds: float
    solve_seconds: float
    preconditioner_rebuilt: bool | None = None
    equation: str | None = None


def _deviation_norm(b: np.ndarray, applied_guess: np.ndarray, applied_mean: np.ndarray) -> float:
    """Return :func:`deviation_norm_factor` from ``b``, ``A x0`` and ``A mean(x0)``."""
    factor = float(np.linalg.norm(applied_guess - applied_mean))
    factor += float(np.linalg.norm(b - applied_mean))
    scale = max(float(np.linalg.norm(b)), float(np.linalg.norm(applied_mean)))
    return max(factor, 1e-12 * scale, np.finfo(np.float64).tiny)


def deviation_norm_factor(A: csr_matrix, b: np.ndarray, x0: np.ndarray | None) -> float:
    """Return ``||A x0 - A m|| + ||b - A m||`` with ``m`` the mean of the guess ``x0``.

    ``||b||`` holds the transport of the mean of the solution. For the streamwise
    momentum in a free stream that part is orders of magnitude larger than the
    motion near a wall, and a residual relative to it accepts the velocity of the
    previous step as solution. This norm measures only the deviation from the
    mean, and equals ``||b||`` without a guess.

    A uniform field can solve the equation up to round-off. Both terms are then
    round-off, so the factor has a floor of 1e-12 of the equation itself.
    """
    b = np.asarray(b, dtype=np.float64)
    if x0 is None:
        return max(float(np.linalg.norm(b)), 1e-30)
    mean_state = np.full(A.shape[0], float(np.mean(x0)))
    return _deviation_norm(b, A @ x0, A @ mean_state)


def normalized_residual_target(
    A: csr_matrix,
    b: np.ndarray,
    x0: np.ndarray | None,
    absolute_tolerance: float,
    relative_tolerance: float = 0.0,
) -> tuple[float, float, float]:
    """Return the initial normalised residual, the target and the norm factor.

    A solve stops at the absolute tolerance or when the residual has fallen by
    the relative tolerance. The target is never below
    ``LINEAR_ROUNDOFF_RESIDUAL`` times the larger of ``||b||`` and ``||A x0||``:
    where the guess solves the equation, as in a uniform stream, the norm factor
    is at its floor and the tolerance would ask for less than round-off.
    """
    b = np.asarray(b, dtype=np.float64)
    guess = np.zeros_like(b) if x0 is None else x0
    applied_guess = A @ guess
    applied_mean = A @ np.full(len(b), float(np.mean(guess)))
    norm_factor = _deviation_norm(b, applied_guess, applied_mean)
    initial_residual = float(np.linalg.norm(b - applied_guess) / norm_factor)
    scale = max(float(np.linalg.norm(b)), float(np.linalg.norm(applied_guess)))
    target = max(
        absolute_tolerance,
        relative_tolerance * initial_residual,
        LINEAR_ROUNDOFF_RESIDUAL * scale / norm_factor,
    )
    return initial_residual, target, norm_factor


def petsc_options_prefix(equation_type: str | None) -> str:
    """Return the PETSc options prefix of an equation.

    Command-line options such as ``-fvm_kinematic_pressure_pc_type hypre`` then
    reach one equation only. Everything but the pressure reads the momentum
    options.
    """
    return "fvm_kinematic_pressure_" if equation_type == "kinematic_pressure" else "fvm_momentum_"


@njit(cache=True)
def _dilu_reciprocal_diagonal(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray
) -> np.ndarray:
    """Return ``1/r`` for the diagonal-based incomplete LU of a CSR matrix.

    The diagonal is ``r_jj = a_jj - sum_{i<j} a_ji a_ij / r_ii``; the
    off-diagonal coefficients are kept unchanged, so the preconditioner is
    ``(R + L) R^-1 (R + U)``. The CSR matrix must be canonical: sorted column
    indices without duplicates.
    """
    n_rows = indptr.size - 1
    reciprocal = np.zeros(n_rows)
    diagonal = np.zeros(n_rows)
    for row in range(n_rows):
        for entry in range(indptr[row], indptr[row + 1]):
            if indices[entry] == row:
                diagonal[row] = data[entry]
    for row in range(n_rows):
        if diagonal[row] == 0.0 or not np.isfinite(diagonal[row]):
            return reciprocal[:0]
        reciprocal[row] = 1.0 / diagonal[row]
        for entry in range(indptr[row + 1] - 1, indptr[row] - 1, -1):
            column = indices[entry]
            if column <= row:
                break
            # Lower coefficient a_(column,row) of the transposed position.
            for transposed in range(indptr[column], indptr[column + 1]):
                if indices[transposed] == row:
                    diagonal[column] -= data[transposed] * data[entry] * reciprocal[row]
                    break
                if indices[transposed] > row:
                    break
    return reciprocal


@njit(cache=True)
def _apply_dilu(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    reciprocal_diagonal: np.ndarray,
    residual: np.ndarray,
) -> np.ndarray:
    """Apply ``((R + L) R^-1 (R + U))^-1`` by forward and backward sweeps."""
    n_rows = residual.size
    correction = np.empty(n_rows)
    for row in range(n_rows):
        value = residual[row]
        for entry in range(indptr[row], indptr[row + 1]):
            column = indices[entry]
            if column >= row:
                break
            value -= data[entry] * correction[column]
        correction[row] = value * reciprocal_diagonal[row]
    for row in range(n_rows - 1, -1, -1):
        value = 0.0
        for entry in range(indptr[row + 1] - 1, indptr[row] - 1, -1):
            column = indices[entry]
            if column <= row:
                break
            value += data[entry] * correction[column]
        correction[row] -= value * reciprocal_diagonal[row]
    return correction


def _dilu_preconditioner(A: csr_matrix) -> LinearOperator:
    """Return the diagonal-based incomplete LU preconditioner of the current matrix."""
    reciprocal = _dilu_reciprocal_diagonal(A.indptr, A.indices, A.data)
    if len(reciprocal) != A.shape[0] or not np.all(np.isfinite(reciprocal)):
        raise ValueError("DILU preconditioner produced a zero or non-finite diagonal")
    return LinearOperator(
        A.shape,
        matvec=lambda residual: _apply_dilu(
            A.indptr, A.indices, A.data, reciprocal, residual.ravel()
        ),
        dtype=A.dtype,
    )


def _amg_preconditioner(
    A: csr_matrix, workspace: MatrixAssemblyWorkspace, force_rebuild: bool = False
) -> tuple[LinearOperator, bool]:
    """Return the multigrid preconditioner of the pressure matrix and whether it was rebuilt.

    The hierarchy is kept on ``workspace`` until the diagonal changes by more
    than ``AMG_REUSE_TOLERANCE``. An older hierarchy only preconditions the
    conjugate gradients, which solve with the current matrix.
    """
    try:
        import pyamg
    except ImportError as error:
        raise LinearSolveError("The multigrid pressure solve requires pyamg") from error

    diagonal = A.diagonal()
    rebuild = force_rebuild or workspace.amg_hierarchy is None
    if not rebuild:
        reference = workspace.amg_hierarchy[1]
        change = np.linalg.norm(diagonal - reference) / (np.linalg.norm(reference) + 1e-30)
        rebuild = bool(change > AMG_REUSE_TOLERANCE)
    if rebuild:
        random_state = np.random.get_state()
        np.random.seed(_AMG_BUILD_SEED)
        try:
            hierarchy = pyamg.smoothed_aggregation_solver(A)
            # pyamg stores the coarse levels as 1x1-block BSR, whose Gauss-Seidel sweeps
            # cost four times the CSR ones; same smoother, same iterations.
            for level in hierarchy.levels:
                level.A = level.A.tocsr()
            smoother = ("gauss_seidel", {"sweep": "symmetric"})
            pyamg.relaxation.smoothing.change_smoothers(hierarchy, smoother, smoother)
        finally:
            np.random.set_state(random_state)
        workspace.amg_hierarchy = (hierarchy, diagonal)
    return workspace.amg_hierarchy[0].aspreconditioner(cycle="V"), rebuild


class _DirectFactorization:
    """Sparse LU factors with a copy of the matrix they belong to."""

    def __init__(self, matrix: csr_matrix) -> None:
        """Factorize ``matrix``."""
        self._data = matrix.data.copy()
        self._factors = splu(matrix.tocsc())

    def matches(self, matrix: csr_matrix) -> bool:
        """Return whether the factors belong to ``matrix``, whose pattern never changes."""
        return np.array_equal(matrix.data, self._data)

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Return the solution for one right-hand side."""
        return self._factors.solve(b)


class _SerialSolve:
    """One linear system with its initial guess and residual target."""

    def __init__(
        self, A: csr_matrix, b: np.ndarray, x0: np.ndarray | None, settings: LinearSolveSettings
    ) -> None:
        """Measure the residual of the initial guess."""
        self.A = A
        self.b = b
        self.guess = np.zeros_like(b) if x0 is None else x0
        self.max_iterations = settings.max_iterations
        self.initial_residual, self.target, self.norm_factor = normalized_residual_target(
            A, b, x0, settings.tolerance, settings.relative_tolerance
        )
        self.iterations = 0

    def residual(self, x: np.ndarray) -> float:
        """Return the normalised residual of ``x``."""
        return float(np.linalg.norm(self.b - self.A @ x) / self.norm_factor)

    def initially_solved(self) -> bool:
        """Return whether the initial guess already meets the target.

        SciPy reports a breakdown instead of convergence if started there.
        """
        return self.initial_residual <= self.target

    def run(
        self,
        krylov: Callable[..., tuple[np.ndarray, int]],
        preconditioner: LinearOperator,
    ) -> np.ndarray | None:
        """Run a SciPy Krylov method; return ``None`` if it misses the target.

        It solves for the correction of the guess with a right-hand side of unit
        norm, which keeps its scalar products away from underflow.
        """
        residual = self.b - self.A @ self.guess
        norm = float(np.linalg.norm(residual))

        def count_iteration(_state: object) -> None:
            self.iterations += 1

        correction, status = krylov(
            self.A,
            residual / norm,
            rtol=float(np.clip(self.target * self.norm_factor / norm, 1e-14, 0.99)),
            maxiter=self.max_iterations,
            callback=count_iteration,
            M=preconditioner,
        )
        solution = self.guess + norm * correction
        # A breakdown usually means that the residual is already below what the
        # recurrence resolves, so the true residual decides.
        return solution if status == 0 or self.residual(solution) <= self.target else None


def _solve_scipy(
    A: csr_matrix,
    b: np.ndarray,
    equation: str,
    settings: LinearSolveSettings,
    x0: np.ndarray | None,
    workspace: MatrixAssemblyWorkspace,
) -> tuple[np.ndarray, LinearSolveResult]:
    """Solve a serial system and verify its residual."""
    method = settings.method
    system = _SerialSolve(A, b, x0, settings)
    preconditioner = {"bicgstab": "dilu", "amg": "pyamg", "spsolve": None}[method]
    rebuilt = None
    start = Stopwatch()
    if method == "spsolve":
        factors = workspace.direct_factorization
        if factors is None or not factors.matches(A):
            workspace.direct_factorization = factors = None  # free the old factors first
            try:
                workspace.direct_factorization = factors = _DirectFactorization(A)
            except RuntimeError as error:
                raise LinearSolveError(f"Sparse direct factorization failed: {error}") from error
        setup_seconds = start.seconds
        solution = factors.solve(b)
        system.iterations = 1
        reason = "sparse direct solve completed"
    elif system.initially_solved():
        setup_seconds = start.seconds
        solution = system.guess
        reason = "initial residual satisfied tolerance"
    elif method == "amg":
        operator, rebuilt = _amg_preconditioner(A, workspace)
        setup_seconds = start.seconds
        solution = system.run(cg, operator)
        if solution is None and not rebuilt:
            # The coefficients may have drifted too far from the cached hierarchy.
            operator, rebuilt = _amg_preconditioner(A, workspace, force_rebuild=True)
            solution = system.run(cg, operator)
        reason = "AMG-preconditioned CG converged"
    else:
        operator, rebuilt = _dilu_preconditioner(A), True
        setup_seconds = start.seconds
        solution = system.run(bicgstab, operator)
        reason = "Krylov solver converged"
    if solution is None:
        raise LinearSolveError(
            f"The {equation} solve with {method} did not converge in {system.iterations} iterations"
        )
    solve_seconds = start.seconds - setup_seconds

    final_residual = system.residual(solution)
    limit = max(LINEAR_VERIFICATION_FACTOR * system.target, LINEAR_RESIDUAL_FLOOR)
    if not final_residual <= limit:
        raise LinearSolveError(
            f"SciPy {method} returned residual {final_residual:.3e}, "
            f"above the verified limit {limit:.3e}"
        )
    return solution, LinearSolveResult(
        backend="scipy",
        method=method,
        preconditioner=preconditioner,
        nullspace=None,
        converged=True,
        reason=reason,
        iterations=system.iterations,
        initial_residual=system.initial_residual,
        final_residual=final_residual,
        setup_seconds=setup_seconds,
        solve_seconds=solve_seconds,
        preconditioner_rebuilt=rebuilt,
        equation=equation,
    )


def solve_linear_system(
    A: csr_matrix,
    b: np.ndarray,
    *,
    equation: Literal["momentum", "kinematic_pressure"],
    settings: LinearSolveSettings,
    workspace: MatrixAssemblyWorkspace,
    x0: np.ndarray | None = None,
    backend: Literal["scipy", "petsc"] = "scipy",
    parallel: ParallelContext | None = None,
    partitioned_workspace: PartitionedLinearWorkspace | None = None,
    constant_nullspace: bool = False,
    matrix_values_unchanged: bool = False,
) -> tuple[np.ndarray, LinearSolveResult]:
    """Solve ``A x = b`` with SciPy, or with PETSc on one or more ranks.

    Parameters
    ----------
    A : scipy.sparse.csr_matrix
        Matrix with sorted column indices.
    b : numpy.ndarray
        Right-hand side.
    equation : {'momentum', 'kinematic_pressure'}
        Equation being solved; it selects the PETSc options and labels the result.
    settings : LinearSolveSettings
        Method and stopping criterion.
    workspace : MatrixAssemblyWorkspace
        Keeps the direct factors and the multigrid hierarchy between solves.
    x0 : numpy.ndarray, optional
        Initial guess, zero by default.
    backend : {'scipy', 'petsc'}
        Linear-algebra library.
    parallel : ParallelContext, optional
        Communicator of the PETSc backend.
    partitioned_workspace : PartitionedLinearWorkspace, optional
        PETSc objects of this equation, required on a partitioned mesh.
    constant_nullspace : bool, default=False
        Whether a constant solves the homogeneous system; PETSc only.
    matrix_values_unchanged : bool, default=False
        Whether ``A`` is the matrix of the previous solve of this equation.

    Returns
    -------
    solution : numpy.ndarray
        Solution, with refreshed halo rows on a partitioned mesh.
    result : LinearSolveResult
        Convergence record.

    Raises
    ------
    LinearSolveError
        If the solve does not reach the requested residual.
    """
    if settings.method == "amg" and equation != "kinematic_pressure":
        raise ValueError("AMG is supported only for the pressure equation")
    if backend == "scipy":
        if constant_nullspace:
            raise ValueError("A solve with a constant null space requires the PETSc backend")
        return _solve_scipy(A, b, equation, settings, x0, workspace)
    if parallel is not None and parallel.is_partitioned:
        from .petsc_partitioned import solve_local_partitioned_system

        solution, result = solve_local_partitioned_system(
            A,
            b,
            parallel,
            method=settings.method,
            tolerance=settings.tolerance,
            relative_tolerance=settings.relative_tolerance,
            max_iterations=settings.max_iterations,
            constant_nullspace=constant_nullspace,
            initial_guess=x0,
            workspace=partitioned_workspace,
            matrix_values_unchanged=matrix_values_unchanged,
            preconditioner_reuse_tolerance=(
                AMG_REUSE_TOLERANCE if settings.method == "amg" else None
            ),
        )
    else:
        from .petsc_replicated import solve_replicated_system

        solution, result = solve_replicated_system(
            A,
            b,
            settings.method,
            equation,
            settings.tolerance,
            settings.relative_tolerance,
            settings.max_iterations,
            x0,
            parallel,
            "constant" if constant_nullspace else None,
        )
    return solution, replace(result, equation=equation)
