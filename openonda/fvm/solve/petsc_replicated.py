"""PETSc solve of a system that every rank holds completely."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from openonda.core.profiling import Stopwatch

from .linear_interface import (
    LINEAR_RESIDUAL_FLOOR,
    LINEAR_VERIFICATION_FACTOR,
    LinearSolveError,
    LinearSolveResult,
    normalized_residual_target,
    petsc_options_prefix,
)

if TYPE_CHECKING:
    from ..core.parallel import ParallelContext


def solve_replicated_system(
    A: sparse.spmatrix,
    b: np.ndarray,
    method: str,
    equation_type: str,
    tol: float,
    rel_tol: float,
    maxiter: int,
    x0: np.ndarray | None,
    parallel_context: ParallelContext,
    nullspace: str | None,
) -> tuple[np.ndarray, LinearSolveResult]:
    """Solve ``A x = b`` on all ranks, each of which passes the same ``A``, ``b`` and ``x0``.

    Every rank inserts the rows that its part of the PETSc matrix owns, and
    receives the whole solution. The call is collective.

    Parameters
    ----------
    A : scipy.sparse.spmatrix
        Global matrix.
    b : numpy.ndarray, shape (n,)
        Global right-hand side.
    method : {'bicgstab', 'amg'}
        BiCGSTAB with a block-Jacobi preconditioner, or conjugate gradients with
        PETSc's algebraic multigrid (pressure only).
    equation_type : {'momentum', 'kinematic_pressure'}
        Equation, which selects the PETSc options prefix.
    tol, rel_tol : float
        Largest normalised residual, and its largest ratio to the initial one.
    maxiter : int
        Iteration limit.
    x0 : numpy.ndarray or None
        Initial guess.
    parallel_context : ParallelContext
        Communicator, which must span the same ranks as PETSc's.
    nullspace : {'constant'} or None
        Null space of a pressure matrix without a prescribed pressure.
    """
    try:
        from petsc4py import PETSc
    except ImportError as error:
        raise RuntimeError(
            "linear_backend='petsc' requires petsc4py linked against PETSc"
        ) from error

    if parallel_context is None:
        raise ValueError("PETSc solves require the solver ParallelContext")
    petsc_size = int(PETSc.COMM_WORLD.getSize())
    if petsc_size != int(parallel_context.size):
        raise RuntimeError(
            f"PETSc communicator size {petsc_size} does not match MPI context "
            f"size {parallel_context.size}; petsc4py and mpi4py must use the same MPI"
        )
    if np.asarray(b).ndim != 1:
        raise ValueError("The PETSc backend currently accepts one RHS vector per solve")

    A_csr = A.tocsr()
    b_array = np.asarray(b, dtype=np.float64)
    n = A_csr.shape[0]
    if A_csr.shape != (n, n) or b_array.shape != (n,):
        raise ValueError("PETSc solve requires a square matrix and matching RHS")

    with ExitStack() as resources:
        setup_start = Stopwatch()
        max_row_nnz = max(int(np.max(np.diff(A_csr.indptr))), 1)
        mat = PETSc.Mat().createAIJ(
            size=A_csr.shape,
            nnz=max_row_nnz,
            comm=PETSc.COMM_WORLD,
        )
        resources.callback(mat.destroy)
        mat.setOption(
            PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR,
            False,
        )
        row_start, row_end = mat.getOwnershipRange()
        for row in range(row_start, row_end):
            start, end = A_csr.indptr[row], A_csr.indptr[row + 1]
            if end > start:
                mat.setValues(
                    row,
                    A_csr.indices[start:end],
                    A_csr.data[start:end],
                )
        mat.assemblyBegin()
        mat.assemblyEnd()

        petsc_nullspace = None
        if nullspace is not None:
            if nullspace != "constant" or equation_type != "kinematic_pressure":
                raise ValueError("PETSc currently supports only a constant pressure null space")
            petsc_nullspace = PETSc.NullSpace().create(constant=True, comm=PETSc.COMM_WORLD)
            resources.callback(petsc_nullspace.destroy)
            mat.setNullSpace(petsc_nullspace)

        rhs = PETSc.Vec().createMPI(n, comm=PETSc.COMM_WORLD)
        resources.callback(rhs.destroy)
        rhs_start, rhs_end = rhs.getOwnershipRange()
        if rhs_end > rhs_start:
            rows = np.arange(rhs_start, rhs_end, dtype=PETSc.IntType)
            rhs.setValues(
                rows,
                b_array[rhs_start:rhs_end],
            )
        rhs.assemblyBegin()
        rhs.assemblyEnd()
        if petsc_nullspace is not None:
            petsc_nullspace.remove(rhs)
        solution = rhs.duplicate()
        resources.callback(solution.destroy)

        initial = np.zeros(n, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64)
        if initial.shape != (n,):
            raise ValueError(f"PETSc initial guess must have shape ({n},)")
        sol_start, sol_end = solution.getOwnershipRange()
        if sol_end > sol_start:
            rows = np.arange(sol_start, sol_end, dtype=PETSc.IntType)
            solution.setValues(
                rows,
                initial[sol_start:sol_end],
            )
        solution.assemblyBegin()
        solution.assemblyEnd()

        ksp = PETSc.KSP().create(comm=PETSc.COMM_WORLD)
        resources.callback(ksp.destroy)
        ksp.setOperators(mat)
        pc = ksp.getPC()
        # getPC() owns an extra reference. MPI Python finalizers defer its release,
        # keeping each solved preconditioner alive until collective garbage cleanup.
        resources.callback(pc.destroy)
        requested = str(method).lower()
        ksp_types = {
            "bicgstab": PETSc.KSP.Type.BCGS,
        }
        if requested == "amg":
            if equation_type != "kinematic_pressure":
                raise ValueError("PETSc AMG is supported only for pressure equations")
            ksp.setType(PETSc.KSP.Type.CG)
            pc.setType(PETSc.PC.Type.GAMG)
            method_name = "cg+gamg"
        elif requested in ksp_types:
            ksp.setType(ksp_types[requested])
            if nullspace == "constant":
                # On one rank the block of block Jacobi is the whole singular
                # matrix and cannot be factorized; point Jacobi needs no
                # factorization.
                pc.setType(PETSc.PC.Type.JACOBI)
                method_name = f"{requested}+jacobi"
            else:
                pc.setType(PETSc.PC.Type.BJACOBI)
                method_name = f"{requested}+bjacobi"
        else:
            raise ValueError(f"Unknown PETSc iterative solver {method!r}")
        # The target below is scaled by the algebraic ||b||, not ||PC^-1 b||.
        # CG/GAMG's default preconditioned norm can declare convergence while
        # leaving a much larger true residual, especially on pressure systems.
        ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
        initial_residual, residual_target, norm_factor = normalized_residual_target(
            A_csr, b_array, x0, tol, rel_tol
        )
        # PETSc tests the residual relative to ||b||, so the target is rescaled from
        # the norm of the deviation from the mean (see deviation_norm_factor).
        b_norm = max(float(np.linalg.norm(b_array)), 1e-30)
        rtol_eff = float(np.clip(residual_target * norm_factor / b_norm, 1e-14, 0.99))
        ksp.setTolerances(rtol=rtol_eff, max_it=int(maxiter))
        ksp.setInitialGuessNonzero(x0 is not None)
        # Allow command-line PETSc options such as ``-fvm_kinematic_pressure_pc_type hypre``.
        ksp.setOptionsPrefix(petsc_options_prefix(equation_type))
        ksp.setFromOptions()
        setup_seconds = setup_start.seconds

        solve_start = Stopwatch()
        ksp.solve(rhs, solution)
        solve_seconds = solve_start.seconds
        reason_code = int(ksp.getConvergedReason())
        iterations = int(ksp.getIterationNumber())

        scatter, solution_all = PETSc.Scatter.toAll(solution)
        resources.callback(solution_all.destroy)
        resources.callback(scatter.destroy)
        scatter.begin(
            solution,
            solution_all,
            addv=PETSc.InsertMode.INSERT_VALUES,
            mode=PETSc.ScatterMode.FORWARD,
        )
        scatter.end(
            solution,
            solution_all,
            addv=PETSc.InsertMode.INSERT_VALUES,
            mode=PETSc.ScatterMode.FORWARD,
        )
        x = solution_all.getArray(readonly=True).copy()
        if nullspace == "constant":
            x -= np.mean(x)
        final_residual = float(np.linalg.norm(b_array - A_csr @ x) / norm_factor)
        reason = str(ksp.getConvergedReason())
        converged = (
            reason_code > 0
            and np.isfinite(final_residual)
            and final_residual
            <= max(LINEAR_VERIFICATION_FACTOR * residual_target, LINEAR_RESIDUAL_FLOOR)
        )
        info = LinearSolveResult(
            backend="petsc",
            method=method_name,
            preconditioner=str(pc.getType()),
            nullspace=nullspace,
            converged=converged,
            reason=reason,
            iterations=iterations,
            initial_residual=initial_residual,
            final_residual=final_residual,
            setup_seconds=setup_seconds,
            solve_seconds=solve_seconds,
            preconditioner_rebuilt=True,
        )

        if not info.converged:
            raise LinearSolveError(
                f"PETSc {method_name} failed after {iterations} iterations: {reason}; "
                f"algebraic residual {final_residual:.6e}, target {residual_target:.6e}, "
                "verification limit "
                f"{max(LINEAR_VERIFICATION_FACTOR * residual_target, LINEAR_RESIDUAL_FLOOR):.6e}"
            )
        if not np.isfinite(final_residual):
            raise LinearSolveError("PETSc returned a non-finite algebraic residual")
        return x, info
