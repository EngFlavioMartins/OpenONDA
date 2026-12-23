"""Numerical settings of an FVM case: every choice that changes the solution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ._validation import check_counts, check_types, choice, set_reals
from .turbulence import TurbulenceConfig

CONVECTION_SCHEMES = frozenset(
    {
        "central",
        "limited_linear",
        "linear_upwind",
        "lust",
        "upwind",
    }
)


@dataclass(frozen=True, slots=True)
class TransportConfig:
    """Constant fluid properties of the incompressible equations.

    Parameters
    ----------
    density : float, default=1.225
        Positive density in kg/m^3. It dimensionalizes kinematic pressure and
        surface forces and cancels from the velocity equations.
    kinematic_viscosity : float, default=1.5e-5
        Positive molecular kinematic viscosity ``nu`` in m^2/s.
    """

    density: float = 1.225
    kinematic_viscosity: float = 1.5e-5

    def __post_init__(self) -> None:
        set_reals(self, "density", "kinematic_viscosity", minimum=0.0, strict_minimum=True)


@dataclass(frozen=True, slots=True)
class DiscretizationConfig:
    """Spatial reconstruction and time discretization.

    Parameters
    ----------
    convection_scheme : str, default='limited_linear'
        Face interpolation of the convected velocity: ``upwind`` (first
        order, bounded), ``central``, ``linear_upwind``, ``lust`` (0.75
        central + 0.25 linear upwind), or the TVD-limited ``limited_linear``.
    gradient_scheme : {'gauss', 'lsq'}, default='lsq'
        Cell-centred gradient: Gauss divergence theorem or least squares.
    time_scheme : {'euler_implicit', 'backward'}, default='backward'
        Time derivative. ``backward`` is the second-order BDF2 formula once
        two accepted time levels exist; ``euler_implicit`` is first order.
    """

    convection_scheme: Literal[
        "upwind",
        "central",
        "linear_upwind",
        "lust",
        "limited_linear",
    ] = "limited_linear"
    gradient_scheme: Literal["gauss", "lsq"] = "lsq"
    time_scheme: Literal["euler_implicit", "backward"] = "backward"

    def __post_init__(self) -> None:
        choice("DiscretizationConfig.convection_scheme", self.convection_scheme, CONVECTION_SCHEMES)
        choice("DiscretizationConfig.gradient_scheme", self.gradient_scheme, {"gauss", "lsq"})
        choice("DiscretizationConfig.time_scheme", self.time_scheme, {"euler_implicit", "backward"})


@dataclass(frozen=True, slots=True)
class LinearSolverConfig:
    """Linear solvers of the momentum and pressure equations.

    Parameters
    ----------
    linear_solver : {'bicgstab', 'spsolve'}, default='bicgstab'
        Momentum method: BiCGSTAB with a diagonal incomplete LU preconditioner
        (block Jacobi with PETSc), or a direct solve.
    pressure_solver : {'amg', 'bicgstab', 'spsolve'} or None, default='amg'
        Pressure method; ``None`` uses ``linear_solver``.
    pressure_nullspace_method : {'auto', 'reference', 'petsc'}, default='auto'
        Treatment of the free pressure constant when no boundary fixes the
        pressure: ``reference`` pins one cell, ``petsc`` attaches the nullspace.
    momentum_tolerance, pressure_tolerance : float
        Absolute residual tolerances in the units of the assembled equations,
        ``1e-9`` for momentum and ``1e-8`` for pressure by default.
    momentum_relative_tolerance, pressure_relative_tolerance : float, default=0.0
        Residual reduction relative to the initial residual of a solve; the last
        corrector of a time step solves to the absolute tolerance only.
    momentum_max_iterations, pressure_max_iterations : int
        Largest numbers of iterations; a solve that does not converge raises.
    """

    linear_solver: Literal["bicgstab", "amg", "spsolve"] = "bicgstab"
    pressure_solver: Literal["amg", "bicgstab", "spsolve"] | None = "amg"
    pressure_nullspace_method: Literal[
        "auto",
        "reference",
        "petsc",
    ] = "auto"

    momentum_tolerance: float = 1e-9
    momentum_relative_tolerance: float = 0.0
    momentum_max_iterations: int = 1000

    pressure_tolerance: float = 1e-8
    pressure_relative_tolerance: float = 0.0
    pressure_max_iterations: int = 500

    def __post_init__(self) -> None:
        if self.linear_solver == "amg":
            raise ValueError("LinearSolverConfig.linear_solver drives momentum and cannot be 'amg'")
        choice("LinearSolverConfig.linear_solver", self.linear_solver, {"bicgstab", "spsolve"})
        if self.pressure_solver is not None:
            choice(
                "LinearSolverConfig.pressure_solver",
                self.pressure_solver,
                {"amg", "bicgstab", "spsolve"},
            )
        choice(
            "LinearSolverConfig.pressure_nullspace_method",
            self.pressure_nullspace_method,
            {"auto", "petsc", "reference"},
        )
        set_reals(
            self, "momentum_tolerance", "pressure_tolerance", minimum=0.0, strict_minimum=True
        )
        set_reals(self, "momentum_relative_tolerance", "pressure_relative_tolerance", minimum=0.0)
        check_counts(self, "momentum_max_iterations", "pressure_max_iterations", minimum=1)


@dataclass(frozen=True, slots=True)
class PimpleConfig:
    """Transient pressure--velocity coupling with PIMPLE.

    Parameters
    ----------
    n_correctors : int, default=2
        Pressure-correction solves per outer pass.
    n_outer_correctors : int, default=1
        Nonlinear outer passes; PISO uses one.
    n_nonorthogonal_correctors : int, default=0
        Extra pressure solves for the non-orthogonal correction.
    velocity_relaxation, pressure_relaxation : float, default=1.0
        Under-relaxation factors in ``(0, 1]``.
    """

    n_correctors: int = 2
    n_outer_correctors: int = 1
    n_nonorthogonal_correctors: int = 0
    velocity_relaxation: float = 1.0
    pressure_relaxation: float = 1.0

    def __post_init__(self) -> None:
        check_counts(self, "n_correctors", "n_outer_correctors", minimum=1)
        check_counts(self, "n_nonorthogonal_correctors", minimum=0)
        set_reals(
            self,
            "velocity_relaxation",
            "pressure_relaxation",
            minimum=0.0,
            maximum=1.0,
            strict_minimum=True,
        )


@dataclass(frozen=True, slots=True)
class ComputeConfig:
    """Execution backends of the operators, linear algebra, MPI and output.

    Parameters
    ----------
    operator_backend : {'numba'}, default='numba'
        Implementation of the local discrete operators. Numba is the only
        implementation; the field remains because coupled cases set it.
    linear_backend : {'scipy', 'petsc'}, default='scipy'
        Sparse linear-algebra library. Serial runs use SciPy.
    parallel_mode : {'serial', 'petsc_replicated', 'petsc_partitioned'}
        Mesh distribution: every rank holds the global mesh (replicated) or
        its owned cells plus a halo layer (partitioned).
    """

    operator_backend: Literal["numba"] = "numba"
    linear_backend: Literal["scipy", "petsc"] = "scipy"
    parallel_mode: Literal["serial", "petsc_replicated", "petsc_partitioned"] = "serial"

    def __post_init__(self) -> None:
        choice("ComputeConfig.operator_backend", self.operator_backend, {"numba"})
        choice("ComputeConfig.linear_backend", self.linear_backend, {"petsc", "scipy"})
        choice(
            "ComputeConfig.parallel_mode",
            self.parallel_mode,
            {"petsc_partitioned", "petsc_replicated", "serial"},
        )
        if self.parallel_mode == "serial" and self.linear_backend != "scipy":
            raise ValueError("ComputeConfig serial mode requires linear_backend='scipy'")
        if self.parallel_mode != "serial" and self.linear_backend != "petsc":
            raise ValueError(
                f"ComputeConfig.parallel_mode={self.parallel_mode!r} requires linear_backend='petsc'"
            )


@dataclass(frozen=True, slots=True)
class MaximumCourantTimeStep:
    """Adaptive time-step size from the maximum cell Courant number.

    Before every step the solver measures the Courant number of the current
    face fluxes and selects the step size with the damped adjustment of
    OpenFOAM: a reduction acts at once, an increase is limited to twenty percent
    per step. Output events in physical time shorten the step so that they are
    reached exactly.

    Parameters
    ----------
    maximum : float, default=0.9
        Target maximum cell Courant number.
    maximum_time_step_size : float or None
        Optional upper bound of the time-step size in s.
    """

    maximum: float = 0.9
    maximum_time_step_size: float | None = None

    def __post_init__(self) -> None:
        set_reals(self, "maximum", minimum=0.0, strict_minimum=True)
        set_reals(self, "maximum_time_step_size", minimum=0.0, strict_minimum=True, optional=True)


@dataclass(frozen=True, slots=True)
class RunAcceptanceLimits:
    """Warning and rejection thresholds of candidate FVM steps.

    Parameters
    ----------
    sustained_steps : int, default=1
        Consecutive exceeding steps before a step is rejected.
    max_continuity_error_warning, max_continuity_error_abort : float or None
        Maximum cell divergence in 1/s.
    max_equation_residual_warning, max_equation_residual_abort : float or None
        Maximum momentum or pressure equation residual.
    max_courant_number_warning, max_courant_number_abort : float or None
        Maximum cell Courant number.
    max_velocity_magnitude_warning, max_velocity_magnitude_abort : float or None
        Maximum cell velocity magnitude in m/s.

    ``None`` disables a threshold. A warning is logged; an abort rejects the
    candidate step with :class:`~openonda.fvm.AcceptanceLimitError`.
    """

    sustained_steps: int = 1
    max_continuity_error_warning: float | None = None
    max_continuity_error_abort: float | None = None
    max_equation_residual_warning: float | None = None
    max_equation_residual_abort: float | None = None
    max_courant_number_warning: float | None = None
    max_courant_number_abort: float | None = None
    max_velocity_magnitude_warning: float | None = None
    max_velocity_magnitude_abort: float | None = None

    def __post_init__(self) -> None:
        check_counts(self, "sustained_steps", minimum=1)
        for metric in (
            "max_continuity_error",
            "max_equation_residual",
            "max_courant_number",
            "max_velocity_magnitude",
        ):
            levels = (f"{metric}_warning", f"{metric}_abort")
            set_reals(self, *levels, minimum=0.0, strict_minimum=True, optional=True)
            warning, abort = (getattr(self, name) for name in levels)
            if warning is not None and abort is not None and warning > abort:
                raise ValueError(f"RunAcceptanceLimits.{levels[0]} cannot exceed {levels[1]}")


@dataclass(frozen=True, slots=True)
class Numerics:
    """Every FVM setting that changes the computed solution.

    Parameters
    ----------
    time_step_size : float, default=0.01
        Fixed, or initial adaptive, time-step size in s.
    time_step_control : MaximumCourantTimeStep or None
        Adaptive time-step size; ``None`` keeps ``time_step_size`` fixed.
    transport : TransportConfig
        Density and molecular kinematic viscosity.
    schemes : DiscretizationConfig
        Convection, gradient and time discretization.
    linear : LinearSolverConfig
        Momentum and pressure linear solvers.
    pimple : PimpleConfig
        Pressure--velocity coupling.
    execution : ComputeConfig
        Operator, linear-algebra, MPI and output backends.
    turbulence : TurbulenceConfig
        Subgrid-scale closure; :meth:`TurbulenceConfig.dns` by default.
    acceptance : RunAcceptanceLimits
        Warning and rejection thresholds of candidate steps.
    """

    time_step_size: float = 0.01
    time_step_control: MaximumCourantTimeStep | None = None
    transport: TransportConfig = field(default_factory=TransportConfig)
    schemes: DiscretizationConfig = field(default_factory=DiscretizationConfig)
    linear: LinearSolverConfig = field(default_factory=LinearSolverConfig)
    pimple: PimpleConfig = field(default_factory=PimpleConfig)
    execution: ComputeConfig = field(default_factory=ComputeConfig)
    turbulence: TurbulenceConfig = field(default_factory=TurbulenceConfig.dns)
    acceptance: RunAcceptanceLimits = field(default_factory=RunAcceptanceLimits)

    def __post_init__(self) -> None:
        set_reals(self, "time_step_size", minimum=0.0, strict_minimum=True)
        if self.time_step_control is not None and not isinstance(
            self.time_step_control, MaximumCourantTimeStep
        ):
            raise TypeError("Numerics.time_step_control must be a MaximumCourantTimeStep or None")
        check_types(
            self,
            {
                "transport": TransportConfig,
                "schemes": DiscretizationConfig,
                "linear": LinearSolverConfig,
                "pimple": PimpleConfig,
                "execution": ComputeConfig,
                "turbulence": TurbulenceConfig,
                "acceptance": RunAcceptanceLimits,
            },
        )
