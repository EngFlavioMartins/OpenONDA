"""Limits that a solved time step has to respect."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace

from openonda.core.errors import NonFiniteSolutionError

from ..config.numerics import RunAcceptanceLimits
from ..diagnostics.step import StepDiagnostics

_MEASURES = (
    "max_continuity_error",
    "max_equation_residual",
    "max_courant_number",
    "max_velocity_magnitude",
)


class AcceptanceLimitError(RuntimeError):
    """A solved step exceeds a limit of :class:`~openonda.fvm.RunAcceptanceLimits`."""


class StepAcceptance:
    """Check of the solved steps of a run against its limits.

    Parameters
    ----------
    limits : RunAcceptanceLimits
        Limits of the case.

    Attributes
    ----------
    n_exceeding_steps : dict[str, int]
        Number of accepted steps in a row above each limit, up to the last one.
    """

    def __init__(self, limits: RunAcceptanceLimits) -> None:
        self._limits = asdict(limits)
        self.n_exceeding_steps = dict.fromkeys(_MEASURES, 0)
        self._n_with_candidate = self.n_exceeding_steps

    def check(self, diagnostics: StepDiagnostics) -> StepDiagnostics:
        """Return the record of a solved step with the warning limits that it exceeds.

        A step that is solved again is checked against the same accepted steps.

        Raises
        ------
        NonFiniteSolutionError
            If a field has a value that is not finite.
        RuntimeError
            If a linear solve did not converge.
        FloatingPointError
            If an eddy viscosity is negative.
        AcceptanceLimitError
            If the step is the last of ``sustained_steps`` steps above a limit.
        """
        if diagnostics.n_nonfinite_values:
            raise NonFiniteSolutionError(
                f"FVM step contains {diagnostics.n_nonfinite_values} non-finite field values"
            )
        n_failed = sum(not result.converged for result in diagnostics.linear_solves)
        if n_failed:
            raise RuntimeError(f"FVM step contains {n_failed} failed linear solve(s)")
        if diagnostics.min_eddy_viscosity is not None and diagnostics.min_eddy_viscosity < 0.0:
            raise FloatingPointError("FVM step contains negative turbulent viscosity")

        residuals = diagnostics.residuals
        values = {
            "max_continuity_error": diagnostics.max_continuity_error,
            "max_equation_residual": max(
                residuals.get("velocity", 0.0), residuals.get("kinematic_pressure", 0.0)
            ),
            "max_courant_number": diagnostics.max_courant_number,
            "max_velocity_magnitude": diagnostics.max_velocity_magnitude,
        }
        warnings = []
        counters = {}
        for name, value in values.items():
            warning, abort = self._limits[f"{name}_warning"], self._limits[f"{name}_abort"]
            if warning is not None and value > warning:
                warnings.append(f"{name}={value:.6g} exceeds warning threshold {warning:.6g}")
            exceeds = abort is not None and value > abort
            counters[name] = self.n_exceeding_steps[name] + 1 if exceeds else 0
            if exceeds and counters[name] >= self._limits["sustained_steps"]:
                raise AcceptanceLimitError(
                    f"FVM acceptance limits rejected the step: {name}={value:.6g} "
                    f"exceeded {abort:.6g} for {counters[name]} consecutive accepted step(s)"
                )
        self._n_with_candidate = counters
        return replace(diagnostics, warnings=tuple(warnings))

    def accept(self) -> None:
        """Count the step that was checked last as accepted."""
        self.n_exceeding_steps = self._n_with_candidate

    def restore(self, n_exceeding_steps: Mapping[str, int]) -> None:
        """Take the counters of a backup."""
        self.n_exceeding_steps = dict(n_exceeding_steps)
