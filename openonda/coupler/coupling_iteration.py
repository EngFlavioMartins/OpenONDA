"""FVM solution and vorticity transfer of one coupling interval, once or iterated.

The particles have advanced to the end of the interval and supply predicted
boundary data there. Without iterations the FVM domains take these data. With
coupling iterations (Picard iterations of the boundary data) the FVM interval
and the transfer are repeated from the same start until the boundary data no
longer change.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np

from openonda.core.parallel import collective_phase
from openonda.fvm.io.backup import capture_restart_state, restore_restart_state

from .boundary import BoundaryData, reference_speed
from .boundary_mismatch import face_side_rms
from .domain import BoundaryCorrection
from .records import domain_records
from .reporting import PhaseSeconds

if TYPE_CHECKING:
    from .domain import CoupledDomain
    from .solver import CoupledSolver
    from .vorticity_transfer import TransferResult

logger = logging.getLogger("openonda.coupler")


class ResidualRecord(TypedDict):
    """Area-weighted RMS change of the boundary data of a domain over one iteration.

    The normal-velocity residual is in m/s and the normal-gradient residual in
    1/s; the scaled residual is the larger of both over their tolerances.
    """

    normal_velocity_residual: float
    normal_gradient_residual: float
    scaled_residual: float
    converged: bool
    scaled_residual_by_side: dict[str, float]


@dataclass
class IntervalSolution:
    """Outcome of one coupling interval.

    Attributes
    ----------
    transfer_results : list
        Accepted transfer result of each domain; ``None`` off the root rank.
    iterations : dict or None
        Record of the coupling iterations for the diagnostics; ``None`` without
        iterations.
    fvm_seconds, transfer_seconds : float
        Wall time in s besides that of the domains: the accepted FVM output, and
        the capture and restoration of the state at the interval start.
    """

    transfer_results: list[TransferResult | None]
    iterations: dict[str, Any] | None = None
    fvm_seconds: float = 0.0
    transfer_seconds: float = 0.0


def solve_interval(coupler: CoupledSolver, predictor: Sequence[BoundaryData]) -> IntervalSolution:
    """Solve the FVM domains over one interval and transfer their vorticity to the particles.

    Collective.

    Parameters
    ----------
    coupler : CoupledSolver
        Coupled solver with its particles at the end of the interval.
    predictor : sequence of BoundaryData
        Boundary data of each domain at the interval end, from these particles.
    """
    if coupler.config.max_coupling_iterations > 1:
        return _CouplingIterations(coupler, predictor).solve()
    for domain, data in zip(coupler.domains, predictor, strict=True):
        domain.advance_fvm(data)
    results = coupler.transfer_vorticity()
    for domain in coupler.domains:
        domain.renew_boundary_data()
    return IntervalSolution(results)


def first_estimate(domain: CoupledDomain, predictor: BoundaryData) -> BoundaryData:
    r"""Add the expected correction of this interval to the boundary data of the predictor.

    The vorticity transfer and the FVM response change the boundary data by a
    correction ``c_k`` over the interval ``dt_k``. With
    ``boundary_data_extrapolation="constant"`` the estimate for the next interval
    ``dt`` is ``dt r_k``, where ``r_k = c_k / dt_k``; with ``"linear"`` it is
    ``dt [r_k + (r_k - r_(k-1)) (dt + dt_k) / (dt_k + dt_(k-1))]``, which is
    ``2 c_k - c_(k-1)`` for equal intervals.

    Parameters
    ----------
    domain : CoupledDomain
        FVM domain with the corrections of its last intervals.
    predictor : BoundaryData
        Boundary data at the interval end from the particle predictor.

    Returns
    -------
    BoundaryData
        First estimate; ``predictor`` itself without a correction to extrapolate.
    """
    last, previous = domain.correction, domain.previous_correction
    if last is None:
        return predictor
    interval = domain.coupler.vpm_time_step_size
    velocity_rate, gradient_rate = last.rates()
    if previous is not None and domain.config.boundary_data_extrapolation == "linear":
        # The line through both rates, at the middle of the next interval.
        reach = (interval + last.interval) / (last.interval + previous.interval)
        previous_velocity_rate, previous_gradient_rate = previous.rates()
        velocity_rate = velocity_rate + (velocity_rate - previous_velocity_rate) * reach
        gradient_rate = gradient_rate + (gradient_rate - previous_gradient_rate) * reach
    return BoundaryData.from_velocity(
        predictor.velocity + interval * velocity_rate,
        predictor.normal_gradient + interval * gradient_rate,
        domain.faces.normal,
    )


def coupling_tolerances(domain: CoupledDomain, face_velocity: np.ndarray) -> tuple[float, float]:
    """Return the tolerances of the normal velocity in m/s and the normal gradient in 1/s.

    The configured tolerances are relative to the reference speed ``U`` of the
    boundary data and to ``U / h`` with the particle spacing ``h``, so that one
    value fits every case. ``face_velocity`` is that of :func:`reference_speed`.
    """
    speed = reference_speed(domain, face_velocity)
    config = domain.config
    return (
        config.normal_velocity_tolerance * speed,
        config.normal_gradient_tolerance * speed / domain.coupler.vpm_particle_spacing,
    )


def boundary_residuals(
    domain: CoupledDomain,
    updated: BoundaryData,
    estimate: BoundaryData,
    tolerances: tuple[float, float],
) -> ResidualRecord:
    """Return the change of the boundary data of a domain over one coupling iteration.

    Parameters
    ----------
    domain : CoupledDomain
        FVM domain with its outer boundary.
    updated, estimate : BoundaryData
        Boundary data after the transfer, and those the FVM took.
    tolerances : tuple[float, float]
        Those of :func:`coupling_tolerances`.
    """
    change = updated - estimate
    area = domain.faces.area
    squared_gradient = np.sum(change.normal_gradient**2, axis=1)
    velocity = float(np.sqrt(np.average(change.normal_velocity**2, weights=area)))
    gradient = float(np.sqrt(np.average(squared_gradient, weights=area)))
    velocity_tolerance, gradient_tolerance = tolerances
    # The scaled change of each face shows on which side the residual sits.
    scaled_change = np.maximum(
        np.abs(change.normal_velocity) / velocity_tolerance,
        np.sqrt(squared_gradient) / gradient_tolerance,
    )
    return {
        "normal_velocity_residual": velocity,
        "normal_gradient_residual": gradient,
        "scaled_residual": max(velocity / velocity_tolerance, gradient / gradient_tolerance),
        "converged": velocity <= velocity_tolerance and gradient <= gradient_tolerance,
        "scaled_residual_by_side": face_side_rms(domain.body_faces.normal, scaled_change),
    }


@dataclass
class _IntervalStart:
    """State of the solvers at the start of the interval, with the predictor particles."""

    fvm_states: list[Any]
    particles: Any
    boundary_data: list[BoundaryData]
    transfer_steps: list[int]

    @classmethod
    def capture(cls, coupler: CoupledSolver) -> _IntervalStart:
        """Copy the state that every iteration starts from."""
        domains = coupler.domains
        return cls(
            fvm_states=[capture_restart_state(domain.fvm_solver) for domain in domains],
            particles=(
                coupler.vpm_solver.capture_particle_snapshot(slot="coupler-predictor")
                if coupler.is_root
                else None
            ),
            boundary_data=[domain.boundary_data for domain in domains],
            transfer_steps=[domain.vorticity_transfer.step for domain in domains],
        )

    def restore(self, coupler: CoupledSolver) -> None:
        """Set the solvers back to the captured state."""
        if coupler.is_root:
            coupler.vpm_solver.restore_particle_snapshot(self.particles)
        for domain, state, data, step in zip(
            coupler.domains, self.fvm_states, self.boundary_data, self.transfer_steps, strict=True
        ):
            restore_restart_state(domain.fvm_solver, state)
            domain.boundary_data = data
            domain.vorticity_transfer.step = step


class _CouplingIterations:
    """Repeats the FVM intervals and the transfers until the boundary data converge.

    Each iteration restarts every FVM domain and the predictor particles from the
    same state, solves the FVM domains with the present estimate of their
    boundary data, transfers the FVM vorticity of every domain and evaluates the
    boundary data from the corrected particles. Those data are the next
    estimate. The iterations end when the residuals of every domain meet their
    tolerances. Only the accepted iteration writes FVM output. The ranks share
    the residuals and the decision of the root rank.
    """

    def __init__(self, coupler: CoupledSolver, predictor: Sequence[BoundaryData]) -> None:
        self.coupler = coupler
        self.predictor = predictor
        # The tolerances of the interval hold for all its iterations.
        self.tolerances = (
            [
                coupling_tolerances(domain, data.velocity)
                for domain, data in zip(coupler.domains, predictor, strict=True)
            ]
            if coupler.is_root
            else []
        )
        self.phase_seconds = PhaseSeconds.fromkeys(
            ("state_capture", "state_restore", "boundary_refresh", "accepted_output"), 0.0
        )

    def solve(self) -> IntervalSolution:
        """Iterate, accept the last iteration and write the FVM output (collective)."""
        coupler, domains = self.coupler, self.coupler.domains
        with (
            self.phase_seconds.phase("state_capture"),
            collective_phase(coupler.comm, "coupling-iteration state capture"),
        ):
            start = _IntervalStart.capture(coupler)
            estimate = [
                first_estimate(domain, data)
                for domain, data in zip(domains, self.predictor, strict=True)
            ]
        is_predictor = all(e is p for e, p in zip(estimate, self.predictor, strict=True))
        rows: list[dict[str, Any]] = []
        while True:
            imposed = estimate
            if rows:
                with self.phase_seconds.phase("state_restore"):
                    start.restore(coupler)
            results = self._iterate(imposed)
            estimate = [domain.boundary_data for domain in domains]
            rows.append(self._residual_row(len(rows) + 1, estimate, imposed))
            if rows[-1]["converged"] or len(rows) == coupler.config.max_coupling_iterations:
                break
        self._accept(rows[-1], estimate, imposed)
        with self.phase_seconds.phase("accepted_output"):
            for domain in domains:
                domain.fvm_solver.write_step_output()
        self._log(rows)
        seconds = self.phase_seconds
        return IntervalSolution(
            results,
            iterations={
                "iterations": len(rows),
                "converged": rows[-1]["converged"],
                "first_estimate": "vpm_predictor" if is_predictor else "previous_correction",
                "residuals": rows,
                "phase_seconds": seconds,
            },
            fvm_seconds=seconds["accepted_output"],
            transfer_seconds=seconds["state_capture"] + seconds["state_restore"],
        )

    def _iterate(self, estimate: Sequence[BoundaryData]) -> list[TransferResult | None]:
        """Solve the interval once with an estimate of the boundary data (collective)."""
        for domain, data in zip(self.coupler.domains, estimate, strict=True):
            domain.advance_fvm(data)
        results = self.coupler.transfer_vorticity()
        with self.phase_seconds.phase("boundary_refresh"):
            for domain in self.coupler.domains:
                domain.renew_boundary_data()
        return results

    def _residual_row(
        self, iteration: int, updated: Sequence[BoundaryData], estimate: Sequence[BoundaryData]
    ) -> dict[str, Any]:
        """Return the residuals of an iteration on every rank (collective).

        A one-domain run has its residuals at the top level, several domains
        below ``domains``; ``scaled_residual`` and ``converged`` cover all.
        """
        coupler = self.coupler
        row = None
        with collective_phase(coupler.comm, "coupling-iteration residuals"):
            if coupler.is_root:
                records = {
                    domain.name: boundary_residuals(domain, new, old, tolerances)
                    for domain, new, old, tolerances in zip(
                        coupler.domains, updated, estimate, self.tolerances, strict=True
                    )
                }
                row = {
                    "iteration": iteration,
                    "scaled_residual": max(
                        record["scaled_residual"] for record in records.values()
                    ),
                    "converged": all(record["converged"] for record in records.values()),
                    **domain_records(records),
                }
        return coupler.broadcast(row)

    def _accept(
        self,
        row: dict[str, Any],
        updated: Sequence[BoundaryData],
        imposed: Sequence[BoundaryData],
    ) -> None:
        """Keep the corrections of a converged interval, or stop or go on without convergence."""
        coupler = self.coupler
        converged = row["converged"]
        if not converged and coupler.config.stop_on_unconverged_coupling:
            with collective_phase(coupler.comm, "coupling iterations"):
                if coupler.is_root:
                    raise RuntimeError(self._unconverged_message(row))
        for domain, accepted, first, taken in zip(
            coupler.domains, updated, self.predictor, imposed, strict=True
        ):
            if converged:
                domain.previous_correction = domain.correction
                domain.correction = BoundaryCorrection(accepted - first, coupler.vpm_time_step_size)
            else:
                domain.previous_correction = domain.correction = None
                # The FVM ended the interval on the data it took; the next one starts from them.
                domain.boundary_data = taken

    def _domain_records(self, row: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Return the residual record of each domain, by name."""
        domains = self.coupler.domains
        if len(domains) == 1:
            return {domains[0].name: row}
        return row["domains"]

    def _log(self, rows: list[dict[str, Any]]) -> None:
        """Log the number of iterations and the last residuals of every domain."""
        if not self.coupler.is_root:
            return
        converged = rows[-1]["converged"]
        records = self._domain_records(rows[-1])
        for name, record in records.items():
            logger.log(
                logging.INFO if converged else logging.WARNING,
                "coupler  coupling iterations%s | iterations=%d | converged=%s | "
                "normal velocity=%.3e | normal gradient=%.3e",
                "" if len(records) == 1 else f", {name}",
                len(rows),
                converged,
                record["normal_velocity_residual"],
                record["normal_gradient_residual"],
            )

    def _unconverged_message(self, row: dict[str, Any]) -> str:
        """Return the stop message for the domain furthest from its tolerances."""
        coupler = self.coupler
        records = self._domain_records(row)
        name = max(records, key=lambda item: records[item]["scaled_residual"])
        record = records[name]
        velocity_tolerance, gradient_tolerance = self.tolerances[list(records).index(name)]
        where = "" if len(records) == 1 else f" in the FVM domain {name!r}"
        return (
            f"the coupling iterations did not converge in {row['iteration']} iterations at "
            f"t = {coupler.coupling_time(coupler.step + 1):.6g} s{where}: normal-velocity residual "
            f"{record['normal_velocity_residual']:.3e} m/s (tolerance {velocity_tolerance:.3e}), "
            f"normal-gradient residual {record['normal_gradient_residual']:.3e} 1/s "
            f"(tolerance {gradient_tolerance:.3e})"
        )


__all__ = [
    "IntervalSolution",
    "boundary_residuals",
    "coupling_tolerances",
    "first_estimate",
    "solve_interval",
]
