"""Record and log of one vorticity transfer, and the strength balance of the particle set."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from typing import TYPE_CHECKING

import numpy as np

from openonda.core import log_style

from .reporting import format_coupler_log

if TYPE_CHECKING:
    from .config import CouplerConfig

logger = logging.getLogger("openonda.coupler")


@dataclass(frozen=True, kw_only=True)
class TransferResult:
    """Particle counts, removed strength and conservation of one vorticity transfer.

    Its fields are the ``transfer`` entries of ``coupler_diagnostics.jsonl``. Strengths are in
    m^3/s, linear impulse in m^4/s, angular impulse in m^5/s; ``l1`` is a sum of magnitudes and
    ``net`` a vector sum in the axes of the particle frame.

    ``n_particles_before`` and ``n_particles_after`` count the whole set.
    ``n_particles_retained`` and ``preserved_outer_particles`` stay as they are, and
    ``n_particles_removed`` leave the set. ``n_particles_blended`` and
    ``transfer_input_particles`` lie in the remeshing region. ``n_particles_injected``,
    ``mapped_target_nodes`` and ``transfer_output_particles`` are put on the lattice nodes.
    ``coalesced_outer_particles`` join a new particle on their node.
    ``excluded_solid_target_nodes`` is the number of lattice nodes in the solid.

    ``injected_*`` and ``mapped_target_*`` belong to the new particles, ``replaced_*`` to those
    removed, ``particle_set_*`` to the whole set after the transfer and
    ``input_vortex_strength_l1`` to it before. ``state_change_vortex_strength_net`` is the
    change of the whole set, ``fringe_removed_vortex_strength`` what the outflow fringe has
    removed since the start, and ``particle_set_net_strength_fraction`` the change of the
    balance of :class:`ParticleSetBalance`. ``excluded_solid_vortex_strength_l1`` is the FVM
    strength deep in the solid; ``solid_particle_vortex_strength_l1`` that of the particles
    found inside walls, which are dropped.

    ``removed_*`` is what the threshold took from the nodes, and
    ``dropped_particle_vortex_strength_fraction`` the fraction lost where the particles must
    keep their strength. ``transfer_cfl`` is the free-stream travel in one interval over the
    extension of the remeshing region.

    ``transfer_raw_*_error`` is the error of a moment before the correction,
    ``transfer_applied_*_correction`` the change by it, ``transfer_*_error`` and
    ``transfer_conservation_error`` what remains in storage precision, and
    ``transfer_*_tolerance`` the largest accepted error.
    ``transfer_applied_particle_strength_fraction`` is the changed fraction of the strength.
    ``moment_fallback_*`` belong to the fluid regions that could not take a correction.

    ``fvm_budget_*`` are the entries of :class:`~openonda.coupler.fvm_budget.FVMBudget`, in body
    axes. ``relocated_shell_*`` moved from inside a wall into the fluid, and
    ``dropped_shell_*`` had no fluid node in reach.
    """

    n_particles_before: int
    n_particles_retained: int
    n_particles_removed: int
    n_particles_blended: int
    n_particles_injected: int
    n_particles_after: int
    injected_vortex_strength_l1: float
    injected_vortex_strength_net: np.ndarray
    replaced_vortex_strength_l1: float
    replaced_vortex_strength_net: np.ndarray
    state_change_vortex_strength_net: np.ndarray
    particle_set_vortex_strength_net: np.ndarray
    particle_set_vortex_strength_l1: float
    input_vortex_strength_l1: float
    fringe_removed_vortex_strength: np.ndarray
    particle_set_net_strength_fraction: float = 0.0
    blending_enabled: bool
    mapped_target_nodes: int
    excluded_solid_target_nodes: int
    excluded_solid_vortex_strength_l1: float
    mapped_target_vortex_strength_l1: float
    mapped_target_vortex_strength_net: np.ndarray
    maximum_mapped_vortex_strength: float
    transfer_input_particles: int
    transfer_output_particles: int
    preserved_outer_particles: int
    coalesced_outer_particles: int
    removed_lattice_nodes: int
    removed_vortex_strength_l1: float
    removed_vortex_strength_fraction: float
    dropped_particle_vortex_strength_fraction: float
    transfer_cfl: float
    transfer_raw_vortex_strength_error: float
    transfer_applied_vortex_strength_correction: float
    transfer_conservation_error: float
    transfer_vortex_strength_tolerance: float
    transfer_raw_linear_impulse_error: float
    transfer_applied_linear_impulse_correction: float
    transfer_linear_impulse_error: float
    transfer_linear_impulse_tolerance: float
    transfer_raw_angular_impulse_error: float
    transfer_applied_angular_impulse_correction: float
    transfer_angular_impulse_error: float
    transfer_applied_particle_strength_fraction: float
    fvm_budget_total_vortex_strength: np.ndarray
    fvm_budget_emitted_total_vortex_strength: np.ndarray
    fvm_budget_linear_impulse: np.ndarray
    fvm_budget_emitted_linear_impulse: np.ndarray
    fvm_budget_relative_error: float
    fvm_budget_wall_total_vortex_strength: np.ndarray
    fvm_budget_wall_emitted_total_vortex_strength: np.ndarray
    fvm_budget_wall_circulation_ratio: float
    relocated_shell_vortex_strength_l1: float
    dropped_shell_vortex_strength_l1: float
    solid_particle_vortex_strength_l1: float
    moment_fallback_component_count: int
    moment_fallback_vortex_strength_l1: float


def transfer_log_event(step: int, result: TransferResult) -> log_style.Event:
    """Return the log entry of a transfer, whose rows are formatted only if it is written."""
    return log_style.Event("vorticity transfer", lambda: _transfer_log_rows(step, result))


def _transfer_log_rows(step: int, result: TransferResult) -> tuple[log_style.Row, ...]:
    """Return the log rows of the transfer of a coupling step."""

    def count(label: str, value: int) -> log_style.Row:
        return (label, f"{value:,}")

    def strength(label: str, value: float) -> log_style.Row:
        return (label, f"{value:.3e}", "m^3/s")

    def number(label: str, value: float) -> log_style.Row:
        return (label, f"{value:.3e}")

    def percentage(label: str, value: float) -> log_style.Row:
        return (label, f"{100.0 * value:.3f}", "%")

    net_change = float(np.linalg.norm(result.state_change_vortex_strength_net))
    return (
        ("coupling step", step),
        ("blending", "on" if result.blending_enabled else "off"),
        count("particles, before", result.n_particles_before),
        count("particles, removed", result.n_particles_removed),
        count("particles, blended", result.n_particles_blended),
        count("particles, injected", result.n_particles_injected),
        count("particles, after", result.n_particles_after),
        count("outer wake, kept", result.preserved_outer_particles),
        count("outer wake, merged at lattice nodes", result.coalesced_outer_particles),
        count("lattice nodes, removed", result.removed_lattice_nodes),
        percentage("removed strength, fraction", result.removed_vortex_strength_fraction),
        strength("solid strength, excluded l1", result.excluded_solid_vortex_strength_l1),
        strength("shell strength moved to fluid, l1", result.relocated_shell_vortex_strength_l1),
        strength("particles in the solid, dropped l1", result.solid_particle_vortex_strength_l1),
        number("fvm circulation budget, error", result.fvm_budget_relative_error),
        ("near-wall circulation ratio", f"{result.fvm_budget_wall_circulation_ratio:.4f}"),
        number("particle-set net strength, of L1", result.particle_set_net_strength_fraction),
        strength("vortex strength replaced, l1", result.replaced_vortex_strength_l1),
        strength("vortex strength injected, l1", result.injected_vortex_strength_l1),
        strength("vortex strength, largest particle", result.maximum_mapped_vortex_strength),
        strength("vortex strength, net change", net_change),
        ("transfer CFL, U dt / L_remesh", f"{result.transfer_cfl:.3f}"),
        number(
            "moment correction, total strength before", result.transfer_raw_vortex_strength_error
        ),
        number(
            "moment correction, total strength applied",
            result.transfer_applied_vortex_strength_correction,
        ),
        number("moment correction, total strength after", result.transfer_conservation_error),
        number(
            "moment correction, total strength tolerance",
            result.transfer_vortex_strength_tolerance,
        ),
        number(
            "moment correction, linear impulse before", result.transfer_raw_linear_impulse_error
        ),
        number(
            "moment correction, linear impulse applied",
            result.transfer_applied_linear_impulse_correction,
        ),
        number("moment correction, linear impulse after", result.transfer_linear_impulse_error),
        number(
            "moment correction, linear impulse tolerance",
            result.transfer_linear_impulse_tolerance,
        ),
        percentage(
            "moment correction, strength fraction",
            result.transfer_applied_particle_strength_fraction,
        ),
    )


class ParticleSetBalance:
    """Change of the strength balance of the whole particle set since the first transfer.

    The balance is the net strength of the particles plus the strength that the outflow
    fringe has removed. The strengths of a complete vorticity field in three dimensions sum to
    zero, so the balance changes only through an unresolved transfer or particle step.

    Parameters
    ----------
    config : CouplerConfig
        Settings with ``particle_net_strength_warning`` and ``particle_net_strength_limit``,
        and the interval in coupling steps of a repeated warning.
    """

    def __init__(self, config: CouplerConfig) -> None:
        self._warning = config.particle_net_strength_warning
        self._limit = config.particle_net_strength_limit
        self._diagnostic_interval = config.transfer_diagnostic_interval_steps
        self._first: np.ndarray | None = None
        self._is_above_warning = False

    def update(self, result: TransferResult, step: int) -> TransferResult:
        """Return the result with its ``particle_set_net_strength_fraction``.

        Parameters
        ----------
        result : TransferResult
            Last transfer of the interval, so that its particle set follows the transfers of
            all FVM domains.
        step : int
            Coupling step.

        Raises
        ------
        RuntimeError
            If the change exceeds ``particle_net_strength_limit``.
        """
        balance = result.particle_set_vortex_strength_net + result.fringe_removed_vortex_strength
        if self._first is None:
            self._first = balance
        change = float(np.linalg.norm(balance - self._first))
        l1 = result.particle_set_vortex_strength_l1
        fraction = change / l1 if l1 > 0.0 else 0.0
        if self._limit is not None and fraction > self._limit:
            raise RuntimeError(
                "the particle-set strength balance (net strength plus the strength removed "
                f"by the outflow fringe) changed by {fraction:.3e} of the particle L1 norm "
                f"since the first transfer, above the limit {self._limit:.3e}"
            )
        was_above_warning = self._is_above_warning
        self._is_above_warning = self._warning is not None and fraction > self._warning
        is_due = not was_above_warning or step % self._diagnostic_interval == 0
        if self._is_above_warning and is_due:
            logger.warning(
                format_coupler_log(
                    "particle-set net strength",
                    ("coupling step", step),
                    ("balance change, of L1", f"{fraction:.3e}"),
                    ("warning above", f"{self._warning:.3e}"),
                )
            )
        return replace(result, particle_set_net_strength_fraction=fraction)


__all__ = ["ParticleSetBalance", "TransferResult", "transfer_log_event"]
