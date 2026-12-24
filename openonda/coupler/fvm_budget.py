"""Check that the particles of a transfer hold the circulation of the FVM."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .transfer_lattice import TransferLattice
from .vortex_moments import strength_l1, vortex_moments

_NET_CIRCULATION_FRACTION = 0.05
"""Net FVM strength near a wall, as a fraction of its L1 norm, above which the ratio of the
emitted to the FVM strength is checked. The wall sheets of a body without lift nearly cancel;
the ratio of two such small totals follows the removal of weak strengths."""

_ROUND_OFF_FRACTION = 1.0e-6
"""Net FVM strength near a wall, as a fraction of its L1 norm, below which it is round-off."""


def _no_strength() -> np.ndarray:
    return np.zeros(3)


@dataclass(frozen=True)
class FVMBudget:
    """Strength of the transferred particles against the FVM vorticity they replace.

    The sums run over the fluid nodes of the replacement region, where the blending weight is
    one, in body coordinates. The FVM strengths are those before the removal of weak strengths,
    with the strength of the shell nodes moved into the fluid as for the particles.

    Attributes
    ----------
    fvm_total_vortex_strength, emitted_total_vortex_strength : numpy.ndarray
        Total strength in m^3/s of the FVM and of the transferred particles.
    fvm_linear_impulse, emitted_linear_impulse : numpy.ndarray
        Linear impulse in m^4/s.
    relative_error : float
        Norm of the difference of the total strengths over the L1 norm of the FVM strengths.
    wall_fvm_total_vortex_strength, wall_emitted_total_vortex_strength : numpy.ndarray
        Total strengths in m^3/s of the nodes next to walls.
    wall_circulation_ratio : float
        Emitted over FVM total strength next to walls, along the FVM total; one without walls
        or without net strength there.
    wall_fvm_vortex_strength_l1 : float
        L1 norm in m^3/s of the FVM strengths next to walls.
    """

    fvm_total_vortex_strength: np.ndarray
    emitted_total_vortex_strength: np.ndarray
    fvm_linear_impulse: np.ndarray
    emitted_linear_impulse: np.ndarray
    relative_error: float
    wall_fvm_total_vortex_strength: np.ndarray = field(default_factory=_no_strength)
    wall_emitted_total_vortex_strength: np.ndarray = field(default_factory=_no_strength)
    wall_circulation_ratio: float = 1.0
    wall_fvm_vortex_strength_l1: float = 0.0


def fvm_budget(
    lattice: TransferLattice, fvm_strength: np.ndarray, emitted_strength: np.ndarray
) -> FVMBudget:
    """Return the budget of a transfer.

    Parameters
    ----------
    lattice : TransferLattice
        Transfer lattice.
    fvm_strength : numpy.ndarray
        FVM strengths in m^3/s of the lattice cubes, zero deep in the solid, shape ``(n, 3)``.
    emitted_strength : numpy.ndarray
        Strengths in m^3/s of the transferred particles on their nodes, zero elsewhere.
    """
    target, _, _ = lattice.move_shell_strength(fvm_strength)
    region = (lattice.blending_weight >= 1.0) & lattice.in_fluid
    fvm = vortex_moments(lattice.positions[region], target[region])
    emitted = vortex_moments(lattice.positions[region], emitted_strength[region])
    difference = emitted.total_vortex_strength - fvm.total_vortex_strength
    l1 = strength_l1(target[region])
    wall_entries = {}
    if lattice.near_wall is not None:
        near = region & lattice.near_wall
        wall_entries = _wall_entries(target[near], emitted_strength[near])
    return FVMBudget(
        fvm_total_vortex_strength=fvm.total_vortex_strength,
        emitted_total_vortex_strength=emitted.total_vortex_strength,
        fvm_linear_impulse=fvm.linear_impulse,
        emitted_linear_impulse=emitted.linear_impulse,
        relative_error=float(np.linalg.norm(difference)) / l1 if l1 > 0.0 else 0.0,
        **wall_entries,
    )


def _wall_entries(fvm_strength: np.ndarray, emitted_strength: np.ndarray) -> dict:
    """Return the entries of :class:`FVMBudget` on the nodes next to walls."""
    fvm, emitted = fvm_strength.sum(axis=0), emitted_strength.sum(axis=0)
    l1 = strength_l1(fvm_strength)
    squared = float(fvm @ fvm)
    ratio = 1.0
    if squared > (_ROUND_OFF_FRACTION * l1) ** 2:
        ratio = float(emitted @ fvm) / squared
    return {
        "wall_fvm_total_vortex_strength": fvm,
        "wall_emitted_total_vortex_strength": emitted,
        "wall_circulation_ratio": ratio,
        "wall_fvm_vortex_strength_l1": l1,
    }


def check_fvm_budget(
    budget: FVMBudget,
    *,
    relative_limit: float | None,
    wall_ratio_bounds: tuple[float, float] | None,
) -> None:
    """Raise if a transfer loses the FVM circulation.

    Parameters
    ----------
    budget : FVMBudget
        Budget of the transfer.
    relative_limit : float or None
        Largest ``relative_error``; ``None`` disables the check.
    wall_ratio_bounds : tuple[float, float] or None
        Bounds of the circulation ratio next to walls that carry a net circulation; ``None``
        disables the check. The bound circulation of a lifting body is far smaller than the L1
        norm of its wall sheets, so the first check alone cannot see it lost.

    Raises
    ------
    RuntimeError
        If the budget exceeds a limit.
    """
    ratio = budget.wall_circulation_ratio
    if relative_limit is not None and not budget.relative_error <= relative_limit:
        raise RuntimeError(
            "the vorticity transfer does not hold the FVM circulation of the replacement "
            f"region: total-strength error {budget.relative_error:.3e} of the FVM L1 norm, "
            f"limit {relative_limit:.3e}; near-wall circulation ratio {ratio:.4f}"
        )
    if wall_ratio_bounds is None:
        return
    lower, upper = wall_ratio_bounds
    net = float(np.linalg.norm(budget.wall_fvm_total_vortex_strength))
    l1 = budget.wall_fvm_vortex_strength_l1
    if net > _NET_CIRCULATION_FRACTION * l1 and not lower <= ratio <= upper:
        raise RuntimeError(
            "the vorticity transfer does not hold the FVM circulation next to the wall: "
            f"near-wall circulation ratio {ratio:.4f}, bounds [{lower:g}, {upper:g}]; net "
            f"near-wall FVM circulation {net:.3e} of L1 {l1:.3e} m^3/s"
        )


__all__ = ["FVMBudget", "check_fvm_budget", "fvm_budget"]
