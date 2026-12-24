"""Replacement of the particles of the particle solver by those of one vorticity transfer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .frame import MeshFrame, box_corners
from .fvm_budget import check_fvm_budget
from .geometry import SolidBoundary
from .lattice_transfer import LatticeTransferResult, fraction_of, transfer_on_lattice
from .transfer_lattice import TransferLattice
from .transfer_result import TransferResult
from .vortex_moments import VortexMoments, strength_l1, vortex_moments

if TYPE_CHECKING:
    from openonda.vpm import VPMSolver
    from openonda.vpm.particles.container import Particles

    from .config import CouplerConfig

_DROPPED_FRACTION_LIMIT = 1.0e-12
"""Largest fraction of the particle strength that nodes of zero blending weight may lose. They
keep it bit for bit. The total strength does not show such a loss, since that of a wake which
leaves the FVM domain sums to about zero."""

_CONSERVATION_ROUND_OFF = 32.0
"""Largest accepted moment error, in units of the storage round-off of the strength."""

_CORE_ROUND_OFF = 64.0
"""Largest relative deviation of a core radius or volume, in units of storage round-off."""


@dataclass(frozen=True)
class _StoredParticles:
    """Transferred particles in the precision of the particle solver, and their moments."""

    position: np.ndarray
    vortex_strength: np.ndarray
    moments: VortexMoments
    vortex_strength_l1: float
    correction_fraction: float
    """Fraction of the strength changed by the moment correction and by the storage."""
    strength_tolerance: float
    """Largest accepted error in m^3/s of the total strength."""
    impulse_tolerance: float
    """Largest accepted error in m^4/s of the linear impulse."""


def _rows_near_lattice(
    position: np.ndarray, lattice: TransferLattice, frame: MeshFrame
) -> np.ndarray:
    """Return the rows of the particles in the frame bounds of the lattice of a moving mesh.

    The bounds are one spacing wider than the lattice. They hold all particles that a transfer
    changes: those of the remeshing region and those that join a node of its M4' support.
    """
    box = lattice.box
    lower, upper = box.positions(np.full(3, -1)), box.positions(np.array(box.shape))
    corners = frame.from_body(box_corners(np.column_stack((lower, upper)).ravel()))
    inside = (position >= corners.min(axis=0)) & (position <= corners.max(axis=0))
    return np.flatnonzero(np.all(inside, axis=1))


def _store(
    result: LatticeTransferResult,
    lattice: TransferLattice,
    dtype: np.dtype,
    strength_threshold: float,
) -> _StoredParticles:
    """Return the transferred particles in storage precision and check their moments.

    Raises
    ------
    RuntimeError
        If the total strength or the linear impulse is not conserved to round-off.
    """
    position, strength = result.position.astype(dtype), result.vortex_strength.astype(dtype)
    position_f64, strength_f64 = position.astype(np.float64), strength.astype(np.float64)
    moments = vortex_moments(position_f64, strength_f64)
    # Strengths below the threshold are not resolved. They keep a field of round-off, as that
    # of a uniform stream, from tightening the check.
    scale = max(result.reference_l1, strength_threshold)
    distance = float(np.linalg.norm(position_f64, axis=1).max(initial=lattice.box.spacing))
    strength_tolerance = _CONSERVATION_ROUND_OFF * float(np.finfo(dtype).eps) * scale
    impulse_tolerance = strength_tolerance * distance
    strength_error, impulse_error, _ = (result.moments - moments).norms()
    for name, error, tolerance in (
        ("total strength", strength_error, strength_tolerance),
        ("linear impulse", impulse_error, impulse_tolerance),
    ):
        if not error <= tolerance:
            raise RuntimeError(
                f"the vorticity transfer does not conserve the {name} in storage precision: "
                f"error={error:.6e}, tolerance={tolerance:.6e}"
            )
    storage_change = strength_l1(strength_f64 - result.vortex_strength)
    return _StoredParticles(
        position=position,
        vortex_strength=strength,
        moments=moments,
        vortex_strength_l1=strength_l1(strength_f64),
        correction_fraction=result.correction_fraction
        + fraction_of(storage_change, result.reference_l1),
        strength_tolerance=strength_tolerance,
        impulse_tolerance=impulse_tolerance,
    )


def _check_transfer(
    result: LatticeTransferResult, correction_fraction: float, config: CouplerConfig
) -> None:
    """Raise if a transfer loses particle strength or circulation, or corrects too much."""
    if not result.dropped_particle_fraction <= _DROPPED_FRACTION_LIMIT:
        raise RuntimeError(
            "the vorticity transfer loses particle strength where the blending weight is zero: "
            f"{result.dropped_particle_fraction:.3e} of its L1 norm there, limit "
            f"{_DROPPED_FRACTION_LIMIT:.0e}"
        )
    check_fvm_budget(
        result.budget,
        relative_limit=config.circulation_budget_limit,
        wall_ratio_bounds=config.wall_circulation_ratio_bounds,
    )
    if not correction_fraction <= config.max_moment_correction_fraction:
        raise RuntimeError(
            "the moment correction of the vorticity transfer exceeds its limit: "
            f"fraction={correction_fraction:.6e}, "
            f"limit={config.max_moment_correction_fraction:.6e}"
        )


def _check_uniform(name: str, stored: np.ndarray, value: float) -> None:
    """Raise unless every kept particle has the core radius or volume of the lattice.

    The diffusion on a grid needs one value for the whole particle set.
    """
    if not len(stored):
        return
    expected = float(np.asarray(value, dtype=stored.dtype))
    deviation = float(np.max(np.abs(stored.astype(np.float64) - expected))) / expected
    if deviation > _CORE_ROUND_OFF * float(np.finfo(stored.dtype).eps):
        raise RuntimeError(
            f"the {name} of the kept outer-wake particles differs from the transfer lattice "
            f"value by up to {deviation:.3e} (relative); the vorticity transfer needs one GBD "
            "particle set"
        )


def _replace_particles(
    vpm: VPMSolver,
    kept: np.ndarray,
    position: np.ndarray,
    vortex_strength: np.ndarray,
    *,
    core_radius: float,
    particle_volume: float,
    kinematic_viscosity: float,
) -> None:
    """Give the particle solver the kept particles and, before them, the new ones.

    The kept particles keep their eddy viscosity, group and zone; the new ones start with
    zeros. ``kept`` holds the rows of the kept particles in the present set.
    """
    particles: Particles = vpm.particles
    count, dtype = len(position), position.dtype
    _check_uniform("core radius", particles.core_radius_cpu().reshape(-1)[kept], core_radius)
    _check_uniform(
        "particle volume", particles.particle_volume_cpu().reshape(-1)[kept], particle_volume
    )

    def carried(values: np.ndarray, carried_dtype: type | np.dtype) -> np.ndarray:
        result = np.zeros(count, dtype=carried_dtype)
        result[count - len(kept) :] = values.reshape(-1)[kept]
        return result

    vpm.replace_vortex_particles(
        position=position,
        velocity=np.zeros((count, 3), dtype=dtype),
        vortex_strength=vortex_strength,
        core_radius=np.full(count, core_radius, dtype=dtype),
        particle_volume=np.full(count, particle_volume, dtype=dtype),
        kinematic_viscosity=np.full(count, kinematic_viscosity, dtype=dtype),
        eddy_viscosity=carried(particles.eddy_viscosity_cpu(), dtype),
        group_id=carried(particles.group_id_cpu(), np.int32),
        zone_id=carried(particles.zone_id_cpu(), np.int32),
    )


def transfer_vorticity_to_particles(
    vpm: VPMSolver,
    lattice: TransferLattice,
    fvm_strength: np.ndarray,
    config: CouplerConfig,
    *,
    walls: SolidBoundary | None,
    frame: MeshFrame,
    replacement_threshold: float,
    surface_threshold: float,
    core_radius: float,
    kinematic_viscosity: float,
    courant_number: float,
) -> TransferResult:
    """Replace the particles of the remeshing region by the FVM vorticity.

    The new particle set is complete and checked before the particle solver receives it, so a
    failed check leaves the particles as they were.

    Parameters
    ----------
    vpm : VPMSolver
        Particle solver with diffusion on a grid.
    lattice : TransferLattice
        Transfer lattice in body coordinates.
    fvm_strength : numpy.ndarray
        FVM strength in m^3/s of each lattice cube in body axes, shape ``(n, 3)``.
    config : CouplerConfig
        Settings with the limits of the moment correction and of the FVM budget.
    walls : SolidBoundary or None
        Walls in body coordinates. Particles inside them are dropped.
    frame : MeshFrame
        Body coordinates seen from the particle frame.
    replacement_threshold, surface_threshold : float
        Strength thresholds in m^3/s, see :func:`transfer_on_lattice`.
    core_radius : float
        Core radius in m of the particle set.
    kinematic_viscosity : float
        Kinematic viscosity in m^2/s of the particles.
    courant_number : float
        Free-stream travel in one coupling interval over the extension of the remeshing region.

    Raises
    ------
    RuntimeError
        If the transfer does not conserve strength and impulse, exceeds a limit of
        ``config``, or yields more particles than the solver can hold.
    """
    if courant_number > 1.0:
        raise RuntimeError(
            f"the free stream carries particles {courant_number:.3g} remeshing-region "
            "extensions in one coupling interval (transfer CFL U dt / L_remesh above 1); "
            "particles would leave the remeshing region between two transfers"
        )
    particles = vpm.particles
    stored_position = particles.position_cpu().reshape(-1, 3)
    stored_strength = particles.vortex_strength_cpu().reshape(-1, 3)
    strength_before = stored_strength.astype(np.float64)
    # A moving mesh reads the particles near its lattice only, in body coordinates.
    rows = np.arange(len(stored_position))
    position, strength = stored_position, strength_before
    if frame.moves:
        rows = _rows_near_lattice(stored_position, lattice, frame)
        position = frame.to_body(stored_position[rows])
        strength = frame.vectors_to_body(strength_before[rows])
    position_f64 = position.astype(np.float64)
    in_solid = np.zeros(len(rows), dtype=bool)
    if walls is not None:
        in_solid = walls.contains(position_f64, include_boundary=False)
    result = transfer_on_lattice(
        position_f64,
        strength,
        lattice,
        fvm_strength,
        in_solid=in_solid,
        position_dtype=position.dtype,
        replacement_threshold=replacement_threshold,
        surface_threshold=surface_threshold,
    )
    dtype = np.dtype(vpm.np_dtype)
    new = _store(result, lattice, dtype, replacement_threshold)
    _check_transfer(result, new.correction_fraction, config)

    is_kept = np.ones(len(stored_position), dtype=bool)
    is_kept[rows] = False
    is_kept[rows[result.kept_rows]] = True
    kept = np.flatnonzero(is_kept)
    new_position, new_strength = new.position, new.vortex_strength
    injected_net = new.moments.total_vortex_strength
    if frame.moves:
        new_position = frame.from_body(new_position).astype(dtype)
        new_strength = frame.vectors_from_body(new_strength).astype(dtype)
        injected_net = frame.vectors_from_body(injected_net[None])[0]
    n_after = len(new_position) + len(kept)
    if n_after > particles.capacity:
        raise RuntimeError(
            f"the vorticity transfer produced {n_after:,} particles, exceeding "
            f"the VPM capacity {particles.capacity:,}"
        )
    strength_after = np.concatenate((new_strength, stored_strength[kept]))
    _replace_particles(
        vpm,
        kept,
        np.concatenate((new_position, stored_position[kept])),
        strength_after,
        core_radius=core_radius,
        particle_volume=lattice.particle_volume,
        kinematic_viscosity=kinematic_viscosity,
    )
    return TransferResult(
        **_count_entries(result, lattice, len(is_kept), len(kept)),
        **_strength_entries(strength_before, is_kept, strength_after.astype(np.float64)),
        **_conservation_entries(result, new),
        **_budget_entries(result),
        injected_vortex_strength_l1=new.vortex_strength_l1,
        injected_vortex_strength_net=injected_net,
        mapped_target_vortex_strength_l1=new.vortex_strength_l1,
        mapped_target_vortex_strength_net=injected_net,
        fringe_removed_vortex_strength=np.array(
            vpm.stabilization.outflow_fringe_vortex_strength_removed, dtype=np.float64
        ),
        transfer_cfl=courant_number,
    )


def _count_entries(
    result: LatticeTransferResult, lattice: TransferLattice, n_before: int, n_kept: int
) -> dict[str, int | bool]:
    """Return the counts of :class:`TransferResult`."""
    n_new = len(result.position)
    weight = lattice.blending_weight
    return {
        "n_particles_before": n_before,
        "n_particles_retained": n_kept,
        "n_particles_removed": n_before - n_kept,
        "n_particles_blended": result.remeshed_count,
        "n_particles_injected": n_new,
        "n_particles_after": n_new + n_kept,
        "blending_enabled": bool(np.any((weight > 0.0) & (weight < 1.0))),
        "mapped_target_nodes": n_new,
        "excluded_solid_target_nodes": int(np.count_nonzero(lattice.in_solid)),
        "transfer_input_particles": result.remeshed_count,
        "transfer_output_particles": n_new,
        "preserved_outer_particles": n_kept,
        "coalesced_outer_particles": result.merged_count,
        "removed_lattice_nodes": result.removed_node_count,
        "moment_fallback_component_count": result.uncorrected_region_count,
    }


def _strength_entries(
    before: np.ndarray, is_kept: np.ndarray, after: np.ndarray
) -> dict[str, float | np.ndarray]:
    """Return the entries on the whole particle set before and after the transfer."""
    replaced = before[~is_kept]
    net = after.sum(axis=0)
    return {
        "replaced_vortex_strength_l1": strength_l1(replaced),
        "replaced_vortex_strength_net": replaced.sum(axis=0),
        "state_change_vortex_strength_net": net - before.sum(axis=0),
        "particle_set_vortex_strength_net": net,
        "particle_set_vortex_strength_l1": strength_l1(after),
        "input_vortex_strength_l1": strength_l1(before),
        "maximum_mapped_vortex_strength": float(np.linalg.norm(after, axis=1).max(initial=0.0)),
    }


def _conservation_entries(result: LatticeTransferResult, new: _StoredParticles) -> dict[str, float]:
    """Return the entries on the moment correction, with the three moments of each stage."""
    raw = (result.moments - result.uncorrected_moments).norms()
    applied = (result.uncorrected_moments - new.moments).norms()
    remaining = (result.moments - new.moments).norms()
    return {
        "transfer_raw_vortex_strength_error": raw[0],
        "transfer_applied_vortex_strength_correction": applied[0],
        "transfer_conservation_error": remaining[0],
        "transfer_vortex_strength_tolerance": new.strength_tolerance,
        "transfer_raw_linear_impulse_error": raw[1],
        "transfer_applied_linear_impulse_correction": applied[1],
        "transfer_linear_impulse_error": remaining[1],
        "transfer_linear_impulse_tolerance": new.impulse_tolerance,
        "transfer_raw_angular_impulse_error": raw[2],
        "transfer_applied_angular_impulse_correction": applied[2],
        "transfer_angular_impulse_error": remaining[2],
        "transfer_applied_particle_strength_fraction": new.correction_fraction,
    }


def _budget_entries(result: LatticeTransferResult) -> dict[str, float | np.ndarray]:
    """Return the entries on removed strength and on the FVM budget."""
    budget = result.budget
    return {
        "removed_vortex_strength_l1": result.removed_l1,
        "removed_vortex_strength_fraction": result.removed_fraction,
        "dropped_particle_vortex_strength_fraction": result.dropped_particle_fraction,
        "excluded_solid_vortex_strength_l1": result.excluded_fvm_l1,
        "solid_particle_vortex_strength_l1": result.solid_particle_l1,
        "moment_fallback_vortex_strength_l1": result.uncorrected_region_l1,
        "relocated_shell_vortex_strength_l1": result.relocated_shell_l1,
        "dropped_shell_vortex_strength_l1": result.dropped_shell_l1,
        "fvm_budget_total_vortex_strength": budget.fvm_total_vortex_strength,
        "fvm_budget_emitted_total_vortex_strength": budget.emitted_total_vortex_strength,
        "fvm_budget_linear_impulse": budget.fvm_linear_impulse,
        "fvm_budget_emitted_linear_impulse": budget.emitted_linear_impulse,
        "fvm_budget_relative_error": budget.relative_error,
        "fvm_budget_wall_total_vortex_strength": budget.wall_fvm_total_vortex_strength,
        "fvm_budget_wall_emitted_total_vortex_strength": budget.wall_emitted_total_vortex_strength,
        "fvm_budget_wall_circulation_ratio": budget.wall_circulation_ratio,
    }


__all__ = ["transfer_vorticity_to_particles"]
