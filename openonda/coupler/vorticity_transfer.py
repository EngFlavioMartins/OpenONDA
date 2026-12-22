"""Vorticity transfer: FVM vorticity replaces the particle vorticity inside the transfer region."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree  # type: ignore[missing-module-attribute]

from openonda.core import log_style
from openonda.core.parallel import collective_phase
from openonda.coupler.frame import MeshFrame
from openonda.coupler.geometry import SolidBoundary, TriangulatedWall
from openonda.coupler.interpolation import FVMVelocityInterpolator
from openonda.coupler.reporting import format_coupler_log
from openonda.coupler.transfer_lattice import (
    FVMBudget,
    LatticeTransferResult,
    TransferLattice,
    VortexMoments,
    build_transfer_lattice,
    check_dropped_particle_strength,
    check_fvm_budget,
    cross,
    transfer_on_lattice,
    vortex_moment_residual,
)

if TYPE_CHECKING:
    from openonda.coupler.domain import CoupledDomain
    from openonda.fvm import FVMSolver
    from openonda.vpm import VPMSolver
    from openonda.vpm.particles.container import Particles

logger = logging.getLogger("openonda.coupler")

_PARTICLE_REDUCTION_CHUNK_SIZE = 65_536
REMESHING_TRAVEL_FACTOR = 1.5
"""Remeshing-region extension over the free-stream travel of one coupling interval; it covers
particles faster than the free stream in the wake."""


def _smoothstep(values: np.ndarray | float, lower: float, upper: float) -> np.ndarray:
    """C1 Hermite ramp of the fluid weight next to the wall."""
    span = float(upper) - float(lower)
    if abs(span) < np.finfo(np.float64).tiny:
        return np.where(np.asarray(values, dtype=np.float64) >= upper, 1.0, 0.0)
    phase = np.clip((np.asarray(values, dtype=np.float64) - lower) / span, 0.0, 1.0)
    return phase * phase * (3.0 - 2.0 * phase)


def remeshing_extension_length(
    freestream_velocity: np.ndarray | list[float] | tuple[float, ...],
    coupling_time_step_size: float,
    particle_spacing: float,
) -> float:
    """Return the outward extension ``L_remesh`` of the remeshing region, in m.

    It holds the distance a particle travels in one coupling interval, times
    ``REMESHING_TRAVEL_FACTOR``, plus the two-spacing M4' support.
    """
    velocity = np.asarray(freestream_velocity, dtype=np.float64).reshape(3)
    dt = float(coupling_time_step_size)
    spacing = float(particle_spacing)
    if (
        not np.all(np.isfinite(velocity))
        or not np.isfinite(dt)
        or dt < 0.0
        or not np.isfinite(spacing)
        or spacing <= 0.0
    ):
        raise ValueError(
            "the free-stream velocity, coupling time step and particle spacing must be finite, "
            "with a non-negative time step and a positive spacing"
        )
    return REMESHING_TRAVEL_FACTOR * float(np.linalg.norm(velocity)) * dt + 2.0 * spacing


@dataclass(frozen=True)
class TransferResult:
    """Particle counts, weak-strength removal and conservation of one vorticity transfer.

    Strengths are in m^3/s, linear impulse in m^4/s, angular impulse in m^5/s and
    relative errors are dimensionless. The ``transfer_*`` fields describe the
    transfer-lattice particles: the raw mismatch before the moment correction,
    the applied correction and the remaining error of the total strength and
    impulse.
    """

    n_particles_before: int
    n_particles_retained: int
    n_particles_removed: int
    n_particles_blended: int
    n_particles_injected: int
    n_particles_after: int
    injected_vortex_strength_l1: float
    injected_vortex_strength_net: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    replaced_vortex_strength_l1: float = 0.0
    replaced_vortex_strength_net: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    state_change_vortex_strength_net: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    particle_set_vortex_strength_net: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    particle_set_vortex_strength_l1: float = 0.0
    input_vortex_strength_l1: float = 0.0
    fringe_removed_vortex_strength: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    particle_set_net_strength_fraction: float = 0.0
    blending_enabled: bool = False
    mapped_target_nodes: int = 0
    excluded_solid_target_nodes: int = 0
    excluded_solid_vortex_strength_l1: float = 0.0
    mapped_target_vortex_strength_l1: float = 0.0
    mapped_target_vortex_strength_net: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    maximum_mapped_vortex_strength: float = 0.0
    transfer_input_particles: int = 0
    transfer_output_particles: int = 0
    preserved_outer_particles: int = 0
    coalesced_outer_particles: int = 0
    removed_lattice_nodes: int = 0
    removed_vortex_strength_l1: float = 0.0
    removed_vortex_strength_fraction: float = 0.0
    dropped_particle_vortex_strength_fraction: float = 0.0
    transfer_cfl: float = 0.0
    transfer_raw_vortex_strength_error: float = 0.0
    transfer_applied_vortex_strength_correction: float = 0.0
    transfer_conservation_error: float = 0.0
    transfer_vortex_strength_tolerance: float = 0.0
    transfer_raw_linear_impulse_error: float = 0.0
    transfer_applied_linear_impulse_correction: float = 0.0
    transfer_linear_impulse_error: float = 0.0
    transfer_linear_impulse_tolerance: float = 0.0
    transfer_raw_angular_impulse_error: float = 0.0
    transfer_applied_angular_impulse_correction: float = 0.0
    transfer_angular_impulse_error: float = 0.0
    transfer_applied_particle_strength_fraction: float = 0.0
    fvm_budget_total_vortex_strength: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    fvm_budget_emitted_total_vortex_strength: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    fvm_budget_linear_impulse: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    fvm_budget_emitted_linear_impulse: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    fvm_budget_relative_error: float = 0.0
    fvm_budget_wall_total_vortex_strength: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    fvm_budget_wall_emitted_total_vortex_strength: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    fvm_budget_wall_circulation_ratio: float = 1.0
    relocated_shell_vortex_strength_l1: float = 0.0
    dropped_shell_vortex_strength_l1: float = 0.0
    solid_particle_vortex_strength_l1: float = 0.0
    tapered_vortex_strength_l1: float = 0.0
    moment_fallback_component_count: int = 0
    moment_fallback_vortex_strength_l1: float = 0.0


def _validate_particle_sources(
    position: np.ndarray,
    cell_volume: np.ndarray,
    vorticity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize and check the FVM cell arrays used by a vorticity transfer.

    Parameters
    ----------
    position : ndarray, shape (M, 3)
        FVM cell centres in metres.
    cell_volume : ndarray, shape (M,)
        Positive cell volumes in m^3.
    vorticity : ndarray, shape (M, 3)
        Cell-centred vorticity in 1/s.

    Returns
    -------
    tuple of ndarray
        Float64 position, volume, and vorticity arrays with the same leading
        length and contiguous-compatible reshape semantics.

    Raises
    ------
    ValueError
        If the three leading dimensions do not match.
    RuntimeError
        If any coordinate, volume, or vorticity value is non-finite, or if a
        cell volume is not strictly positive.
    """
    source_position = np.asarray(position, dtype=np.float64).reshape(-1, 3)
    volume = np.asarray(cell_volume, dtype=np.float64).reshape(-1)
    source_vorticity = np.asarray(vorticity, dtype=np.float64).reshape(-1, 3)
    if len(source_position) != len(volume) or len(source_position) != len(source_vorticity):
        raise ValueError("FVM position, volume, and vorticity counts must match")
    if not np.all(np.isfinite(source_position)):
        raise RuntimeError("FVM cell positions contain non-finite values")
    if not np.all(np.isfinite(volume)) or np.any(volume <= 0.0):
        raise RuntimeError("FVM cell volumes must be finite and positive")
    if not np.all(np.isfinite(source_vorticity)):
        raise RuntimeError("FVM cell vorticity contains non-finite values")
    return source_position, volume, source_vorticity


def _particle_state_snapshot(vpm, *, slot: str = "coupler-transfer"):
    """Capture every particle field needed to restore the particle state."""
    return vpm.capture_particle_snapshot(slot=slot)


def _restore_particle_state(vpm, snapshot) -> None:
    """Restore a particle state captured by :func:`_particle_state_snapshot`."""
    vpm.restore_particle_snapshot(snapshot)


@dataclass(frozen=True)
class _TransferParticleReductions:
    """Moments and norms of the transfer-lattice particles about to be written to the VPM."""

    transfer_moments: VortexMoments
    transfer_vortex_strength_l1: float
    cast_correction_l1: float
    transfer_position_scale: float


def _reduce_transfer_particles(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    reference_vortex_strength: np.ndarray,
) -> _TransferParticleReductions:
    """Reduce the transfer particles in storage precision, in chunks, without float64 copies."""
    applied_position = np.asarray(position)
    applied_strength = np.asarray(vortex_strength)
    reference_strength = np.asarray(reference_vortex_strength, dtype=np.float64).reshape(-1, 3)
    if applied_position.ndim != 2 or applied_position.shape[1:] != (3,):
        raise ValueError("applied particle position must have shape (N, 3)")
    if applied_strength.shape != applied_position.shape:
        raise ValueError("applied position and vortex strength must have one common shape")
    if reference_strength.shape != applied_strength.shape:
        raise ValueError("reference vortex strength must match the applied particle state")

    total = np.zeros(3, dtype=np.float64)
    linear_impulse = np.zeros(3, dtype=np.float64)
    angular_impulse = np.zeros(3, dtype=np.float64)
    transfer_l1 = 0.0
    cast_correction_l1 = 0.0
    position_scale = 0.0
    for start in range(0, len(applied_position), _PARTICLE_REDUCTION_CHUNK_SIZE):
        stop = min(start + _PARTICLE_REDUCTION_CHUNK_SIZE, len(applied_position))
        position_storage_chunk = applied_position[start:stop]
        if not np.all(np.isfinite(position_storage_chunk)):
            raise RuntimeError(
                "the vorticity transfer overflows the VPM position storage precision"
            )
        strength_chunk = applied_strength[start:stop].astype(np.float64, copy=False)
        if not np.all(np.isfinite(strength_chunk)):
            raise RuntimeError(
                "the vorticity transfer overflows the VPM strength storage precision"
            )
        transfer_position = position_storage_chunk.astype(np.float64, copy=False)
        position_cross_strength = cross(transfer_position, strength_chunk)
        total += strength_chunk.sum(axis=0, dtype=np.float64)
        linear_impulse += 0.5 * position_cross_strength.sum(axis=0, dtype=np.float64)
        angular_impulse += (1.0 / 3.0) * cross(
            transfer_position,
            position_cross_strength,
        ).sum(axis=0, dtype=np.float64)
        transfer_l1 += float(np.linalg.norm(strength_chunk, axis=1).sum(dtype=np.float64))
        cast_correction_l1 += float(
            np.linalg.norm(
                strength_chunk - reference_strength[start:stop],
                axis=1,
            ).sum(dtype=np.float64)
        )
        position_scale = max(
            position_scale,
            float(np.linalg.norm(transfer_position, axis=1).max(initial=0.0)),
        )

    return _TransferParticleReductions(
        transfer_moments=VortexMoments(
            total_vortex_strength=total,
            linear_impulse=linear_impulse,
            angular_impulse=angular_impulse,
        ),
        transfer_vortex_strength_l1=transfer_l1,
        cast_correction_l1=cast_correction_l1,
        transfer_position_scale=position_scale,
    )


def _particle_set_strength(vortex_strength: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Net strength, strength L1 norm and largest particle strength of a particle set, in m^3/s.

    The reduction runs chunk by chunk in float64 over the storage-precision strengths.
    """
    strength = np.asarray(vortex_strength)
    net = np.zeros(3, dtype=np.float64)
    l1 = 0.0
    maximum = 0.0
    for start in range(0, len(strength), _PARTICLE_REDUCTION_CHUNK_SIZE):
        chunk = strength[start : start + _PARTICLE_REDUCTION_CHUNK_SIZE].astype(
            np.float64, copy=False
        )
        magnitude = np.linalg.norm(chunk, axis=1)
        net += chunk.sum(axis=0, dtype=np.float64)
        l1 += float(magnitude.sum(dtype=np.float64))
        maximum = max(maximum, float(magnitude.max(initial=0.0)))
    return net, l1, maximum


def _rows_near_lattice(
    position: np.ndarray, lattice: TransferLattice, frame: MeshFrame
) -> np.ndarray:
    """Rows of the particles within the frame bounds of the transfer lattice of a moving mesh.

    The bounds hold the lattice nodes, one particle spacing wider, at the current
    mesh pose. A transfer in body coordinates changes only these particles: those
    of the remeshing region and the kept particles that merge with a node of its
    M4' support.
    """
    spacing = lattice.particle_spacing
    box = np.ravel(
        np.column_stack(
            (lattice.origin - spacing, lattice.origin + spacing * np.asarray(lattice.shape))
        )
    )
    corners = frame.box_corners(box)
    inside = (position >= corners.min(axis=0)) & (position <= corners.max(axis=0))
    return np.flatnonzero(np.all(inside, axis=1))


def _kept_particle_fields(
    n_after: int,
    dtype: np.dtype,
    kept: np.ndarray,
    particles: Particles,
    core_radius_ratio: float,
    lattice: TransferLattice,
    core_radius: np.ndarray,
    particle_volume: np.ndarray,
    transfer_output_count: int,
    returned: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the output eddy viscosity, group and zone; fill the kept radii and volumes.

    The kept outer particles must hold the lattice core radius and volume, since the
    GBD set has one of each.
    """
    eddy_viscosity = np.zeros(n_after, dtype=dtype)
    group_id = np.zeros(n_after, dtype=np.int32)
    zone_id = np.zeros(n_after, dtype=np.int32)
    if len(kept):
        for name, existing, lattice_value, written in (
            (
                "core radius",
                particles.core_radius_cpu(),
                float(core_radius_ratio) * lattice.particle_spacing,
                core_radius,
            ),
            (
                "particle volume",
                particles.particle_volume_cpu(),
                lattice.particle_volume,
                particle_volume,
            ),
        ):
            stored = np.asarray(existing).reshape(-1)[kept]
            expected = float(np.asarray(lattice_value, dtype=dtype))
            deviation = float(np.max(np.abs(stored.astype(np.float64) - expected) / expected))
            if deviation > 64.0 * float(np.finfo(dtype).eps):
                raise RuntimeError(
                    f"the {name} of the kept outer-wake particles differs from the transfer "
                    f"lattice value by up to {deviation:.3e} (relative); the vorticity transfer "
                    "needs one GBD particle set"
                )
            written[transfer_output_count:][~returned] = stored[~returned]
        kept_rows = slice(transfer_output_count, n_after)
        eddy_viscosity[kept_rows] = np.asarray(particles.eddy_viscosity_cpu()).reshape(-1)[kept]
        group_id[kept_rows] = np.asarray(particles.group_id_cpu()).reshape(-1)[kept]
        zone_id[kept_rows] = np.asarray(particles.zone_id_cpu()).reshape(-1)[kept]
    return eddy_viscosity, group_id, zone_id


def _removed_input_rows(
    rows: np.ndarray,
    particle_in_solid: Callable[[np.ndarray], np.ndarray] | None,
    existing_position: np.ndarray,
    lattice: TransferLattice,
    result: LatticeTransferResult,
) -> np.ndarray:
    """Return which transfer input particles the output replaces.

    These are the particles in the remeshing region or in a solid, and those merged
    into a node.
    """
    removed_rows = np.ones(len(rows), dtype=bool)
    if len(rows):
        valid = np.ones(len(rows), dtype=bool)
        if particle_in_solid is not None:
            solid_mask = np.asarray(
                particle_in_solid(existing_position),
                dtype=bool,
            ).reshape(-1)
            if len(solid_mask) != len(rows):
                raise RuntimeError("particle_in_solid must return one value per existing particle")
            valid &= ~solid_mask
        preserved = valid & ~np.all(
            (existing_position >= lattice.remeshing_region_bounds[::2])
            & (existing_position <= lattice.remeshing_region_bounds[1::2]),
            axis=1,
        )
        removed_rows = ~preserved
    coalesced_input = np.asarray(
        result.coalesced_outer_input_indices,
        dtype=np.int64,
    ).reshape(-1)
    if len(coalesced_input):
        if np.any((coalesced_input < 0) | (coalesced_input >= len(rows))):
            raise RuntimeError("the vorticity transfer returned an invalid merged-particle index")
        removed_rows[coalesced_input] = True
    return removed_rows


def _check_storage_conservation(
    dtype: np.dtype,
    result: LatticeTransferResult,
    strength_threshold: float,
    reductions: _TransferParticleReductions,
    lattice: TransferLattice,
    conservation: dict[str, float],
) -> tuple[float, float]:
    """Return the storage round-off tolerances of total strength and linear impulse.

    Raises if the stored transfer particles miss either by more than its tolerance.
    """
    storage_epsilon = float(np.finfo(dtype).eps)
    # Strengths below the strength threshold are unresolved; this floor keeps a
    # round-off field, such as a uniform free stream, from tightening the check.
    reference_strength_l1 = max(
        float(result.conservation_reference_strength_l1), float(strength_threshold)
    )
    position_scale = max(
        reductions.transfer_position_scale,
        float(lattice.particle_spacing),
    )
    transfer_vortex_strength_tolerance = 32.0 * storage_epsilon * reference_strength_l1
    transfer_linear_impulse_tolerance = (
        32.0 * storage_epsilon * reference_strength_l1 * position_scale
    )
    strength_error = float(conservation["total_vortex_strength"])
    impulse_error = float(conservation["linear_impulse"])
    if strength_error > transfer_vortex_strength_tolerance + np.finfo(np.float64).tiny:
        raise RuntimeError(
            "the vorticity transfer does not conserve the total strength in storage precision: "
            f"error={strength_error:.6e}, "
            f"tolerance={transfer_vortex_strength_tolerance:.6e}"
        )
    if impulse_error > transfer_linear_impulse_tolerance + np.finfo(np.float64).tiny:
        raise RuntimeError(
            "the vorticity transfer does not conserve the linear impulse in storage precision: "
            f"error={impulse_error:.6e}, "
            f"tolerance={transfer_linear_impulse_tolerance:.6e}"
        )
    return transfer_vortex_strength_tolerance, transfer_linear_impulse_tolerance


def _transfer_moments(
    result: LatticeTransferResult,
    transfer_position: np.ndarray,
    transfer_strength: np.ndarray,
    transfer_output_count: int,
    max_moment_correction_fraction: float | None,
) -> tuple[
    _TransferParticleReductions, dict[str, float], dict[str, float], dict[str, float], float
]:
    """Return the reductions, raw, applied and total moment residuals and correction fraction.

    Raises if the correction fraction is not finite or exceeds its limit.
    """
    target_moments = result.conservation_target_moments
    raw_moments = result.conservation_raw_moments
    if target_moments is None or raw_moments is None:
        raise RuntimeError("the vorticity transfer returned no reference moments")
    reductions = _reduce_transfer_particles(
        transfer_position,
        transfer_strength,
        result.vortex_strength[:transfer_output_count],
    )
    applied_moments = reductions.transfer_moments
    raw_conservation = vortex_moment_residual(target_moments, raw_moments)
    applied_conservation = vortex_moment_residual(raw_moments, applied_moments)
    conservation = vortex_moment_residual(target_moments, applied_moments)
    moment_correction_fraction = float(
        result.conservation_applied_particle_strength_fraction
        + reductions.cast_correction_l1 / (result.conservation_reference_strength_l1 + 1.0e-30)
    )
    if not np.isfinite(moment_correction_fraction):
        raise RuntimeError("the vorticity transfer produced a non-finite moment correction")
    if (
        max_moment_correction_fraction is not None
        and moment_correction_fraction > max_moment_correction_fraction
    ):
        raise RuntimeError(
            "the moment correction of the vorticity transfer exceeds its limit: "
            f"fraction={moment_correction_fraction:.6e}, "
            f"limit={max_moment_correction_fraction:.6e}"
        )
    return (
        reductions,
        raw_conservation,
        applied_conservation,
        conservation,
        moment_correction_fraction,
    )


def _stored_particle_set(
    vpm: VPMSolver, kinematic_viscosity: float, max_moment_correction_fraction: float | None
) -> tuple[float, Particles, int, np.ndarray, np.ndarray]:
    """Return the viscosity, particle container, count, and stored positions and strengths.

    Raises if the viscous scheme, viscosity or correction limit is not valid.
    """
    if vpm.viscous_scheme != "gbd":
        raise ValueError("the vorticity transfer requires the GBD viscous scheme")
    viscosity = float(kinematic_viscosity)
    if not np.isfinite(viscosity) or viscosity < 0.0:
        raise ValueError("kinematic_viscosity must be finite and non-negative")
    if max_moment_correction_fraction is not None and (
        not np.isfinite(max_moment_correction_fraction)
        or not 0.0 < max_moment_correction_fraction <= 1.0
    ):
        raise ValueError("max_moment_correction_fraction must lie in (0, 1]")

    particles = vpm.particles
    n_before = int(particles.n_particles_total)
    # The storage precision distinguishes node roundoff from particles that are
    # off the lattice and need the fluid-side M4' stencil.
    stored_position = np.asarray(particles.position_cpu()).reshape(-1, 3)
    stored_strength = np.asarray(particles.vortex_strength_cpu(), dtype=np.float64).reshape(-1, 3)
    if len(stored_position) != n_before or len(stored_strength) != n_before:
        raise RuntimeError("VPM particle arrays do not match the active particle count")
    if not np.all(np.isfinite(stored_position)) or not np.all(np.isfinite(stored_strength)):
        raise RuntimeError("VPM particle state contains non-finite values")
    return viscosity, particles, n_before, stored_position, stored_strength


def _output_particles(
    removed_mask: np.ndarray,
    n_before: int,
    rows: np.ndarray,
    result: LatticeTransferResult,
    dtype: np.dtype,
    frame: MeshFrame | None,
    n_after: int,
    transfer_output_count: int,
    transfer_position: np.ndarray,
    transfer_strength: np.ndarray,
    stored_position: np.ndarray,
    stored_strength: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the kept rows, the returned mask and the output particle arrays.

    The output holds the transferred particles, then the kept ones in input order.
    Kept particles that the transfer read come back from it, in the particle frame;
    the others keep their stored state.
    """
    kept = np.flatnonzero(~removed_mask)
    returned = np.zeros(n_before, dtype=bool)
    returned[rows[np.asarray(result.preserved_outer_input_indices, dtype=np.int64)]] = True
    returned = returned[kept]

    def in_particle_frame(position_rows, strength_rows):
        position_rows = np.ascontiguousarray(position_rows, dtype=dtype)
        strength_rows = np.ascontiguousarray(strength_rows, dtype=dtype)
        if frame is None:
            return position_rows, strength_rows
        return (
            np.ascontiguousarray(frame.from_body(position_rows), dtype=dtype),
            np.ascontiguousarray(frame.vectors_from_body(strength_rows), dtype=dtype),
        )

    position = np.empty((n_after, 3), dtype=dtype)
    vortex_strength = np.empty((n_after, 3), dtype=dtype)
    position[:transfer_output_count], vortex_strength[:transfer_output_count] = in_particle_frame(
        transfer_position, transfer_strength
    )
    (
        position[transfer_output_count:][returned],
        vortex_strength[transfer_output_count:][returned],
    ) = in_particle_frame(
        result.position[transfer_output_count:], result.vortex_strength[transfer_output_count:]
    )
    position[transfer_output_count:][~returned] = stored_position[kept[~returned]]
    vortex_strength[transfer_output_count:][~returned] = stored_strength[kept[~returned]]
    core_radius = np.empty(n_after, dtype=dtype)
    particle_volume = np.empty(n_after, dtype=dtype)
    for written, values in (
        (core_radius, result.core_radius),
        (particle_volume, result.particle_volume),
    ):
        written[:transfer_output_count] = values[:transfer_output_count]
        written[transfer_output_count:][returned] = values[transfer_output_count:]
    return kept, returned, position, vortex_strength, core_radius, particle_volume


def _checked_output_count(
    result: LatticeTransferResult,
    circulation_budget_limit: float | None,
    wall_circulation_ratio_bounds: tuple[float, float] | None,
    n_before: int,
    rows: np.ndarray,
    particles: Particles,
) -> tuple[FVMBudget | None, int]:
    """Return the FVM budget and the particle count after the transfer.

    Raises if the transfer Courant number, dropped strength, FVM budget or particle
    capacity is out of bounds.
    """
    if result.transfer_cfl > 1.0:
        raise RuntimeError(
            f"the free stream carries particles {result.transfer_cfl:.3g} remeshing-region "
            "extensions in one coupling interval (transfer CFL U dt / L_remesh above 1); "
            "particles would leave the remeshing region between two transfers"
        )
    check_dropped_particle_strength(result.dropped_particle_vortex_strength_fraction)
    budget = result.fvm_budget
    if budget is not None:
        check_fvm_budget(
            budget,
            relative_limit=circulation_budget_limit,
            wall_ratio_bounds=wall_circulation_ratio_bounds,
        )
    n_after = result.particle_count + n_before - len(rows)
    if n_after > int(particles.capacity):
        raise RuntimeError(
            f"the vorticity transfer produced {n_after:,} particles, exceeding "
            f"the VPM capacity {int(particles.capacity):,}"
        )
    return budget, n_after


def transfer_vorticity_to_particles(
    vpm,
    *,
    lattice: TransferLattice,
    fvm_target_strength_at_node: Callable[[np.ndarray], np.ndarray],
    particle_fluid_weight: Callable[[np.ndarray], np.ndarray] | None,
    particle_in_solid: Callable[[np.ndarray], np.ndarray] | None,
    strength_threshold: float,
    core_radius_ratio: float,
    kinematic_viscosity: float,
    freestream_speed: float,
    time_step_size: float,
    max_moment_correction_fraction: float | None = None,
    surface_strength_threshold: float | None = None,
    frame: MeshFrame | None = None,
    circulation_budget_limit: float | None = None,
    wall_circulation_ratio_bounds: tuple[float, float] | None = None,
) -> TransferResult:
    """Transfer the FVM vorticity to the particles of a GBD particle set in one step.

    :func:`transfer_on_lattice` builds the new particle state; it is checked for
    capacity, for conservation of the total strength and linear impulse in
    storage precision, against the FVM circulation budget of the replacement
    region and next to the walls (``circulation_budget_limit`` and
    ``wall_circulation_ratio_bounds``, see :func:`check_fvm_budget`) and for the
    particle strength of the zero-weight nodes
    (:func:`check_dropped_particle_strength`) before it replaces the VPM
    particles. ``frame`` of a mesh that moves in the particle frame transfers in
    body coordinates, where the lattice and the walls are fixed: the particles
    within the frame bounds of the lattice are turned and moved to body
    coordinates and back, and all others keep their stored state. ``None``
    transfers in the VPM coordinates. The net strengths of the injected, the
    replaced and all particles are in the axes of the particle frame, the FVM
    budget in body coordinates.
    """
    viscosity, particles, n_before, stored_position, stored_strength = _stored_particle_set(
        vpm, kinematic_viscosity, max_moment_correction_fraction
    )
    # The transfer reads every particle in the VPM coordinates or, for a mesh that
    # moves in the particle frame, those near its lattice in body coordinates.
    if frame is None:
        rows = np.arange(n_before)
        existing_position, existing_strength = stored_position, stored_strength
    else:
        rows = _rows_near_lattice(stored_position, lattice, frame)
        existing_position = frame.to_body(stored_position[rows])
        existing_strength = frame.vectors_to_body(stored_strength[rows])

    result = transfer_on_lattice(
        existing_position,
        existing_strength,
        lattice,
        fvm_target_strength_at_node=fvm_target_strength_at_node,
        particle_fluid_weight=particle_fluid_weight,
        particle_in_solid=particle_in_solid,
        strength_threshold=strength_threshold,
        surface_strength_threshold=surface_strength_threshold,
        core_radius_ratio=core_radius_ratio,
        freestream_speed=freestream_speed,
        time_step_size=time_step_size,
    )
    budget, n_after = _checked_output_count(
        result, circulation_budget_limit, wall_circulation_ratio_bounds, n_before, rows, particles
    )

    dtype = np.dtype(vpm.np_dtype)
    transfer_output_count = min(int(result.transfer_output_count), result.particle_count)
    transfer_position = np.ascontiguousarray(result.position[:transfer_output_count], dtype=dtype)
    transfer_strength = np.ascontiguousarray(
        result.vortex_strength[:transfer_output_count], dtype=dtype
    )
    reductions, raw_conservation, applied_conservation, conservation, moment_correction_fraction = (
        _transfer_moments(
            result,
            transfer_position,
            transfer_strength,
            transfer_output_count,
            max_moment_correction_fraction,
        )
    )
    transfer_vortex_strength_tolerance, transfer_linear_impulse_tolerance = (
        _check_storage_conservation(
            dtype, result, strength_threshold, reductions, lattice, conservation
        )
    )

    # Check the complete particle count before changing the VPM, so a wrong
    # result leaves the previous particle state untouched.
    removed_rows = _removed_input_rows(rows, particle_in_solid, existing_position, lattice, result)
    removed_mask = np.zeros(n_before, dtype=bool)
    removed_mask[rows[removed_rows]] = True
    removed_count = int(np.count_nonzero(removed_mask))
    if n_before - removed_count + transfer_output_count != n_after:
        raise RuntimeError("the vorticity transfer returned an inconsistent particle count")
    replaced_strength = stored_strength[removed_mask]
    input_net = stored_strength.sum(axis=0, dtype=np.float64)

    # The particles outside the remeshing region are kept in their input order: those the
    # transfer read come back from it, the others keep their stored state. The GBD set holds
    # one core radius and one particle volume, so theirs must already equal the transfer's;
    # all keep their eddy viscosity, group and zone.
    kept, returned, position, vortex_strength, core_radius, particle_volume = _output_particles(
        removed_mask,
        n_before,
        rows,
        result,
        dtype,
        frame,
        n_after,
        transfer_output_count,
        transfer_position,
        transfer_strength,
        stored_position,
        stored_strength,
    )
    eddy_viscosity, group_id, zone_id = _kept_particle_fields(
        n_after,
        dtype,
        kept,
        particles,
        core_radius_ratio,
        lattice,
        core_radius,
        particle_volume,
        transfer_output_count,
        returned,
    )
    output_net, output_l1, maximum_strength = _particle_set_strength(vortex_strength)
    injected_net = reductions.transfer_moments.total_vortex_strength
    if frame is not None:
        injected_net = frame.vectors_from_body(injected_net[None])[0]
    vpm.replace_vortex_particles(
        position=position,
        velocity=np.zeros((n_after, 3), dtype=dtype),
        vortex_strength=vortex_strength,
        core_radius=core_radius,
        particle_volume=particle_volume,
        kinematic_viscosity=np.full(n_after, viscosity, dtype=dtype),
        eddy_viscosity=eddy_viscosity,
        group_id=group_id,
        zone_id=zone_id,
        report_removal=False,
    )
    if int(particles.n_particles_total) != n_after:
        raise RuntimeError(
            f"VPM particle count after the vorticity transfer is "
            f"{int(particles.n_particles_total)}, expected {n_after}"
        )

    return TransferResult(
        n_particles_before=n_before,
        n_particles_retained=len(kept),
        n_particles_removed=removed_count,
        n_particles_blended=int(result.transfer_input_count),
        n_particles_injected=transfer_output_count,
        n_particles_after=n_after,
        injected_vortex_strength_l1=reductions.transfer_vortex_strength_l1,
        injected_vortex_strength_net=injected_net,
        replaced_vortex_strength_l1=float(
            np.linalg.norm(replaced_strength, axis=1).sum(dtype=np.float64)
        ),
        replaced_vortex_strength_net=replaced_strength.sum(axis=0, dtype=np.float64),
        state_change_vortex_strength_net=output_net - input_net,
        particle_set_vortex_strength_net=output_net,
        particle_set_vortex_strength_l1=output_l1,
        input_vortex_strength_l1=float(
            np.linalg.norm(stored_strength, axis=1).sum(dtype=np.float64)
        ),
        fringe_removed_vortex_strength=np.array(
            vpm.stabilization.outflow_fringe_vortex_strength_removed, dtype=np.float64
        ),
        blending_enabled=bool(
            np.any((lattice.blending_weight > 0.0) & (lattice.blending_weight < 1.0))
        ),
        mapped_target_nodes=transfer_output_count,
        excluded_solid_target_nodes=int(np.count_nonzero(lattice.solid_interior)),
        excluded_solid_vortex_strength_l1=float(result.excluded_target_vortex_strength_l1),
        mapped_target_vortex_strength_l1=reductions.transfer_vortex_strength_l1,
        mapped_target_vortex_strength_net=injected_net,
        maximum_mapped_vortex_strength=maximum_strength,
        transfer_input_particles=int(result.transfer_input_count),
        transfer_output_particles=transfer_output_count,
        preserved_outer_particles=len(kept),
        coalesced_outer_particles=int(result.coalesced_outer_count),
        removed_lattice_nodes=int(result.removed_node_count),
        removed_vortex_strength_l1=float(result.removed_vortex_strength_l1),
        removed_vortex_strength_fraction=float(result.removed_vortex_strength_fraction),
        dropped_particle_vortex_strength_fraction=float(
            result.dropped_particle_vortex_strength_fraction
        ),
        transfer_cfl=float(result.transfer_cfl),
        transfer_raw_vortex_strength_error=float(
            raw_conservation.get("total_vortex_strength", 0.0)
        ),
        transfer_applied_vortex_strength_correction=float(
            applied_conservation.get("total_vortex_strength", 0.0)
        ),
        transfer_conservation_error=float(conservation.get("total_vortex_strength", 0.0)),
        transfer_vortex_strength_tolerance=transfer_vortex_strength_tolerance,
        transfer_raw_linear_impulse_error=float(raw_conservation.get("linear_impulse", 0.0)),
        transfer_applied_linear_impulse_correction=float(
            applied_conservation.get("linear_impulse", 0.0)
        ),
        transfer_linear_impulse_error=float(conservation.get("linear_impulse", 0.0)),
        transfer_linear_impulse_tolerance=transfer_linear_impulse_tolerance,
        transfer_raw_angular_impulse_error=float(raw_conservation.get("angular_impulse", 0.0)),
        transfer_applied_angular_impulse_correction=float(
            applied_conservation.get("angular_impulse", 0.0)
        ),
        transfer_angular_impulse_error=float(conservation.get("angular_impulse", 0.0)),
        transfer_applied_particle_strength_fraction=moment_correction_fraction,
        solid_particle_vortex_strength_l1=float(result.solid_particle_vortex_strength_l1),
        tapered_vortex_strength_l1=float(result.tapered_vortex_strength_l1),
        moment_fallback_component_count=int(result.moment_fallback_component_count),
        moment_fallback_vortex_strength_l1=float(result.moment_fallback_vortex_strength_l1),
        **_budget_fields(budget),
    )


def _budget_fields(budget) -> dict[str, object]:
    """Return the TransferResult fields of an FVM circulation budget."""
    if budget is None:
        return {}
    return {
        "fvm_budget_total_vortex_strength": np.asarray(budget.fvm_total_vortex_strength),
        "fvm_budget_emitted_total_vortex_strength": np.asarray(
            budget.emitted_total_vortex_strength
        ),
        "fvm_budget_linear_impulse": np.asarray(budget.fvm_linear_impulse),
        "fvm_budget_emitted_linear_impulse": np.asarray(budget.emitted_linear_impulse),
        "fvm_budget_relative_error": float(budget.relative_error),
        "fvm_budget_wall_total_vortex_strength": np.asarray(budget.wall_fvm_total_vortex_strength),
        "fvm_budget_wall_emitted_total_vortex_strength": np.asarray(
            budget.wall_emitted_total_vortex_strength
        ),
        "fvm_budget_wall_circulation_ratio": float(budget.wall_circulation_ratio),
        "relocated_shell_vortex_strength_l1": float(budget.relocated_shell_vortex_strength_l1),
        "dropped_shell_vortex_strength_l1": float(budget.dropped_shell_vortex_strength_l1),
    }


def _transfer_log_record(step: int, result: TransferResult) -> log_style.Event:
    """Keep the immutable transfer result until an enabled report needs its rows."""
    return log_style.Event("vorticity transfer", lambda: _transfer_log_rows(step, result))


def _transfer_log_rows(step: int, result: TransferResult) -> tuple[log_style.Row, ...]:
    """Build the log rows of one vorticity transfer.

    Parameters
    ----------
    step : int
        Coupled accepted-step index associated with the transfer.
    result : TransferResult
        Immutable transfer accounting and error diagnostics.

    Returns
    -------
    tuple[log_style.Row, ...]
        Labelled scalar measurements, units and short host-vector norms. Row
        construction leaves the transferred state and stored result unchanged.
    """
    rows: list[log_style.Row] = [
        ("coupling step", step),
        ("blending", "on" if result.blending_enabled else "off"),
        ("particles, before", f"{result.n_particles_before:,}"),
        ("particles, removed", f"{result.n_particles_removed:,}"),
        ("particles, blended", f"{result.n_particles_blended:,}"),
        ("particles, injected", f"{result.n_particles_injected:,}"),
        ("particles, after", f"{result.n_particles_after:,}"),
        ("lattice nodes, active", f"{result.mapped_target_nodes:,}"),
        (
            "solid strength, excluded l1",
            f"{result.excluded_solid_vortex_strength_l1:.3e}",
            "m^3/s",
        ),
        (
            "shell strength moved to fluid, l1",
            f"{result.relocated_shell_vortex_strength_l1:.3e}",
            "m^3/s",
        ),
        ("fvm circulation budget, error", f"{result.fvm_budget_relative_error:.3e}"),
        ("near-wall circulation ratio", f"{result.fvm_budget_wall_circulation_ratio:.4f}"),
        ("particle-set net strength, of L1", f"{result.particle_set_net_strength_fraction:.3e}"),
        (
            "particles in the solid, dropped l1",
            f"{result.solid_particle_vortex_strength_l1:.3e}",
            "m^3/s",
        ),
        ("wall taper, removed l1", f"{result.tapered_vortex_strength_l1:.3e}", "m^3/s"),
    ]
    rows.extend(
        (
            (
                "vortex strength replaced, l1",
                f"{result.replaced_vortex_strength_l1:.3e}",
                "m^3/s",
            ),
            (
                "vortex strength mapped, l1",
                f"{result.mapped_target_vortex_strength_l1:.3e}",
                "m^3/s",
            ),
            (
                "vortex strength born, l1",
                f"{result.injected_vortex_strength_l1:.3e}",
                "m^3/s",
            ),
            (
                "vortex strength, max node",
                f"{result.maximum_mapped_vortex_strength:.3e}",
                "m^3/s",
            ),
            (
                "vortex strength, net change",
                f"{float(np.linalg.norm(result.state_change_vortex_strength_net)):.3e}",
                "m^3/s",
            ),
        )
    )
    rows.extend(
        (
            ("remeshing region, particles in", f"{result.transfer_input_particles:,}"),
            ("transfer-lattice particles", f"{result.transfer_output_particles:,}"),
            ("outer wake, kept", f"{result.preserved_outer_particles:,}"),
            ("outer wake, merged at lattice nodes", f"{result.coalesced_outer_particles:,}"),
            ("lattice nodes, removed", f"{result.removed_lattice_nodes:,}"),
            (
                "removed strength, fraction",
                f"{100.0 * result.removed_vortex_strength_fraction:.3f}",
                "%",
            ),
            ("transfer CFL, U dt / L_remesh", f"{result.transfer_cfl:.3f}"),
            (
                "moment correction, total strength before",
                f"{result.transfer_raw_vortex_strength_error:.3e}",
            ),
            (
                "moment correction, total strength applied",
                f"{result.transfer_applied_vortex_strength_correction:.3e}",
            ),
            (
                "moment correction, total strength after",
                f"{result.transfer_conservation_error:.3e}",
            ),
            (
                "moment correction, total strength tolerance",
                f"{result.transfer_vortex_strength_tolerance:.3e}",
            ),
            (
                "moment correction, linear impulse before",
                f"{result.transfer_raw_linear_impulse_error:.3e}",
            ),
            (
                "moment correction, linear impulse applied",
                f"{result.transfer_applied_linear_impulse_correction:.3e}",
            ),
            (
                "moment correction, linear impulse after",
                f"{result.transfer_linear_impulse_error:.3e}",
            ),
            (
                "moment correction, linear impulse tolerance",
                f"{result.transfer_linear_impulse_tolerance:.3e}",
            ),
            (
                "moment correction, strength fraction",
                f"{100.0 * result.transfer_applied_particle_strength_fraction:.3f}",
                "%",
            ),
        )
    )
    return tuple(rows)


class VorticityTransfer:
    """Vorticity transfer from the accepted cell-centred FVM state to the particles.

    :class:`CoupledSolver` constructs one for each FVM domain once both
    discretizations are known.
    The FVM target strength of each lattice node is the Stokes integral of the
    reconstructed FVM velocity over the faces of its lattice cube, ``Gamma^FVM_j``.
    Inside the transfer region the FVM vorticity replaces the particle vorticity
    according to the blending weight; the outer wake is kept.

    Parameters
    ----------
    coupler : CoupledDomain
        Initialized FVM domain of the coupled solver, providing the transfer
        settings, the FVM domain bounds, the kinematic viscosity in m^2/s, the
        particle spacing, the core radius ratio and the coupling time step in s.

    Attributes
    ----------
    particle_spacing : float
        Particle and transfer-lattice spacing ``h`` in m.
    core_radius_ratio : float
        Dimensionless ``sigma/h`` of the transfer-lattice particles.
    coupling_time_step_size : float
        Coupling interval ``dt_VPM``, in s.
    step : int
        Number of transfer calls attempted. Incremented at call entry.
    last_transfer_surface_flow : dict[str, float]
        Mean outward normal FVM velocity on each face of the transfer surface, in m/s.
    last_transfer_surface_vorticity : dict[str, float]
        Mean normal FVM vorticity on each face of the transfer surface, relative to the
        mean vorticity magnitude.

    Raises
    ------
    RuntimeError
        If the coupled solver has not resolved the FVM domain bounds, the fluid
        properties, the particle spacing and core radius ratio, or the coupling
        time step.
    ValueError
        If the VPM does not use GBD diffusion with an absolute threshold.

    Notes
    -----
    It is used through the coupled solver. Call :meth:`setup` once for an FVM
    mesh (or :meth:`read_mesh` and then :meth:`build`, when the lattice phase is
    shared with other domains), then :meth:`transfer` at accepted coupling times
    only. A transfer
    changes the VPM particles and their caches; :meth:`setup` only builds the
    transfer lattice, the interpolation stencils and the solid masks.
    """

    def __init__(self, coupler: CoupledDomain) -> None:
        """Read the transfer settings from an initialized FVM domain of the coupled solver."""
        cfg = coupler.config
        if coupler.kinematic_viscosity is None or coupler.fvm_domain_bounds is None:
            raise RuntimeError("VorticityTransfer requires initialized FVM and VPM state")
        self.config = cfg
        self._frame: MeshFrame | None = getattr(coupler, "frame", None)
        numerics = coupler.vpm_case.numerics
        viscous = numerics.viscous
        # Fluid-side M4' remeshing of off-lattice particles, from the VPM GBD grid.
        vpm = getattr(coupler, "vpm_solver", None)
        self._vpm_lattice = None if vpm is None else vpm.physics.lattice
        self._wall_fallback_limit = None if vpm is None else viscous.gbd_wall_fallback_limit
        self._wall_scatter_correction = (
            None
            if vpm is None
            else partial(
                vpm.physics.lattice.wall.compute_m4_wall_corrections,
                wall_fallback_limit=viscous.gbd_wall_fallback_limit,
            )
        )
        if not np.isfinite(coupler.vpm_core_radius_ratio):
            raise RuntimeError("VorticityTransfer requires the resolved VPM core-radius ratio")
        self.core_radius_ratio = float(coupler.vpm_core_radius_ratio)
        if not np.isfinite(coupler.vpm_particle_spacing):
            raise RuntimeError("VorticityTransfer requires the resolved VPM particle spacing")
        self.particle_spacing = float(coupler.vpm_particle_spacing)
        induction = numerics.induction
        self._slip_slab = getattr(induction, "method", None) == "slip_slab"
        self._slip_z = (float(induction.z_min), float(induction.z_max)) if self._slip_slab else None
        self.blend_start_depth, self.blend_end_depth = cfg.blend_depths(self.particle_spacing)
        self.band_weight = float(cfg.band_blending_weight)
        self.band_depth = cfg.band_depth(self.particle_spacing)
        self.strength_threshold = float(cfg.transfer_removal_threshold) * self.particle_spacing**3
        self.surface_strength_threshold = float(viscous.gbd_threshold)
        self.kinematic_viscosity = float(coupler.kinematic_viscosity)
        self.coupling_time_step_size = float(coupler.maximum_coupling_time_step_size)
        self.remeshing_extension_length = remeshing_extension_length(
            [cfg.maximum_freestream_speed, 0.0, 0.0],
            self.coupling_time_step_size,
            self.particle_spacing,
        )
        self.diagnostic_interval = int(cfg.transfer_diagnostic_interval_steps)
        self.max_moment_correction_fraction = float(cfg.max_moment_correction_fraction)
        self.circulation_budget_limit = cfg.circulation_budget_limit
        # Set by the coupler before each transfer from the boundary data.
        self.reference_speed = float(np.linalg.norm(cfg.freestream_velocity_vector))
        self.wall_circulation_ratio_bounds = cfg.wall_circulation_ratio_bounds
        self._fvm_domain_bounds = np.asarray(coupler.fvm_domain_bounds, dtype=np.float64)
        self._transfer_region_bounds: np.ndarray | None = None
        self._cell_tree: cKDTree | None = None
        self._cell_centre: np.ndarray | None = None
        self._cell_volume: np.ndarray | None = None
        self._velocity_interpolator: FVMVelocityInterpolator | None = None
        self._target_stencils: list | None = None
        self._fvm_solid_mask: np.ndarray | None = None
        self._solid_bodies: tuple = ()
        self.solid_boundary: SolidBoundary | None = None
        self._lattice_anchor: np.ndarray | None = None
        # Velocity of the solid in body axes at body points, m/s, for deforming
        # walls; ``None`` for a solid at rest in body coordinates.
        self.solid_velocity: Callable[[np.ndarray], np.ndarray] | None = None
        self._transfer_lattice: TransferLattice | None = None
        self._face_cells: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._fvm_transfer_cell_mask: np.ndarray | None = None
        self.step = 0
        self.last_transfer_surface_flow: dict[str, float] = {}
        self.last_transfer_surface_vorticity: dict[str, float] = {}

    @staticmethod
    def _vorticity_from_gradient(gradient: np.ndarray) -> np.ndarray:
        """Curl for the FVM layout ``G[i,j] = d(u_j)/d(x_i)``."""
        g = np.asarray(gradient, dtype=np.float64).reshape(-1, 3, 3)
        return np.stack(
            [
                g[:, 1, 2] - g[:, 2, 1],
                g[:, 2, 0] - g[:, 0, 2],
                g[:, 0, 1] - g[:, 1, 0],
            ],
            axis=1,
        )

    def _points_in_solid(self, points, *, include_boundary: bool) -> np.ndarray:
        """Classify transfer points against configured solid geometry.

        Parameters
        ----------
        points : array_like, shape (K, 3)
            Particle or lattice-node coordinates in metres.
        include_boundary : bool
            Include points exactly on a solid boundary when true; use a
            strict interior test when false.

        Returns
        -------
        ndarray, shape (K,), dtype=bool
            ``True`` for points excluded from the fluid transfer region.
            The input is converted to float64 but is not modified.
        """
        query = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if self.solid_boundary is not None:
            return self.solid_boundary.contains(query, include_boundary=include_boundary)
        return np.zeros(len(query), dtype=bool)

    def _signed_solid_distance(self, points: np.ndarray, margin: float) -> np.ndarray:
        """Signed distance in m from the configured wall where below ``margin``, +inf elsewhere."""
        query = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if self.solid_boundary is not None:
            return self.solid_boundary.signed_distance_near(query, margin)
        return np.full(len(query), np.inf, dtype=np.float64)

    def _face_cell_index(self, bounds: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Index the FVM cells that lie on each face of the transfer surface.

        Parameters
        ----------
        bounds : ndarray, shape (6,)
            ``(xmin, xmax, ymin, ymax, zmin, zmax)`` bounds in metres.

        Returns
        -------
        dict[str, tuple[ndarray, ndarray]]
            Face-name to ``(cell_indices, outward_normal)`` mapping. Indices
            refer to the FVM cell-centre array and normals are dimensionless.
            Faces without FVM cells are omitted.
        """
        faces: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if self._cell_centre is None:
            return faces
        centres = self._cell_centre
        scale = (
            np.cbrt(self._cell_volume) if self._cell_volume is not None else np.zeros(len(centres))
        )
        for axis in range(3):
            for side, (bound, sign) in enumerate(
                ((bounds[2 * axis], -1.0), (bounds[2 * axis + 1], 1.0))
            ):
                inside = np.ones(len(centres), dtype=bool)
                for other in range(3):
                    if other != axis:
                        inside &= (centres[:, other] >= bounds[2 * other]) & (
                            centres[:, other] <= bounds[2 * other + 1]
                        )
                index = np.flatnonzero(inside & (np.abs(centres[:, axis] - bound) <= scale))
                if index.size:
                    normal = np.zeros(3)
                    normal[axis] = sign
                    name = f"{'xyz'[axis]}{'min' if side == 0 else 'max'}"
                    faces[name] = (index, normal)
        return faces

    def _build_face_cell_index(self) -> None:
        """Refresh the cached cells of each face of the transfer surface."""
        bounds = self._transfer_region_bounds
        self._face_cells = {} if bounds is None else self._face_cell_index(bounds)

    def check_transfer_surface_flow(self, velocity: np.ndarray) -> dict[str, float]:
        """Return the mean outward normal velocity on each face of the transfer surface.

        Parameters
        ----------
        velocity : ndarray, shape (n_cells, 3)
            Accepted cell-centred Cartesian FVM velocity in m/s, ordered like
            the cell centres supplied to :meth:`setup`.

        Returns
        -------
        dict[str, float]
            Mean ``u dot n`` in m/s keyed by ``xmin`` through ``zmax`` for
            every face with FVM cells.
        """
        values = np.asarray(velocity, dtype=np.float64).reshape(-1, 3)
        return {
            name: float(np.mean(values[index] @ normal))
            for name, (index, normal) in self._face_cells.items()
            if index.max(initial=-1) < len(values)
        }

    def check_transfer_surface_vorticity(self, velocity_gradient: np.ndarray) -> dict[str, float]:
        """Return the mean normal vorticity on each face of the transfer surface.

        Vorticity crossing the transfer surface is cut by the replacement; a
        small value means the vortex lines leave the transfer region mostly
        through the outer wake.

        Parameters
        ----------
        velocity_gradient : ndarray, shape (n_cells, 3, 3)
            Accepted FVM gradient in 1/s using ``G[i, j] = d(u_j)/d(x_i)``.

        Returns
        -------
        dict[str, float]
            Mean absolute ``omega dot n`` divided by the global mean vorticity
            magnitude, keyed by face. Values are dimensionless.
        """
        vorticity = self._vorticity_from_gradient(velocity_gradient)
        scale = float(np.linalg.norm(vorticity, axis=1).mean()) + np.finfo(float).tiny
        return {
            name: float(np.mean(np.abs(vorticity[index] @ normal)) / scale)
            for name, (index, normal) in self._face_cells.items()
            if index.max(initial=-1) < len(vorticity)
        }

    def setup(self, fvm: FVMSolver) -> None:
        """Read the FVM mesh and build the transfer lattice at the mesh's own phase (collective)."""
        self.read_mesh(fvm)
        self.build(fvm, self.natural_lattice_anchor())

    def natural_lattice_anchor(self) -> np.ndarray | None:
        """The lattice anchor of this mesh alone: the smallest cell-centre coordinates, in m.

        Between slip planes the z anchor keeps both planes halfway between
        particle nodes. ``None`` on a rank without the gathered cells.
        """
        if self._cell_centre is None or len(self._cell_centre) == 0:
            return None
        # One mesh-derived lattice phase for every geometry, independent of cell
        # ordering, wall patch names and inferred body dimensions.
        anchor = self._cell_centre.min(axis=0)
        if self._slip_z is not None:
            # The FVM cell-centre z phase need not match the particle h.
            anchor[2] = self._slip_z[0] + 0.5 * self.particle_spacing
        return anchor

    def _body_wall_scatter_correction(self):
        """The fluid-side M4' wall correction against the walls in body coordinates.

        The transfer of a mesh that moves in the particle frame works in body
        coordinates, while the walls of the particle solver stand at the mesh
        pose in frame coordinates; its wall correction therefore queries the
        walls of this mesh where they are fixed, in body coordinates.
        """
        from openonda.vpm.physics.diffusion.wall import BodyWall

        boundary = self.solid_boundary
        wall = BodyWall(self._vpm_lattice)
        wall.configure_body_classifier(
            boundary.contains,
            revision=boundary.revision,
            query_bounds=boundary.bounds,
            segments_cross_wall=boundary.segments_cross_wall,
            clear_of_solid=boundary.clear_of_solid,
        )
        return partial(
            wall.compute_m4_wall_corrections, wall_fallback_limit=self._wall_fallback_limit
        )

    def read_mesh(self, fvm: FVMSolver) -> None:
        """Read the FVM cells and walls in body coordinates (collective).

        Partitioned FVM getters are collective, even though only rank zero
        receives the assembled arrays; their call order is identical on every
        rank.
        """
        self._target_stencils = None
        # FVM cells and walls are kept in body coordinates, fixed in the mesh.
        frame = MeshFrame(fvm) if self._frame is None else self._frame
        self._transfer_region_bounds = self.config.transfer_region(
            self._fvm_domain_bounds, self.particle_spacing, self._slip_slab
        )
        self._cell_centre = frame.to_body(
            frame.to_frame(
                np.asarray(fvm.gather_cell_centre_coordinates(), dtype=np.float64).reshape(-1, 3)
            )
        )
        self._cell_volume = np.asarray(fvm.gather_cell_volume(), dtype=np.float64).reshape(-1)
        self._wall_patches = [
            boundary_condition.name
            for boundary_condition in fvm.case.boundaries
            if boundary_condition.mesh_type == "wall"
        ]
        wall_triangles = fvm.gather_wall_surface_triangles()
        if wall_triangles is not None:
            wall_triangles = frame.to_body(frame.to_frame(wall_triangles))
        self._wall_triangles = wall_triangles

    def _lattice_plane_rows(self) -> list[log_style.Row]:
        """Return the log rows of the streamwise planes that bound the transfer zones."""
        if self._transfer_lattice is None:
            return []
        geometry_rows: list[log_style.Row] = []
        velocity = np.asarray(self.config.freestream_velocity, dtype=np.float64)
        streamwise_axis = int(np.argmax(np.abs(velocity)))
        downstream_is_maximum = velocity[streamwise_axis] >= 0.0
        axis_name = "xyz"[streamwise_axis]
        lattice = self._transfer_lattice
        planes = lattice.origin[streamwise_axis] + self.particle_spacing * np.arange(
            lattice.shape[streamwise_axis]
        )
        blend_weight_grid = lattice.blending_weight.reshape(lattice.shape)
        plane_blend_weight = np.max(
            np.moveaxis(blend_weight_grid, streamwise_axis, 0).reshape(len(planes), -1),
            axis=1,
        )
        fvm_transfer_planes = planes[plane_blend_weight > 0.0]
        face_index = 2 * streamwise_axis + int(downstream_is_maximum)
        face = self._transfer_region_bounds[face_index]
        remeshing_edge = lattice.remeshing_region_bounds[face_index]
        beyond_face = planes > face if downstream_is_maximum else planes < face
        inside_remeshing = (
            planes <= remeshing_edge if downstream_is_maximum else planes >= remeshing_edge
        )
        beyond_remeshing = ~inside_remeshing
        support_edge = remeshing_edge + (
            2.0 * self.particle_spacing if downstream_is_maximum else -2.0 * self.particle_spacing
        )
        inside_m4_support = (
            planes <= support_edge if downstream_is_maximum else planes >= support_edge
        )

        def downstream_extreme(values: np.ndarray) -> float:
            return float(values.max() if downstream_is_maximum else values.min())

        def upstream_extreme(values: np.ndarray) -> float:
            return float(values.min() if downstream_is_maximum else values.max())

        fluid_cell_coordinate = self._cell_centre[self._fvm_transfer_cell_mask, streamwise_axis]
        geometry_rows.extend(
            (
                (
                    f"last FVM cell centre, {axis_name}",
                    f"{downstream_extreme(fluid_cell_coordinate):.6f}",
                    "m",
                ),
                (
                    f"transfer surface, {axis_name}",
                    f"{face:.6f}",
                    "m",
                ),
                (
                    f"last plane with FVM vorticity, {axis_name}",
                    f"{downstream_extreme(fvm_transfer_planes):.6f}",
                    "m",
                ),
                (
                    f"first plane of the inset band, {axis_name}",
                    f"{upstream_extreme(planes[beyond_face]):.6f}",
                    "m",
                ),
                (
                    f"last plane of the remeshing region, {axis_name}",
                    f"{downstream_extreme(planes[inside_remeshing]):.6f}",
                    "m",
                ),
                (
                    f"first plane of the kept particles, {axis_name}",
                    f"{upstream_extreme(planes[beyond_remeshing]):.6f}",
                    "m",
                ),
                (
                    f"last plane of the M4' support, {axis_name}",
                    f"{downstream_extreme(planes[inside_m4_support]):.6f}",
                    "m",
                ),
                (
                    f"last transfer-lattice plane, {axis_name}",
                    f"{downstream_extreme(planes):.6f}",
                    "m",
                ),
            )
        )
        return geometry_rows

    def build(self, fvm: FVMSolver, lattice_anchor: np.ndarray | None, *, log: bool = True) -> None:
        """Build the transfer lattice, the interpolation stencils and the solid masks.

        Parameters
        ----------
        fvm : FVMSolver
            Solver whose cells and walls :meth:`read_mesh` read.
        lattice_anchor : numpy.ndarray or None
            A node of the transfer lattice in body coordinates, in m: the
            :meth:`natural_lattice_anchor`, or one shifted by whole particle
            spacings or less to the phase shared by several domains. ``None``
            on a rank without the gathered cells.
        log : bool, default=True
            Whether to log the replacement region; a deforming mesh rebuilds
            it every interval without.

        Raises
        ------
        RuntimeError
            If cell-centre/volume counts disagree, values are non-finite, or a
            required lattice/solid representation cannot be built.
        ValueError
            If transfer bounds or method-specific geometry is invalid.

        Notes
        -----
        Partitioned FVM getters are collective. This method mutates only
        transfer metadata and interpolation caches; it does not modify FVM
        fields, VPM particles, or either accepted clock.
        """
        wall_patches = self._wall_patches
        wall_triangles = self._wall_triangles
        comm = fvm.parallel.comm
        with collective_phase(comm, "transfer geometry"):
            if len(self._cell_centre) == 0:
                self._build_face_cell_index()
                return
            if len(self._cell_volume) != len(self._cell_centre):
                raise RuntimeError("FVM cell-centre and cell-volume counts do not match")
            _validate_particle_sources(
                self._cell_centre,
                self._cell_volume,
                np.zeros_like(self._cell_centre),
            )
            self._cell_tree = cKDTree(self._cell_centre)

            self._solid_bodies = ()
            if wall_triangles is not None and len(wall_triangles):
                self._solid_bodies = (TriangulatedWall(wall_triangles, self._fvm_domain_bounds),)
            elif wall_patches:
                raise RuntimeError("Body-fitted transfer requires the FVM wall surface triangles")
            self.solid_boundary = SolidBoundary(self._solid_bodies) if self._solid_bodies else None
            if (
                self.solid_boundary is not None
                and self._frame is not None
                and (
                    self._frame.moves
                    or (fvm.mesh_motion is not None and fvm.mesh_motion.deformation is not None)
                )
                and self._vpm_lattice is not None
            ):
                # Deforming walls: the particle solver holds the walls of the
                # last transfer, the transfer those of the accepted mesh.
                self._wall_scatter_correction = self._body_wall_scatter_correction()
            if lattice_anchor is None:
                raise RuntimeError("the transfer lattice of the gathered cells needs an anchor")
            self._lattice_anchor = np.array(lattice_anchor, dtype=np.float64)
            self._velocity_interpolator = FVMVelocityInterpolator(
                self._cell_centre,
                self._cell_tree,
                neighbour_count=4,
                solid_boundary=self.solid_boundary,
            )

            if self._cell_tree is None:
                raise RuntimeError("the vorticity transfer requires an FVM cell search tree")

            def mesh_weight_at_node(points: np.ndarray) -> np.ndarray:
                # The distance to a cell centre is not a fluid-domain test:
                # coarse or anisotropic cells span many particles. Solid
                # exclusion uses the wall geometry, independently of h.
                domain = self._fvm_domain_bounds
                roundoff = 64 * np.finfo(float).eps * np.maximum(1.0, np.abs(domain))
                return np.all(
                    (points >= domain[::2] - roundoff[::2])
                    & (points <= domain[1::2] + roundoff[1::2]),
                    axis=1,
                ).astype(np.float64)

            has_solid = self.solid_boundary is not None

            def fluid_weight_at_node(points: np.ndarray) -> np.ndarray:
                # The weight is one at d >= 0, so only points in the solid need their distance.
                return _smoothstep(
                    self._signed_solid_distance(points, 0.0),
                    -self.particle_spacing,
                    0.0,
                )

            def interior_at_node(points: np.ndarray) -> np.ndarray:
                return self._points_in_solid(points, include_boundary=False)

            self._transfer_lattice = build_transfer_lattice(
                self._transfer_region_bounds,
                self.particle_spacing,
                remeshing_extension_length=self.remeshing_extension_length,
                blend_start_depth=self.blend_start_depth,
                blend_end_depth=self.blend_end_depth,
                band_weight=self.band_weight,
                band_depth=self.band_depth,
                lattice_anchor=self._lattice_anchor,
                mesh_weight_at_node=mesh_weight_at_node,
                fluid_weight_at_node=fluid_weight_at_node if has_solid else None,
                interior_at_node=interior_at_node if has_solid else None,
                solid_boundary=self.solid_boundary,
                wall_scatter_correction=self._wall_scatter_correction,
                slip_slab=self._slip_slab,
            )
            self._fvm_solid_mask = self._points_in_solid(
                self._cell_centre,
                include_boundary=True,
            )
            inside = np.all(
                (self._cell_centre >= self._transfer_region_bounds[::2])
                & (self._cell_centre <= self._transfer_region_bounds[1::2]),
                axis=1,
            )
            self._fvm_transfer_cell_mask = inside & ~self._fvm_solid_mask
            fluid_cell_count = int(np.count_nonzero(self._fvm_transfer_cell_mask))
            if fluid_cell_count == 0:
                raise ValueError("the transfer region contains no FVM fluid cell centre")
            self._build_face_cell_index()
            lattice_count = (
                len(self._transfer_lattice.positions) if self._transfer_lattice is not None else 0
            )
            geometry_rows = self._lattice_plane_rows()
            if not log:
                return
            logger.info(
                format_coupler_log(
                    "replacement region",
                    ("fvm fluid cells", f"{fluid_cell_count:,}"),
                    *(
                        (("blending", "off"),)
                        if self.blend_end_depth == 0.0
                        else (
                            ("blend start depth, delta_0", f"{self.blend_start_depth:.4g}", "m"),
                            ("blend end depth, delta_1", f"{self.blend_end_depth:.4g}", "m"),
                        )
                    ),
                    (
                        "remeshing extension, L_remesh",
                        f"{self.remeshing_extension_length:.4g}",
                        "m",
                    ),
                    ("transfer-lattice nodes", f"{lattice_count:,}"),
                    *geometry_rows,
                    ("fvm target strength", "Stokes integral of the reconstructed FVM velocity"),
                )
            )

    def _transfer_on_lattice(
        self,
        vpm,
        *,
        fvm_velocity: np.ndarray,
        fvm_velocity_gradient: np.ndarray,
    ) -> TransferResult:
        """Transfer the FVM vorticity of one accepted FVM state on the transfer lattice."""
        if self._transfer_lattice is None or self._velocity_interpolator is None:
            raise RuntimeError("the transfer lattice was not initialized")
        has_solid = self.solid_boundary is not None

        def fluid_weight(points: np.ndarray) -> np.ndarray:
            # The weight is one at d >= 0, so only points in the solid need their distance.
            distance = self.solid_boundary.signed_distance_near(points, 0.0)
            return _smoothstep(distance, -self.particle_spacing, 0.0)

        def in_solid(points: np.ndarray) -> np.ndarray:
            return self._points_in_solid(points, include_boundary=False)

        lattice = self._transfer_lattice
        slab_bounds = self._transfer_region_bounds if self._slip_slab else None
        # Only the stencil geometry is cached: every coupling iteration supplies new fields.
        needed = (lattice.mesh_weight > 0.0) | (lattice.fluid_weight < 1.0)
        if slab_bounds is not None:
            plane = 1.0e-8 * self.particle_spacing
            needed &= (lattice.positions[:, 2] >= slab_bounds[4] - plane) & (
                lattice.positions[:, 2] <= slab_bounds[5] + plane
            )
        if self._target_stencils is None:
            stencils = []
            positions = lattice.positions[needed]
            node = np.column_stack(np.unravel_index(np.flatnonzero(needed), lattice.shape))
            for axis in range(3):
                # The face of a node on its upper side is the lower face of the next
                # node: each face midpoint is sampled once and read by both nodes.
                face_shape = list(lattice.shape)
                face_shape[axis] += 1
                upper = node.copy()
                upper[:, axis] += 1
                face, first, user = np.unique(
                    np.concatenate(
                        (
                            np.ravel_multi_index(upper.T, face_shape),
                            np.ravel_multi_index(node.T, face_shape),
                        )
                    ),
                    return_index=True,
                    return_inverse=True,
                )
                del face
                query = np.concatenate((positions, positions))[first]
                query[:, axis] += (
                    np.where(first < len(positions), 0.5, -0.5) * self.particle_spacing
                )
                reflected = np.zeros(len(query), dtype=bool)
                if slab_bounds is not None:
                    below = query[:, 2] < slab_bounds[4]
                    above = query[:, 2] > slab_bounds[5]
                    query[below, 2] = 2.0 * slab_bounds[4] - query[below, 2]
                    query[above, 2] = 2.0 * slab_bounds[5] - query[above, 2]
                    reflected = below | above
                    if np.any((query[:, 2] < slab_bounds[4]) | (query[:, 2] > slab_bounds[5])):
                        raise RuntimeError(
                            "the FVM target strength needs more than one slab reflection"
                        )
                # The weight is one from one particle spacing off the wall, so the
                # points beyond it need no distance.
                wall_weight = (
                    _smoothstep(
                        self.solid_boundary.signed_distance_near(query, self.particle_spacing),
                        0.0,
                        self.particle_spacing,
                    )
                    if has_solid
                    else np.ones(len(query))
                )
                fluid = wall_weight > 0.0
                stencil = self._velocity_interpolator.prepare(query[fluid])
                solid = wall_weight < 1.0
                stencils.append(
                    (
                        user[: len(positions)],
                        user[len(positions) :],
                        fluid,
                        wall_weight[fluid],
                        reflected,
                        stencil,
                        (solid, query[solid], 1.0 - wall_weight[solid]),
                    )
                )
            self._target_stencils = stencils

        def fvm_target_at_node(points: np.ndarray) -> np.ndarray:
            # Stokes integral of n x u on the six face midpoints of each lattice cube.
            # The velocity is zero in a solid at rest in body coordinates, and
            # that of the deformation in a deforming solid.
            strength = np.zeros((np.count_nonzero(needed), 3), dtype=np.float64)
            for axis, (
                upper_face,
                lower_face,
                fluid,
                weight,
                reflected,
                stencil,
                (solid, solid_query, solid_weight),
            ) in enumerate(self._target_stencils):
                velocity = np.zeros((len(fluid), 3), dtype=np.float64)
                velocity[fluid] = (
                    stencil.sample(fvm_velocity, fvm_velocity_gradient) * weight[:, None]
                )
                if self.solid_velocity is not None and len(solid_query):
                    velocity[solid] += solid_weight[:, None] * self.solid_velocity(solid_query)
                velocity[reflected, 2] *= -1.0
                normal = np.zeros(3)
                normal[axis] = 1.0
                strength += self.particle_spacing**2 * cross(
                    normal, velocity[upper_face] - velocity[lower_face]
                )
            target = np.zeros_like(points)
            target[needed] = strength
            return target

        return transfer_vorticity_to_particles(
            vpm,
            lattice=self._transfer_lattice,
            fvm_target_strength_at_node=fvm_target_at_node,
            particle_fluid_weight=fluid_weight if has_solid else None,
            particle_in_solid=in_solid if has_solid else None,
            strength_threshold=self.interval_strength_threshold(),
            surface_strength_threshold=self.surface_strength_threshold,
            core_radius_ratio=self.core_radius_ratio,
            kinematic_viscosity=self.kinematic_viscosity,
            freestream_speed=float(np.linalg.norm(self.config.freestream_velocity_vector)),
            time_step_size=self.coupling_time_step_size,
            max_moment_correction_fraction=self.max_moment_correction_fraction,
            circulation_budget_limit=self.circulation_budget_limit,
            wall_circulation_ratio_bounds=self.wall_circulation_ratio_bounds,
            frame=self._frame if self._frame is not None and self._frame.moves else None,
        )

    def interval_strength_threshold(self) -> float:
        """Return the strength threshold of the replacement region for the current interval, m^3/s.

        It is ``tau_transfer h^3 sqrt(U dt / h)``, at least the GBD threshold at the transfer
        surface, so the removal per convective time ``h / U`` does not depend on the interval. ``U`` is the coupler's
        reference speed of the outer boundary (:func:`boundary.reference_speed`), the
        free-stream speed or the RMS particle speed there, whichever is larger.
        """
        factor = np.sqrt(
            self.reference_speed * self.coupling_time_step_size / self.particle_spacing
        )
        return max(self.strength_threshold * float(factor), self.surface_strength_threshold)

    def transfer(
        self,
        vpm: VPMSolver,
        velocity: np.ndarray,
        velocity_gradient: np.ndarray,
    ) -> TransferResult:
        """Transfer the vorticity of one accepted FVM state to the particles.

        Parameters
        ----------
        vpm : VPMSolver
            Particle solver of the root rank. Its particle fields and source
            caches are replaced in one step on success.
        velocity : ndarray, shape (M, 3)
            Accepted cell-centred FVM velocity in m/s, ordered like the FVM
            cells read by :meth:`setup`.
        velocity_gradient : ndarray, shape (M, 3, 3)
            Accepted FVM gradient in 1/s with
            ``G[i, j] = d(u_j)/d(x_i)``; with the velocity it reconstructs the
            FVM velocity at the faces of each lattice cube.

        Returns
        -------
        TransferResult
            Particle counts, weak-strength removal and
            conservation of the total strength and impulse of this transfer.

        Raises
        ------
        RuntimeError
            If :meth:`setup` has not run, or a conservation or capacity check
            of the new particle state fails.
        ValueError
            If the velocity or gradient count differs from the FVM cell count.

        Notes
        -----
        The method increments :attr:`step`, updates the transfer-surface
        diagnostics and replaces the accepted VPM particle state. The new state
        is checked before the particles are replaced, so a failed check leaves
        them unchanged; no FVM array is modified.
        """
        self.step += 1
        if (
            self._transfer_region_bounds is None
            or self._cell_centre is None
            or self._cell_volume is None
        ):
            raise RuntimeError("VorticityTransfer.setup() has not read the FVM cells")
        velocity_values = np.asarray(velocity, dtype=np.float64).reshape(-1, 3)
        gradient_values = np.asarray(velocity_gradient, dtype=np.float64).reshape(-1, 3, 3)
        if len(velocity_values) != len(self._cell_centre) or len(gradient_values) != len(
            self._cell_centre
        ):
            raise ValueError("FVM velocity, gradient, and cell-centre counts must match")

        self.last_transfer_surface_flow = self.check_transfer_surface_flow(velocity_values)
        self.last_transfer_surface_vorticity = self.check_transfer_surface_vorticity(
            gradient_values
        )
        if self._lattice_anchor is None:
            raise RuntimeError("VorticityTransfer.setup() did not resolve a lattice anchor")
        result = self._transfer_on_lattice(
            vpm,
            fvm_velocity=velocity_values,
            fvm_velocity_gradient=gradient_values,
        )
        if self.step % self.diagnostic_interval == 0:
            logger.info(_transfer_log_record(self.step, result))
        if result.moment_fallback_component_count:
            logger.warning(
                format_coupler_log(
                    "moment correction fallback",
                    ("coupling step", self.step),
                    (
                        "fluid components without a correction",
                        result.moment_fallback_component_count,
                    ),
                    (
                        "their strength, l1",
                        f"{result.moment_fallback_vortex_strength_l1:.3e}",
                        "m^3/s",
                    ),
                )
            )
        return result


class ParticleSetBalance:
    """Change of the strength balance of the whole particle set since the first transfer.

    The balance is the net strength of the particles plus the strength the
    outflow fringe has removed. In three dimensions the strengths of a complete
    vorticity field sum to zero, so the balance changes only through an
    unresolved transfer or particle step. With several FVM domains it is
    measured once all of them have transferred.

    Parameters
    ----------
    config : CouplerConfig
        Supplies ``particle_net_strength_warning`` and ``particle_net_strength_limit``.
    diagnostic_interval : int
        Coupling steps between two warnings while the balance stays above the warning.
    """

    def __init__(self, config, diagnostic_interval: int) -> None:
        self.warning = config.particle_net_strength_warning
        self.limit = config.particle_net_strength_limit
        self.diagnostic_interval = int(diagnostic_interval)
        self.baseline: np.ndarray | None = None
        self._above_warning = False

    def update(self, result: TransferResult, step: int) -> TransferResult:
        """Return ``result`` with ``particle_set_net_strength_fraction``; warn or stop on its growth.

        ``result`` is the last transfer of the interval, whose particle-set
        fields describe the particles after every domain transferred. The check
        follows the particle state just written, so a stop leaves the run at its
        last backup.
        """
        balance = result.particle_set_vortex_strength_net + result.fringe_removed_vortex_strength
        if self.baseline is None:
            self.baseline = balance.copy()
        fraction = float(
            np.linalg.norm(balance - self.baseline)
            / (result.particle_set_vortex_strength_l1 + 1.0e-30)
        )
        if self.limit is not None and fraction > self.limit:
            raise RuntimeError(
                "the particle-set strength balance (net strength plus the strength removed "
                f"by the outflow fringe) changed by {fraction:.3e} of the particle L1 norm "
                f"since the first transfer, above the limit {self.limit:.3e}"
            )
        above = self.warning is not None and fraction > self.warning
        crossed = above and not self._above_warning
        self._above_warning = above
        if above and (crossed or step % self.diagnostic_interval == 0):
            logger.warning(
                format_coupler_log(
                    "particle-set net strength",
                    ("coupling step", step),
                    ("balance change, of L1", f"{fraction:.3e}"),
                    ("warning above", f"{self.warning:.3e}"),
                )
            )
        return replace(result, particle_set_net_strength_fraction=fraction)


__all__ = [
    "ParticleSetBalance",
    "TransferResult",
    "VorticityTransfer",
    "remeshing_extension_length",
    "transfer_vorticity_to_particles",
]
