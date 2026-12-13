"""Conservative regularization of a distorted vortex-particle cloud.

This is the most invasive stabilization worker: it rebuilds the cloud on a
Gaussian redistribution grid, which restores overlap but throws away the
Lagrangian history of the discretization.  It therefore runs only when the
discretization-resolution_metrics diagnostics say the current cloud has stopped being a
faithful vorticity field, and it enforces its own admissibility rules before it
lets the new field stand:

* vector strength, linear impulse, and finite-core angular impulse are
  restored by a minimum-norm correction and re-checked after the upload;
* a candidate that dissipates both energy and enstrophy is taken directly,
  otherwise enstrophy is restored exactly along a moment-preserving direction;
* every accepted event stays inside the declared dissipation limits, and a
  rejected one restores the original field before raising.

The global judgement of whether the event helped is left to
:class:`~openonda.vpm.stabilization.manager.StabilizationManager`.

The explicit transfer-only mode keeps the Gaussian remap and moment correction
but omits the stabilizing adjustments. Its signed quadratic transfer is audited
against symmetric error bounds; it never broadens cores or projects the field.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from openonda.core.cleanup import on_failure

from ..diagnostics.resolution import particle_resolution_metrics

if TYPE_CHECKING:
    from ..config.types import StabilizationConfig
    from ..numerics.fourier_integrals import CartesianGrid
    from .context import StabilizationContext

ENSTROPHY_RESTORATION_TOLERANCE = 1.0e-4  # float32 reduction roundoff scale


def _transfer_integrals(
    position: np.ndarray,
    strength: np.ndarray,
    core_radius: np.ndarray,
    volume: np.ndarray,
    grid: CartesianGrid,
) -> dict:
    """Measure every side of a remap on the same periodic quadratic form.

    Particle count must not switch a transfer audit between unbounded direct
    energy and periodic FFT energy. Trial measurements never touch the solver's
    accepted diagnostic history or its persistent grid.
    """
    from ..numerics.fourier_integrals import gaussian_fourier_integrals

    result = gaussian_fourier_integrals(
        position, strength, core_radius, volume, grid=grid, radius_expansion_order=6
    )
    for name, tolerance in (("total_kinetic_energy", 1e-3), ("total_enstrophy", 5e-3)):
        value = getattr(result, name)
        previous = getattr(result, "previous_order_" + name)
        if not np.isfinite(value) or abs(value - previous) > tolerance * max(abs(value), 1e-30):
            raise ValueError(f"remeshing {name} transfer audit has not converged in core expansion")
    return {
        name: getattr(result, name)
        for name in ("total_kinetic_energy", "total_enstrophy", "total_helicity")
    }


@dataclass(frozen=True)
class RegularizationOutcome:
    """What one accepted regularization event did, in one line of numbers."""

    particles_before: int
    particles_after: int
    total_kinetic_energy_change_relative: float
    total_enstrophy_change_relative: float
    projected: bool
    total_kinetic_energy_transfer: float
    total_enstrophy_transfer: float

    @property
    def detail(self) -> str:
        """Return a compact human-readable summary of the accepted event."""
        return (
            f"dE/E={self.total_kinetic_energy_change_relative:.2e}, dZ/Z={self.total_enstrophy_change_relative:.2e}"
            + (", solenoidal projection" if self.projected else "")
        )


def _regularization_triggered(
    resolution_metrics: dict[str, float],
    core_radius: np.ndarray,
    *,
    divergence_trigger: float | None,
    misalignment_trigger: float | None,
    core_radius_trigger: float | None,
) -> bool:
    """Return whether any enabled cloud-resolution_metrics trigger requests redistribution."""
    divergence_exceeded = divergence_trigger is not None and (
        resolution_metrics["vorticity_divergence_error"] > divergence_trigger
    )
    misalignment_exceeded = misalignment_trigger is not None and (
        resolution_metrics["vortex_strength_misalignment_degrees"] > misalignment_trigger
    )
    radius_exceeded = core_radius_trigger is not None and (
        float(np.max(core_radius, initial=0.0)) >= core_radius_trigger
    )
    return divergence_exceeded or misalignment_exceeded or radius_exceeded


def _restore_enstrophy(
    cfg: StabilizationConfig,
    nullspace,
    moment_corrected: np.ndarray,
    candidate: np.ndarray,
    candidate_integrals: dict,
    candidate_energy_change: float,
    candidate_enstrophy_change: float,
    before_integrals: dict,
    upload_and_integrate,
) -> tuple[float, np.ndarray, dict]:
    """Add the moment-preserving direction that restores the enstrophy with the least energy loss.

    Returns the relative energy change, the uploaded strength and its integrals.
    """
    direction = nullspace.to_correction(moment_corrected / nullspace.sqrt_volume[:, None])
    direction_norm = float(np.linalg.norm(direction))
    vortex_strength_norm = float(np.linalg.norm(moment_corrected))
    # The direction is the strength's own moment-preserving part; at
    # round-off size relative to the strength no such direction exists.
    if direction_norm <= np.sqrt(np.finfo(float).eps) * vortex_strength_norm:
        raise RuntimeError("regularization has no enstrophy-restoration direction")
    direction *= vortex_strength_norm / direction_norm
    _, plus_integrals = upload_and_integrate(moment_corrected + direction)
    _, minus_integrals = upload_and_integrate(moment_corrected - direction)
    candidate_enstrophy = float(candidate_integrals["total_enstrophy"])
    target_enstrophy = float(before_integrals["total_enstrophy"])
    linear = 0.5 * (
        float(plus_integrals["total_enstrophy"]) - float(minus_integrals["total_enstrophy"])
    )
    quadratic = (
        0.5 * (float(plus_integrals["total_enstrophy"]) + float(minus_integrals["total_enstrophy"]))
        - candidate_enstrophy
    )
    roots = np.roots((quadratic, linear, candidate_enstrophy - target_enstrophy))
    real_roots = sorted(
        (float(value.real) for value in roots if np.isfinite(value) and abs(value.imag) <= 1.0e-9),
        key=abs,
    )
    if not real_roots:
        raise RuntimeError("regularization could not restore enstrophy")

    admissible: list[tuple[float, np.ndarray, dict]] = []
    rejected: list[str] = []
    energy_before = float(before_integrals["total_kinetic_energy"])
    energy_scale = max(abs(energy_before), np.finfo(float).tiny)
    enstrophy_scale = max(abs(target_enstrophy), np.finfo(float).tiny)
    for multiplier in real_roots:
        uploaded, trial_integrals = upload_and_integrate(
            candidate.astype(np.float64) + multiplier * direction
        )
        trial_energy_change = (
            float(trial_integrals["total_kinetic_energy"]) - energy_before
        ) / energy_scale
        trial_enstrophy_change = (
            float(trial_integrals["total_enstrophy"]) - target_enstrophy
        ) / enstrophy_scale
        if (
            -cfg.regularization_total_kinetic_energy_dissipation_limit
            <= trial_energy_change
            <= 1.0e-7
            and abs(trial_enstrophy_change) <= ENSTROPHY_RESTORATION_TOLERANCE
        ):
            admissible.append((trial_energy_change, uploaded.copy(), trial_integrals))
        else:
            rejected.append(
                f"lambda={multiplier:.3e}: dE/E={trial_energy_change:.3e}, "
                f"dZ/Z={trial_enstrophy_change:.3e}"
            )
    if not admissible:
        raise RuntimeError(
            "regularization candidate changed "
            f"dE/E={candidate_energy_change:.3e}, "
            f"dZ/Z={candidate_enstrophy_change:.3e}; "
            "no dissipative enstrophy-preserving root (" + "; ".join(rejected) + ")"
        )

    # Choose the admissible root with the least energy loss.
    total_kinetic_energy_change_relative, uploaded, after_integrals = max(
        admissible, key=lambda item: item[0]
    )
    uploaded, after_integrals = upload_and_integrate(uploaded)
    return total_kinetic_energy_change_relative, uploaded, after_integrals


def _moment_errors(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    core_radius: np.ndarray,
    before_moments: tuple,
    after_moments: tuple,
) -> dict[str, float]:
    """Return the relative change of total strength, linear and angular impulse."""
    impulse_scale = max(
        0.5
        * float(np.linalg.norm(np.cross(position, vortex_strength), axis=1).sum(dtype=np.float64)),
        np.finfo(float).tiny,
    )
    angular_terms = (
        np.cross(position, np.cross(position, vortex_strength)) / 3.0
        - core_radius[:, None] ** 2 * vortex_strength / 3.0
    )
    angular_scale = max(
        float(np.linalg.norm(angular_terms, axis=1).sum(dtype=np.float64)),
        np.finfo(float).tiny,
    )
    errors = {
        "vortex_strength": float(np.linalg.norm(after_moments[0] - before_moments[0]))
        / max(before_moments[1], np.finfo(float).tiny),
        "linear_impulse": float(np.linalg.norm(after_moments[2] - before_moments[2]))
        / impulse_scale,
        "angular_impulse": float(np.linalg.norm(after_moments[3] - before_moments[3]))
        / angular_scale,
    }
    return errors


def regularize(ctx: StabilizationContext, cfg: StabilizationConfig) -> RegularizationOutcome | None:
    """Redistribute the cloud if its resolution_metrics has fallen below the triggers.

    Returns ``None`` when the resolution_metrics triggers are not met and nothing was done.
    """

    from ..config.divergence_relaxation import DivergenceRelaxationConfig
    from .divergence_relaxation import (
        _MomentNullspace,
        constrained_divergence_relaxation,
        gaussian_invariant_rows,
    )
    from .filament_refinement import gaussian_particle_moments

    particles = ctx.particles
    position = particles.position_cpu().astype(np.float64)
    vortex_strength = particles.vortex_strength_cpu().astype(np.float64)
    core_radius = particles.core_radius_cpu().astype(np.float64)
    particle_volume = particles.particle_volume_cpu().astype(np.float64)
    kinematic_viscosity = particles.kinematic_viscosity_cpu().astype(np.float64)
    if len(position) == 0:
        return

    before_metrics = particle_resolution_metrics(
        position, vortex_strength, core_radius, slip_slab=ctx.slip_slab
    )
    particle_capacity = particles.capacity
    spacing = float(cfg.regularization_grid_spacing)
    if not _regularization_triggered(
        before_metrics,
        core_radius,
        divergence_trigger=cfg.regularization_divergence_trigger,
        misalignment_trigger=cfg.regularization_misalignment_trigger,
        core_radius_trigger=cfg.regularization_core_radius_trigger,
    ):
        return

    # Between slip planes the slab moments of the spanwise strength are the invariants.
    slip_slab = ctx.slip_slab
    slab = slip_slab is not None
    before_moments = gaussian_particle_moments(
        position, vortex_strength, core_radius, slip_slab=slab
    )
    old_state = {
        "position": position.astype(ctx.np_dtype),
        "velocity": particles.velocity_cpu().astype(ctx.np_dtype),
        "vortex_strength": vortex_strength.astype(ctx.np_dtype),
        "core_radius": core_radius.astype(ctx.np_dtype),
        "particle_volume": particle_volume.astype(ctx.np_dtype),
        "kinematic_viscosity": kinematic_viscosity.astype(ctx.np_dtype),
        "eddy_viscosity": particles.eddy_viscosity_cpu().astype(ctx.np_dtype),
        "zone_id": particles.zone_id_cpu().astype(np.int32),
        "group_id": particles.group_id_cpu().astype(np.int32),
    }
    removed_before = ctx.state.particles_removed
    vortex_strength_removed_before = ctx.state.vortex_strength_removed.copy()
    configured_core_radius = cfg.regularization_core_radius
    from .remeshing import gaussian_core_remesh

    # Gaussian redistribution preserves variable source-core variance.  The
    # container capacity is the sole limit on the particle count; the remesher rejects a
    # proposal that cannot satisfy both that limit and the tail budget.
    proposal = gaussian_core_remesh(
        particles,
        spacing=spacing,
        core_radius=(configured_core_radius or float(np.min(core_radius))),
        tail_budget=cfg.regularization_tail_budget,
        max_particles=particle_capacity,
        solenoidal=cfg.regularization_solenoidal_remesh,
        preserve_groups=cfg.regularization_preserve_groups,
        slip_slab=slip_slab,
    )
    new_position = np.asarray(proposal["position"], dtype=np.float64)
    proposed_vortex_strength = np.asarray(proposal["vortex_strength"], dtype=np.float64)
    new_core_radius = np.asarray(proposal["core_radius"], dtype=np.float64)
    new_particle_volume = np.asarray(proposal["particle_volume"], dtype=np.float64)
    count = len(new_position)
    new_velocity = np.asarray(proposal["velocity"], dtype=ctx.np_dtype)
    new_kinematic_viscosity = np.asarray(proposal["kinematic_viscosity"], dtype=ctx.np_dtype)
    new_eddy_viscosity = np.asarray(proposal["eddy_viscosity"], dtype=ctx.np_dtype)
    new_zone_id = np.asarray(proposal["zone_id"], dtype=np.int32)
    new_group_id = np.asarray(proposal["group_id"], dtype=np.int32)
    from ..numerics.fourier_integrals import _grid_for_particles

    audit_grid = _grid_for_particles(
        np.vstack((position, new_position)),
        spacing,
        padding=max(3, int(np.ceil(3 * float(core_radius.max()) / spacing))),
        slip_slab=slip_slab,
    )
    if np.prod(audit_grid.shape, dtype=np.int64) * 8 > 16_000_000:
        raise ValueError("remeshing transfer audit exceeds 16 million padded grid nodes")
    before_integrals = _transfer_integrals(
        position, vortex_strength, core_radius, particle_volume, audit_grid
    )

    def upload_and_integrate(vortex_strength: np.ndarray) -> tuple[np.ndarray, dict]:
        uploaded_vortex_strength = np.asarray(vortex_strength, dtype=ctx.np_dtype)
        ctx.mutations.replace(
            position=np.asarray(proposal["position"], dtype=ctx.np_dtype),
            velocity=new_velocity,
            vortex_strength=uploaded_vortex_strength,
            core_radius=np.asarray(proposal["core_radius"], dtype=ctx.np_dtype),
            particle_volume=np.asarray(proposal["particle_volume"], dtype=ctx.np_dtype),
            kinematic_viscosity=new_kinematic_viscosity,
            eddy_viscosity=new_eddy_viscosity,
            zone_id=new_zone_id,
            group_id=new_group_id,
        )
        integrals = _transfer_integrals(
            particles.position_cpu(),
            particles.vortex_strength_cpu(),
            particles.core_radius_cpu(),
            particles.particle_volume_cpu(),
            audit_grid,
        )
        return uploaded_vortex_strength, integrals

    def restore_old_field() -> None:
        ctx.mutations.replace(**old_state)
        ctx.state.particles_removed = removed_before
        ctx.state.vortex_strength_removed = vortex_strength_removed_before

    def evaluate_moment_corrected_candidate() -> tuple:
        candidate_core_radius = np.asarray(proposal["core_radius"], dtype=np.float64)
        candidate_nullspace = _MomentNullspace(
            gaussian_invariant_rows(new_position, candidate_core_radius, slip_slab=slab),
            new_particle_volume,
        )
        proposed_moments = gaussian_particle_moments(
            new_position,
            proposed_vortex_strength,
            candidate_core_radius,
            slip_slab=slab,
        )
        moment_change = np.concatenate(
            (
                before_moments[0] - proposed_moments[0],
                before_moments[2] - proposed_moments[2],
                before_moments[3] - proposed_moments[3],
            )
        )
        corrected = proposed_vortex_strength + candidate_nullspace.correction_for_moment_change(
            moment_change
        )
        if cfg.regularization_preserve_groups:
            corrected = proposed_vortex_strength.copy()
            old_labels = np.column_stack((old_state["group_id"], old_state["zone_id"]))
            new_labels = np.column_stack((new_group_id, new_zone_id))
            for label in np.unique(new_labels, axis=0):
                old = np.all(old_labels == label, axis=1)
                new = np.all(new_labels == label, axis=1)
                target = gaussian_particle_moments(
                    position[old], vortex_strength[old], core_radius[old], slip_slab=slab
                )
                actual = gaussian_particle_moments(
                    new_position[new],
                    proposed_vortex_strength[new],
                    candidate_core_radius[new],
                    slip_slab=slab,
                )
                group_nullspace = _MomentNullspace(
                    gaussian_invariant_rows(
                        new_position[new], candidate_core_radius[new], slip_slab=slab
                    ),
                    new_particle_volume[new],
                )
                change = np.concatenate([target[index] - actual[index] for index in (0, 2, 3)])
                corrected[new] += group_nullspace.correction_for_moment_change(change)
        candidate, integrals = upload_and_integrate(corrected)
        total_kinetic_energy_change_relative = (
            float(integrals["total_kinetic_energy"])
            - float(before_integrals["total_kinetic_energy"])
        ) / max(abs(float(before_integrals["total_kinetic_energy"])), np.finfo(float).tiny)
        total_enstrophy_change_relative = (
            float(integrals["total_enstrophy"]) - float(before_integrals["total_enstrophy"])
        ) / max(abs(float(before_integrals["total_enstrophy"])), np.finfo(float).tiny)
        correction_relative = float(
            np.linalg.norm(candidate.astype(np.float64) - proposed_vortex_strength)
            / max(np.linalg.norm(proposed_vortex_strength), np.finfo(float).tiny)
        )
        return (
            candidate_core_radius,
            candidate_nullspace,
            corrected,
            candidate,
            integrals,
            total_kinetic_energy_change_relative,
            total_enstrophy_change_relative,
            correction_relative,
        )

    projection_result = None
    adaptive_core_used = False
    with on_failure(lambda _: restore_old_field()):
        (
            new_core_radius,
            nullspace,
            moment_corrected,
            candidate,
            candidate_integrals,
            candidate_energy_change,
            candidate_enstrophy_change,
            moment_correction_relative,
        ) = evaluate_moment_corrected_candidate()

        # Broaden a fixed regenerated core only when it would inject energy or enstrophy.
        if not cfg.regularization_transfer_only and configured_core_radius is not None:
            for retry in range(1, 9):
                if candidate_energy_change <= 1.0e-7 and candidate_enstrophy_change <= 1.0e-7:
                    break
                adaptive_core_used = True
                trial_core_radius = configured_core_radius * 1.05**retry
                proposal["core_radius"] = np.full(
                    count,
                    trial_core_radius,
                    dtype=ctx.np_dtype,
                )
                (
                    new_core_radius,
                    nullspace,
                    moment_corrected,
                    candidate,
                    candidate_integrals,
                    candidate_energy_change,
                    candidate_enstrophy_change,
                    moment_correction_relative,
                ) = evaluate_moment_corrected_candidate()
            if candidate_energy_change > 1.0e-7 or candidate_enstrophy_change > 1.0e-7:
                raise RuntimeError(
                    "regularization could not find a non-injecting Gaussian core: "
                    f"core_radius={float(new_core_radius.mean()):.3e}, "
                    f"dE/E={candidate_energy_change:.3e}, "
                    f"dZ/Z={candidate_enstrophy_change:.3e}"
                )

        if adaptive_core_used:
            ctx.logger.section(
                "regularization, adaptive core",
                ("core radius, configured", f"{configured_core_radius:.3e}", "m"),
                ("core radius, selected", f"{float(new_core_radius.mean()):.3e}", "m"),
            )

        if cfg.regularization_transfer_only or (
            -cfg.regularization_total_kinetic_energy_dissipation_limit
            <= candidate_energy_change
            <= 1.0e-7
            and -cfg.regularization_total_enstrophy_dissipation_limit
            <= candidate_enstrophy_change
            <= 1.0e-7
        ):
            uploaded = candidate
            after_integrals = candidate_integrals
            total_kinetic_energy_change_relative = candidate_energy_change
        else:
            total_kinetic_energy_change_relative, uploaded, after_integrals = _restore_enstrophy(
                cfg,
                nullspace,
                moment_corrected,
                candidate,
                candidate_integrals,
                candidate_energy_change,
                candidate_enstrophy_change,
                before_integrals,
                upload_and_integrate,
            )

        preliminary_metrics = particle_resolution_metrics(
            new_position,
            uploaded.astype(np.float64),
            new_core_radius,
            slip_slab=ctx.slip_slab,
        )
        if (
            not cfg.regularization_transfer_only
            and preliminary_metrics["vorticity_divergence_error"]
            > cfg.regularization_projection_trigger
        ):
            projection_result = constrained_divergence_relaxation(
                new_position,
                uploaded.astype(np.float64),
                new_core_radius,
                new_particle_volume,
                DivergenceRelaxationConfig(
                    grid_spacing=spacing,
                    max_projection_sweeps=1,
                    max_correction_norm=cfg.regularization_projection_max_correction,
                    max_residual_ratio=0.9,
                    total_kinetic_energy_tolerance=0.02,
                    total_enstrophy_tolerance=cfg.regularization_total_enstrophy_dissipation_limit,
                    total_helicity_tolerance=0.05,
                    variation_tolerance=0.05,
                    spectral_convergence_fraction=0.25,
                ),
                target_moments=(before_moments[0], before_moments[2], before_moments[3]),
                slip_slab=slip_slab,
            )
            uploaded, after_integrals = upload_and_integrate(projection_result.vortex_strength)

    audited = uploaded.astype(np.float64)
    after_moments = gaussian_particle_moments(
        new_position, audited, new_core_radius, slip_slab=slab
    )
    energy_transfer = float(after_integrals["total_kinetic_energy"]) - float(
        before_integrals["total_kinetic_energy"]
    )
    total_kinetic_energy_change_relative = energy_transfer / max(
        abs(float(before_integrals["total_kinetic_energy"])), np.finfo(float).tiny
    )
    total_enstrophy_change_relative = (
        float(after_integrals["total_enstrophy"]) - float(before_integrals["total_enstrophy"])
    ) / max(abs(float(before_integrals["total_enstrophy"])), np.finfo(float).tiny)
    energy_upper = (
        cfg.regularization_total_kinetic_energy_dissipation_limit
        if cfg.regularization_transfer_only
        else 1.0e-7
    )
    enstrophy_upper = (
        cfg.regularization_total_enstrophy_dissipation_limit
        if cfg.regularization_transfer_only
        else ENSTROPHY_RESTORATION_TOLERANCE
    )
    if (
        not -cfg.regularization_total_kinetic_energy_dissipation_limit
        <= total_kinetic_energy_change_relative
        <= energy_upper
    ):
        restore_old_field()
        raise RuntimeError(
            f"regularization changed energy by {total_kinetic_energy_change_relative:.3e}, outside its "
            "declared transfer interval"
        )
    if not (
        -cfg.regularization_total_enstrophy_dissipation_limit
        <= total_enstrophy_change_relative
        <= enstrophy_upper
    ):
        restore_old_field()
        raise RuntimeError(
            f"regularization changed enstrophy by {total_enstrophy_change_relative:.3e}, outside "
            "its declared transfer interval"
        )

    errors = _moment_errors(position, vortex_strength, core_radius, before_moments, after_moments)
    roundoff_limit = 1024.0 * np.finfo(ctx.np_dtype).eps
    if max(errors.values()) > roundoff_limit:
        restore_old_field()
        raise RuntimeError(
            "uploaded regularization exceeded its moment roundoff allowance: "
            + ", ".join(f"{name}={value:.3e}" for name, value in errors.items())
        )

    ctx.state.particles_removed = 0
    ctx.state.vortex_strength_removed = np.zeros(3, dtype=ctx.np_dtype)

    return RegularizationOutcome(
        particles_before=len(position),
        particles_after=len(new_position),
        total_kinetic_energy_change_relative=total_kinetic_energy_change_relative,
        total_enstrophy_change_relative=total_enstrophy_change_relative,
        projected=projection_result is not None or cfg.regularization_solenoidal_remesh,
        total_kinetic_energy_transfer=energy_transfer,
        total_enstrophy_transfer=float(after_integrals["total_enstrophy"])
        - float(before_integrals["total_enstrophy"]),
    )
