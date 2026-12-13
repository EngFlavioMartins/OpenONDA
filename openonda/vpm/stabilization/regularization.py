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


@dataclass
class _Candidate:
    """A moment-corrected regularization candidate uploaded to the particles."""

    core_radius: np.ndarray
    nullspace: object
    moment_corrected: np.ndarray
    uploaded: np.ndarray
    integrals: dict
    energy_change: float
    enstrophy_change: float


def _relative_change(after: dict, before: dict, name: str) -> float:
    return (float(after[name]) - float(before[name])) / max(
        abs(float(before[name])), np.finfo(float).tiny
    )


class _Regularization:
    """One regularization of the particle cloud: the remesh proposal, its uploads and the
    audit against the state before it.

    Parameters
    ----------
    ctx : StabilizationContext
        Particles, mutations and run state of the stabilization step.
    cfg : StabilizationConfig
        Regularization settings.
    state : dict[str, numpy.ndarray]
        Float64 position, vortex strength, core radius, particle volume and kinematic
        viscosity of the particles before the regularization.
    """

    def __init__(
        self, ctx: StabilizationContext, cfg: StabilizationConfig, state: dict[str, np.ndarray]
    ) -> None:
        from ..numerics.fourier_integrals import _grid_for_particles
        from .filament_refinement import gaussian_particle_moments
        from .remeshing import gaussian_core_remesh

        self.ctx, self.cfg = ctx, cfg
        particles = ctx.particles
        self.position = state["position"]
        self.vortex_strength = state["vortex_strength"]
        self.core_radius = state["core_radius"]
        particle_volume = state["particle_volume"]
        # Between slip planes the slab moments of the spanwise strength are the invariants.
        self.slip_slab = ctx.slip_slab
        self.slab = self.slip_slab is not None
        self.before_moments = gaussian_particle_moments(
            self.position, self.vortex_strength, self.core_radius, slip_slab=self.slab
        )
        self.old_state = {
            "position": self.position.astype(ctx.np_dtype),
            "velocity": particles.velocity_cpu().astype(ctx.np_dtype),
            "vortex_strength": self.vortex_strength.astype(ctx.np_dtype),
            "core_radius": self.core_radius.astype(ctx.np_dtype),
            "particle_volume": particle_volume.astype(ctx.np_dtype),
            "kinematic_viscosity": state["kinematic_viscosity"].astype(ctx.np_dtype),
            "eddy_viscosity": particles.eddy_viscosity_cpu().astype(ctx.np_dtype),
            "zone_id": particles.zone_id_cpu().astype(np.int32),
            "group_id": particles.group_id_cpu().astype(np.int32),
        }
        self.removed_before = ctx.state.particles_removed
        self.vortex_strength_removed_before = ctx.state.vortex_strength_removed.copy()
        self.spacing = float(cfg.regularization_grid_spacing)
        self.configured_core_radius = cfg.regularization_core_radius
        # Gaussian redistribution preserves variable source-core variance.  The
        # container capacity is the sole limit on the particle count; the remesher rejects a
        # proposal that cannot satisfy both that limit and the tail budget.
        self.proposal = proposal = gaussian_core_remesh(
            particles,
            spacing=self.spacing,
            core_radius=(self.configured_core_radius or float(np.min(self.core_radius))),
            tail_budget=cfg.regularization_tail_budget,
            max_particles=particles.capacity,
            solenoidal=cfg.regularization_solenoidal_remesh,
            preserve_groups=cfg.regularization_preserve_groups,
            slip_slab=self.slip_slab,
        )
        self.new_position = np.asarray(proposal["position"], dtype=np.float64)
        self.proposed_vortex_strength = np.asarray(proposal["vortex_strength"], dtype=np.float64)
        self.new_particle_volume = np.asarray(proposal["particle_volume"], dtype=np.float64)
        self.count = len(self.new_position)
        self.new_velocity = np.asarray(proposal["velocity"], dtype=ctx.np_dtype)
        self.new_kinematic_viscosity = np.asarray(
            proposal["kinematic_viscosity"], dtype=ctx.np_dtype
        )
        self.new_eddy_viscosity = np.asarray(proposal["eddy_viscosity"], dtype=ctx.np_dtype)
        self.new_zone_id = np.asarray(proposal["zone_id"], dtype=np.int32)
        self.new_group_id = np.asarray(proposal["group_id"], dtype=np.int32)
        self.audit_grid = _grid_for_particles(
            np.vstack((self.position, self.new_position)),
            self.spacing,
            padding=max(3, int(np.ceil(3 * float(self.core_radius.max()) / self.spacing))),
            slip_slab=self.slip_slab,
        )
        if np.prod(self.audit_grid.shape, dtype=np.int64) * 8 > 16_000_000:
            raise ValueError("remeshing transfer audit exceeds 16 million padded grid nodes")
        self.before_integrals = _transfer_integrals(
            self.position, self.vortex_strength, self.core_radius, particle_volume, self.audit_grid
        )

    def upload_and_integrate(self, vortex_strength: np.ndarray) -> tuple[np.ndarray, dict]:
        """Upload the proposal with ``vortex_strength`` and integrate the uploaded field."""
        ctx, proposal, particles = self.ctx, self.proposal, self.ctx.particles
        uploaded_vortex_strength = np.asarray(vortex_strength, dtype=ctx.np_dtype)
        ctx.mutations.replace(
            position=np.asarray(proposal["position"], dtype=ctx.np_dtype),
            velocity=self.new_velocity,
            vortex_strength=uploaded_vortex_strength,
            core_radius=np.asarray(proposal["core_radius"], dtype=ctx.np_dtype),
            particle_volume=np.asarray(proposal["particle_volume"], dtype=ctx.np_dtype),
            kinematic_viscosity=self.new_kinematic_viscosity,
            eddy_viscosity=self.new_eddy_viscosity,
            zone_id=self.new_zone_id,
            group_id=self.new_group_id,
        )
        integrals = _transfer_integrals(
            particles.position_cpu(),
            particles.vortex_strength_cpu(),
            particles.core_radius_cpu(),
            particles.particle_volume_cpu(),
            self.audit_grid,
        )
        return uploaded_vortex_strength, integrals

    def restore_old_field(self, _error: BaseException | None = None) -> None:
        """Put the particles and the removal counters back as they were."""
        self.ctx.mutations.replace(**self.old_state)
        self.ctx.state.particles_removed = self.removed_before
        self.ctx.state.vortex_strength_removed = self.vortex_strength_removed_before

    def _group_corrected(self, candidate_core_radius: np.ndarray) -> np.ndarray:
        """Correct the moments of every group and zone label separately."""
        from .divergence_relaxation import _MomentNullspace, gaussian_invariant_rows
        from .filament_refinement import gaussian_particle_moments

        slab = self.slab
        corrected = self.proposed_vortex_strength.copy()
        old_labels = np.column_stack((self.old_state["group_id"], self.old_state["zone_id"]))
        new_labels = np.column_stack((self.new_group_id, self.new_zone_id))
        for label in np.unique(new_labels, axis=0):
            old = np.all(old_labels == label, axis=1)
            new = np.all(new_labels == label, axis=1)
            target = gaussian_particle_moments(
                self.position[old], self.vortex_strength[old], self.core_radius[old], slip_slab=slab
            )
            actual = gaussian_particle_moments(
                self.new_position[new],
                self.proposed_vortex_strength[new],
                candidate_core_radius[new],
                slip_slab=slab,
            )
            group_nullspace = _MomentNullspace(
                gaussian_invariant_rows(
                    self.new_position[new], candidate_core_radius[new], slip_slab=slab
                ),
                self.new_particle_volume[new],
            )
            change = np.concatenate([target[index] - actual[index] for index in (0, 2, 3)])
            corrected[new] += group_nullspace.correction_for_moment_change(change)
        return corrected

    def evaluate_candidate(self) -> _Candidate:
        """Correct the proposal's moments, upload it and measure its energy and enstrophy."""
        from .divergence_relaxation import _MomentNullspace, gaussian_invariant_rows
        from .filament_refinement import gaussian_particle_moments

        before_moments = self.before_moments
        candidate_core_radius = np.asarray(self.proposal["core_radius"], dtype=np.float64)
        candidate_nullspace = _MomentNullspace(
            gaussian_invariant_rows(self.new_position, candidate_core_radius, slip_slab=self.slab),
            self.new_particle_volume,
        )
        proposed_moments = gaussian_particle_moments(
            self.new_position,
            self.proposed_vortex_strength,
            candidate_core_radius,
            slip_slab=self.slab,
        )
        moment_change = np.concatenate(
            (
                before_moments[0] - proposed_moments[0],
                before_moments[2] - proposed_moments[2],
                before_moments[3] - proposed_moments[3],
            )
        )
        corrected = self.proposed_vortex_strength + (
            candidate_nullspace.correction_for_moment_change(moment_change)
        )
        if self.cfg.regularization_preserve_groups:
            corrected = self._group_corrected(candidate_core_radius)
        candidate, integrals = self.upload_and_integrate(corrected)
        return _Candidate(
            core_radius=candidate_core_radius,
            nullspace=candidate_nullspace,
            moment_corrected=corrected,
            uploaded=candidate,
            integrals=integrals,
            energy_change=_relative_change(
                integrals, self.before_integrals, "total_kinetic_energy"
            ),
            enstrophy_change=_relative_change(integrals, self.before_integrals, "total_enstrophy"),
        )

    def non_injecting_candidate(self) -> _Candidate:
        """Broaden a fixed regenerated core only when it would inject energy or enstrophy."""
        cfg, configured = self.cfg, self.configured_core_radius
        candidate = self.evaluate_candidate()
        if cfg.regularization_transfer_only or configured is None:
            return candidate
        adaptive_core_used = False
        for retry in range(1, 9):
            if candidate.energy_change <= 1.0e-7 and candidate.enstrophy_change <= 1.0e-7:
                break
            adaptive_core_used = True
            self.proposal["core_radius"] = np.full(
                self.count, configured * 1.05**retry, dtype=self.ctx.np_dtype
            )
            candidate = self.evaluate_candidate()
        if candidate.energy_change > 1.0e-7 or candidate.enstrophy_change > 1.0e-7:
            raise RuntimeError(
                "regularization could not find a non-injecting Gaussian core: "
                f"core_radius={float(candidate.core_radius.mean()):.3e}, "
                f"dE/E={candidate.energy_change:.3e}, "
                f"dZ/Z={candidate.enstrophy_change:.3e}"
            )
        if adaptive_core_used:
            self.ctx.logger.section(
                "regularization, adaptive core",
                ("core radius, configured", f"{configured:.3e}", "m"),
                ("core radius, selected", f"{float(candidate.core_radius.mean()):.3e}", "m"),
            )
        return candidate

    def transfer(self, candidate: _Candidate) -> tuple[np.ndarray, dict, object]:
        """Restore the enstrophy and relax the divergence of the uploaded candidate.

        Returns the uploaded strength, its integrals and the divergence relaxation result,
        or None when no relaxation ran.
        """
        from ..config.divergence_relaxation import DivergenceRelaxationConfig
        from .divergence_relaxation import constrained_divergence_relaxation

        cfg = self.cfg
        if cfg.regularization_transfer_only or (
            -cfg.regularization_total_kinetic_energy_dissipation_limit
            <= candidate.energy_change
            <= 1.0e-7
            and -cfg.regularization_total_enstrophy_dissipation_limit
            <= candidate.enstrophy_change
            <= 1.0e-7
        ):
            uploaded = candidate.uploaded
            after_integrals = candidate.integrals
        else:
            _, uploaded, after_integrals = _restore_enstrophy(
                cfg,
                candidate.nullspace,
                candidate.moment_corrected,
                candidate.uploaded,
                candidate.integrals,
                candidate.energy_change,
                candidate.enstrophy_change,
                self.before_integrals,
                self.upload_and_integrate,
            )
        preliminary_metrics = particle_resolution_metrics(
            self.new_position,
            uploaded.astype(np.float64),
            candidate.core_radius,
            slip_slab=self.slip_slab,
        )
        projection_result = None
        if (
            not cfg.regularization_transfer_only
            and preliminary_metrics["vorticity_divergence_error"]
            > cfg.regularization_projection_trigger
        ):
            projection_result = constrained_divergence_relaxation(
                self.new_position,
                uploaded.astype(np.float64),
                candidate.core_radius,
                self.new_particle_volume,
                DivergenceRelaxationConfig(
                    grid_spacing=self.spacing,
                    max_projection_sweeps=1,
                    max_correction_norm=cfg.regularization_projection_max_correction,
                    max_residual_ratio=0.9,
                    total_kinetic_energy_tolerance=0.02,
                    total_enstrophy_tolerance=cfg.regularization_total_enstrophy_dissipation_limit,
                    total_helicity_tolerance=0.05,
                    variation_tolerance=0.05,
                    spectral_convergence_fraction=0.25,
                ),
                target_moments=(
                    self.before_moments[0],
                    self.before_moments[2],
                    self.before_moments[3],
                ),
                slip_slab=self.slip_slab,
            )
            uploaded, after_integrals = self.upload_and_integrate(projection_result.vortex_strength)
        return uploaded, after_integrals, projection_result

    def audit(
        self,
        uploaded: np.ndarray,
        after_integrals: dict,
        new_core_radius: np.ndarray,
        projected: bool,
    ) -> RegularizationOutcome:
        """Check the energy, enstrophy and moments of the uploaded field against the old one.

        A failed check restores the old field and raises.
        """
        from .filament_refinement import gaussian_particle_moments

        cfg, ctx, before_integrals = self.cfg, self.ctx, self.before_integrals
        after_moments = gaussian_particle_moments(
            self.new_position, uploaded.astype(np.float64), new_core_radius, slip_slab=self.slab
        )
        energy_transfer = float(after_integrals["total_kinetic_energy"]) - float(
            before_integrals["total_kinetic_energy"]
        )
        total_kinetic_energy_change_relative = energy_transfer / max(
            abs(float(before_integrals["total_kinetic_energy"])), np.finfo(float).tiny
        )
        total_enstrophy_change_relative = _relative_change(
            after_integrals, before_integrals, "total_enstrophy"
        )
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
            self.restore_old_field()
            raise RuntimeError(
                f"regularization changed energy by {total_kinetic_energy_change_relative:.3e}, "
                "outside its declared transfer interval"
            )
        if not (
            -cfg.regularization_total_enstrophy_dissipation_limit
            <= total_enstrophy_change_relative
            <= enstrophy_upper
        ):
            self.restore_old_field()
            raise RuntimeError(
                f"regularization changed enstrophy by {total_enstrophy_change_relative:.3e}, "
                "outside its declared transfer interval"
            )
        errors = _moment_errors(
            self.position,
            self.vortex_strength,
            self.core_radius,
            self.before_moments,
            after_moments,
        )
        roundoff_limit = 1024.0 * np.finfo(ctx.np_dtype).eps
        if max(errors.values()) > roundoff_limit:
            self.restore_old_field()
            raise RuntimeError(
                "uploaded regularization exceeded its moment roundoff allowance: "
                + ", ".join(f"{name}={value:.3e}" for name, value in errors.items())
            )
        ctx.state.particles_removed = 0
        ctx.state.vortex_strength_removed = np.zeros(3, dtype=ctx.np_dtype)
        return RegularizationOutcome(
            particles_before=len(self.position),
            particles_after=len(self.new_position),
            total_kinetic_energy_change_relative=total_kinetic_energy_change_relative,
            total_enstrophy_change_relative=total_enstrophy_change_relative,
            projected=projected,
            total_kinetic_energy_transfer=energy_transfer,
            total_enstrophy_transfer=float(after_integrals["total_enstrophy"])
            - float(before_integrals["total_enstrophy"]),
        )


def regularize(ctx: StabilizationContext, cfg: StabilizationConfig) -> RegularizationOutcome | None:
    """Redistribute the cloud if its resolution_metrics has fallen below the triggers.

    Returns ``None`` when the resolution_metrics triggers are not met and nothing was done.
    """
    particles = ctx.particles
    state = {
        "position": particles.position_cpu().astype(np.float64),
        "vortex_strength": particles.vortex_strength_cpu().astype(np.float64),
        "core_radius": particles.core_radius_cpu().astype(np.float64),
        "particle_volume": particles.particle_volume_cpu().astype(np.float64),
        "kinematic_viscosity": particles.kinematic_viscosity_cpu().astype(np.float64),
    }
    if len(state["position"]) == 0:
        return None
    before_metrics = particle_resolution_metrics(
        state["position"], state["vortex_strength"], state["core_radius"], slip_slab=ctx.slip_slab
    )
    if not _regularization_triggered(
        before_metrics,
        state["core_radius"],
        divergence_trigger=cfg.regularization_divergence_trigger,
        misalignment_trigger=cfg.regularization_misalignment_trigger,
        core_radius_trigger=cfg.regularization_core_radius_trigger,
    ):
        return None
    run = _Regularization(ctx, cfg, state)
    with on_failure(run.restore_old_field):
        candidate = run.non_injecting_candidate()
        uploaded, after_integrals, projection_result = run.transfer(candidate)
    return run.audit(
        uploaded,
        after_integrals,
        candidate.core_radius,
        projected=projection_result is not None or cfg.regularization_solenoidal_remesh,
    )
