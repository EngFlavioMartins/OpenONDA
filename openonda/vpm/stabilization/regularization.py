"""Conservative remeshing of a distorted particle cloud.

When the particles no longer overlap, or their strengths have turned away from the vorticity they
induce, the cloud is remapped onto a lattice. The remap restores the overlap, and it forgets the
history of the particles. The particles change only after the new field has passed every check:

- the smallest strength change restores the total strength and both impulses;
- a field that loses a little energy and enstrophy is accepted as it is. Otherwise a
  moment-preserving change restores the enstrophy, and the core radius grows as far as needed for
  the remap not to add energy;
- a field whose divergence is still large is relaxed once
  (:mod:`~openonda.vpm.stabilization.divergence_relaxation`);
- energy, enstrophy and moments must stay within the limits of the configuration.

The transfer-only mode remaps and restores the moments, and leaves out the other adjustments. Its
energy and enstrophy may change in either direction within the limits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..config.divergence_relaxation import DivergenceRelaxationConfig
from ..diagnostics.resolution import particle_resolution_metrics
from ..numerics.fourier_integrals import _grid_for_particles, gaussian_fourier_integrals
from ..numerics.moments import (
    MomentConstraint,
    ParticleMoments,
    impulse_scales,
    invariant_rows,
    particle_moments,
    restore_moments,
)
from .divergence_relaxation import constrained_divergence_relaxation
from .remeshing import gaussian_core_remesh, label_masks

if TYPE_CHECKING:
    from ..config.stabilization import StabilizationConfig
    from ..core.solver import VPMSolver

_TINY = np.finfo(float).tiny
# Relative growth of energy or enstrophy that counts as round-off of the float32 strengths, and
# the enstrophy error that the restoration may leave.
_GROWTH_ROUND_OFF = 1.0e-7
_ENSTROPHY_TOLERANCE = 1.0e-4
_CORE_GROWTH = 1.05  # factor between two tried core radii
_MAX_CORE_GROWTHS = 8
_MAX_AUDIT_NODES = 16_000_000
_PARTICLE_FIELDS = (
    "position",
    "vortex_strength",
    "core_radius",
    "particle_volume",
    "kinematic_viscosity",
    "eddy_viscosity",
    "group_id",
    "zone_id",
)


class _Integrals(NamedTuple):
    """Kinetic energy in m^5/s^2 and enstrophy in m^3/s^2, per unit density."""

    energy: float
    enstrophy: float

    def change_from(self, before: _Integrals) -> _Integrals:
        """Return the changes relative to ``before``."""
        return _Integrals(
            *((new - old) / max(abs(old), _TINY) for new, old in zip(self, before, strict=True))
        )


@dataclass(frozen=True)
class RegularizationOutcome:
    """Changes of an accepted remesh.

    Attributes
    ----------
    energy_transfer, enstrophy_transfer : float
        Change of the kinetic energy in m^5/s^2 and of the enstrophy in m^3/s^2.
    energy_change_relative, enstrophy_change_relative : float
        The same relative to the values before the remesh.
    projected : bool
        Whether the divergence of the new field was reduced.
    """

    energy_transfer: float
    enstrophy_transfer: float
    energy_change_relative: float
    enstrophy_change_relative: float
    projected: bool

    @property
    def detail(self) -> str:
        """Summary for the log."""
        return (
            f"dE/E={self.energy_change_relative:.2e}, dZ/Z={self.enstrophy_change_relative:.2e}"
            + (", solenoidal projection" if self.projected else "")
        )


@dataclass(frozen=True)
class _Candidate:
    """Strengths for the remeshed particles, with the energy and enstrophy of their field.

    ``vortex_strength`` has the precision of the solver, ``unrounded`` holds the float64 strengths
    from which it was rounded.
    """

    core_radius: np.ndarray
    unrounded: np.ndarray
    vortex_strength: np.ndarray
    integrals: _Integrals
    change: _Integrals


class _Regularization:
    """One remesh: the proposed particles and their comparison with the cloud before it.

    Parameters
    ----------
    old : dict[str, ndarray]
        Particle fields before the remesh, in the precision of the solver.
    config : StabilizationConfig
        Regularization settings.
    max_particles : int
        Particle capacity.
    slip_slab : tuple[float, float] or None
        Free-slip planes ``(z_min, z_max)`` in m.
    """

    def __init__(
        self,
        old: dict[str, np.ndarray],
        config: StabilizationConfig,
        *,
        max_particles: int,
        slip_slab: tuple[float, float] | None,
    ) -> None:
        self.old = old
        self.config = config
        self.slip_slab = slip_slab
        self.dtype = old["position"].dtype
        self.spacing = float(config.regularization_grid_spacing)
        core_radius = old["core_radius"].astype(np.float64)
        self.new = gaussian_core_remesh(
            old,
            spacing=self.spacing,
            core_radius=config.regularization_core_radius or float(core_radius.min()),
            tail_budget=config.regularization_tail_budget,
            max_particles=max_particles,
            solenoidal=config.regularization_solenoidal_remesh,
            preserve_groups=config.regularization_preserve_groups,
            slip_slab=slip_slab,
        )
        # One lattice for every audit, so that a difference is a difference of the fields
        self.audit_lattice = _grid_for_particles(
            np.vstack((old["position"], self.new["position"])),
            self.spacing,
            padding=max(3, int(np.ceil(3 * float(core_radius.max()) / self.spacing))),
            slip_slab=slip_slab,
        )
        if np.prod(self.audit_lattice.shape, dtype=np.int64) * 8 > _MAX_AUDIT_NODES:
            raise ValueError("the audit of the remesh exceeds 16 million padded lattice nodes")
        self.old_moments = self._moments(old)
        self.old_integrals = self._integrals(old)

    def _moments(self, particles: dict[str, np.ndarray]) -> ParticleMoments:
        """Return the moments of a cloud."""
        return particle_moments(
            particles["position"],
            particles["vortex_strength"],
            particles["core_radius"],
            slip_slab=self.slip_slab is not None,
        )

    def _integrals(self, particles: dict[str, np.ndarray]) -> _Integrals:
        """Return energy and enstrophy of a cloud, both on the lattice of the audits."""
        result = gaussian_fourier_integrals(
            *(
                particles[name].astype(self.dtype)
                for name in ("position", "vortex_strength", "core_radius", "particle_volume")
            ),
            grid=self.audit_lattice,
            radius_expansion_order=6,
        )
        for name, tolerance in (("total_kinetic_energy", 1e-3), ("total_enstrophy", 5e-3)):
            value = getattr(result, name)
            error = abs(value - getattr(result, "previous_order_" + name))
            if not np.isfinite(value) or error > tolerance * max(abs(value), 1e-30):
                raise ValueError(
                    f"the {name} of the remesh has not converged in the expansion of the core radii"
                )
        return _Integrals(result.total_kinetic_energy, result.total_enstrophy)

    def _candidate(self, vortex_strength: np.ndarray, core_radius: np.ndarray) -> _Candidate:
        """Round strengths to the precision of the solver and measure their field."""
        rounded = vortex_strength.astype(self.dtype)
        integrals = self._integrals(
            {**self.new, "vortex_strength": rounded, "core_radius": core_radius}
        )
        return _Candidate(
            core_radius,
            vortex_strength,
            rounded,
            integrals,
            integrals.change_from(self.old_integrals),
        )

    def _with_old_moments(self, core_radius: np.ndarray) -> _Candidate:
        """Return the remeshed field after the smallest change that restores the moments."""
        new = {**self.new, "core_radius": core_radius}
        masks = [(slice(None), slice(None))]
        if self.config.regularization_preserve_groups:
            old_labels = np.column_stack((self.old["group_id"], self.old["zone_id"]))
            masks = [
                (np.all(old_labels == label, axis=1), mask)
                for label, mask in label_masks(new["group_id"], new["zone_id"])
            ]
        corrected = new["vortex_strength"].copy()
        for old_mask, new_mask in masks:
            corrected[new_mask] += restore_moments(
                new["position"][new_mask],
                new["vortex_strength"][new_mask],
                core_radius[new_mask],
                new["particle_volume"][new_mask],
                self._moments({name: values[old_mask] for name, values in self.old.items()}),
                slip_slab=self.slip_slab is not None,
            )
        return self._candidate(corrected, core_radius)

    def non_injecting_candidate(self, log: Callable[..., None]) -> _Candidate:
        """Return the remeshed field with the smallest core radius that adds no energy.

        Only a configured core radius grows, and only outside the transfer-only mode. ``log``
        receives the rows of a section when it had to grow.
        """
        configured = self.config.regularization_core_radius
        candidate = self._with_old_moments(self.new["core_radius"])
        if self.config.regularization_transfer_only or configured is None:
            return candidate
        for growths in range(1, _MAX_CORE_GROWTHS + 1):
            if max(candidate.change) <= _GROWTH_ROUND_OFF:
                break
            core_radius = np.full(
                len(self.new["position"]), configured * _CORE_GROWTH**growths, dtype=self.dtype
            )
            candidate = self._with_old_moments(core_radius.astype(np.float64))
        selected = float(candidate.core_radius.mean())
        if max(candidate.change) > _GROWTH_ROUND_OFF:
            raise RuntimeError(
                "the remesh adds energy or enstrophy with every tried core radius: "
                f"core_radius={selected:.3e}, dE/E={candidate.change.energy:.3e}, "
                f"dZ/Z={candidate.change.enstrophy:.3e}"
            )
        if candidate.core_radius is not self.new["core_radius"]:
            log(
                "regularization, adaptive core",
                ("core radius, configured", f"{configured:.3e}", "m"),
                ("core radius, selected", f"{selected:.3e}", "m"),
            )
        return candidate

    def with_old_enstrophy(self, candidate: _Candidate) -> _Candidate:
        """Return a field with the enstrophy of the old one and the least loss of energy.

        The enstrophy is quadratic in the strength, so along the moment-preserving direction d it
        is exactly Z(c + m d) = Z(c) + b m + a m^2.
        """
        constraint = MomentConstraint(
            invariant_rows(
                self.new["position"], candidate.core_radius, slip_slab=self.slip_slab is not None
            ),
            self.new["particle_volume"],
        )
        strength = candidate.unrounded
        direction = constraint.neutral_change(strength / constraint.sqrt_volume)
        norm, direction_norm = np.linalg.norm(strength), np.linalg.norm(direction)
        if direction_norm <= np.sqrt(np.finfo(float).eps) * norm:
            raise RuntimeError("no moment-preserving change restores the enstrophy of the remesh")
        direction *= float(norm) / float(direction_norm)
        plus, minus = (
            self._candidate(strength + sign * direction, candidate.core_radius).integrals.enstrophy
            for sign in (1.0, -1.0)
        )
        enstrophy = candidate.integrals.enstrophy
        roots = np.roots(
            (
                0.5 * (plus + minus) - enstrophy,
                0.5 * (plus - minus),
                enstrophy - self.old_integrals.enstrophy,
            )
        )
        rounded = candidate.vortex_strength.astype(np.float64)
        trials = [
            self._candidate(rounded + float(root.real) * direction, candidate.core_radius)
            for root in sorted(roots, key=abs)
            if np.isfinite(root) and abs(root.imag) <= 1.0e-9
        ]
        energy_loss = self.config.regularization_total_kinetic_energy_dissipation_limit
        admissible = [
            trial
            for trial in trials
            if -energy_loss <= trial.change.energy <= _GROWTH_ROUND_OFF
            and abs(trial.change.enstrophy) <= _ENSTROPHY_TOLERANCE
        ]
        if not admissible:
            tried = "; ".join(
                f"dE/E={trial.change.energy:.3e}, dZ/Z={trial.change.enstrophy:.3e}"
                for trial in trials
            )
            raise RuntimeError(
                f"the remesh changed dE/E={candidate.change.energy:.3e}, "
                f"dZ/Z={candidate.change.enstrophy:.3e}, and no change that restores the "
                f"enstrophy loses an admissible energy ({tried or 'no real solution'})"
            )
        return max(admissible, key=lambda trial: trial.change.energy)

    def with_small_divergence(self, candidate: _Candidate) -> tuple[_Candidate, bool]:
        """Relax the divergence of the field if it exceeds its trigger, and tell whether it did."""
        config = self.config
        strength = candidate.vortex_strength.astype(np.float64)
        metrics = particle_resolution_metrics(
            self.new["position"], strength, candidate.core_radius, slip_slab=self.slip_slab
        )
        if metrics["vorticity_divergence_error"] <= config.regularization_projection_trigger:
            return candidate, False
        relaxed = constrained_divergence_relaxation(
            self.new["position"],
            strength,
            candidate.core_radius,
            self.new["particle_volume"],
            DivergenceRelaxationConfig(
                grid_spacing=self.spacing,
                max_projection_sweeps=1,
                max_correction_norm=config.regularization_projection_max_correction,
                max_residual_ratio=0.9,
                total_kinetic_energy_tolerance=0.02,
                total_enstrophy_tolerance=config.regularization_total_enstrophy_dissipation_limit,
                total_helicity_tolerance=0.05,
                variation_tolerance=0.05,
                spectral_convergence_fraction=0.25,
            ),
            target_moments=self.old_moments,
            slip_slab=self.slip_slab,
        )
        return self._candidate(relaxed.vortex_strength, candidate.core_radius), True

    def within_dissipation_limits(self, change: _Integrals) -> bool:
        """Tell whether a field loses energy and enstrophy within the limits, and gains none."""
        return (
            -self.config.regularization_total_kinetic_energy_dissipation_limit
            <= change.energy
            <= _GROWTH_ROUND_OFF
            and -self.config.regularization_total_enstrophy_dissipation_limit
            <= change.enstrophy
            <= _GROWTH_ROUND_OFF
        )

    def check(self, candidate: _Candidate) -> None:
        """Raise if energy, enstrophy or a moment changed beyond its limit."""
        config = self.config
        energy_loss = config.regularization_total_kinetic_energy_dissipation_limit
        enstrophy_loss = config.regularization_total_enstrophy_dissipation_limit
        energy_gain, enstrophy_gain = _GROWTH_ROUND_OFF, _ENSTROPHY_TOLERANCE
        if config.regularization_transfer_only:
            energy_gain, enstrophy_gain = energy_loss, enstrophy_loss
        for name, change, loss, gain in (
            ("energy", candidate.change.energy, energy_loss, energy_gain),
            ("enstrophy", candidate.change.enstrophy, enstrophy_loss, enstrophy_gain),
        ):
            if not -loss <= change <= gain:
                raise RuntimeError(
                    f"the remesh changed the {name} by {change:.3e}, outside the admissible "
                    f"interval from {-loss:.3e} to {gain:.3e}"
                )
        moments = self._moments(
            {
                **self.new,
                "vortex_strength": candidate.vortex_strength,
                "core_radius": candidate.core_radius,
            }
        )
        errors = np.linalg.norm(
            (moments.invariants - self.old_moments.invariants).reshape(3, 3), axis=1
        ) / (
            max(self.old_moments.magnitude_sum, _TINY),
            *impulse_scales(
                *(
                    self.old[name].astype(np.float64)
                    for name in ("position", "vortex_strength", "core_radius")
                )
            ),
        )
        if errors.max() > 1024.0 * np.finfo(self.dtype).eps:
            raise RuntimeError(
                "the remesh changed the moments beyond round-off: total strength "
                "{:.3e}, linear impulse {:.3e}, angular impulse {:.3e}".format(*errors)
            )


def _is_distorted(
    particles: dict[str, np.ndarray],
    config: StabilizationConfig,
    slip_slab: tuple[float, float] | None,
) -> bool:
    """Tell whether divergence, misalignment or core radius exceeds its trigger."""
    core_radius = particles["core_radius"].astype(np.float64)
    metrics = particle_resolution_metrics(
        particles["position"].astype(np.float64),
        particles["vortex_strength"].astype(np.float64),
        core_radius,
        slip_slab=slip_slab,
    )
    divergence = config.regularization_divergence_trigger
    misalignment = config.regularization_misalignment_trigger
    core_trigger = config.regularization_core_radius_trigger
    return (
        (divergence is not None and metrics["vorticity_divergence_error"] > divergence)
        or (
            misalignment is not None
            and metrics["vortex_strength_misalignment_degrees"] > misalignment
        )
        or (core_trigger is not None and float(core_radius.max()) >= core_trigger)
    )


def regularize(solver: VPMSolver, config: StabilizationConfig) -> RegularizationOutcome | None:
    """Remesh the particles of ``solver`` if they are distorted beyond a trigger.

    Returns None when no trigger is exceeded. An error leaves the particles as they were.
    """
    particles = solver.particles
    if particles.n_particles_total == 0:
        return None
    slip_slab = solver.physics.lattice.slip_slab_bounds
    old = {name: getattr(particles, f"{name}_cpu")() for name in _PARTICLE_FIELDS}
    if not _is_distorted(old, config, slip_slab):
        return None

    remesh = _Regularization(old, config, max_particles=particles.capacity, slip_slab=slip_slab)
    candidate = remesh.non_injecting_candidate(solver.logger.section)
    projected = False
    if not config.regularization_transfer_only:
        if not remesh.within_dissipation_limits(candidate.change):
            candidate = remesh.with_old_enstrophy(candidate)
        candidate, projected = remesh.with_small_divergence(candidate)
    remesh.check(candidate)

    new = {
        **remesh.new,
        "vortex_strength": candidate.vortex_strength,
        "core_radius": candidate.core_radius,
        "velocity": np.zeros_like(remesh.new["position"]),
    }
    solver.replace_vortex_particles(
        **{
            name: values.astype(np.int32 if name.endswith("_id") else remesh.dtype)
            for name, values in new.items()
        }
    )
    return RegularizationOutcome(
        energy_transfer=candidate.integrals.energy - remesh.old_integrals.energy,
        enstrophy_transfer=candidate.integrals.enstrophy - remesh.old_integrals.enstrophy,
        energy_change_relative=candidate.change.energy,
        enstrophy_change_relative=candidate.change.enstrophy,
        projected=projected or config.regularization_solenoidal_remesh,
    )
