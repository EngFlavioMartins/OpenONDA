"""Schedule of the stabilization mechanisms, and the checks that all of them have to pass.

Every mechanism enforces the limits of its own algorithm. The manager decides when it runs and
compares the particles before and after it. A mechanism may take strength or vorticity from the
field and must not add any, so these numbers are limited:

- the change of the total strength, unless the mechanism turns strengths by design;
- the growth of the summed strength magnitudes and of the largest particle vorticity. Both depend
  on the discretization, so they say nothing about a mechanism that replaces the particles by a
  lattice; that one limits energy and enstrophy itself.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..numerics.moments import particle_moments, restore_moments
from ..runtime.timing import remainder_section
from .divergence_relaxation import DivergenceRelaxationError, constrained_divergence_relaxation
from .filament_refinement import FilamentRefinementError, split_stretched_filaments
from .operators import add_selective_eddy_viscosity, align_with_vorticity
from .regularization import regularize

if TYPE_CHECKING:
    from ..config.stabilization import StabilizationConfig
    from ..core.solver import VPMSolver

_TINY = np.finfo(float).tiny
_MOMENTS = ("vortex_strength", "linear_impulse", "angular_impulse")


class StabilizationError(RuntimeError):
    """A stabilization event that changed the total strength or amplified the field."""


def outflow_fringe_damping_rate(
    position: np.ndarray,
    bounds: tuple[float, ...],
    depth: tuple[float, ...],
    *,
    speed: float,
    attenuation: float,
) -> np.ndarray:
    """Return the rate in 1/s at which the outflow fringes damp the strength at each position.

    With the depth s into a fringe of width L normalized to [0, 1], the rate is
    ``2 A U / L * s^3 (10 - 15 s + 6 s^2)``. Its first two derivatives vanish where the fringe
    starts, and it integrates to A e-folds for transport at the speed U across the fringe.
    Overlapping fringes add.
    """
    point = np.asarray(position, dtype=np.float64).reshape(-1, 3)
    rate = np.zeros(len(point), dtype=np.float64)
    for face, width in enumerate(depth):
        if width <= 0.0:
            continue
        axis, upper = divmod(face, 2)
        distance = bounds[face] - point[:, axis] if upper else point[:, axis] - bounds[face]
        s = np.clip(1.0 - distance / width, 0.0, 1.0)
        rate += 2.0 * attenuation * speed / width * s**3 * (10.0 - 15.0 * s + 6.0 * s * s)
    return rate


@dataclass(frozen=True)
class ParticleStrengthMetrics:
    """Sums and maximum of the particle strengths.

    Attributes
    ----------
    n_particles : int
        Number of particles.
    vortex_strength : ndarray, shape (3,)
        Total strength in m^3/s. Between slip planes only the spanwise one is conserved, and the
        others are given as zero.
    magnitude_sum : float
        Sum of the strength magnitudes in m^3/s.
    peak_vorticity : float
        Largest strength magnitude per particle volume, in 1/s.
    """

    n_particles: int
    vortex_strength: np.ndarray
    magnitude_sum: float
    peak_vorticity: float

    @classmethod
    def measure(
        cls, vortex_strength: np.ndarray, particle_volume: np.ndarray, *, slip_slab: bool = False
    ) -> ParticleStrengthMetrics:
        """Return the metrics of strengths in m^3/s on volumes in m^3."""
        vortex_strength = np.asarray(vortex_strength, dtype=np.float64)
        magnitude = np.linalg.norm(vortex_strength, axis=1)
        vorticity = magnitude / np.maximum(np.asarray(particle_volume, dtype=np.float64), _TINY)
        total = vortex_strength.sum(axis=0)
        if slip_slab:
            total[:2] = 0.0
        return cls(
            n_particles=len(magnitude),
            vortex_strength=total,
            magnitude_sum=float(magnitude.sum(dtype=np.float64)),
            peak_vorticity=float(vorticity.max(initial=0.0)),
        )


def _above_round_off(magnitude: np.ndarray, fraction: float = 1e-12) -> np.ndarray:
    """Return magnitudes raised to at least ``fraction`` of the largest one."""
    return np.maximum(magnitude, max(float(magnitude.max(initial=0.0)) * fraction, _TINY))


class StabilizationManager:
    """Run the configured stabilization mechanisms in their phase of the time step.

    Parameters
    ----------
    solver : VPMSolver
        Solver whose particles the mechanisms change.

    Attributes
    ----------
    reference_vortex_strength, reference_lengths : ndarray or None
        Strength magnitude in m^3/s and line length in m of every particle when it was created or
        last bisected; None without filament refinement. The backup holds them.
    outflow_fringe_vortex_strength_removed : ndarray, shape (3,)
        Strength in m^3/s that the outflow fringes have removed so far.
    lagrangian_cfl : float
        Largest strain increment of the last accepted step, which the solver sets.
    domain_bounds_enforced : bool
        Whether no particle of this step can be outside the domain of the particles.
    """

    def __init__(self, solver: VPMSolver) -> None:
        self.solver = solver
        self.particles = solver.particles
        self.config: StabilizationConfig = solver.numerics.stabilization
        self.slip_slab = solver.physics.lattice.slip_slab_bounds
        self._phases: dict[str, tuple[tuple[str, Callable[[], None]], ...]] = {
            # With the velocity gradient at the start of the step, before the strengths change
            "pre_strength": (
                ("Selective eddy viscosity", self.update_selective_eddy_viscosity),
                ("Pedrizzetti relaxation", self.apply_relaxation),
            ),
            # After advection, stretching and diffusion
            "post_evolution": (
                ("Filament refinement", self.apply_filament_refinement),
                ("Divergence relaxation", self.apply_divergence_relaxation),
                ("Conservative regularization", self.apply_regularization),
                ("Outflow fringe", self.apply_outflow_fringe),
                ("Particle retention", self.apply_retention),
            ),
        }
        self.step = solver.step
        self.time_step_size = solver.time_step_size
        self.domain_bounds_enforced = False
        self.reference_vortex_strength: np.ndarray | None = None
        self.reference_lengths: np.ndarray | None = None

        self.lagrangian_cfl = 0.0
        self.outflow_fringe_vortex_strength_removed = np.zeros(3, dtype=np.float64)
        self._events = 0
        self._last_mechanism = "none"
        self._last_vortex_strength_error = 0.0
        self._last_strength_growth = 0.0
        self._last_vorticity_growth = 0.0
        self._max_vorticity_growth = 0.0
        self._regularization_events = 0
        self._regularization_energy_transfer = 0.0
        self._regularization_enstrophy_transfer = 0.0
        # Total strength, linear and angular impulse added by the Pedrizzetti relaxation
        self._pedrizzetti_moment_transfer = np.zeros((3, 3), dtype=np.float64)

    def active_mechanisms(self) -> tuple[str, ...]:
        """Return the names of the mechanisms that the configuration switches on."""
        config = self.config
        depth = config.outflow_fringe_depth
        switches = {
            "selective eddy viscosity": config.selective_eddy_viscosity_enabled,
            "Pedrizzetti relaxation": config.pedrizzetti_relaxation_enabled,
            "filament refinement": config.filament_refinement.enabled,
            "divergence relaxation": config.divergence_relaxation.enabled,
            "conservative regularization": config.regularization_interval_steps > 0,
            "bounded-domain retention": config.remove_particles_by_bounds is not None,
            "outflow fringe": depth is not None and max(depth) > 0.0,
        }
        return tuple(name for name, active in switches.items() if active)

    def begin_step(self, *, step: int, time_step_size: float) -> None:
        """Set the number and size in s of the step that starts now."""
        self.step = step
        self.time_step_size = time_step_size
        self.domain_bounds_enforced = False
        if self.config.filament_refinement.enabled and self.reference_vortex_strength is None:
            self.reference_vortex_strength = _above_round_off(
                np.linalg.norm(self.particles.vortex_strength_cpu(), axis=1)
            )
            self.reference_lengths = np.cbrt(self.particles.particle_volume_cpu())

    def run_phase(self, phase: str) -> None:
        """Run the mechanisms of ``"pre_strength"`` or ``"post_evolution"``, each timed."""
        for name, mechanism in self._phases[phase]:
            with remainder_section(self.solver.profiler, name):
                mechanism()

    def _is_due(self, interval_steps: int, start_step: int = 0) -> bool:
        """Tell whether a mechanism with this schedule runs now; there have to be particles."""
        elapsed = self.step - start_step
        return (
            interval_steps > 0
            and elapsed >= 0
            and elapsed % interval_steps == 0
            and self.particles.n_particles_total > 0
        )

    def _measure(self) -> ParticleStrengthMetrics:
        """Return the metrics of the present particles."""
        return ParticleStrengthMetrics.measure(
            self.particles.vortex_strength_cpu(),
            self.particles.particle_volume_cpu(),
            slip_slab=self.slip_slab is not None,
        )

    def _accept(
        self,
        mechanism: str,
        before: ParticleStrengthMetrics,
        *,
        detail: str,
        conserves_strength: bool = True,
        keeps_particles: bool = True,
    ) -> None:
        """Compare the particles with ``before``, record the event and log it, or raise.

        ``conserves_strength`` and ``keeps_particles`` tell which limits apply to the mechanism.
        """
        config = self.config
        after = self._measure()
        scale = max(before.magnitude_sum, _TINY)
        error = float(np.linalg.norm(after.vortex_strength - before.vortex_strength)) / scale
        strength_growth = (after.magnitude_sum - before.magnitude_sum) / scale
        vorticity_growth = (after.peak_vorticity - before.peak_vorticity) / max(
            before.peak_vorticity, _TINY
        )
        for name, value, limit, applies in (
            (
                "change of the total strength",
                error,
                config.max_vortex_strength_error,
                conserves_strength,
            ),
            (
                "growth of the strength magnitudes",
                strength_growth,
                config.max_vortex_strength_growth,
                keeps_particles,
            ),
            (
                "growth of the peak vorticity",
                vorticity_growth,
                config.max_vorticity_growth,
                keeps_particles,
            ),
        ):
            if applies and not (np.isfinite(value) and value <= limit):
                raise StabilizationError(
                    f"{mechanism}: the relative {name} is {value:.3e}, beyond the admissible "
                    f"{limit:.3e}"
                )

        self._events += 1
        self._last_mechanism = mechanism
        self._last_vortex_strength_error = error
        self._last_strength_growth = strength_growth
        self._last_vorticity_growth = vorticity_growth
        self._max_vorticity_growth = max(self._max_vorticity_growth, vorticity_growth)
        self.solver.logger.section(
            "stabilization",
            ("mechanism", mechanism),
            ("particles, before", f"{before.n_particles:,}"),
            ("particles, after", f"{after.n_particles:,}"),
            ("vortex strength closure, relative", f"{error:.2e}"),
            ("vortex strength sum, relative change", f"{strength_growth:+.2e}"),
            ("peak vorticity, relative change", f"{vorticity_growth:+.2e}"),
            ("detail", detail),
        )

    @property
    def diagnostics(self) -> dict[str, float | int | str]:
        """Counters and last changes, as the flow integrals and the backup record them."""
        return {
            **{
                f"pedrizzetti_cumulative_{moment}_transfer_{axis}": float(value)
                for moment, row in zip(_MOMENTS, self._pedrizzetti_moment_transfer, strict=True)
                for axis, value in zip("xyz", row, strict=True)
            },
            "n_stabilization_events": self._events,
            "n_regularization_events": self._regularization_events,
            "regularization_cumulative_total_kinetic_energy_transfer": (
                self._regularization_energy_transfer
            ),
            "regularization_cumulative_total_enstrophy_transfer": (
                self._regularization_enstrophy_transfer
            ),
            "last_stabilization_mechanism": self._last_mechanism,
            "stabilization_vortex_strength_error": self._last_vortex_strength_error,
            "stabilization_vortex_strength_growth": self._last_strength_growth,
            "stabilization_vorticity_growth": self._last_vorticity_growth,
            "max_stabilization_vorticity_growth": self._max_vorticity_growth,
            "lagrangian_cfl": self.lagrangian_cfl,
        }

    def restore_diagnostics(self, values: dict[str, float | int | str]) -> None:
        """Continue from the :attr:`diagnostics` of a backup."""
        self._pedrizzetti_moment_transfer = np.array(
            [
                [values[f"pedrizzetti_cumulative_{moment}_transfer_{axis}"] for axis in "xyz"]
                for moment in _MOMENTS
            ],
            dtype=np.float64,
        )
        self._events = int(values["n_stabilization_events"])
        self._regularization_events = int(values["n_regularization_events"])
        self._regularization_energy_transfer = float(
            values["regularization_cumulative_total_kinetic_energy_transfer"]
        )
        self._regularization_enstrophy_transfer = float(
            values["regularization_cumulative_total_enstrophy_transfer"]
        )
        self._last_mechanism = str(values["last_stabilization_mechanism"])
        self._last_vortex_strength_error = float(values["stabilization_vortex_strength_error"])
        self._last_strength_growth = float(values["stabilization_vortex_strength_growth"])
        self._last_vorticity_growth = float(values["stabilization_vorticity_growth"])
        self._max_vorticity_growth = float(values["max_stabilization_vorticity_growth"])
        self.lagrangian_cfl = float(values["lagrangian_cfl"])

    def update_selective_eddy_viscosity(self) -> None:
        """Set the effective viscosity to the sum with the selective eddy viscosity."""
        config, particles = self.config, self.particles
        if (
            not config.selective_eddy_viscosity_enabled
            or self.step < config.selective_eddy_viscosity_start_step
        ):
            return
        add_selective_eddy_viscosity(
            particles.vortex_strength,
            particles.strain_rate,
            particles.particle_volume,
            particles.kinematic_viscosity,
            particles.eddy_viscosity,
            particles.effective_viscosity,
            config.selective_eddy_viscosity_coefficient,
            particles.n_particles_total,
        )

    def apply_relaxation(self) -> None:
        """Turn the strengths towards the vorticity that they induce.

        The strengths represent a vorticity field only while the two are parallel, and the
        divergence of the field grows where they are not.
        """
        config, particles = self.config, self.particles
        end_step = config.pedrizzetti_relaxation_end_step
        if (
            not config.pedrizzetti_relaxation_enabled
            or (end_step is not None and self.step >= end_step)
            or not self._is_due(
                config.pedrizzetti_relaxation_interval_steps,
                config.pedrizzetti_relaxation_start_step,
            )
        ):
            return
        before = self._measure()
        position = particles.position_cpu().astype(np.float64)
        core_radius = particles.core_radius_cpu().astype(np.float64)
        original = particles.vortex_strength_cpu().astype(np.float64)
        angle_sum, magnitude_sum = align_with_vorticity(
            particles.vortex_strength,
            particles.velocity_gradient,
            config.pedrizzetti_relaxation_factor,
            config.pedrizzetti_relaxation_preserve_vortex_strength,
            particles.n_particles_total,
        )
        particles.touch_state()
        relaxed = particles.vortex_strength_cpu().astype(np.float64)

        kernel = {
            "angular_core_coefficient": self.solver.physics.angular_core_coefficient,
            "slip_slab": self.slip_slab is not None,
        }
        correction_relative = 0.0
        if config.pedrizzetti_relaxation_preserve_moments:
            correction = restore_moments(
                position,
                relaxed,
                core_radius,
                particles.particle_volume_cpu(),
                particle_moments(position, original, core_radius, **kernel),
                **kernel,
            )
            correction_relative = float(
                np.linalg.norm(correction) / max(np.linalg.norm(relaxed), _TINY)
            )
            self.solver.set_particle_properties(
                vortex_strength=(relaxed + correction).astype(self.solver.np_dtype)
            )
            relaxed = particles.vortex_strength_cpu().astype(np.float64)
        self._accept(
            "Pedrizzetti relaxation",
            before,
            conserves_strength=config.pedrizzetti_relaxation_preserve_moments,
            detail=(
                f"blend={config.pedrizzetti_relaxation_factor:.6g}, "
                f"misalignment={np.degrees(angle_sum / max(magnitude_sum, _TINY)):.2f} deg, "
                f"moment correction={correction_relative:.2e}"
            ),
        )
        # The moments of the change itself, not the small difference of two large sums
        transfer = particle_moments(position, relaxed - original, core_radius, **kernel)
        self._pedrizzetti_moment_transfer += transfer.invariants.reshape(3, 3)

    def apply_filament_refinement(self) -> None:
        """Bisect the particles that stretching has made too strong."""
        config, particles = self.config.filament_refinement, self.particles
        if not self._is_due(config.interval_steps):
            return
        if self.reference_vortex_strength is None or not (
            len(self.reference_vortex_strength)
            == len(self.reference_lengths)
            == particles.n_particles_total
        ):
            raise FilamentRefinementError(
                "the reference strengths of the filament refinement do not match the particles"
            )
        before = self._measure()
        result = split_stretched_filaments(
            particles.position_cpu(),
            particles.vortex_strength_cpu(),
            particles.core_radius_cpu(),
            particles.particle_volume_cpu(),
            self.reference_vortex_strength,
            self.reference_lengths,
            config,
            max_n_particles=particles.capacity,
            slip_slab=self.slip_slab,
        )
        if result is None:
            return
        # The next evaluation of the induction renews the velocity gradient at the children.
        source, dtype = result.source_index, self.solver.np_dtype
        self.solver.replace_vortex_particles(
            position=result.position.astype(dtype),
            velocity=particles.velocity_cpu()[source],
            vortex_strength=result.vortex_strength.astype(dtype),
            core_radius=result.core_radius.astype(dtype),
            particle_volume=result.particle_volume.astype(dtype),
            kinematic_viscosity=particles.kinematic_viscosity_cpu()[source],
            eddy_viscosity=particles.eddy_viscosity_cpu()[source],
            group_id=particles.group_id_cpu()[source],
            zone_id=particles.zone_id_cpu()[source],
        )
        self.reference_vortex_strength = result.reference_vortex_strength
        self.reference_lengths = result.reference_length
        self._accept(
            "filament refinement",
            before,
            detail=f"split={result.refined_particles}, stretch={result.max_stretch_ratio:.2f}",
        )

    def apply_divergence_relaxation(self) -> None:
        """Move the strengths towards those of a divergence-free vorticity field."""
        config, particles = self.config.divergence_relaxation, self.particles
        if not self._is_due(config.interval_steps, config.start_step):
            return
        kernel = self.solver.physics.particle_kernel
        if kernel != "gaussian":
            raise DivergenceRelaxationError(
                f"divergence relaxation needs the Gaussian particle kernel, not {kernel!r}",
                check="kernel compatibility",
            )
        before = self._measure()
        old_strength = particles.vortex_strength_cpu()
        # Wakes, the coupler, retention and fringes change the moments between two events, so each
        # event keeps those of the particles it finds.
        result = constrained_divergence_relaxation(
            particles.position_cpu(),
            old_strength,
            particles.core_radius_cpu(),
            particles.particle_volume_cpu(),
            config,
            slip_slab=self.slip_slab,
        )
        new_strength = result.vortex_strength.astype(self.solver.np_dtype)
        self.solver.set_particle_properties(vortex_strength=new_strength)
        self._rescale_reference(old_strength, new_strength)
        self._accept(
            "divergence relaxation",
            before,
            detail=(
                f"projection_sweeps={result.projection_sweeps},"
                f"divergence_residual_ratio={result.final_residual_ratio:.2e},"
                f"vortex_strength_correction_l2_rel={result.correction_norm_relative:.2e}"
            ),
        )

    def apply_regularization(self) -> None:
        """Remesh the particles if they are distorted beyond a trigger."""
        config = self.config
        if not self._is_due(config.regularization_interval_steps, config.regularization_start_step):
            return
        before = self._measure()
        outcome = regularize(self.solver, config)
        if outcome is None:
            return
        self._regularization_energy_transfer += outcome.energy_transfer
        self._regularization_enstrophy_transfer += outcome.enstrophy_transfer
        self._accept(
            "conservative regularization", before, detail=outcome.detail, keeps_particles=False
        )
        self._regularization_events += 1

    def apply_outflow_fringe(self) -> None:
        """Damp the strength of the particles inside the outflow fringes.

        Transport at the freestream speed weakens a particle by the configured number of e-folds
        before it reaches the face, so its removal there leaves no jump in the induced velocity.
        """
        config, particles = self.config, self.particles
        depth = config.outflow_fringe_depth
        if depth is None or particles.n_particles_total == 0:
            return
        speed = float(np.linalg.norm(particles.velocity_background_cpu()))
        if speed == 0.0:
            return
        rate = outflow_fringe_damping_rate(
            particles.position_cpu(),
            config.remove_particles_by_bounds,
            depth,
            speed=speed,
            attenuation=config.outflow_fringe_attenuation,
        )
        damped = rate > 0.0
        if not np.any(damped):
            return
        factor = np.exp(-rate[damped] * self.time_step_size)[:, None]
        strength = particles.vortex_strength_cpu().astype(np.float64)
        vorticity = particles.vorticity_cpu().astype(np.float64)
        removed = strength[damped] * (1.0 - factor)
        strength[damped] *= factor
        vorticity[damped] *= factor
        dtype = self.solver.np_dtype
        self.solver.set_particle_properties(
            vortex_strength=strength.astype(dtype), vorticity=vorticity.astype(dtype)
        )
        self.outflow_fringe_vortex_strength_removed += removed.sum(axis=0)

    def apply_retention(self) -> None:
        """Remove the particles that have left their domain."""
        bounds = self.config.remove_particles_by_bounds
        if bounds is not None and not self.domain_bounds_enforced:
            self.solver.remove_particles_by_bounds(bounds, invert_selection=True)

    def _rescale_reference(self, old_strength: np.ndarray, new_strength: np.ndarray) -> None:
        """Scale the reference strengths with a change of the strengths that is no stretching."""
        if self.reference_vortex_strength is None:
            return
        old = np.linalg.norm(old_strength.astype(np.float64), axis=1)
        new = np.linalg.norm(new_strength.astype(np.float64), axis=1)
        floor = max(float(old.max(initial=0.0)) * 1e-14, _TINY)
        updated = np.array(self.reference_vortex_strength, dtype=np.float64)
        resolved = old > floor
        updated[resolved] *= new[resolved] / old[resolved]
        updated[~resolved] = np.maximum(updated[~resolved], new[~resolved])
        self.reference_vortex_strength = np.maximum(updated, floor)

    def on_add(
        self,
        magnitude: np.ndarray,
        particle_volume: np.ndarray,
        start: int,
        loading: bool = False,
    ) -> None:
        """Append the references of particles added behind the first ``start`` ones.

        ``magnitude`` is the strength magnitude in m^3/s. With ``loading`` the particles come from
        a backup, which restores the references itself.
        """
        if self.reference_vortex_strength is None or loading:
            return
        if len(self.reference_vortex_strength) != start:
            raise RuntimeError(
                "the reference strengths of the filament refinement do not match the particles"
            )
        self.reference_vortex_strength = np.concatenate(
            (self.reference_vortex_strength, _above_round_off(magnitude))
        )
        self.reference_lengths = np.concatenate(
            (self.reference_lengths, np.cbrt(np.asarray(particle_volume, dtype=np.float64)))
        )

    def on_removal(self, keep: np.ndarray) -> None:
        """Drop the references of the particles outside the mask ``keep``."""
        if self.reference_vortex_strength is not None:
            self.reference_vortex_strength = np.asarray(self.reference_vortex_strength)[keep]
            self.reference_lengths = np.asarray(self.reference_lengths)[keep]

    def on_replacement(self, magnitude: np.ndarray, particle_volume: np.ndarray) -> None:
        """Take the present strengths and volumes of new particles as their references."""
        if self.reference_vortex_strength is not None:
            self.reference_vortex_strength = _above_round_off(magnitude)
            self.reference_lengths = np.cbrt(np.asarray(particle_volume, dtype=np.float64))
