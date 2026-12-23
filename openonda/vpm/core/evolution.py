"""One time step of the vortex particle solver.

:class:`EvolutionStepper` runs the operators of a step in order: relaxation, Runge-Kutta update,
viscous diffusion, particle control and lifting surfaces. The operators themselves are in
``physics``, ``numerics`` and ``stabilization``.
"""

from __future__ import annotations

from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import taichi as ti

from openonda.core.cleanup import on_failure

from ..io.logging import step_timing
from ..particles.container import inside_box
from ..physics.diffusion.core_spreading import apply_core_spreading
from ..physics.diffusion.dvh import dvh_diffusion
from ..physics.diffusion.gbd import gbd_diffusion
from ..physics.diffusion.random_walk import apply_random_walk
from ..physics.induction.base import StageRates, StageState
from ..runtime.timing import remainder_section
from ..wall_errors import WallCorrectionTooLargeError

if TYPE_CHECKING:
    from openonda.core.log_style import StepLog
    from openonda.core.profiling import Profiler

    from ..config.case import Numerics
    from ..config.stabilization import StabilizationConfig
    from ..config.viscous import ViscousConfig
    from ..numerics.runge_kutta import RungeKutta
    from ..particles.container import Particles
    from ..physics.engine import PhysicsEngine
    from ..physics.stage_rhs import StageRHS, WallGuard
    from ..stabilization import StabilizationManager
    from ..vlm.solver import VLMSolver
    from .solver import VPMSolver


# Halvings of a step whose wall correction is too large before the run stops.
_MAX_WALL_HALVINGS = 10


class _SavedSources(NamedTuple):
    """Particle positions in m, strengths in m^3/s and wall record before a trial step."""

    position: np.ndarray
    vortex_strength: np.ndarray
    solid_projection: dict[str, Any] | None


class EvolutionStepper:
    """Advance the particles of a solver by one time step.

    Parameters
    ----------
    solver : VPMSolver
        Solver whose particles, operators and clock are advanced. It builds the stepper after
        its subsystems and keeps the output and backups around the step.
    """

    def __init__(self, solver: VPMSolver) -> None:
        self.solver = solver
        self.particles: Particles = solver.particles
        self.physics: PhysicsEngine = solver.physics
        self.integrator: RungeKutta = solver.integrator
        self.stage_rhs: StageRHS = solver.stage_rhs
        self.vlm_solver: VLMSolver | None = solver.vlm_solver
        self.profiler: Profiler = solver.profiler
        self.stabilization: StabilizationManager = solver.stabilization
        self.logger: StepLog = solver.logger
        self.numerics: Numerics = solver.numerics
        self.np_dtype: type[np.floating] = solver.np_dtype
        self.viscous_scheme: str = solver.viscous_scheme
        self.stabilization_config: StabilizationConfig = solver.stabilization_config
        self._staged_step: int | None = None
        self._staged_time: float | None = None

    @property
    def step(self) -> int:
        """Step index: the one being computed during a step, else that of the solver."""
        return self.solver.step if self._staged_step is None else self._staged_step

    @property
    def time(self) -> float:
        """Time in s: the end of the step during a step, else that of the solver."""
        return self.solver.time if self._staged_time is None else self._staged_time

    @property
    def time_step_size(self) -> float:
        """Step size of the solver in s."""
        return self.solver.time_step_size

    def advance(self, *, time: float | None = None) -> None:
        """Advance the particles by one time step.

        Position and vortex strength advance together in the Runge-Kutta update. The diffusion
        follows as a split operator; core spreading takes half a step on either side.

        Parameters
        ----------
        time : float or None, default=None
            Time in s at the end of the step, given by a coupler that owns the clock.
        """
        target_step = self.solver.step + 1
        target_time = self.solver._clock_time(target_step) if time is None else float(time)
        self.logger.begin_step(target_step, target_time, self.time_step_size)
        self.profiler.begin_step(self.solver.step, self.solver.time, self.time_step_size)

        # The clock of the solver changes only after every operator has succeeded
        self._staged_step = target_step
        self._staged_time = target_time
        self.stabilization.begin_step(step=target_step, time_step_size=self.time_step_size)

        if (
            self.stabilization_config.selective_eddy_viscosity_enabled
            or self.stabilization_config.pedrizzetti_relaxation_enabled
        ):
            self.update_velocity(gradient=True)
        self.stabilization.run_phase("pre_strength")

        self._apply_coupled_update(self.time_step_size)

        self.stabilization.run_phase("post_evolution")

        if self.vlm_solver is not None:
            # The wake has moved with the previous bound circulation. The new one is solved at
            # the new time, and the particles it sheds do not move before the next step.
            self.particles.touch_state()
            with remainder_section(self.profiler, "VLM coupling"):
                self._advance_vlm()

        # The operators wrote the particle fields on the device, so stored induction is stale
        self.particles.touch_state()
        self.profiler.end_step()
        self.solver.step, self.solver.time = target_step, target_time
        self._staged_step = None
        self._staged_time = None
        step_timing(
            self.solver,
            self.profiler.step_seconds,
            self.profiler.step_sections if self.profiler.enabled else None,
        )
        self.solver.wall_time = self.profiler.total_seconds
        total_steps = None if self.solver._external_clock else self.solver._run_final_step
        log = self.logger
        if log.is_due(self.solver.step, self.solver.time, self.time_step_size, total_steps):
            log.publish(
                self.solver.step,
                self.solver.time,
                self.solver.elapsed_wall_time,
                total_steps=total_steps,
                sections=(
                    ("particles", (("active particles", self.particles.n_particles_total),)),
                ),
            )

    def _advance_vlm(self) -> None:
        """Advance the VLM coupling by one step and append the wake particles it sheds."""
        particles_before = self.particles.n_particles_total
        self.vlm_solver.advance_coupled(
            particles=self.particles,
            physics=self.physics,
            freestream_velocity=self.numerics.freestream_velocity,
            time_step_size=self.time_step_size,
            time=self.time,
        )

        particles_added = self.particles.n_particles_total - particles_before
        if particles_added > 0 and self.stabilization.reference_vortex_strength is not None:
            # The wing writes its particles on the device: only the new ones are read back
            lattice = self.vlm_solver.lattice
            strength = lattice.wake_vortex_strength.to_numpy()[:particles_added]
            volume = lattice.wake_volume.to_numpy()[:particles_added]
            self.stabilization.on_add(np.linalg.norm(strength, axis=1), volume, particles_before)

    def update_velocity(self, *, gradient: bool = False) -> None:
        """Evaluate the velocity at the particles, with its gradient and strain rate if asked."""
        particles, time = self.particles, self.solver.time
        count = len(particles)
        if count == 0:
            return
        state = StageState(
            position=particles.position,
            vortex_strength=particles.vortex_strength,
            core_radius=particles.core_radius,
            count=count,
            time=time,
            accepted_revision=particles.state_revision,
        )
        rates = StageRates(
            velocity=particles.velocity,
            vortex_strength_rate=self.physics.discarded_strength_rate,
            velocity_gradient=particles.velocity_gradient if gradient else None,
            strength_rate_enabled=False,
        )
        self.stage_rhs.evaluate(state, time, rates)
        if gradient:
            with self.profiler.section("Strain-rate tensor"):
                particles.update_strain_rate()

    def _advance_particles(self, time_step_size: float) -> None:
        """Advance position and vortex strength with the Runge-Kutta scheme."""
        wall = self.stage_rhs.wall
        if wall is None or len(self.particles) == 0:
            self._integrate(self.solver.time, time_step_size)
        else:
            self._integrate_near_wall(wall, self.solver.time, time_step_size)
        ti.sync()

    def _integrate(self, start_time: float, time_step_size: float) -> None:
        """Run the Runge-Kutta scheme over one interval."""
        try:
            self.integrator.advance(
                position=self.particles.position,
                vortex_strength=self.particles.vortex_strength,
                core_radius=self.particles.core_radius,
                count=len(self.particles),
                time=start_time,
                time_step_size=time_step_size,
                right_hand_side=self.stage_rhs,
                accepted_revision=self.particles.state_revision,
            )
        finally:
            self.particles.touch_state()

    def _integrate_near_wall(
        self, wall: WallGuard, start_time: float, time_step_size: float
    ) -> None:
        """Integrate over one step; halve an interval whose wall correction is too large.

        A failure restores the particles of the start of the step.
        """
        before = self._save_sources()
        # Intervals still to integrate, the next one last: start, length, number of halvings
        pending = [(start_time, time_step_size, 0)]
        warnings: list[tuple] = []
        retries = accepted = 0
        with on_failure(lambda _: self._restore_sources(before)):
            while pending:
                start, interval, halvings = pending.pop()
                saved = self._save_sources() if halvings else before
                wall.begin_trial()
                try:
                    with on_failure(partial(self._reject_trial, wall, saved)):
                        self._integrate(start, interval)
                except WallCorrectionTooLargeError:
                    # The wake exchange of the lifting surfaces covers whole steps only
                    if self.vlm_solver is not None or halvings == _MAX_WALL_HALVINGS:
                        raise
                    retries += 1
                    half = 0.5 * interval
                    pending.append((start + half, interval - half, halvings + 1))
                    pending.append((start, half, halvings + 1))
                else:
                    warnings += wall.end_trial(accepted=True)
                    accepted += 1
        for arguments in warnings:
            wall.logger.warning(*arguments)
        if retries:
            wall.logger.info(
                "VPM wall correction accepted after %d retries in %d RK intervals",
                retries,
                accepted,
            )

    def _save_sources(self) -> _SavedSources:
        """Copy the particle positions, the strengths and the wall record to the host."""
        particles, count = self.particles, len(self.particles)
        with self.profiler.section("Wall retry snapshot"):
            return _SavedSources(
                self.physics.transfers.download(particles.position, count),
                self.physics.transfers.download(particles.vortex_strength, count),
                deepcopy(self.physics.last_solid_projection),
            )

    def _restore_sources(self, saved: _SavedSources) -> None:
        """Put saved positions, strengths and wall record back."""
        self.physics.transfers.upload(saved.position, self.particles.position)
        self.physics.transfers.upload(saved.vortex_strength, self.particles.vortex_strength)
        self.physics.last_solid_projection = deepcopy(saved.solid_projection)
        self.particles.touch_state()

    def _reject_trial(self, wall: WallGuard, saved: _SavedSources, _error: BaseException) -> None:
        """Undo a trial interval after a failure."""
        self._restore_sources(saved)
        wall.end_trial(accepted=False)

    def _apply_coupled_update(self, time_step_size: float) -> None:
        """Advance the particles by the Runge-Kutta update and the viscous diffusion."""
        if self.viscous_scheme == "cs":
            self._spread_cores(0.5 * time_step_size)
        with remainder_section(self.profiler, "Runge-Kutta update"):
            self._advance_particles(time_step_size)
        if self.viscous_scheme == "cs":
            self._spread_cores(0.5 * time_step_size)
        elif self.viscous_scheme != "none":
            with remainder_section(self.profiler, "Viscous diffusion"):
                self._apply_viscous_diffusion(time_step_size)

    def _spread_cores(self, time_step_size: float) -> None:
        """Grow the particle cores by the diffusion over ``time_step_size`` seconds."""
        with remainder_section(self.profiler, "Viscous diffusion"):
            apply_core_spreading(self.physics, self.particles, time_step_size)

    def _apply_viscous_diffusion(self, time_step_size: float) -> None:
        """Apply the random-walk or grid diffusion of one accepted step."""
        if self.viscous_scheme == "rwm":
            apply_random_walk(
                self.physics,
                self.particles,
                time_step_size,
                random_seed=self.numerics.random_seed,
                accepted_step=self.step,
            )
        else:
            interval = time_step_size
            if self.viscous_scheme == "dvh":
                # The heat kernel of DVH needs a minimum width on its lattice, so the steps
                # accumulate; the particle state lags in diffusion time in between.
                pending_steps = self.solver._n_steps_since_dvh_diffusion + 1
                if pending_steps < self.solver._n_steps_per_dvh_diffusion:
                    self.solver._n_steps_since_dvh_diffusion = pending_steps
                    return
                interval = time_step_size * pending_steps
            regenerated = self._apply_grid_diffusion(self.numerics.viscous, interval)
            if regenerated is not None:
                self._replace_by_regenerated(regenerated)
            # Set after the regeneration, so that a failed one keeps the accumulated interval
            self.solver._n_steps_since_dvh_diffusion = 0
        ti.sync()

    def _replace_by_regenerated(self, regenerated: dict[str, np.ndarray]) -> None:
        """Replace the particles by those that the grid diffusion generated.

        The velocity stays out of date until the next evaluation of the induction.
        """
        count = len(regenerated["position"])
        retention_bounds = self.stabilization_config.remove_particles_by_bounds
        if retention_bounds is not None and count > 0:
            position = regenerated["position"]
            inside = inside_box(position, retention_bounds)
            if not np.any(inside):
                low, high = position.min(axis=0), position.max(axis=0)
                raise RuntimeError(
                    "Grid diffusion generated no particles inside the configured "
                    "retention domain; refusing to replace the wake. "
                    f"Generated extent: x=[{low[0]:.6g}, {high[0]:.6g}], "
                    f"y=[{low[1]:.6g}, {high[1]:.6g}], z=[{low[2]:.6g}, {high[2]:.6g}]."
                )
            # Spares the removal by bounds at the end of the step where nothing is outside
            self.stabilization.domain_bounds_enforced = bool(np.all(inside))
        with self.profiler.section("Particle replacement"):
            self.solver.replace_vortex_particles(**regenerated)

    def _apply_grid_diffusion(
        self, viscous: ViscousConfig, time_step_size: float
    ) -> dict[str, np.ndarray] | None:
        """Diffuse the particles with DVH or GBD and return the fields of the new ones."""
        particles = self.particles
        kinematic_viscosity = viscous.kinematic_viscosity
        if len(particles) and (kinematic_viscosity is None or kinematic_viscosity <= 0.0):
            # The case gives the viscosity with its particles alone
            kinematic_viscosity = float(particles.kinematic_viscosity_cpu().mean())
        if self.viscous_scheme == "dvh":
            return dvh_diffusion(
                self.physics.lattice,
                particles,
                time_step_size=time_step_size,
                particle_spacing=viscous.dvh_grid_spacing,
                kinematic_viscosity=kinematic_viscosity,
                domain_padding=viscous.dvh_domain_padding,
                regen_threshold=viscous.dvh_threshold,
                regen_threshold_mode=viscous.dvh_threshold_mode,
                rd_ratio=viscous.dvh_support_radius_ratio,
                effective_viscosity=particles.effective_viscosity_cpu(),
            )
        # The selective eddy viscosity enters the grid Laplacian as a viscosity of each
        # particle; the spectral closure acts on the lattice after it.
        selective = self.stabilization_config.selective_eddy_viscosity_enabled
        return gbd_diffusion(
            self.physics.lattice,
            particles,
            time_step_size=time_step_size,
            particle_spacing=viscous.gbd_grid_spacing,
            kinematic_viscosity=kinematic_viscosity,
            domain_padding=viscous.gbd_domain_padding,
            regen_threshold=viscous.gbd_threshold,
            regen_threshold_mode=viscous.gbd_threshold_mode,
            effective_viscosity=particles.effective_viscosity_cpu() if selective else None,
            remeshing_kernel=viscous.gbd_remeshing_kernel,
            wall_fallback_limit=viscous.gbd_wall_fallback_limit,
            spectral_closure=self.solver.spectral_closure,
            solenoidal_projection=self.solver.solenoidal_projection,
            # The coupler rebuilds these regions from the FVM after every interval
            spectral_excluded_bounds=self.solver.strain_excluded_bounds,
        )
