"""Rates of the particles at one Runge-Kutta stage: self induction plus external sources."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import replace
import logging
from typing import TYPE_CHECKING, Protocol

import taichi as ti

from openonda.core.profiling import Profiler

from ..runtime.device_fields import TaichiField, zero_vectors
from .induction.base import STRETCHING_MODES, InductionMethod, StageRates, StageState
from .induction.reuse import AcceptedStateInduction, InductionReuseStatistics

if TYPE_CHECKING:
    from ..numerics.rk_tableaux import RKTableau
    from ..particles.container import Particles
    from ..vlm.solver import VLMSolver
    from .engine import PhysicsEngine


class ExternalStageContribution:
    """Rates that a source outside the particles adds at one Runge-Kutta stage.

    A source may add a velocity, its gradient and a rate of the vortex strength. It reads the
    given stage state, never the particles themselves.
    """

    def integration_step(
        self, tableau: "RKTableau", time_step_size: float
    ) -> AbstractContextManager[None]:
        """Return the scope of one integration step; a source with a step state overrides it."""
        return nullcontext()

    def add_stage_rates(
        self, stage_state: StageState, stage_time: float, stage_rates: StageRates
    ) -> None:
        """Add the rates of the source to ``stage_rates``."""
        raise NotImplementedError


class WallGuard(Protocol):
    """Keeps the particles out of solid walls during a Runge-Kutta step."""

    logger: logging.Logger

    def stage(self, state: StageState) -> bool:
        """Project the stage positions in place and return whether any particle moved."""

    def accepted(self, position: TaichiField, strength: TaichiField, count: int) -> None:
        """Project the positions at the end of the step in place."""

    def begin_trial(self) -> None:
        """Hold the warnings back until the step is accepted."""

    def end_trial(self, *, accepted: bool) -> list[tuple]:
        """Return the held log arguments of an accepted step, or an empty list."""


class VLMStageContribution(ExternalStageContribution):
    """Velocity and stretching of the lifting surfaces at the Runge-Kutta stages.

    The bound circulation stays constant during the step. The particles exchange vortex strength
    with the bound strips only inside :meth:`integration_step`.
    """

    def __init__(self, vlm_solver: "VLMSolver", physics: "PhysicsEngine") -> None:
        """Create the contribution of ``vlm_solver`` with the stretching scheme of ``physics``."""
        self.vlm_solver = vlm_solver
        self._stretching_mode = STRETCHING_MODES[physics.induction.stretching_scheme]
        self._stage_weights: tuple[float, ...] | None = None
        self._consumed_stage_indices: set[int] = set()

    @contextmanager
    def integration_step(self, tableau: "RKTableau", time_step_size: float) -> Iterator[None]:
        """Weight the strength exchange of each stage by its part of the accepted step.

        Each stage index publishes one exchange contribution. A repeated query at the same
        stage evaluates the VLM field again but exchanges nothing.
        """
        self._stage_weights = tuple(time_step_size * weight for weight in tableau.b)
        self._consumed_stage_indices = set()
        try:
            with self.vlm_solver.particle_transport_step():
                yield
        finally:
            self._stage_weights = None
            self._consumed_stage_indices.clear()

    def _weight_for_stage(self, stage_state: StageState) -> float:
        """Return the quadrature weight of a stage, or zero after its first use."""
        if self._stage_weights is None:
            return 0.0
        stage_index = stage_state.stage_index
        if stage_index is None:
            raise ValueError("VLM exchange requires an explicit RK stage_index")
        if stage_index >= len(self._stage_weights) or stage_index in self._consumed_stage_indices:
            return 0.0
        self._consumed_stage_indices.add(stage_index)
        return self._stage_weights[stage_index]

    def add_stage_rates(
        self, stage_state: StageState, stage_time: float, stage_rates: StageRates
    ) -> None:
        """Add the velocity and stretching rate induced by the lifting surfaces."""
        weight = self._weight_for_stage(stage_state) if stage_rates.strength_rate_enabled else 0.0
        self.vlm_solver.add_stage_rates(
            stage_state, stage_time, stage_rates, self._stretching_mode, weight
        )


class StageRHS:
    """Rates of the particles at one stage: self induction, external sources and walls.

    The self-induced field of the last accepted particle state is stored, so the refresh at the
    end of a step and the first stage of the next one evaluate the induction once.

    Parameters
    ----------
    induction : InductionMethod
        Self-induced velocity, velocity gradient and stretching rate.
    providers : tuple of ExternalStageContribution, default=()
        External sources, added in order after the self induction.
    retain_strength_rate : bool, default=True
        Evaluate the strength rate also when an accepted state is asked for without it, so that
        the first stage of the next step can use the stored field. Set it to False when an
        operator changes the particles before every first stage, as core spreading does.
    profiler : Profiler or None, default=None
        Receives the phases ``"Induction"``, ``"Wall projection"`` and ``"External stage rates"``.

    Attributes
    ----------
    wall : WallGuard or None
        Wall projection of a coupled run, set by the coupler.
    """

    def __init__(
        self,
        induction: InductionMethod,
        providers: tuple[ExternalStageContribution, ...] = (),
        *,
        retain_strength_rate: bool = True,
        profiler: Profiler | None = None,
    ) -> None:
        self.induction = induction
        self.providers = providers
        self.retain_strength_rate = retain_strength_rate
        self.profiler = Profiler(enabled=False) if profiler is None else profiler
        self.wall: WallGuard | None = None
        self._accepted_state = AcceptedStateInduction()
        self._reuse_statistics = InductionReuseStatistics()
        self._closed = False

    @property
    def induction_reuse_statistics(self) -> InductionReuseStatistics:
        """Cumulative counts of induction evaluations and reused accepted states."""
        return replace(self._reuse_statistics)

    def close(self) -> None:
        """Release owned private fields before the Taichi runtime is reset."""
        if self._closed:
            return
        self._closed = True
        self._accepted_state.close()

    def _evaluate_induction(self, state: StageState, rates: StageRates) -> None:
        """Write the self-induced field, from the store when the accepted state is unchanged."""
        gradient = rates.velocity_gradient is not None
        revision = state.accepted_revision
        if revision is None or state.count == 0:
            self._reuse_statistics.evaluations += 1
            with self.profiler.section("Induction"):
                self.induction.evaluate_stage(
                    position=state.position,
                    vortex_strength=state.vortex_strength,
                    core_radius=state.core_radius,
                    count=state.count,
                    velocity_out=rates.velocity,
                    vortex_strength_rate_out=rates.vortex_strength_rate,
                    velocity_gradient_out=rates.velocity_gradient,
                    strength_rate_enabled=rates.strength_rate_enabled,
                )
            return
        if self._accepted_state.matches(
            self.induction, revision, state.count, gradient, rates.strength_rate_enabled
        ):
            self._reuse_statistics.reuses += 1
        else:
            self._reuse_statistics.evaluations += 1
            with self.profiler.section("Induction"):
                self._accepted_state.evaluate(
                    self.induction,
                    revision,
                    position=state.position,
                    vortex_strength=state.vortex_strength,
                    core_radius=state.core_radius,
                    count=state.count,
                    velocity_out=rates.velocity,
                    gradient=gradient,
                    strength_rate=rates.strength_rate_enabled or self.retain_strength_rate,
                )
        self._accepted_state.publish(
            velocity_out=rates.velocity,
            vortex_strength_rate_out=rates.vortex_strength_rate,
            velocity_gradient_out=rates.velocity_gradient,
            strength_rate_enabled=rates.strength_rate_enabled,
        )

    @contextmanager
    def integration_step(self, tableau: "RKTableau", time_step_size: float) -> Iterator[None]:
        """Enclose one Runge-Kutta step in the step scope of every external source."""
        with ExitStack() as stack:
            for provider in self.providers:
                stack.enter_context(provider.integration_step(tableau, time_step_size))
            yield

    def evaluate(self, stage_state: StageState, stage_time: float, stage_rates: StageRates) -> None:
        """Evaluate all rates of one stage into the fields of ``stage_rates``.

        Parameters
        ----------
        stage_state : StageState
            Particle state of the stage. A wall projection changes its positions in place.
        stage_time : float
            Time of the stage in s.
        stage_rates : StageRates
            Fields that receive the velocity in m/s, the strength rate in m^3/s^2 and, when
            given, the velocity gradient in 1/s.
        """
        if self._closed:
            raise RuntimeError("StageRHS is closed")
        if self.wall is not None:
            with self.profiler.section("Wall projection"):
                moved = self.wall.stage(stage_state)
            if moved and stage_state.accepted_revision is not None:
                # The projection has moved the particles away from the accepted state
                self._accepted_state.invalidate()
                stage_state = replace(stage_state, accepted_revision=None)
        self._evaluate_induction(stage_state, stage_rates)
        if self.providers:
            with self.profiler.section("External stage rates"):
                for provider in self.providers:
                    provider.add_stage_rates(stage_state, stage_time, stage_rates)
        if not stage_rates.strength_rate_enabled:
            zero_vectors(stage_rates.vortex_strength_rate, stage_state.count)

    def project_accepted(
        self, position: TaichiField, vortex_strength: TaichiField, count: int
    ) -> None:
        """Project the positions at the end of a step back into the fluid."""
        if self.wall is not None:
            with self.profiler.section("Wall projection"):
                self.wall.accepted(position, vortex_strength, count)


@ti.data_oriented
class FreestreamContribution(ExternalStageContribution):
    """Uniform background velocity of the particles."""

    def __init__(self, particles: "Particles") -> None:
        self.particles = particles

    @ti.kernel
    def _add_background(self, velocity: ti.template(), count: ti.i32):
        for i in range(count):
            velocity[i] += self.particles.velocity_background[None]

    def add_stage_rates(
        self, stage_state: StageState, stage_time: float, stage_rates: StageRates
    ) -> None:
        """Add the background velocity to the stage velocity."""
        self._add_background(stage_rates.velocity, stage_state.count)


__all__ = [
    "ExternalStageContribution",
    "FreestreamContribution",
    "StageRHS",
    "VLMStageContribution",
    "WallGuard",
]
