"""Explicit Runge-Kutta integration of the position and vortex strength of the particles."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import taichi as ti

from ..physics.induction.base import StageRates, StageState
from ..runtime.device_fields import TaichiDataType, TaichiField, copy_entries
from .rk_tableaux import RKTableau

if TYPE_CHECKING:
    from ..physics.stage_rhs import StageRHS


def _make_add_rates_kernel(
    velocity: list[TaichiField], strength_rate: list[TaichiField], dtype: TaichiDataType
) -> Callable:
    """Create the kernel that adds the weighted rates of all stages to a particle state."""
    stages = len(velocity)

    @ti.kernel
    def add_rates(
        position: ti.template(),
        vortex_strength: ti.template(),
        position_out: ti.template(),
        vortex_strength_out: ti.template(),
        weights: ti.types.vector(stages, dtype),
        time_step_size: dtype,
        count: ti.i32,
    ):
        for i in range(count):
            mean_velocity = weights[0] * velocity[0][i]
            mean_rate = weights[0] * strength_rate[0][i]
            for stage in ti.static(range(1, stages)):
                mean_velocity += weights[stage] * velocity[stage][i]
                mean_rate += weights[stage] * strength_rate[stage][i]
            position_out[i] = position[i] + time_step_size * mean_velocity
            vortex_strength_out[i] = vortex_strength[i] + time_step_size * mean_rate

    return add_rates


class RungeKutta:
    """Advance position and vortex strength with one Runge-Kutta tableau.

    The stage fields are allocated once, at the particle capacity.

    Parameters
    ----------
    tableau : RKTableau
        Coefficients of the scheme.
    max_n_particles : int
        Particle capacity of the stage fields.
    dtype : taichi data type, default=ti.f32
        Precision of the stage fields.
    """

    def __init__(
        self, tableau: RKTableau, *, max_n_particles: int, dtype: TaichiDataType = ti.f32
    ) -> None:
        if max_n_particles < 1:
            raise ValueError("max_n_particles must be positive")
        self.tableau = tableau
        self.max_n_particles = max_n_particles

        def vectors() -> TaichiField:
            return ti.Vector.field(3, dtype=dtype, shape=max_n_particles)

        self.stage_position = vectors()
        self.stage_vortex_strength = vectors()
        self.stage_velocity = [vectors() for _ in range(tableau.stages)]
        self.stage_strength_rate = [vectors() for _ in range(tableau.stages)]
        self._add_rates = _make_add_rates_kernel(
            self.stage_velocity, self.stage_strength_rate, dtype
        )

    @property
    def name(self) -> str:
        """Name of the scheme."""
        return self.tableau.name

    def advance(
        self,
        *,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
        time: float,
        time_step_size: float,
        right_hand_side: "StageRHS",
        accepted_revision: int | None = None,
    ) -> None:
        """Advance the position and vortex strength of the particles by one step, in place.

        The fields change once, after the last stage, so a failed evaluation leaves them as they
        were. A failed wall projection at the end does not: the caller has to restore them.

        Parameters
        ----------
        position, vortex_strength : taichi field
            Particle positions in m and strengths in m^3/s.
        core_radius : taichi field
            Core radii in m, constant over the step.
        count : int
            Number of particles.
        time, time_step_size : float
            Time at the start of the step and its length, in s.
        right_hand_side : StageRHS
            Rates of the particles, evaluated once per stage.
        accepted_revision : int or None, default=None
            ``Particles.state_revision`` of the given fields. The first stage is a copy of them,
            so its induction can be reused.
        """
        if not 0 <= count <= self.max_n_particles:
            raise ValueError(f"particle count {count} exceeds the capacity {self.max_n_particles}")
        if count == 0 or time_step_size == 0.0:
            return

        tableau = self.tableau
        with right_hand_side.integration_step(tableau, time_step_size):
            copy_entries(position, self.stage_position, count)
            copy_entries(vortex_strength, self.stage_vortex_strength, count)
            for stage in range(tableau.stages):
                if stage > 0:
                    self._add_rates(
                        position,
                        vortex_strength,
                        self.stage_position,
                        self.stage_vortex_strength,
                        tableau.a[stage],
                        time_step_size,
                        count,
                    )
                state = StageState(
                    position=self.stage_position,
                    vortex_strength=self.stage_vortex_strength,
                    core_radius=core_radius,
                    count=count,
                    time=float(time + tableau.c[stage] * time_step_size),
                    stage_index=stage,
                    accepted_revision=accepted_revision if stage == 0 else None,
                )
                rates = StageRates(self.stage_velocity[stage], self.stage_strength_rate[stage])
                right_hand_side.evaluate(state, state.time, rates)

            self._add_rates(
                position,
                vortex_strength,
                position,
                vortex_strength,
                tableau.b,
                time_step_size,
                count,
            )
            # Inside the step, so that a rejected projection also undoes the exchange with the
            # lifting surfaces
            right_hand_side.project_accepted(position, vortex_strength, count)


__all__ = ["RungeKutta"]
