"""Limits on the particle state, checked after every complete time step."""

from __future__ import annotations

from dataclasses import dataclass
import math


def _check_limit(value: float | None, name: str, *, zero_allowed: bool) -> None:
    """Raise unless a limit is None or finite and positive (or zero, where that is allowed)."""
    if value is None:
        return
    if not math.isfinite(value) or value < 0.0 or (value == 0.0 and not zero_allowed):
        sign = "non-negative" if zero_allowed else "positive"
        raise ValueError(f"{name} must be finite and {sign} or None")


@dataclass(frozen=True, slots=True)
class FiniteStateCheck:
    """Require finite particle fields, and positive core radii and volumes.

    Parameters
    ----------
    enabled : bool, default=True
        Switch the check on. A run cannot continue from a state with values that are not finite.
    """

    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("FiniteStateCheck.enabled must be a boolean")


@dataclass(frozen=True, slots=True)
class LagrangianCFLLimit:
    """Limit the deformation of the flow in one time step.

    Parameters
    ----------
    maximum : float or None, default=1.0
        Bound of ``dt ||S||_inf`` with the strain rate ``S = (grad u + grad u^T) / 2``. None
        switches the check off.
    """

    maximum: float | None = 1.0

    def __post_init__(self) -> None:
        _check_limit(self.maximum, "LagrangianCFLLimit.maximum", zero_allowed=False)


@dataclass(frozen=True, slots=True)
class ParticleStrengthLimit:
    """Limit the strength of a single particle.

    Parameters
    ----------
    maximum : float or None, default=None
        Bound of ``|Gamma| = |omega| V`` in m^3/s. None switches the check off.
    """

    maximum: float | None = None

    def __post_init__(self) -> None:
        _check_limit(self.maximum, "ParticleStrengthLimit.maximum", zero_allowed=False)


@dataclass(frozen=True, slots=True)
class DivergenceLimit:
    """Limit the divergence of the vorticity field.

    Parameters
    ----------
    maximum : float or None, default=None
        Bound of the divergence over the norm of the gradient, as
        :func:`~openonda.vpm.diagnostics.resolution.particle_resolution_metrics` returns it. A
        value above it in the sample of particles is confirmed with all of them. None switches the
        check off.
    """

    maximum: float | None = None

    def __post_init__(self) -> None:
        _check_limit(self.maximum, "DivergenceLimit.maximum", zero_allowed=True)


@dataclass(frozen=True, slots=True)
class MisalignmentLimit:
    """Limit the angle between the strength of the particles and the vorticity at their centers.

    Parameters
    ----------
    maximum_degrees : float or None, default=None
        Bound of the mean angle in degrees, in [0, 180]. A value above it in the sample of
        particles is confirmed with all of them. None switches the check off.
    """

    maximum_degrees: float | None = None

    def __post_init__(self) -> None:
        name = "MisalignmentLimit.maximum_degrees"
        _check_limit(self.maximum_degrees, name, zero_allowed=True)
        if self.maximum_degrees is not None and self.maximum_degrees > 180.0:
            raise ValueError(f"{name} must not exceed 180")


@dataclass(frozen=True, slots=True)
class GrowthLimit:
    """Limit the growth of the largest values from one time step to the next.

    Parameters
    ----------
    maximum_particle_strength_growth, maximum_vorticity_growth : float or None, default=None
        Bounds of the relative increase of ``max |Gamma|`` and ``max |omega|`` in one step. None
        switches the check off.
    """

    maximum_particle_strength_growth: float | None = None
    maximum_vorticity_growth: float | None = None

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _check_limit(getattr(self, name), f"GrowthLimit.{name}", zero_allowed=True)


@dataclass(frozen=True, slots=True)
class ParticleStateLimits:
    """Limits on the state after every time step; the stages in between are not checked.

    By default the state must be finite and the deformation of a step bounded. The other limits
    depend on the flow and are off.

    Parameters
    ----------
    finite_state : FiniteStateCheck
        Finite fields, positive radii and volumes.
    lagrangian_cfl : LagrangianCFLLimit
        Deformation of the flow in one step.
    maximum_particle_strength : ParticleStrengthLimit
        Strength of one particle.
    divergence : DivergenceLimit
        Divergence of the vorticity field.
    misalignment : MisalignmentLimit
        Angle between strength and vorticity.
    growth : GrowthLimit
        Growth of the largest strength and vorticity in one step.
    """

    finite_state: FiniteStateCheck = FiniteStateCheck()
    lagrangian_cfl: LagrangianCFLLimit = LagrangianCFLLimit()
    maximum_particle_strength: ParticleStrengthLimit = ParticleStrengthLimit()
    divergence: DivergenceLimit = DivergenceLimit()
    misalignment: MisalignmentLimit = MisalignmentLimit()
    growth: GrowthLimit = GrowthLimit()

    def __post_init__(self) -> None:
        for name, limit_type in (
            ("finite_state", FiniteStateCheck),
            ("lagrangian_cfl", LagrangianCFLLimit),
            ("maximum_particle_strength", ParticleStrengthLimit),
            ("divergence", DivergenceLimit),
            ("misalignment", MisalignmentLimit),
            ("growth", GrowthLimit),
        ):
            if not isinstance(getattr(self, name), limit_type):
                raise TypeError(f"ParticleStateLimits.{name} must be a {limit_type.__name__}")
