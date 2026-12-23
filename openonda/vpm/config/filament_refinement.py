"""Configuration of the filament refinement."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class FilamentRefinementConfig:
    """Bisection of the particles that the flow has stretched.

    A particle is split along its strength into two of half the strength and half the volume, at
    ``x +/- offset_fraction * l`` with the length ``l`` of its piece of vortex line. The core
    radius, the group and the zone stay the same. The strength and the impulses are kept, the field
    changes: splitting does not replace the redistribution of the cores by diffusion.

    Parameters
    ----------
    interval_steps : int, default=0
        Steps between two refinements; zero switches them off.
    max_vortex_strength_factor : float, default=2.0
        Split a particle when its ``|Gamma|`` reaches this factor, above one, times the value that
        it had when it was created or split.
    offset_fraction : float, default=0.25
        Distance of the two new particles from the old one over its length ``l``, in [0, 0.5].
    max_absolute_vortex_strength : float or None, default=None
        Split also every particle above this ``|Gamma|`` in m^3/s.
    """

    interval_steps: int = 0
    max_vortex_strength_factor: float = 2.0
    offset_fraction: float = 0.25
    max_absolute_vortex_strength: float | None = None

    def __post_init__(self) -> None:
        if self.interval_steps < 0:
            raise ValueError("filament-refinement interval_steps must be non-negative")
        if np.isnan(self.max_vortex_strength_factor) or self.max_vortex_strength_factor <= 1.0:
            raise ValueError("max_vortex_strength_factor must be greater than one")
        if not 0.0 <= self.offset_fraction <= 0.5:
            raise ValueError("offset_fraction must be in [0, 0.5]")
        if self.max_absolute_vortex_strength is not None and (
            not np.isfinite(self.max_absolute_vortex_strength)
            or self.max_absolute_vortex_strength <= 0.0
        ):
            raise ValueError("max_absolute_vortex_strength must be finite and positive")

    @property
    def enabled(self) -> bool:
        """Whether filament refinement is active."""
        return self.interval_steps > 0

    @staticmethod
    def disabled() -> "FilamentRefinementConfig":
        """Return a configuration without filament refinement."""
        return FilamentRefinementConfig()

    @staticmethod
    def adaptive(
        *,
        interval_steps: int,
        max_vortex_strength_factor: float = 2.0,
        offset_fraction: float = 0.25,
        max_absolute_vortex_strength: float | None = None,
    ) -> "FilamentRefinementConfig":
        """Return a configuration that splits stretched particles every ``interval_steps``."""
        return FilamentRefinementConfig(
            interval_steps=interval_steps,
            max_vortex_strength_factor=max_vortex_strength_factor,
            offset_fraction=offset_fraction,
            max_absolute_vortex_strength=max_absolute_vortex_strength,
        )
