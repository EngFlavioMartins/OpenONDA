"""Numerical settings of a VPM case as JSON values, which tie a backup to its case."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .case import Numerics


def configuration_value(value: Any) -> Any:
    """Return a setting as a JSON value; a dataclass becomes a dictionary of its fields."""
    if is_dataclass(value):
        return {item.name: configuration_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {str(key): configuration_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [configuration_value(item) for item in value]
    if isinstance(value, np.generic):
        return configuration_value(value.item())
    if isinstance(value, float) and math.isinf(value):
        # JSON has no infinite numbers
        return "Infinity" if value > 0 else "-Infinity"
    return value


def numerical_configuration(setup: Numerics) -> dict[str, Any]:
    """Return the settings that determine the motion of the particles.

    Clocks, output and the vortex lattice are not among them. Infinite bounds become the strings
    ``Infinity`` and ``-Infinity``.
    """
    return {
        "domain_bounds": configuration_value(setup.domain_bounds),
        "state_limits": configuration_value(setup.state_limits),
        "max_n_particles": setup.max_n_particles,
        "particle_kernel": setup.particle_kernel,
        "precision": setup.precision,
        "random_seed": setup.random_seed,
        "stabilization": configuration_value(setup.stabilization),
        "integrator": configuration_value(setup.integrator),
        "induction": setup.induction.configuration(),
        "time_step_size": setup.time_step_size,
        "turbulence": configuration_value(setup.turbulence),
        "viscous": configuration_value(setup.viscous),
    }
