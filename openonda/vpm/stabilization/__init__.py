"""Mechanisms that keep the particles a faithful representation of the vorticity field.

``operators``
    Selective eddy viscosity and Pedrizzetti relaxation, particle by particle.
``filament_refinement``
    Bisection of stretched particles.
``divergence_relaxation``
    Strength change towards a divergence-free vorticity field.
``remeshing``, ``regularization``
    Remap onto a lattice, and the checks around it.
``moments``
    Total strength and impulses, and the smallest change that restores them.
``manager``
    :class:`StabilizationManager`, which runs the mechanisms within the time step.

:class:`~openonda.vpm.config.stabilization.StabilizationConfig` holds their settings.
"""

from .divergence_relaxation import DivergenceRelaxationError
from .filament_refinement import FilamentRefinementError
from .manager import StabilizationError, StabilizationManager

__all__ = [
    "DivergenceRelaxationError",
    "FilamentRefinementError",
    "StabilizationError",
    "StabilizationManager",
]
