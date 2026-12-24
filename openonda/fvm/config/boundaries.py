"""Boundary conditions of the FVM mesh patches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from openonda.core.forcing import VelocityRamp

from ._validation import check_booleans, choice, set_reals, vector_or_field

VELOCITY_BOUNDARY_TYPES = frozenset(
    {
        "cyclic",
        "empty",
        "fixed_value",
        "freestream",
        "inlet_outlet",
        "slip",
        "zero_gradient",
    }
)
PRESSURE_BOUNDARY_TYPES = frozenset(
    {"cyclic", "empty", "fixed_flux_pressure", "fixed_value", "freestream", "zero_gradient"}
)


@dataclass(frozen=True, slots=True)
class BoundaryConfig:
    """Boundary condition of one named FVM patch.

    Parameters
    ----------
    name : str
        Mesh patch name; it must match a contiguous boundary range.
    velocity_type : str, default='fixed_value'
        Velocity condition: ``fixed_value``, ``zero_gradient``,
        ``inlet_outlet``, ``slip``, ``freestream``,
        ``empty`` or ``cyclic``. A wall is declared with :meth:`wall`.
    velocity_value : array-like, default=(0, 0, 0)
        Uniform ``(3,)`` or per-face ``(n_faces, 3)`` velocity in m/s.
    pressure_type : str, default='zero_gradient'
        Kinematic-pressure condition: ``fixed_value``, ``zero_gradient``,
        ``fixed_flux_pressure`` (the gradient that keeps the boundary flux of
        a prescribed velocity), ``freestream``, ``empty`` or ``cyclic``.
    kinematic_pressure_value : float, default=0.0
        Fixed kinematic pressure ``p/rho`` in m^2/s^2.
    neighbour_patch : str or None
        Paired patch of a cyclic boundary.
    mesh_type : {'patch', 'wall', 'empty', 'cyclic'} or None
        Topological patch classification; ``None`` keeps the mesh value.

    Notes
    -----
    Face-count checks run after the mesh is constructed.
    """

    name: str
    velocity_type: str = "fixed_value"
    velocity_value: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0)
    pressure_type: str = "zero_gradient"
    kinematic_pressure_value: float = 0.0
    neighbour_patch: str | None = None
    mesh_type: Literal["patch", "wall", "empty", "cyclic"] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("BoundaryConfig.name must be a non-empty string")
        choice("BoundaryConfig.velocity_type", self.velocity_type, VELOCITY_BOUNDARY_TYPES)
        choice("BoundaryConfig.pressure_type", self.pressure_type, PRESSURE_BOUNDARY_TYPES)
        object.__setattr__(
            self,
            "velocity_value",
            vector_or_field("BoundaryConfig.velocity_value", self.velocity_value),
        )
        set_reals(self, "kinematic_pressure_value")
        if self.neighbour_patch is not None and (
            not isinstance(self.neighbour_patch, str) or not self.neighbour_patch.strip()
        ):
            raise ValueError("BoundaryConfig.neighbour_patch must be a non-empty string or None")
        if self.mesh_type not in {None, "patch", "wall", "empty", "cyclic"}:
            raise ValueError("BoundaryConfig.mesh_type must be patch, wall, empty, cyclic, or None")

    @staticmethod
    def inlet(name: str, velocity: Sequence[float] | np.ndarray) -> BoundaryConfig:
        """Return an inlet of fixed velocity, uniform or per face, with zero-gradient pressure."""
        return BoundaryConfig(name=name, velocity_type="fixed_value", velocity_value=velocity)

    @staticmethod
    def outlet(name: str, kinematic_pressure: float = 0.0) -> BoundaryConfig:
        """Return an inlet-outlet velocity boundary at fixed kinematic pressure in m^2/s^2."""
        return BoundaryConfig(
            name=name,
            velocity_type="inlet_outlet",
            pressure_type="fixed_value",
            kinematic_pressure_value=kinematic_pressure,
        )

    @staticmethod
    def freestream(
        name: str, velocity: Sequence[float] | np.ndarray, kinematic_pressure: float = 0.0
    ) -> BoundaryConfig:
        """Return an incompressible external-flow boundary."""
        return BoundaryConfig(
            name=name,
            velocity_type="freestream",
            velocity_value=velocity,
            pressure_type="freestream",
            kinematic_pressure_value=kinematic_pressure,
        )

    @staticmethod
    def cyclic(name: str, neighbour_patch: str) -> BoundaryConfig:
        """Return one side of a periodic patch pair."""
        return BoundaryConfig(
            name=name,
            velocity_type="cyclic",
            pressure_type="cyclic",
            neighbour_patch=neighbour_patch,
            mesh_type="cyclic",
        )

    @staticmethod
    def wall(name: str) -> BoundaryConfig:
        """Return a no-slip wall."""
        return BoundaryConfig(name=name, velocity_type="fixed_value", mesh_type="wall")

    @staticmethod
    def slip(name: str) -> BoundaryConfig:
        """Return an impermeable zero-shear boundary."""
        return BoundaryConfig(name=name, velocity_type="slip", mesh_type="patch")

    @staticmethod
    def empty(name: str) -> BoundaryConfig:
        """Return an empty patch of an extruded two-dimensional mesh."""
        return BoundaryConfig(
            name=name, velocity_type="empty", pressure_type="empty", mesh_type="empty"
        )


@dataclass(frozen=True)
class VelocityBoundary:
    """Apply a velocity history to named FVM patches.

    Parameters
    ----------
    patches : tuple[str, ...]
        Names of the patches, without repetition.
    velocity : VelocityRamp
        Velocity in m/s over the time in s.
    normal_only : bool, default=False
        Prescribe only the normal velocity and let the tangential velocity slip
        freely. A slip patch is an ordinary slip patch again once its normal
        velocity is zero.
    """

    patches: tuple[str, ...]
    velocity: VelocityRamp
    normal_only: bool = False

    def __post_init__(self) -> None:
        patches = tuple(self.patches)
        if not patches or any(not isinstance(name, str) or not name for name in patches):
            raise ValueError("VelocityBoundary requires named patches")
        if len(set(patches)) != len(patches):
            raise ValueError("VelocityBoundary patches must be unique")
        if not isinstance(self.velocity, VelocityRamp):
            raise TypeError("VelocityBoundary.velocity must be a VelocityRamp")
        check_booleans(self, "normal_only")
        object.__setattr__(self, "patches", patches)
