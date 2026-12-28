"""Configuration of the viscous diffusion."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from .constants import DVH_BETA

_SCHEMES = ("cs", "rwm", "none", "dvh", "gbd")
_THRESHOLD_MODES = ("budget", "relative_max", "absolute")
_REMESHING_KERNELS = ("m4_prime", "lagrange6")


@dataclass(frozen=True, slots=True)
class ViscousConfig:
    """Viscosity and diffusion scheme of the particles.

    ``cs`` lets the cores grow (core spreading) and ``rwm`` moves the particles at random (random
    walk method). ``dvh`` (diffused vortex hydrodynamics) and ``gbd`` (grid-based diffusion)
    diffuse the strengths on a lattice and replace the particles by its nodes. ``rwm`` and ``dvh``
    need the same viscosity everywhere; with a subgrid model use ``gbd``.

    Parameters
    ----------
    scheme : {'cs', 'rwm', 'none', 'dvh', 'gbd'}, default='cs'
        Diffusion scheme.
    core_radius_ratio : float, default=2.5
        Core radius over spacing of the particles that leave the lattice.
    dvh_grid_spacing, gbd_grid_spacing : float or None, default=None
        Spacing ``h`` of the lattice in m. :meth:`dvh` and :meth:`gbd` take the particle spacing.
    dvh_domain_padding, gbd_domain_padding : float, default=20.0
        Lattice cells around the particles.
    dvh_threshold, gbd_threshold : float, default=1e-5
        Strength below which a node gives no particle, in the unit of the mode.
    dvh_threshold_mode, gbd_threshold_mode : {'budget', 'relative_max', 'absolute'}
        ``budget``: share of the summed strength magnitude that may be dropped in one step.
        ``relative_max``: fraction of the strongest node. ``absolute``: strength in m^3/s.
    gbd_remeshing_kernel : {'m4_prime', 'lagrange6'}, default='m4_prime'
        Interpolation of the particles onto the lattice. The six-point Lagrange kernel is
        experimental, gives negative weights and needs at least four cells of padding.
    gbd_solenoidal_projection : bool or None, default=None
        Remove the divergence of the diffused vorticity with a Fourier transform of the lattice.
        This keeps the velocity, the energy and the total strength. Without it the divergence
        that the interpolation leaves grows where the flow stretches the vorticity, until a
        three-dimensional wake diverges. Between slip planes one image period is transformed, and
        the nodes inside a wall stay empty. None switches it on for ``gbd``.
    gbd_wall_fallback_limit : float, default=0.0
        Largest share, in [0, 1), of the summed strength that one step may deposit at a wall
        without keeping its first moments. This happens where the wall is thinner than the
        lattice spacing. With zero the run stops at the first such particle.
    dvh_support_radius_ratio : {3, 4, 5}, default=4
        Radius of the heat kernel of DVH over the lattice spacing.
    kinematic_viscosity : float or None, default=None
        Molecular viscosity in m^2/s; required by every scheme but ``none``.
    particle_spacing : float or None, default=None
        Spacing of the particles in m.

    Examples
    --------
    >>> viscous = ViscousConfig.gbd(
    ...     particle_spacing=0.05, kinematic_viscosity=1e-5,
    ...     threshold=1e-4, threshold_mode="budget",
    ... )
    """

    scheme: Literal["cs", "rwm", "none", "dvh", "gbd"] = "cs"
    core_radius_ratio: float = 2.5
    dvh_grid_spacing: float | None = None
    dvh_domain_padding: float = 20.0
    dvh_threshold: float = 1e-5
    dvh_threshold_mode: str = "budget"
    gbd_grid_spacing: float | None = None
    gbd_domain_padding: float = 20.0
    gbd_threshold: float = 1e-5
    gbd_threshold_mode: str = "budget"
    gbd_remeshing_kernel: str = "m4_prime"
    gbd_solenoidal_projection: bool | None = None
    gbd_wall_fallback_limit: float = 0.0
    dvh_support_radius_ratio: int = 4
    kinematic_viscosity: float | None = None
    particle_spacing: float | None = None

    def __post_init__(self) -> None:
        for name, choices in (
            ("scheme", _SCHEMES),
            ("dvh_support_radius_ratio", (3, 4, 5)),
            ("dvh_threshold_mode", _THRESHOLD_MODES),
            ("gbd_threshold_mode", _THRESHOLD_MODES),
            ("gbd_remeshing_kernel", _REMESHING_KERNELS),
        ):
            if getattr(self, name) not in choices:
                expected = ", ".join(repr(choice) for choice in choices)
                raise ValueError(f"{name} must be one of {expected} (got {getattr(self, name)!r})")
        for name in (
            "core_radius_ratio",
            "particle_spacing",
            "dvh_grid_spacing",
            "gbd_grid_spacing",
        ):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive (got {value})")
        viscosity = self.kinematic_viscosity
        if viscosity is not None and (not math.isfinite(viscosity) or viscosity < 0.0):
            raise ValueError(
                f"kinematic_viscosity must be finite and non-negative (got {viscosity})"
            )
        if not 0.0 <= self.gbd_wall_fallback_limit < 1.0:
            raise ValueError("gbd_wall_fallback_limit must be in [0, 1)")
        if self.gbd_solenoidal_projection is None:
            object.__setattr__(self, "gbd_solenoidal_projection", self.scheme == "gbd")
        if not isinstance(self.gbd_solenoidal_projection, bool):
            raise TypeError("gbd_solenoidal_projection must be a bool")
        if self.gbd_solenoidal_projection and self.scheme != "gbd":
            raise ValueError(
                "gbd_solenoidal_projection acts on the lattice of the grid-based diffusion; "
                f"use ViscousConfig.gbd(), not scheme={self.scheme!r}"
            )
        if self.gbd_remeshing_kernel == "lagrange6" and self.gbd_domain_padding < 4:
            raise ValueError(
                "gbd_remeshing_kernel='lagrange6' needs gbd_domain_padding of at least four "
                f"grid cells (got {self.gbd_domain_padding})"
            )

    def _positive_viscosity(self) -> float:
        """Return the viscosity in m^2/s, or raise when the scheme has none."""
        if self.kinematic_viscosity is None or self.kinematic_viscosity <= 0.0:
            raise ValueError(f"kinematic_viscosity must be positive for scheme={self.scheme!r}")
        return self.kinematic_viscosity

    def rwm_accuracy_time_step_size(self) -> float:
        """Return the time step ``h^2 / (4 nu)`` in s above which the random walk is inaccurate."""
        if self.particle_spacing is None:
            raise ValueError("particle_spacing must be set for the RWM accuracy check")
        return self.particle_spacing**2 / (4.0 * self._positive_viscosity())

    def dvh_required_time_step_size(self) -> float:
        """Return the time ``beta R^2 / (4 nu)`` in s of one DVH step with the support radius R."""
        if self.dvh_grid_spacing is None:
            raise ValueError("dvh_grid_spacing must be set to a positive value")
        support_radius = self.dvh_support_radius_ratio * self.dvh_grid_spacing
        return DVH_BETA * support_radius * support_radius / (4.0 * self._positive_viscosity())

    def gbd_max_time_step_size(self) -> float:
        """Return the largest stable time step ``h^2 / (6 nu)`` in s of the explicit diffusion."""
        if self.gbd_grid_spacing is None:
            raise ValueError("gbd_grid_spacing must be set to a positive value")
        return self.gbd_grid_spacing**2 / (6.0 * self._positive_viscosity())

    @staticmethod
    def cs(
        kinematic_viscosity: float | None = None,
        particle_spacing: float | None = None,
        core_radius_ratio: float = 2.5,
    ) -> ViscousConfig:
        """Return core spreading: the cores grow, the particles and strengths stay."""
        return ViscousConfig(
            scheme="cs",
            kinematic_viscosity=kinematic_viscosity,
            particle_spacing=particle_spacing,
            core_radius_ratio=core_radius_ratio,
        )

    @staticmethod
    def rwm(
        kinematic_viscosity: float | None = None,
        particle_spacing: float | None = None,
        core_radius_ratio: float = 2.5,
    ) -> ViscousConfig:
        """Return the random walk method, for the same viscosity everywhere."""
        return ViscousConfig(
            scheme="rwm",
            kinematic_viscosity=kinematic_viscosity,
            particle_spacing=particle_spacing,
            core_radius_ratio=core_radius_ratio,
        )

    @staticmethod
    def inviscid(
        particle_spacing: float | None = None,
        core_radius_ratio: float = 2.5,
    ) -> ViscousConfig:
        """Return a configuration without molecular diffusion."""
        return ViscousConfig(
            scheme="none",
            particle_spacing=particle_spacing,
            core_radius_ratio=core_radius_ratio,
        )

    @staticmethod
    def dvh(
        particle_spacing: float | None = None,
        padding: float = 20.0,
        threshold: float = 1e-5,
        threshold_mode: str = "budget",
        dvh_support_radius_ratio: int = 4,
        kinematic_viscosity: float | None = None,
        core_radius_ratio: float = 2.5,
    ) -> ViscousConfig:
        """Return the diffused vortex hydrodynamics on a lattice of the particle spacing.

        The scheme diffuses over a fixed time, :meth:`dvh_required_time_step_size`, and so acts
        only once in several time steps of the flow. The arguments are the settings of the class
        without the prefix ``dvh_``.
        """
        return ViscousConfig(
            scheme="dvh",
            particle_spacing=particle_spacing,
            dvh_grid_spacing=particle_spacing,
            dvh_domain_padding=padding,
            dvh_threshold=threshold,
            dvh_threshold_mode=threshold_mode,
            dvh_support_radius_ratio=dvh_support_radius_ratio,
            kinematic_viscosity=kinematic_viscosity,
            core_radius_ratio=core_radius_ratio,
        )

    @staticmethod
    def gbd(
        particle_spacing: float | None = None,
        padding: float = 20.0,
        threshold: float = 1e-5,
        threshold_mode: str = "budget",
        kinematic_viscosity: float | None = None,
        core_radius_ratio: float = 2.5,
        remeshing_kernel: str = "m4_prime",
        gbd_grid_spacing: float | None = None,
        wall_fallback_limit: float = 0.0,
        solenoidal_projection: bool = True,
    ) -> ViscousConfig:
        """Return the grid-based diffusion.

        The arguments are the settings of the class without the prefix ``gbd_``. The spacing of
        the lattice is ``particle_spacing`` unless ``gbd_grid_spacing`` gives another one.
        """
        if gbd_grid_spacing is None:
            gbd_grid_spacing = particle_spacing
        return ViscousConfig(
            scheme="gbd",
            particle_spacing=particle_spacing,
            gbd_grid_spacing=gbd_grid_spacing,
            gbd_domain_padding=padding,
            gbd_threshold=threshold,
            gbd_threshold_mode=threshold_mode,
            kinematic_viscosity=kinematic_viscosity,
            gbd_remeshing_kernel=remeshing_kernel,
            gbd_wall_fallback_limit=wall_fallback_limit,
            gbd_solenoidal_projection=solenoidal_projection,
            core_radius_ratio=core_radius_ratio,
        )
