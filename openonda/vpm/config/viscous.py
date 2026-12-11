"""Viscous-diffusion configuration for the VPM solver."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from .constants import DVH_BETA

_THRESHOLD_MODES = {
    "budget",
    "relative_max",
    "absolute",
}


@dataclass(frozen=True, slots=True)
class ViscousConfig:
    """Configure molecular viscous diffusion and particle regeneration.

    Parameters
    ----------
    scheme : {'cs', 'rwm', 'none', 'dvh', 'gbd'}, default='cs'
        Core spreading, random walk, no diffusion, Diffused Vortex
        Hydrodynamics, or Grid-Based Diffusion.
    core_radius_ratio : float, default=2.5
        Positive dimensionless regenerated-particle ratio ``sigma/h``.
    dvh_grid_spacing : float or None
        Positive DVH regeneration-grid spacing ``h`` in m. The factory defaults
        it to ``particle_spacing``.
    dvh_domain_padding, gbd_domain_padding : float, default=20.0
        Number of grid cells padded beyond the active particle bounds.
    dvh_threshold, gbd_threshold : float, default=1e-5
        Weak-strength removal thresholds interpreted by the corresponding threshold mode.
        ``budget`` is the allowed discarded L1 fraction, ``relative_max`` is a
        fraction of peak node strength, and ``absolute`` is a threshold in m³/s.
        The :meth:`dvh` and :meth:`gbd` factories default to 1e-5.
    dvh_threshold_mode, gbd_threshold_mode : {'budget', 'relative_max', 'absolute'}
        Interpretation of the associated threshold.
    gbd_remeshing_kernel : {'m4_prime', 'lagrange6'}, default='m4_prime'
        Particle-to-grid scatter. The six-point Lagrange option is experimental,
        non-positivity-preserving, and requires at least four padding cells.
    gbd_solenoidal_projection : bool or None, default=None
        Project the diffused lattice vorticity onto its divergence-free part before the
        regeneration (an FFT Helmholtz projection on the support of the field). It removes the
        longitudinal part that remeshing an advected particle set leaves, and keeps the induced
        velocity, the kinetic energy and the total vorticity. Between slip planes it
        transforms one image period; next to walls the solid nodes stay empty. ``None`` turns
        it on for grid-based diffusion and off for the other schemes. On by default:
        without it the divergence of the remeshed field grows under stretching until a
        three-dimensional wake blows up (the oscillating cylinder, the pitching airfoil and the rotor).
    dvh_support_radius_ratio : {3, 4, 5}, default=4
        Compact DVH heat-kernel support radius divided by grid spacing.
    kinematic_viscosity : float or None
        Non-negative molecular viscosity ``nu`` in m²/s. A positive value is
        required by active diffusion schemes.
    particle_spacing : float or None
        Positive representative particle spacing in m, used for accuracy and
        regeneration defaults.
    gbd_grid_spacing : float or None
        Independent GBD regeneration-grid spacing in m. The factory defaults
        this to ``particle_spacing``; set it explicitly when a fixed GPU grid
        over the full VPM domain would exceed the device diffusion budget.

    Raises
    ------
    ValueError
        If a choice, physical scale, support, or padding is invalid.

    Notes
    -----
    ``CS`` grows particle cores deterministically; ``RWM`` applies stochastic
    Brownian displacement; ``DVH`` and ``GBD`` replace the accepted particle
    cloud on a regular grid. RWM and DVH require spatially uniform effective
    viscosity; use GBD for LES variable-viscosity diffusion. Configuration is
    immutable and does not itself mutate particles.

    Examples
    --------
    >>> viscous = ViscousConfig.gbd(
    ...     particle_spacing=0.05, kinematic_viscosity=1e-5,
    ...     threshold=1e-4, threshold_mode="budget",
    ... )
    """

    scheme: Literal["cs", "rwm", "none", "dvh", "gbd"] = "cs"

    core_radius_ratio: float = 2.5
    """Regenerated-particle core radius divided by regeneration-grid spacing."""

    dvh_grid_spacing: float | None = None
    """DVH regeneration-grid spacing [m]."""

    dvh_domain_padding: float = 20.0
    """DVH domain padding in grid cells."""

    dvh_threshold: float = 1e-5
    """DVH weak-strength removal threshold interpreted by ``dvh_threshold_mode``."""

    dvh_threshold_mode: str = "budget"
    """DVH weak-strength removal mode."""

    gbd_grid_spacing: float | None = None
    """GBD regeneration-grid spacing [m]."""

    gbd_domain_padding: float = 20.0
    """GBD domain padding in grid cells."""

    gbd_threshold: float = 1e-5
    """GBD weak-strength removal threshold interpreted by ``gbd_threshold_mode``."""

    gbd_threshold_mode: str = "budget"
    """GBD weak-strength removal mode."""

    gbd_remeshing_kernel: str = "m4_prime"
    """Scatter kernel: ``'m4_prime'`` or the experimental six-point ``'lagrange6'``."""

    gbd_solenoidal_projection: bool | None = None
    """Project the diffused GBD lattice onto its divergence-free part before the regeneration."""

    gbd_wall_fallback_limit: float = 0.0
    """Largest fraction of the total vortex strength per GBD step that may be deposited at a wall
    without first-moment conservation, where the wall is thinner than the lattice spacing. Zero
    stops the run at the first such particle."""

    dvh_support_radius_ratio: int = 4
    """DVH compact-support radius ``R_d / h``; allowed values are 3, 4, and 5."""

    kinematic_viscosity: float | None = None
    """Molecular kinematic viscosity ``kinematic_viscosity`` [m²/s]."""

    particle_spacing: float | None = None
    """Representative inter-particle spacing ``h`` [m]."""

    def __post_init__(self) -> None:
        if self.scheme not in {"cs", "rwm", "none", "dvh", "gbd"}:
            raise ValueError(
                f"scheme must be 'cs', 'rwm', 'none', 'dvh' or 'gbd' (got {self.scheme!r})"
            )

        if self.core_radius_ratio <= 0.0 or not math.isfinite(self.core_radius_ratio):
            raise ValueError(
                f"core_radius_ratio must be finite and positive (got {self.core_radius_ratio})"
            )

        for name in ("particle_spacing", "dvh_grid_spacing", "gbd_grid_spacing"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive when set (got {value})")

        if self.kinematic_viscosity is not None and (
            not math.isfinite(self.kinematic_viscosity) or self.kinematic_viscosity < 0.0
        ):
            raise ValueError(
                "kinematic_viscosity must be finite and non-negative when set "
                f"(got {self.kinematic_viscosity})"
            )

        if self.dvh_support_radius_ratio not in {3, 4, 5}:
            raise ValueError(
                f"dvh_support_radius_ratio must be 3, 4, or 5 (got {self.dvh_support_radius_ratio})"
            )

        if self.dvh_threshold_mode not in _THRESHOLD_MODES:
            raise ValueError(
                f"dvh_threshold_mode must be one of {sorted(_THRESHOLD_MODES)} "
                f"(got {self.dvh_threshold_mode!r})"
            )
        if self.gbd_threshold_mode not in _THRESHOLD_MODES:
            raise ValueError(
                f"gbd_threshold_mode must be one of {sorted(_THRESHOLD_MODES)} "
                f"(got {self.gbd_threshold_mode!r})"
            )
        if not 0.0 <= self.gbd_wall_fallback_limit < 1.0:
            raise ValueError("gbd_wall_fallback_limit must be in [0, 1)")
        if self.gbd_remeshing_kernel not in {"m4_prime", "lagrange6"}:
            raise ValueError(
                "gbd_remeshing_kernel must be 'm4_prime' or 'lagrange6' "
                f"(got {self.gbd_remeshing_kernel!r})"
            )
        if self.gbd_solenoidal_projection is None:
            object.__setattr__(self, "gbd_solenoidal_projection", self.scheme == "gbd")
        if not isinstance(self.gbd_solenoidal_projection, bool):
            raise TypeError("gbd_solenoidal_projection must be a bool")
        if self.gbd_solenoidal_projection and self.scheme != "gbd":
            raise ValueError(
                "gbd_solenoidal_projection acts on the grid-based-diffusion lattice; "
                f"use ViscousConfig.gbd(), not scheme={self.scheme!r}"
            )
        if self.gbd_remeshing_kernel == "lagrange6" and self.gbd_domain_padding < 4:
            raise ValueError(
                "gbd_remeshing_kernel='lagrange6' needs gbd_domain_padding of at least four "
                f"grid cells (got {self.gbd_domain_padding})"
            )

    def rwm_accuracy_time_step_size(self) -> float:
        """Return the RWM accuracy bound ``h²/(4*nu)`` in s.

        Raises
        ------
        ValueError
            If particle spacing is unset or viscosity is unset/non-positive.
        """
        if self.particle_spacing is None:
            raise ValueError("particle_spacing must be set for the RWM accuracy check")
        if self.kinematic_viscosity is None or self.kinematic_viscosity <= 0.0:
            raise ValueError("kinematic_viscosity must be positive for the RWM accuracy check")
        return self.particle_spacing**2 / (4.0 * self.kinematic_viscosity)

    def dvh_required_time_step_size(self) -> float:
        """Return required DVH increment ``beta*R_d²/(4*nu)`` in s.

        ``R_d = dvh_support_radius_ratio * dvh_grid_spacing``. Raises
        :class:`ValueError` when spacing or positive viscosity is unavailable.
        """
        if self.dvh_grid_spacing is None:
            raise ValueError("dvh_grid_spacing must be set to a positive value")
        if self.kinematic_viscosity is None or self.kinematic_viscosity <= 0.0:
            raise ValueError("kinematic_viscosity must be positive for DVH")

        support_radius = self.dvh_support_radius_ratio * self.dvh_grid_spacing
        return DVH_BETA * support_radius * support_radius / (4.0 * self.kinematic_viscosity)

    def gbd_max_time_step_size(self) -> float:
        """Return the explicit GBD stability bound ``h²/(6*nu)`` in s.

        Raises :class:`ValueError` when GBD spacing or positive viscosity is
        unavailable.
        """
        if self.gbd_grid_spacing is None:
            raise ValueError("gbd_grid_spacing must be set to a positive value")
        if self.kinematic_viscosity is None or self.kinematic_viscosity <= 0.0:
            raise ValueError("kinematic_viscosity must be positive for GBD")
        return self.gbd_grid_spacing**2 / (6.0 * self.kinematic_viscosity)

    @staticmethod
    def cs(
        kinematic_viscosity: float | None = None,
        particle_spacing: float | None = None,
        core_radius_ratio: float = 2.5,
    ) -> ViscousConfig:
        """Configure deterministic Gaussian core spreading.

        ``kinematic_viscosity`` is in m²/s, ``particle_spacing`` in m, and
        ``core_radius_ratio`` is the dimensionless regenerated ``sigma/h``.
        """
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
        """Configure stochastic random-walk molecular diffusion.

        ``kinematic_viscosity`` is in m²/s, ``particle_spacing`` in m, and
        ``core_radius_ratio`` is dimensionless. RWM is incompatible with LES
        variable effective viscosity.
        """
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
        """Configure inviscid particle evolution without molecular diffusion."""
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
        """Configure heat-kernel DVH regeneration.

        ``particle_spacing`` sets both nominal particle and DVH grid spacing in
        m; ``kinematic_viscosity`` is m²/s; ``padding`` and ``threshold`` follow
        the constructor conventions. DVH may accumulate macro-steps until its
        required diffusion interval is reached.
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
        """Return Grid-Based Diffusion configuration.

        ``remeshing_kernel='lagrange6'`` selects an experimental six-point,
        degree-five Lagrange scatter. On the vortex-interaction core-transport
        controls it damps less in remapping than the default ``'m4_prime'``;
        it does not preserve positivity and needs at least four padding cells.
        The molecular Laplacian and viscosity coefficient are the same for both.

        ``gbd_grid_spacing`` defaults to ``particle_spacing``. It sets the
        diffusion and regeneration lattice resolution independently of the
        representative particle spacing used by VPM accuracy checks.

        ``wall_fallback_limit`` lets wall deposits that have no bounded moment-conserving
        support (a wall thinner than the lattice spacing) keep their strength without their
        first moments, up to this fraction of the total vortex strength per step.

        ``solenoidal_projection`` removes the divergent part of the diffused lattice before
        the regeneration (see ``gbd_solenoidal_projection``).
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
