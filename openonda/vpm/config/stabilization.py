"""Stabilization configuration of the VPM solver."""

from dataclasses import dataclass, field, replace

import numpy as np

from .divergence_relaxation import DivergenceRelaxationConfig
from .filament_refinement import FilamentRefinementConfig


def _require(condition: bool, message: str) -> None:
    """Raise ValueError with ``message`` unless ``condition`` holds."""
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class StabilizationConfig:
    """Select the stabilization mechanisms of the particles and their limits.

    Parameters
    ----------
    selective_eddy_viscosity_coefficient : float or None, default=None
        Coefficient C of the eddy viscosity ``C h^2 max(e . S . e, 0)``, with the direction e of the
        particle strength, the strain rate S and the particle spacing h. It acts only where the
        flow stretches the vorticity. Viscosity holds a tube stretched at the rate s at the squared
        radius 4 nu / s; without this term a tube thinner than the spacing keeps collapsing, and
        its vorticity grows without bound. With C = 0.5 the radius stays above the spacing. None
        and zero switch it off.
    selective_eddy_viscosity_start_step : int, default=0
        First step with selective eddy viscosity.
    pedrizzetti_relaxation_factor : float, default=0
        Fraction in [0, 1] of the strength that is replaced by a vector of the same magnitude along
        the local vorticity; zero switches the relaxation off.
    pedrizzetti_relaxation_interval_steps, pedrizzetti_relaxation_start_step : int
        Steps between two relaxations, and first step with one.
    pedrizzetti_relaxation_end_step : int or None, optional
        First step without relaxation again.
    pedrizzetti_relaxation_preserve_vortex_strength : bool, default=True
        Keep the strength magnitude of every particle. The total strength still changes.
    pedrizzetti_relaxation_preserve_moments : bool, default=False
        Restore the total strength and both impulses, which changes the magnitudes slightly.
    filament_refinement : FilamentRefinementConfig
        Bisection of stretched particles.
    divergence_relaxation : DivergenceRelaxationConfig
        Relaxation of the divergence of the vorticity field.
    remove_particles_by_bounds : tuple[float, ...] or None, optional
        Box ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m; particles outside it are removed.
    outflow_fringe_depth : tuple[float, ...] or None, optional
        Depth in m of the fringe inside each face of the box, in the order of the bounds. The
        strength of a particle decays smoothly through the fringe. The abrupt removal of a shed
        vortex would change the impulse of the wake and induce a velocity at the body; a fringe of
        at least two wake wavelengths avoids that. Zero for a face without fringe, such as a slip
        plane.
    outflow_fringe_attenuation : float, default=8
        E-folds of the strength across a fringe for transport at the freestream speed.
    regularization_interval_steps, regularization_start_step : int
        Steps between two checks for a remesh, and first step with one. Zero steps switch it off.
    regularization_grid_spacing : float or None
        Spacing in m of the remeshed particles; required when enabled.
    regularization_tail_budget : float, default=3e-3
        Fraction in (0, 1) of the summed strength magnitude that may be dropped with weak nodes.
    regularization_solenoidal_remesh : bool, default=False
        Remove the divergence of the field on the lattice.
    regularization_transfer_only : bool, default=False
        Remap and restore the moments only, without growth of the core radius, restoration of the
        enstrophy and relaxation of the divergence. The limits of energy and enstrophy then hold
        for a gain as for a loss.
    regularization_preserve_groups : bool, default=False
        Remap the particles of every group and zone by themselves and restore the moments of each.
        Overlapping groups need more particles. Requires the transfer-only mode. A group labels
        where vorticity came from, not the core it has merged into.
    regularization_total_kinetic_energy_dissipation_limit,
    regularization_total_enstrophy_dissipation_limit : float, default=0.15
        Largest accepted loss in (0, 1), relative to the value before the remesh.
    regularization_divergence_trigger : float or None, default=0.04
        Divergence of the vorticity over the norm of its gradient that triggers a remesh.
    regularization_misalignment_trigger : float or None, default=20
        Mean angle in degrees between strength and vorticity that triggers a remesh.
    regularization_core_radius_trigger : float or None, optional
        Largest core radius in m that triggers a remesh.
    regularization_core_radius : float or None, optional
        Core radius in m of the remeshed particles; None takes the smallest present one.
    regularization_projection_trigger : float, default=0.08
        Relative divergence after a remesh above which the field is relaxed once.
    regularization_projection_max_correction : float, default=0.20
        Largest change in (0, 1) of the strength by that relaxation, relative to its norm.
    max_vortex_strength_error, max_vortex_strength_growth, max_vorticity_growth : float
        Largest relative change of the total strength, growth of the summed strength magnitudes
        and growth of the peak vorticity by one stabilization event.
    """

    selective_eddy_viscosity_coefficient: float | None = None
    selective_eddy_viscosity_start_step: int = 0

    pedrizzetti_relaxation_factor: float = 0.0
    pedrizzetti_relaxation_interval_steps: int = 1
    pedrizzetti_relaxation_start_step: int = 0
    pedrizzetti_relaxation_end_step: int | None = None
    pedrizzetti_relaxation_preserve_vortex_strength: bool = True
    pedrizzetti_relaxation_preserve_moments: bool = False

    filament_refinement: FilamentRefinementConfig = field(
        default_factory=FilamentRefinementConfig.disabled
    )
    divergence_relaxation: DivergenceRelaxationConfig = field(
        default_factory=DivergenceRelaxationConfig.disabled
    )

    remove_particles_by_bounds: tuple[float, ...] | None = None
    outflow_fringe_depth: tuple[float, ...] | None = None
    outflow_fringe_attenuation: float = 8.0

    regularization_interval_steps: int = 0
    regularization_start_step: int = 0
    regularization_grid_spacing: float | None = None
    regularization_tail_budget: float = 3.0e-3
    regularization_solenoidal_remesh: bool = False
    regularization_transfer_only: bool = False
    regularization_preserve_groups: bool = False
    regularization_total_kinetic_energy_dissipation_limit: float = 0.15
    regularization_total_enstrophy_dissipation_limit: float = 0.15
    regularization_divergence_trigger: float | None = 0.04
    regularization_misalignment_trigger: float | None = 20.0
    regularization_core_radius_trigger: float | None = None
    regularization_core_radius: float | None = None
    regularization_projection_trigger: float = 0.08
    regularization_projection_max_correction: float = 0.20

    max_vortex_strength_error: float = 1.0e-5
    max_vortex_strength_growth: float = 1.0e-3
    max_vorticity_growth: float = 5.0e-2

    def __post_init__(self) -> None:
        for name in (
            "selective_eddy_viscosity_start_step",
            "pedrizzetti_relaxation_start_step",
            "regularization_interval_steps",
            "regularization_start_step",
            "regularization_projection_trigger",
            "max_vortex_strength_error",
            "max_vortex_strength_growth",
            "max_vorticity_growth",
        ):
            value = getattr(self, name)
            _require(np.isfinite(value) and value >= 0, f"{name} must be finite and non-negative")
        for name in ("selective_eddy_viscosity_coefficient", "regularization_divergence_trigger"):
            value = getattr(self, name)
            _require(
                value is None or (np.isfinite(value) and value >= 0.0),
                f"{name} must be finite and non-negative, or None",
            )
        for name in ("regularization_core_radius_trigger", "regularization_core_radius"):
            value = getattr(self, name)
            _require(
                value is None or (np.isfinite(value) and value > 0.0),
                f"{name} must be finite and positive, or None",
            )
        for name in (
            "regularization_tail_budget",
            "regularization_total_kinetic_energy_dissipation_limit",
            "regularization_total_enstrophy_dissipation_limit",
            "regularization_projection_max_correction",
        ):
            _require(0.0 < getattr(self, name) < 1.0, f"{name} must lie in (0, 1)")
        self._check_pedrizzetti_relaxation()
        self._check_domain()
        self._check_regularization()

    def _check_pedrizzetti_relaxation(self) -> None:
        """Check the blend and the schedule of the Pedrizzetti relaxation."""
        _require(
            0.0 <= self.pedrizzetti_relaxation_factor <= 1.0,
            "pedrizzetti_relaxation_factor must lie in [0, 1]",
        )
        _require(
            self.pedrizzetti_relaxation_interval_steps >= 1,
            "pedrizzetti_relaxation_interval_steps must be at least one",
        )
        end_step = self.pedrizzetti_relaxation_end_step
        _require(
            end_step is None or end_step >= self.pedrizzetti_relaxation_start_step,
            "pedrizzetti_relaxation_end_step must be no smaller than the start step",
        )

    def _check_domain(self) -> None:
        """Convert the domain and its fringes to tuples of floats and check them."""
        _require(
            np.isfinite(self.outflow_fringe_attenuation) and self.outflow_fringe_attenuation > 0.0,
            "outflow_fringe_attenuation must be finite and positive",
        )
        bounds, depth = self.remove_particles_by_bounds, self.outflow_fringe_depth
        if bounds is not None:
            bounds = tuple(float(value) for value in bounds)
            _require(len(bounds) == 6, "remove_particles_by_bounds must contain six values")
            object.__setattr__(self, "remove_particles_by_bounds", bounds)
        if depth is not None:
            _require(bounds is not None, "outflow_fringe_depth requires remove_particles_by_bounds")
            depth = tuple(float(value) for value in depth)
            _require(
                len(depth) == 6 and all(np.isfinite(depth)) and min(depth) >= 0.0,
                "outflow_fringe_depth must contain six finite non-negative depths",
            )
            extent = np.diff(np.reshape(bounds, (3, 2)), axis=1).ravel()
            _require(
                bool(np.all(np.reshape(depth, (3, 2)).sum(axis=1) <= extent)),
                "opposite outflow fringes must not overlap",
            )
            object.__setattr__(self, "outflow_fringe_depth", depth)

    def _check_regularization(self) -> None:
        """Check the mode, the lattice and the misalignment trigger of the regularization."""
        _require(
            not (self.regularization_transfer_only and self.regularization_solenoidal_remesh),
            "transfer-only redistribution cannot enable solenoidal projection",
        )
        _require(
            self.regularization_transfer_only or not self.regularization_preserve_groups,
            "group-preserving redistribution requires transfer-only mode",
        )
        spacing = self.regularization_grid_spacing
        _require(
            self.regularization_interval_steps == 0
            or (spacing is not None and np.isfinite(spacing) and spacing > 0.0),
            "enabled regularization requires a finite positive regularization_grid_spacing",
        )
        angle = self.regularization_misalignment_trigger
        _require(
            angle is None or 0.0 <= angle <= 180.0,
            "regularization_misalignment_trigger must lie in [0, 180], or be None",
        )

    @property
    def selective_eddy_viscosity_enabled(self) -> bool:
        """Whether the selective eddy viscosity is switched on."""
        return (self.selective_eddy_viscosity_coefficient or 0.0) > 0.0

    @property
    def pedrizzetti_relaxation_enabled(self) -> bool:
        """Whether the Pedrizzetti relaxation is switched on."""
        return self.pedrizzetti_relaxation_factor > 0.0

    @staticmethod
    def disabled() -> "StabilizationConfig":
        """Return a configuration without any stabilization."""
        return StabilizationConfig(selective_eddy_viscosity_coefficient=0.0)

    def resolved(self) -> "StabilizationConfig":
        """Return this configuration with an unset selective eddy viscosity set to zero."""
        if self.selective_eddy_viscosity_coefficient is not None:
            return self
        return replace(self, selective_eddy_viscosity_coefficient=0.0)

    @staticmethod
    def bounded_domain(
        bounds: list[float] | tuple[float, ...],
        *,
        outflow_fringe_depth: list[float] | tuple[float, ...] | None = None,
    ) -> "StabilizationConfig":
        """Remove particles outside one declared domain, optionally through outflow fringes."""
        return StabilizationConfig(
            remove_particles_by_bounds=tuple(bounds),
            outflow_fringe_depth=(
                None if outflow_fringe_depth is None else tuple(outflow_fringe_depth)
            ),
        )

    @staticmethod
    def selective_eddy_viscosity(
        coefficient: float = 0.5,
        start_step: int = 0,
    ) -> "StabilizationConfig":
        """Enable selective eddy viscosity."""
        return StabilizationConfig(
            selective_eddy_viscosity_coefficient=coefficient,
            selective_eddy_viscosity_start_step=start_step,
        )

    @staticmethod
    def pedrizzetti_relaxation(
        *,
        factor: float = 0.3,
        interval_steps: int = 1,
        start_step: int = 0,
        end_step: int | None = None,
        preserve_vortex_strength: bool = True,
        preserve_moments: bool = False,
    ) -> "StabilizationConfig":
        """Enable Pedrizzetti relaxation at a fixed step interval."""
        return StabilizationConfig(
            pedrizzetti_relaxation_factor=factor,
            pedrizzetti_relaxation_interval_steps=interval_steps,
            pedrizzetti_relaxation_start_step=start_step,
            pedrizzetti_relaxation_end_step=end_step,
            pedrizzetti_relaxation_preserve_vortex_strength=preserve_vortex_strength,
            pedrizzetti_relaxation_preserve_moments=preserve_moments,
        )

    @staticmethod
    def conservative_filter(
        *,
        coefficient: float = 0.5,
        interval_steps: int,
        start_step: int,
        grid_spacing: float,
        tail_budget: float = 3.0e-3,
        solenoidal_remesh: bool = False,
        total_kinetic_energy_dissipation_limit: float = 0.15,
        total_enstrophy_dissipation_limit: float = 0.15,
        divergence_trigger: float | None = 0.04,
        misalignment_trigger: float | None = 20.0,
        core_radius_trigger: float | None = None,
        core_radius: float | None = None,
        projection_trigger: float = 0.08,
        projection_max_correction: float = 0.20,
    ) -> "StabilizationConfig":
        """Enable the selective eddy viscosity and the conservative regularization."""
        return StabilizationConfig(
            selective_eddy_viscosity_coefficient=coefficient,
            regularization_interval_steps=interval_steps,
            regularization_start_step=start_step,
            regularization_grid_spacing=grid_spacing,
            regularization_tail_budget=tail_budget,
            regularization_solenoidal_remesh=solenoidal_remesh,
            regularization_total_kinetic_energy_dissipation_limit=(
                total_kinetic_energy_dissipation_limit
            ),
            regularization_total_enstrophy_dissipation_limit=total_enstrophy_dissipation_limit,
            regularization_divergence_trigger=divergence_trigger,
            regularization_misalignment_trigger=misalignment_trigger,
            regularization_core_radius_trigger=core_radius_trigger,
            regularization_core_radius=core_radius,
            regularization_projection_trigger=projection_trigger,
            regularization_projection_max_correction=projection_max_correction,
        )
