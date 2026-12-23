"""Configuration of the divergence relaxation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DivergenceRelaxationConfig:
    """Relaxation of the divergence of the particle vorticity between time steps.

    A linear solve on a lattice gives the smallest change of the strengths that reduces the
    divergence. A change that breaks one of the limits is taken back and raises an error.

    Parameters
    ----------
    interval_steps : int, default=0
        Steps between two relaxations; zero switches them off.
    start_step : int, default=0
        First step with a relaxation.
    grid_spacing : float or None, default=None
        Spacing of the lattice in m; required when enabled.
    regularization : float, default=0.1
        Weight of the size of the change in the linear solve (Tikhonov), positive.
    solver_relative_tolerance : float, default=1e-5
        Relative tolerance of the linear solve.
    max_iterations, max_projection_sweeps : int
        Largest number of iterations of one solve, and of solves of one relaxation.
    max_correction_norm : float, default=2e-2
        Largest change relative to the norm of the strengths.
    max_residual_ratio : float, default=0.9
        Divergence after over divergence before the relaxation that is required, in (0, 1).
    total_kinetic_energy_tolerance, total_enstrophy_tolerance, total_helicity_tolerance : float
        Largest relative changes of the energy, the enstrophy and the helicity.
    variation_tolerance : float, default=1e-3
        Largest relative growth of the summed strength magnitudes.
    spectral_convergence_fraction : float, default=0.1
        Stop the solves when the divergence on the lattice has dropped to this fraction, in (0, 1].
    """

    interval_steps: int = 0
    start_step: int = 0
    grid_spacing: float | None = None
    regularization: float = 0.1
    solver_relative_tolerance: float = 1e-5
    max_iterations: int = 30
    max_projection_sweeps: int = 3
    max_correction_norm: float = 2e-2
    max_residual_ratio: float = 0.9
    total_kinetic_energy_tolerance: float = 1e-6
    total_enstrophy_tolerance: float = 1e-4
    total_helicity_tolerance: float = 1e-4
    variation_tolerance: float = 1e-3
    spectral_convergence_fraction: float = 0.1

    def __post_init__(self) -> None:
        if self.interval_steps < 0:
            raise ValueError("divergence-relaxation interval_steps must be non-negative")
        if self.start_step < 0:
            raise ValueError("divergence-relaxation start_step must be non-negative")
        if self.interval_steps > 0 and (self.grid_spacing is None or self.grid_spacing <= 0.0):
            raise ValueError("enabled divergence relaxation requires positive grid_spacing")
        if self.regularization <= 0.0:
            raise ValueError("regularization must be positive")
        if self.solver_relative_tolerance <= 0.0:
            raise ValueError("solver_relative_tolerance must be positive")
        if self.max_iterations < 1 or self.max_projection_sweeps < 1:
            raise ValueError("iteration and projection-sweep limits must be positive")
        if self.max_correction_norm <= 0.0:
            raise ValueError("max_correction_norm must be positive")
        if not 0.0 < self.max_residual_ratio < 1.0:
            raise ValueError("max_residual_ratio must lie in (0, 1)")
        if not 0.0 < self.spectral_convergence_fraction <= 1.0:
            raise ValueError("spectral_convergence_fraction must lie in (0, 1]")

        for name in (
            "total_kinetic_energy_tolerance",
            "total_enstrophy_tolerance",
            "total_helicity_tolerance",
            "variation_tolerance",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")

    @property
    def enabled(self) -> bool:
        """Whether divergence relaxation is active."""
        return self.interval_steps > 0

    @staticmethod
    def disabled() -> "DivergenceRelaxationConfig":
        """Return a configuration without divergence relaxation."""
        return DivergenceRelaxationConfig()
