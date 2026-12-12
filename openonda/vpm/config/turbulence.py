"""Turbulence-model configuration for the VPM solver."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

_REMOVED_PARTICLE_LES = (
    "The particle eddy-viscosity LES (smagorinsky, equilibrium_smagorinsky, sigma) was "
    "removed on 13 Dec 2026; use TurbulenceConfig.spectral_cusp() with ViscousConfig.gbd(), "
    "or TurbulenceConfig.dns() with an explicit StabilizationConfig.selective_eddy_viscosity()"
)


@dataclass(frozen=True, slots=True)
class TurbulenceConfig:
    """Configure the VPM turbulence/LES closure.

    Parameters
    ----------
    model : {'dns', 'spectral_cusp', 'inviscid'}, default='dns'
        ``dns`` applies no subgrid closure, ``spectral_cusp`` the spectral
        eddy viscosity with the Kraichnan cusp on the grid-based-diffusion
        lattice, and ``inviscid`` disables viscous/SGS modeling at this layer.
    kolmogorov_constant : float, default=1.4
        Positive Kolmogorov constant ``C_K`` of the ``spectral_cusp`` model.
    cutoff_wavenumber : float or None, default=None
        Positive cut-off ``k_c`` of the ``spectral_cusp`` model in rad/m; None
        uses the lattice Nyquist wavenumber ``pi/h``.

    Attributes
    ----------
    flow_model : {'dns', 'les', 'inviscid'}
        Derived solver category, excluded from the constructor.

    Raises
    ------
    ValueError
        If ``model`` is unsupported or a coefficient violates its range.
    """

    model: Literal["dns", "spectral_cusp", "inviscid"] = "dns"
    """Turbulence-model identifier."""

    kolmogorov_constant: float = 1.4
    """Kolmogorov constant of the spectral cusp model."""

    cutoff_wavenumber: float | None = None
    """Cut-off wavenumber of the spectral cusp model in rad/m, or None for ``pi/h``."""

    flow_model: str = field(default="dns", init=False)
    """Solver flow-model category derived from ``model``."""

    def __post_init__(self) -> None:
        model = self.model
        if model in {"smagorinsky", "equilibrium_smagorinsky", "sigma"}:
            raise ValueError(_REMOVED_PARTICLE_LES)
        valid_models = {"dns", "spectral_cusp", "inviscid"}
        if model not in valid_models:
            raise ValueError(
                f"Invalid turbulence model {self.model!r}; expected one of {sorted(valid_models)}"
            )
        if not math.isfinite(self.kolmogorov_constant) or self.kolmogorov_constant <= 0.0:
            raise ValueError("kolmogorov_constant must be finite and positive")
        if self.cutoff_wavenumber is not None and (
            not math.isfinite(self.cutoff_wavenumber) or self.cutoff_wavenumber <= 0.0
        ):
            raise ValueError("cutoff_wavenumber must be finite and positive or None")
        flow_model = {"dns": "dns", "spectral_cusp": "les", "inviscid": "inviscid"}[model]
        object.__setattr__(self, "flow_model", flow_model)

    @staticmethod
    def dns() -> TurbulenceConfig:
        """Return DNS configuration without an SGS closure."""
        return TurbulenceConfig(model="dns")

    @staticmethod
    def spectral_cusp(
        kolmogorov_constant: float = 1.4,
        cutoff_wavenumber: float | None = None,
    ) -> TurbulenceConfig:
        """Return the spectral eddy viscosity with the Kraichnan cusp, for grid-based diffusion.

        Every GBD step multiplies each Fourier mode of the lattice vorticity by
        ``exp(-nu_t(k|k_c) k^2 dt)``, with ``nu_t(k|k_c) = C_K^(-3/2) [0.441 +
        15.2 exp(-3.03 k_c/k)] sqrt(E(k_c)/k_c)`` (Chollet & Lesieur 1981). The
        amplitude follows the energy that has reached the cut-off, so laminar
        vortices are left alone. The particles carry no eddy viscosity.
        """
        return TurbulenceConfig(
            model="spectral_cusp",
            kolmogorov_constant=kolmogorov_constant,
            cutoff_wavenumber=cutoff_wavenumber,
        )

    @staticmethod
    def inviscid() -> TurbulenceConfig:
        """Return inviscid turbulence-model configuration."""
        return TurbulenceConfig(model="inviscid")

    @staticmethod
    def smagorinsky(*args: object, **kwargs: object) -> TurbulenceConfig:
        """Removed: raises with the replacement."""
        raise ValueError(_REMOVED_PARTICLE_LES)

    equilibrium_smagorinsky = smagorinsky
    sigma = smagorinsky
