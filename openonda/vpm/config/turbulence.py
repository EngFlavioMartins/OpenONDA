"""Configuration of the subgrid model."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

_FLOW_MODELS = {"dns": "dns", "spectral_cusp": "les", "inviscid": "inviscid"}
_NO_PARTICLE_LES = (
    "The particles carry no eddy-viscosity model (smagorinsky, equilibrium_smagorinsky, sigma). "
    "Use TurbulenceConfig.spectral_cusp() with ViscousConfig.gbd(), or TurbulenceConfig.dns() "
    "with StabilizationConfig.selective_eddy_viscosity()"
)


@dataclass(frozen=True, slots=True)
class TurbulenceConfig:
    """Subgrid model of the particle flow.

    Parameters
    ----------
    model : {'dns', 'spectral_cusp', 'inviscid'}, default='dns'
        ``dns`` has no subgrid model. ``spectral_cusp`` is the spectral eddy viscosity with the
        Kraichnan cusp on the lattice of the grid-based diffusion. ``inviscid`` has no viscosity
        at all.
    kolmogorov_constant : float, default=1.4
        Kolmogorov constant ``C_K`` of the ``spectral_cusp`` model.
    cutoff_wavenumber : float or None, default=None
        Cut-off ``k_c`` of the ``spectral_cusp`` model in rad/m; None takes the Nyquist wave number
        ``pi/h`` of the lattice.

    Attributes
    ----------
    flow_model : str
        ``dns``, ``les`` or ``inviscid``, as the output names the run.
    """

    model: Literal["dns", "spectral_cusp", "inviscid"] = "dns"
    kolmogorov_constant: float = 1.4
    cutoff_wavenumber: float | None = None
    flow_model: str = field(default="dns", init=False)

    def __post_init__(self) -> None:
        if self.model in {"smagorinsky", "equilibrium_smagorinsky", "sigma"}:
            raise ValueError(_NO_PARTICLE_LES)
        if self.model not in _FLOW_MODELS:
            raise ValueError(
                f"Invalid turbulence model {self.model!r}; expected one of {sorted(_FLOW_MODELS)}"
            )
        if not math.isfinite(self.kolmogorov_constant) or self.kolmogorov_constant <= 0.0:
            raise ValueError("kolmogorov_constant must be finite and positive")
        if self.cutoff_wavenumber is not None and (
            not math.isfinite(self.cutoff_wavenumber) or self.cutoff_wavenumber <= 0.0
        ):
            raise ValueError("cutoff_wavenumber must be finite and positive or None")
        object.__setattr__(self, "flow_model", _FLOW_MODELS[self.model])

    @staticmethod
    def dns() -> TurbulenceConfig:
        """Return a configuration without a subgrid model."""
        return TurbulenceConfig(model="dns")

    @staticmethod
    def spectral_cusp(
        kolmogorov_constant: float = 1.4,
        cutoff_wavenumber: float | None = None,
    ) -> TurbulenceConfig:
        """Return the spectral eddy viscosity with the Kraichnan cusp, for grid-based diffusion.

        Every step multiplies each Fourier mode of the lattice vorticity by
        ``exp(-nu_t(k|k_c) k^2 dt)``, with ``nu_t(k|k_c) = C_K^(-3/2) [0.441 +
        15.2 exp(-3.03 k_c/k)] sqrt(E(k_c)/k_c)`` (Chollet & Lesieur 1981). The
        amplitude follows the energy that has reached the cut-off, so a laminar
        vortex is not damped. The particles carry no eddy viscosity.
        """
        return TurbulenceConfig(
            model="spectral_cusp",
            kolmogorov_constant=kolmogorov_constant,
            cutoff_wavenumber=cutoff_wavenumber,
        )

    @staticmethod
    def inviscid() -> TurbulenceConfig:
        """Return a configuration without any viscosity."""
        return TurbulenceConfig(model="inviscid")

    @staticmethod
    def smagorinsky(*args: object, **kwargs: object) -> TurbulenceConfig:
        """Raise an error that names the models to use instead."""
        raise ValueError(_NO_PARTICLE_LES)

    equilibrium_smagorinsky = smagorinsky
    sigma = smagorinsky
