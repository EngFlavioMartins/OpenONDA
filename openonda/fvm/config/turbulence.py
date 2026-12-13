"""Subgrid-scale turbulence closure of the FVM solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ._validation import choice, finite_real

TURBULENCE_MODELS = frozenset({"dns", "equilibrium_smagorinsky", "smagorinsky", "wale"})


@dataclass(frozen=True, slots=True)
class TurbulenceConfig:
    """LES closure and its dimensionless coefficients.

    Parameters
    ----------
    model : {'dns', 'smagorinsky', 'equilibrium_smagorinsky', 'wale'}, default='dns'
        ``dns`` applies no subgrid closure. The Smagorinsky and WALE models add
        a cell-centred eddy viscosity ``nu_t`` in m^2/s, and the momentum
        equation uses ``nu + nu_t``.
    smagorinsky_coefficient : float, default=0.17
        Non-negative Smagorinsky coefficient ``C_s``.
    subgrid_kinetic_energy_coefficient : float, default=0.094
        Non-negative equilibrium coefficient ``C_k``.
    subgrid_dissipation_coefficient : float, default=1.048
        Positive equilibrium dissipation coefficient ``C_e``.
    wale_coefficient : float, default=0.325
        Non-negative WALE coefficient ``C_w`` (Nicoud and Ducros 1999; 0.325 is
        OpenFOAM's default).

    Use the constructors :meth:`dns`, :meth:`smagorinsky`,
    :meth:`equilibrium_smagorinsky` and :meth:`wale`.
    """

    model: Literal["dns", "smagorinsky", "equilibrium_smagorinsky", "wale"] = "dns"
    smagorinsky_coefficient: float = 0.17
    subgrid_kinetic_energy_coefficient: float = 0.094
    subgrid_dissipation_coefficient: float = 1.048
    wale_coefficient: float = 0.325

    def __post_init__(self) -> None:
        choice("TurbulenceConfig.model", self.model, TURBULENCE_MODELS)
        for name, strict in (
            ("smagorinsky_coefficient", False),
            ("subgrid_kinetic_energy_coefficient", False),
            ("subgrid_dissipation_coefficient", True),
            ("wale_coefficient", False),
        ):
            object.__setattr__(
                self,
                name,
                finite_real(
                    f"TurbulenceConfig.{name}",
                    getattr(self, name),
                    minimum=0.0,
                    strict_minimum=strict,
                ),
            )

    @staticmethod
    def dns() -> TurbulenceConfig:
        """Return direct numerical simulation without a subgrid closure."""
        return TurbulenceConfig(model="dns")

    @staticmethod
    def smagorinsky(smagorinsky_coefficient: float = 0.17) -> TurbulenceConfig:
        """Return the classical Smagorinsky closure."""
        return TurbulenceConfig(
            model="smagorinsky", smagorinsky_coefficient=smagorinsky_coefficient
        )

    @staticmethod
    def wale(wale_coefficient: float = 0.325) -> TurbulenceConfig:
        """Return the WALE closure of Nicoud and Ducros (1999).

               ``nu_t = (C_w Delta)^2 (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4))``, with
               ``Sd`` the traceless symmetric part of the squared velocity gradient: zero
        in pure shear, so the eddy viscosity falls as the cube of the distance to
               a no-slip wall.
        """
        return TurbulenceConfig(model="wale", wale_coefficient=wale_coefficient)

    @staticmethod
    def equilibrium_smagorinsky(
        subgrid_kinetic_energy_coefficient: float = 0.094,
        subgrid_dissipation_coefficient: float = 1.048,
    ) -> TurbulenceConfig:
        """Return the algebraic-equilibrium Smagorinsky closure.

        The equivalent classical coefficient is
        ``C_s = C_k**(3/4) / C_e**(1/4)``.
        """
        coefficient_k = finite_real(
            "subgrid_kinetic_energy_coefficient", subgrid_kinetic_energy_coefficient, minimum=0.0
        )
        coefficient_e = finite_real(
            "subgrid_dissipation_coefficient",
            subgrid_dissipation_coefficient,
            minimum=0.0,
            strict_minimum=True,
        )
        return TurbulenceConfig(
            model="equilibrium_smagorinsky",
            smagorinsky_coefficient=coefficient_k**0.75 / coefficient_e**0.25,
            subgrid_kinetic_energy_coefficient=coefficient_k,
            subgrid_dissipation_coefficient=coefficient_e,
        )
