"""Construction of the configured eddy-viscosity model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..mesh.data import GeometryData, MeshData
from .eddy_viscosity import EddyViscosityModel
from .smagorinsky import EquilibriumSmagorinskyModel, SmagorinskyModel
from .wale import WALEModel

if TYPE_CHECKING:
    from ..config.turbulence import TurbulenceConfig


def create_model(
    config: TurbulenceConfig, mesh_data: MeshData, geo_data: GeometryData
) -> EddyViscosityModel | None:
    """Return the eddy-viscosity model of ``config``, or ``None`` for ``dns``."""
    if config.model == "dns":
        return None
    if config.model == "wale":
        return WALEModel(mesh_data, geo_data, config.wale_coefficient)
    if config.model == "equilibrium_smagorinsky":
        return EquilibriumSmagorinskyModel(
            mesh_data,
            geo_data,
            config.subgrid_kinetic_energy_coefficient,
            config.subgrid_dissipation_coefficient,
        )
    return SmagorinskyModel(mesh_data, geo_data, config.smagorinsky_coefficient)
