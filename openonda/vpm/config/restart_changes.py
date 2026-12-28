"""Settings of a VPM backup that may differ from those of the case that continues from it."""

from collections.abc import Collection, Mapping
from copy import deepcopy
from typing import Any

from openonda.core.configuration_changes import (
    MISSING_CONFIGURATION_VALUE,
    check_configuration_changes,
)

# Settings of the particle eddy-viscosity models that only backups hold, whatever their model
_PARTICLE_LES_KEYS = (
    "smagorinsky_coefficient",
    "filter_width",
    "sigma_coefficient",
    "consistency_angle",
    "subgrid_transport",
)
_PARTICLE_LES_MODELS = frozenset({"smagorinsky", "sigma"})
# Limits of the size and the memory of a mesh field, which do not change its values
_MESH_LIMITS = (
    "max_sources",
    "max_query_points",
    "max_scratch_bytes",
    "max_correction_bytes",
    "max_plan_bytes",
    "max_total_bytes",
)


def restart_configuration_values(configuration: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a configuration with only the settings that change the particles."""
    result = deepcopy(configuration)
    result.pop("compute_device", None)
    turbulence = result["turbulence"]
    if turbulence["model"] in _PARTICLE_LES_MODELS:
        raise ValueError(
            f"it ran the particle eddy viscosity {turbulence['model']!r}, which this version does "
            "not have; continue it with the version that wrote it, or start a new run"
        )
    for name in _PARTICLE_LES_KEYS:
        turbulence.pop(name, None)
    # A backup without this key was written without the projection
    if result["viscous"].get("gbd_solenoidal_projection") is False:
        del result["viscous"]["gbd_solenoidal_projection"]
    mesh = result["induction"].get("gaussian_mesh_settings")
    if isinstance(mesh, dict):
        for name in _MESH_LIMITS:
            mesh.pop(name, None)
        # The host and the CUDA transforms evaluate the same sums
        if mesh.get("tail_error_method") == "gaussian_interval_remainder_v1" and mesh.get(
            "backend"
        ) in {"auto", "cpu", "cupy_cuda"}:
            del mesh["backend"]
    return result


def validate_configuration_changes(
    current: dict[str, Any],
    stored: dict[str, Any],
    *,
    allowed_config_differences: Collection[str] = (),
    expected_config_differences: Mapping[str, tuple[object, object]] | None = None,
    allow_time_step_size_mismatch: bool = False,
) -> tuple[dict[str, Any], ...]:
    """Raise unless a VPM backup differs from the case in the allowed settings only.

    The compute device, the limits of the mesh field and a larger ``max_n_particles`` may always
    differ. ``time_step_size`` has its own argument and cannot be an allowed path. The other
    arguments and the result are those of
    :func:`~openonda.core.configuration_changes.check_configuration_changes`.
    """
    if "time_step_size" in allowed_config_differences:
        raise ValueError(
            "time_step_size is not an allowed path: pass the new time_step_size to load_backup"
        )
    current = restart_configuration_values(current)
    stored = restart_configuration_values(stored)
    ignored = {"time_step_size"} if allow_time_step_size_mismatch else set()
    if current["max_n_particles"] > stored["max_n_particles"]:
        ignored.add("max_n_particles")
    return check_configuration_changes(
        current,
        stored,
        allowed_config_differences=allowed_config_differences,
        expected_config_differences=expected_config_differences,
        ignored=ignored,
    )


__all__ = [
    "MISSING_CONFIGURATION_VALUE",
    "restart_configuration_values",
    "validate_configuration_changes",
]
