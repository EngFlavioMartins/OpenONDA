"""Checks of the FVM and VPM cases a coupled solver is built from."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
from pathlib import Path
from typing import TypeVar

import numpy as np

from openonda.core.schedules import EverySteps
from openonda.fvm import FVMCase
from openonda.vpm import VPMCase

from .config import CouplerConfig
from .config.types import differing_shared_settings

logger = logging.getLogger("openonda.coupler")

PEAK_DOMAIN_FILL = 0.4
"""Largest share of the lattice nodes of the particle domain that a wake fills."""

_Item = TypeVar("_Item")


def as_tuple(value: _Item | Sequence[_Item], kind: type[_Item], name: str) -> tuple[_Item, ...]:
    """Return one case or setting, or a sequence of them, as a tuple of ``kind``."""
    items = (value,) if isinstance(value, kind) else tuple(value)
    if not items or any(not isinstance(item, kind) for item in items):
        raise TypeError(f"CoupledSolver requires one {name} or a sequence of them")
    return items


def nominal_fvm_substeps_per_vpm_step(vpm_time_step_size: float, fvm_time_step_size: float) -> int:
    """Return the FVM steps in one VPM step at the initial step sizes, at least one.

    A ratio within round-off of an integer counts as that integer.
    """
    ratio = vpm_time_step_size / fvm_time_step_size
    return max(1, math.ceil(ratio - 1.0e-12 * max(1.0, ratio)))


def projected_peak_particles(vpm_case: VPMCase) -> int | None:
    """Return the particle count of a wake that fills ``PEAK_DOMAIN_FILL`` of its domain.

    ``None`` without bounds of the particle domain or without a particle spacing.
    """
    bounds = vpm_case.numerics.domain_bounds
    spacing = vpm_case.numerics.viscous.particle_spacing
    if bounds is None or spacing is None:
        return None
    nodes = 1.0
    for low, high in zip(bounds[::2], bounds[1::2], strict=True):
        nodes *= max((high - low) / spacing, 1.0)
    return int(PEAK_DOMAIN_FILL * nodes)


def check_cases(
    fvm_cases: Sequence[FVMCase], vpm_case: VPMCase, configs: Sequence[CouplerConfig]
) -> None:
    """Check that the cases and the coupling settings of a run agree.

    Parameters
    ----------
    fvm_cases : sequence of FVMCase
        Case of each FVM domain.
    vpm_case : VPMCase
        Case of the particle solver.
    configs : sequence of CouplerConfig
        Coupling settings of each FVM domain.

    Raises
    ------
    TypeError
        If ``vpm_case`` has another type.
    ValueError
        If two settings contradict each other or the coupling does not support one.
    """
    if not isinstance(vpm_case, VPMCase):
        raise TypeError("CoupledSolver requires a VPMCase")
    if len(configs) != len(fvm_cases):
        raise ValueError(
            f"CoupledSolver requires one CouplerConfig per FVM domain "
            f"({len(fvm_cases)} domains, {len(configs)} settings)"
        )
    if differing := differing_shared_settings(configs):
        raise ValueError(
            "The FVM domains share one particle set and one clock; these coupling settings "
            f"must be equal in every domain: {', '.join(differing)}"
        )
    _check_solution_layout(fvm_cases, vpm_case)
    _warn_of_small_capacity(vpm_case)
    _check_clocks(fvm_cases, vpm_case)
    _check_particle_scheme(fvm_cases, vpm_case, configs)
    _check_fluid(fvm_cases, vpm_case, configs[0])
    _check_step_schedules(fvm_cases, vpm_case, configs[0])


def _check_solution_layout(fvm_cases: Sequence[FVMCase], vpm_case: VPMCase) -> None:
    """Check that the domains write below the coupled solution directory, each to its own."""
    solution = (Path(vpm_case.directory) / "solution" / (vpm_case.variant or "")).resolve()
    folders = [fvm_case.solution_directory.resolve() for fvm_case in fvm_cases]
    if len(fvm_cases) == 1:
        if folders[0] != solution:
            raise ValueError(
                "The FVM and VPM cases must share their directory and variant; the FVM writes to "
                f"{folders[0]} and the VPM to {solution}"
            )
        return
    names = [fvm_case.name for fvm_case in fvm_cases]
    if len(set(names)) != len(names):
        raise ValueError(f"The FVM domains need distinct case names (got {names})")
    directory = Path(vpm_case.directory).resolve()
    for fvm_case, folder in zip(fvm_cases, folders, strict=True):
        if Path(fvm_case.directory).resolve() != directory or folder.parent != solution:
            raise ValueError(
                f"Each FVM domain writes to a sub-directory of the coupled solution {solution}: "
                f"give it the VPM directory and the variant '<VPM variant>/<domain>'; "
                f"{fvm_case.name!r} writes to {folder}"
            )
    if len(set(folders)) != len(folders):
        raise ValueError("The FVM domains must write to distinct solution directories")


def _warn_of_small_capacity(vpm_case: VPMCase) -> None:
    """Warn if a wake that fills its domain would exceed the particle capacity.

    Narrow wakes stay far below that count, so a smaller capacity is allowed.
    """
    peak = projected_peak_particles(vpm_case)
    capacity = vpm_case.numerics.max_n_particles
    if peak is not None and capacity < peak:
        logger.warning(
            "max_n_particles = %s is below the projected peak of %s particles (%g of the "
            "lattice nodes of the particle domain); a wake that fills its domain stops there",
            f"{capacity:,}",
            f"{peak:,}",
            PEAK_DOMAIN_FILL,
        )


def _check_clocks(fvm_cases: Sequence[FVMCase], vpm_case: VPMCase) -> None:
    """Check the start and end times, and that no solver has backups of its own."""
    if any(case.backup.schedule is not None for case in (vpm_case, *fvm_cases)):
        raise ValueError(
            "Coupled backups are set by CouplerConfig.backup; "
            "the FVM and VPM cases take no backup schedule"
        )
    vpm_end = vpm_case.run.end_time
    for fvm_case in fvm_cases:
        run = fvm_case.run
        if run.start_time != 0.0:
            raise ValueError(
                "Coupled runs start at time zero "
                f"(fvm_case.run.start_time of {fvm_case.name!r} is {run.start_time})"
            )
        if not math.isclose(run.end_time, vpm_end, rel_tol=1.0e-12):
            raise ValueError(
                f"The FVM end time {run.end_time!r} s of {fvm_case.name!r} differs "
                f"from the VPM end time {vpm_end!r} s"
            )


def _check_particle_scheme(
    fvm_cases: Sequence[FVMCase], vpm_case: VPMCase, configs: Sequence[CouplerConfig]
) -> None:
    """Check that the diffusion scheme of the particles fits the vorticity transfer."""
    viscous = vpm_case.numerics.viscous
    if viscous.particle_spacing is None:
        raise ValueError(
            "Coupled VPM runs require viscous.particle_spacing so the transferred FVM "
            "vorticity and the boundary derivatives use the VPM discretization"
        )
    if viscous.scheme != "gbd":
        raise ValueError(
            f"The vorticity transfer requires the GBD viscous scheme (got {viscous.scheme!r})"
        )
    if viscous.gbd_threshold_mode != "absolute":
        raise ValueError(
            "The vorticity transfer requires ViscousConfig.gbd_threshold_mode='absolute' "
            f"(got {viscous.gbd_threshold_mode!r}), so the removal threshold at the transfer "
            "surface is a resolved physical value"
        )
    for config in configs:
        threshold = config.transfer_removal_threshold * viscous.particle_spacing**3
        if viscous.gbd_threshold > threshold:
            raise ValueError(
                f"The strength threshold h^3 transfer_removal_threshold ({threshold:.6g} "
                f"m^3/s) must be at least the GBD removal threshold of the VPM "
                f"({viscous.gbd_threshold:.6g} m^3/s)"
            )
    has_walls = any(
        boundary.mesh_type == "wall" for fvm_case in fvm_cases for boundary in fvm_case.boundaries
    )
    if has_walls and viscous.gbd_remeshing_kernel != "m4_prime":
        raise ValueError(
            "GBD next to the FVM walls needs gbd_remeshing_kernel='m4_prime' "
            f"(got {viscous.gbd_remeshing_kernel!r})"
        )


def _check_fluid(fvm_cases: Sequence[FVMCase], vpm_case: VPMCase, config: CouplerConfig) -> None:
    """Check that all solvers have one kinematic viscosity and one free stream."""
    numerics = vpm_case.numerics
    viscosity = numerics.viscous.kinematic_viscosity
    first_viscosity = fvm_cases[0].numerics.transport.kinematic_viscosity
    for fvm_case in fvm_cases:
        fvm_viscosity = fvm_case.numerics.transport.kinematic_viscosity
        if viscosity is not None and abs(viscosity - fvm_viscosity) > 1.0e-12:
            raise ValueError(
                f"The VPM kinematic viscosity {viscosity:g} m^2/s differs from the FVM "
                f"kinematic viscosity {fvm_viscosity:g} m^2/s of {fvm_case.name!r}"
            )
        if abs(fvm_viscosity - first_viscosity) > 1.0e-12:
            raise ValueError("The FVM domains must share one kinematic viscosity")
    if not np.allclose(numerics.freestream_velocity, config.freestream_velocity, atol=1.0e-9):
        raise ValueError(
            f"The VPM freestream velocity {numerics.freestream_velocity} differs from "
            f"the coupling freestream velocity {config.freestream_velocity}"
        )


def _check_step_schedules(
    fvm_cases: Sequence[FVMCase], vpm_case: VPMCase, config: CouplerConfig
) -> None:
    """Refuse FVM output counted in steps if an iterated interval can hold several FVM steps."""
    if config.max_coupling_iterations == 1:
        return
    for fvm_case in fvm_cases:
        numerics = fvm_case.numerics
        n_substeps = nominal_fvm_substeps_per_vpm_step(
            vpm_case.numerics.time_step_size, numerics.time_step_size
        )
        if n_substeps == 1 and numerics.time_step_control is None:
            continue
        schedules = [fvm_case.output.schedule]
        schedules += [sampler.schedule for sampler in fvm_case.samplers.samples]
        if any(isinstance(schedule, EverySteps) for schedule in schedules):
            raise ValueError(
                "FVM output and samplers that use EverySteps cannot be combined with "
                "multiple FVM substeps and coupling iterations; use EveryTime schedules"
            )


def check_particle_domain(
    vpm_case: VPMCase, config: CouplerConfig, swept_bounds: np.ndarray
) -> None:
    """Check the particle domain, slip planes and outflow fringes against an FVM domain.

    Parameters
    ----------
    vpm_case : VPMCase
        Case of the particle solver.
    config : CouplerConfig
        Coupling settings of the FVM domain.
    swept_bounds : numpy.ndarray
        Bounds (xmin, xmax, ymin, ymax, zmin, zmax) in m, in the particle frame,
        of the region the FVM domain passes through during the run.
    """
    numerics = vpm_case.numerics
    if numerics.induction.method == "slip_slab":
        _check_slip_planes(vpm_case, config, swept_bounds)
    domain = numerics.domain_bounds
    if domain is not None:
        # The faces of the mesh can lie a few picometres off the intended plane.
        tolerance = 1.0e-9 * max(1.0, float(np.max(np.abs(swept_bounds))))
        lower = np.asarray(domain[::2]) <= swept_bounds[::2] + tolerance
        upper = np.asarray(domain[1::2]) >= swept_bounds[1::2] - tolerance
        if not (np.all(lower) and np.all(upper)):
            raise ValueError(
                f"The VPM domain {domain} does not contain the FVM domain {tuple(swept_bounds.tolist())}: "
                "the transfer-lattice particles would be removed every step"
            )
    fringe = numerics.stabilization.outflow_fringe_depth
    if fringe is not None:
        depth = np.asarray(fringe, dtype=np.float64)
        kept = np.asarray(numerics.stabilization.remove_particles_by_bounds, dtype=np.float64)
        inner = kept + depth * np.array([1.0, -1.0] * 3)
        lower_reach = (depth[::2] > 0.0) & (inner[::2] > swept_bounds[::2])
        upper_reach = (depth[1::2] > 0.0) & (inner[1::2] < swept_bounds[1::2])
        if np.any(lower_reach) or np.any(upper_reach):
            raise ValueError(
                f"The VPM outflow fringes {fringe} reach the FVM domain {tuple(swept_bounds.tolist())}; "
                "place each fringe outside the FVM domain"
            )


def _check_slip_planes(vpm_case: VPMCase, config: CouplerConfig, fvm_bounds: np.ndarray) -> None:
    """Check that the FVM domain and the transfer region span the slip planes of the particles."""
    numerics = vpm_case.numerics
    planes = np.array([numerics.induction.z_min, numerics.induction.z_max], dtype=np.float64)
    tolerance = 1.0e-9 * max(1.0, float(np.max(np.abs(planes))))
    transfer = config.transfer_region(
        fvm_bounds, numerics.viscous.particle_spacing, slip_planes=True
    )
    for name, bounds in (("FVM domain", fvm_bounds), ("transfer_region_bounds", transfer)):
        if np.any(np.abs(bounds[4:6] - planes) > tolerance):
            raise ValueError(
                f"{name} z {tuple(bounds[4:6].tolist())} must equal the VPM slip "
                f"planes {tuple(planes.tolist())}"
            )


__all__ = [
    "as_tuple",
    "check_cases",
    "check_particle_domain",
    "nominal_fvm_substeps_per_vpm_step",
    "projected_peak_particles",
]
