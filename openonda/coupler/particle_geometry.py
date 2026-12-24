"""What the particle solver sees of the FVM domains: walls, excluded regions and lattice phase."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from typing import TYPE_CHECKING

from .geometry import SolidBoundary
from .reporting import format_coupler_log
from .solid import PlacedSolidBoundary, SolidBoundaryUnion, WallProjection

if TYPE_CHECKING:
    from openonda.vpm import VPMSolver

    from .domain import CoupledDomain

logger = logging.getLogger("openonda.coupler")


def _joined_walls(
    domains: Sequence[CoupledDomain], time: float, *, at_interval_end: bool
) -> SolidBoundary | PlacedSolidBoundary | SolidBoundaryUnion | None:
    """Return the walls of all domains in the particle frame, ``None`` without any."""
    walls = [
        wall
        for domain in domains
        if (wall := domain.walls_in_frame(time, at_interval_end=at_interval_end)) is not None
    ]
    if not walls:
        return None
    if len(walls) == 1:
        return walls[0]
    if any(domain.walls_move for domain in domains):
        return SolidBoundaryUnion(walls)
    return SolidBoundary(body for wall in walls for body in wall.bodies)


def place_walls(
    vpm: VPMSolver,
    domains: Sequence[CoupledDomain],
    particle_spacing: float,
    time: float,
    *,
    at_interval_end: bool,
) -> None:
    """Give the particle solver the walls of every domain, for its motion and its diffusion.

    Parameters
    ----------
    vpm : VPMSolver
        Particle solver.
    domains : sequence of CoupledDomain
        FVM domains of the run.
    particle_spacing : float
        Particle spacing in m, which limits the correction of a particle.
    time : float
        Time in s of the walls.
    at_interval_end : bool
        Whether the walls stand where they will be at the end of the coming
        interval, or where the FVM meshes are now.
    """
    walls = _joined_walls(domains, time, at_interval_end=at_interval_end)
    if walls is None:
        return
    vpm.physics.lattice.wall.configure_body_classifier(
        walls.contains,
        query_bounds=walls.bounds,
        segments_cross_wall=walls.segments_cross_wall,
        clear_of_solid=walls.clear_of_solid,
    )
    vpm.stage_rhs.wall = WallProjection(walls, vpm.physics, particle_spacing, logger)


def exclude_remeshing_regions(
    vpm: VPMSolver, domains: Sequence[CoupledDomain], *, at_interval_end: bool
) -> None:
    """Leave the particles of the remeshing regions out of the strain limit of the interval.

    The FVM vorticity replaces these particles after every interval, and the FVM
    step follows its own Courant number.
    """
    vpm.strain_excluded_bounds = tuple(
        domain.remeshing_region_in_frame(at_interval_end=at_interval_end) for domain in domains
    )


def place_moving_geometry(
    vpm: VPMSolver,
    domains: Sequence[CoupledDomain],
    particle_spacing: float,
    time: float,
    *,
    at_interval_end: bool,
) -> None:
    """Renew the walls and excluded regions if a domain moves in the particle frame.

    The parameters are those of :func:`place_walls`.
    """
    if any(domain.walls_move for domain in domains):
        place_walls(vpm, domains, particle_spacing, time, at_interval_end=at_interval_end)
    if any(domain.frame.translates for domain in domains):
        exclude_remeshing_regions(vpm, domains, at_interval_end=at_interval_end)


def configure_particle_geometry(
    vpm: VPMSolver,
    domains: Sequence[CoupledDomain],
    particle_spacing: float,
    diffusion_grid_spacing: float,
    time: float,
) -> None:
    """Set the walls, excluded regions and lattice phase of the particle solver at the set-up.

    Parameters
    ----------
    vpm : VPMSolver
        Particle solver.
    domains : sequence of CoupledDomain
        FVM domains with their transfer lattices.
    particle_spacing, diffusion_grid_spacing : float
        Spacings in m of the particles and of the diffusion lattice.
    time : float
        Start time in s.
    """
    place_walls(vpm, domains, particle_spacing, time, at_interval_end=False)
    revisions = [
        repr(domain.vorticity_transfer.wall_revisions)
        for domain in domains
        if domain.vorticity_transfer.wall_revisions
    ]
    if revisions:
        logger.info(
            format_coupler_log(
                "vpm diffusion grid",
                ("solid mask", "FVM wall geometry"),
                ("geometry revision", ", ".join(revisions)),
            )
        )
    exclude_remeshing_regions(vpm, domains, at_interval_end=False)
    # The diffusion lattice shares its nodes with the transfer lattice of the first domain.
    anchor = domains[0].vorticity_transfer.lattice_anchor
    vpm.physics.lattice.align_origin(anchor, diffusion_grid_spacing)
    logger.info(
        format_coupler_log(
            "vpm diffusion lattice",
            ("anchor", f"[{', '.join(f'{value:.6g}' for value in anchor)}]", "m"),
            ("spacing", f"{diffusion_grid_spacing:.6g}", "m"),
        )
    )


__all__ = [
    "configure_particle_geometry",
    "exclude_remeshing_regions",
    "place_moving_geometry",
    "place_walls",
]
