"""Checks that the FVM domains of a coupled run change distinct particles.

A transfer replaces the particles of the remeshing region of its domain and may
change those within the M4' support around it. As long as these regions stay
apart, the transfers of the domains act on distinct particles and their order
does not matter.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from .frame import box_corners

if TYPE_CHECKING:
    from openonda.core.kinematics import RigidPose

    from .domain import CoupledDomain

M4_SUPPORT_SPACINGS = 2.0
"""Particle spacings beyond its remeshing region that a transfer may change: the M4' support."""


def _separated(first: np.ndarray, second: np.ndarray) -> bool:
    """Return whether a plane separates two boxes, given by the corners of :func:`box_corners`.

    The candidate normals are the face normals of both boxes and the cross
    products of their edges (the separating-axis test of two oriented boxes).
    """
    # The corners 4, 2 and 1 are the neighbours of corner 0 along the three box axes.
    edges = [
        [corners[4] - corners[0], corners[2] - corners[0], corners[1] - corners[0]]
        for corners in (first, second)
    ]
    axes = [*edges[0], *edges[1]]
    axes.extend(np.cross(a, b) for a in edges[0] for b in edges[1])
    shortest = 1.0e-12 * max(1.0, float(np.max(np.abs(first))))
    for axis in axes:
        norm = float(np.linalg.norm(axis))
        if norm <= shortest:
            # Parallel edges have no cross product.
            continue
        a = first @ (axis / norm)
        b = second @ (axis / norm)
        if a.max() < b.min() or b.max() < a.min():
            return True
    return False


def remeshing_regions_overlap(
    first: CoupledDomain, second: CoupledDomain, poses: tuple[RigidPose | None, RigidPose | None]
) -> bool:
    """Return whether the remeshing regions of two domains, with their M4' supports, meet.

    ``poses`` holds the mesh poses of the two domains at one time; ``None`` is
    the pose of a mesh at rest.
    """
    margin = M4_SUPPORT_SPACINGS * first.coupler.vpm_particle_spacing
    corners = []
    for domain, pose in zip((first, second), poses, strict=True):
        region = np.asarray(domain.vorticity_transfer.lattice.remeshing_region_bounds)
        region = region + margin * np.array([-1.0, 1.0] * 3)
        corners.append(domain.frame.from_body(box_corners(region), pose))
    return not _separated(*corners)


def _overlap_message(first: CoupledDomain, second: CoupledDomain, time: float) -> str:
    """Return the message of two remeshing regions that meet at ``time``."""
    return (
        f"The remeshing regions of the FVM domains {first.name!r} and {second.name!r} come "
        f"closer than {2.0 * M4_SUPPORT_SPACINGS:g} particle spacings at t = {time:.6g} s: their "
        "transfers would change the same particles. Move the bodies apart or shrink the transfer "
        "regions."
    )


def check_remeshing_regions_apart(
    domains: Sequence[CoupledDomain], start_time: float, end_time: float, time_step_size: float
) -> None:
    """Refuse a run during which the remeshing regions of two domains meet.

    The poses are those of the prescribed motions, sampled several times per FVM
    step; a flow-driven motion is checked again in every coupling interval by
    :func:`check_interval_regions_apart`.

    Parameters
    ----------
    domains : sequence of CoupledDomain
        FVM domains of the run.
    start_time, end_time : float
        Times of the run in s.
    time_step_size : float
        Smallest FVM time step of the domains in s.

    Raises
    ------
    ValueError
        If two regions meet; the message names the domains and the time.
    """
    for first, second in combinations(domains, 2):
        times, first_poses = first.frame.sample_poses(start_time, end_time, time_step_size)
        _, second_poses = second.frame.sample_poses(start_time, end_time, time_step_size)
        for time, *poses in zip(times, first_poses, second_poses, strict=True):
            if remeshing_regions_overlap(first, second, tuple(poses)):
                raise ValueError(_overlap_message(first, second, float(time)))
            if not (first.frame.moves or second.frame.moves):
                break


def check_interval_regions_apart(domains: Sequence[CoupledDomain], time_end: float) -> None:
    """Stop when the region of a flow-driven domain meets another at the interval end in s.

    Raises
    ------
    ValueError
        If two regions meet; the message names the domains and the time.
    """
    for first, second in combinations(domains, 2):
        if not (first.frame.flow_driven or second.frame.flow_driven):
            continue
        if remeshing_regions_overlap(first, second, (first.interval_pose, second.interval_pose)):
            raise ValueError(_overlap_message(first, second, time_end))


def lattice_phase(anchors: Sequence[np.ndarray]) -> np.ndarray:
    """Return the anchor in m of the particle lattice that all domains share.

    It is the smallest of the anchors that the domains would choose alone, in the
    order (x, y, z), and so does not depend on the order of the domains.
    """
    return np.asarray(min(anchors, key=lambda anchor: tuple(anchor.tolist())), dtype=np.float64)


__all__ = [
    "check_interval_regions_apart",
    "check_remeshing_regions_apart",
    "lattice_phase",
    "remeshing_regions_overlap",
]
