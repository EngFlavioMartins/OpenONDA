"""FVM walls as the particles see them, and the projection of particles that cross them."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from .frame import box_corners, points_bounds
from .geometry import SolidBoundary

if TYPE_CHECKING:
    from openonda.core.kinematics import RigidPose
    from openonda.vpm.physics.engine import PhysicsEngine
    from openonda.vpm.physics.induction.base import StageState

    from .frame import MeshFrame

# Largest wall correction of a particle, in particle spacings, besides the travel of the wall.
_CORRECTION_SPACINGS = 0.25


def empty_solid_projection() -> dict[str, Any]:
    """Return the wall-projection budget of a particle step that has not met a wall.

    ``stage`` entries count the projections of Runge-Kutta stages, ``accepted``
    ones those of accepted positions: the number of particles, the sum of their
    displacements in m and the change of the vortex impulse in m^4/s.
    """
    return {
        "stage_count": 0,
        "accepted_count": 0,
        "stage_displacement_l1": 0.0,
        "accepted_displacement_l1": 0.0,
        "stage_impulse_change": np.zeros(3),
        "accepted_impulse_change": np.zeros(3),
    }


class PlacedSolidBoundary:
    """The walls of a moving mesh, seen from the particle frame at one mesh pose.

    Queries map frame points to body coordinates; corrected positions and
    displacements map back. Particles that need no correction keep their
    stored positions exactly. The queries are those of
    :class:`~openonda.coupler.geometry.SolidBoundary`.

    Parameters
    ----------
    boundary : SolidBoundary
        Walls in body coordinates.
    frame : MeshFrame
        Frame of the moving mesh.
    pose : RigidPose
        Mesh pose the walls take.
    time : float
        Time in s of ``pose``; it labels the geometry revision.
    start_pose : RigidPose, optional
        Mesh pose at the start of the interval that ends at ``pose``. With it a
        particle that the wall overtakes goes back to the face it came from.
    advance : callable, optional
        Map of body points next to a deforming wall from the start of the
        interval to its end.
    travel : float, default=0
        Largest travel in m of a wall point by the deformation over the interval.

    Attributes
    ----------
    revision : tuple
        Label of the wall shape and pose.
    bounds : numpy.ndarray
        Frame bounds (xmin, xmax, ymin, ymax, zmin, zmax) of the walls in m.
    correction_allowance : float
        Travel in m of the walls over the interval, by which a correction may
        exceed its usual limit.
    """

    def __init__(
        self,
        boundary: SolidBoundary,
        frame: MeshFrame,
        pose: RigidPose,
        time: float,
        *,
        start_pose: RigidPose | None = None,
        advance: Callable[[np.ndarray], np.ndarray] | None = None,
        travel: float = 0.0,
    ) -> None:
        self._boundary = boundary
        self._frame = frame
        self._pose = pose
        self._start_pose = start_pose
        self._advance = advance
        self.revision = (boundary.revision, float(time))
        corners = box_corners(boundary.bounds)
        placed = frame.from_body(corners, pose)
        self.bounds = points_bounds(placed)
        self.correction_allowance = float(travel)
        if start_pose is not None:
            moved = placed - frame.from_body(corners, start_pose)
            self.correction_allowance += float(np.linalg.norm(moved, axis=1).max())

    def _to_body(self, points: np.ndarray) -> np.ndarray:
        """Map frame points to body coordinates at the pose of the walls."""
        return self._frame.to_body(np.asarray(points, dtype=np.float64).reshape(-1, 3), self._pose)

    def contains(self, points: np.ndarray, *, include_boundary: bool = False) -> np.ndarray:
        """Return the mask of the points inside the solid."""
        return self._boundary.contains(self._to_body(points), include_boundary=include_boundary)

    def near_surface(self, points: np.ndarray, margin: float) -> np.ndarray:
        """Return the mask of the points that may lie within ``margin`` in m of a wall."""
        return self._boundary.near_surface(self._to_body(points), margin)

    def clear_of_solid(self, points: np.ndarray, distance: float) -> np.ndarray:
        """Return the mask of the points known to have no solid within ``distance`` in m."""
        return self._boundary.clear_of_solid(self._to_body(points), distance)

    def segments_cross_wall(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Return the mask of the segments that enter the solid."""
        return self._boundary.segments_cross_wall(self._to_body(starts), self._to_body(ends))

    def _carried(self, points: np.ndarray) -> np.ndarray:
        """Return body coordinates at the end of the interval of points that go with the wall."""
        body = self._frame.to_body(np.asarray(points, dtype=np.float64), self._start_pose)
        return body if self._advance is None else self._advance(body)

    def constrain_motion(
        self,
        positions: np.ndarray,
        spacing: float,
        *,
        starts: np.ndarray | None = None,
        coordinate_scale: float | None = None,
        overtaken: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Move the particles that crossed a wall back into the fluid.

        The arguments and results are those of
        :meth:`~openonda.coupler.geometry.SolidBoundary.constrain_motion`, in
        frame coordinates. With ``overtaken`` the positions are those of the
        start of the interval, which the wall may have passed on its way to its
        pose: the path of each particle relative to the wall then gives the
        face it goes back to.
        """
        original = np.asarray(positions)
        body = self._to_body(original).astype(original.dtype)
        if overtaken and self._start_pose is not None:
            # Only a particle next to these walls can be overtaken by them.
            reach = _CORRECTION_SPACINGS * spacing + self.correction_allowance
            reached = self._boundary.near_surface(body, reach)
            body_starts = body.astype(np.float64)
            body_starts[reached] = self._carried(original[reached])
        else:
            body_starts = None if starts is None else self._to_body(starts)
        corrected, changed, _, maximum = self._boundary.constrain_motion(
            body,
            spacing,
            starts=body_starts,
            coordinate_scale=coordinate_scale,
            allowance=self.correction_allowance,
        )
        result = original.copy()
        result[changed] = self._frame.from_body(corrected[changed], self._pose)
        displacement = result[changed].astype(np.float64) - original[changed]
        return result, changed, displacement, maximum


class SolidBoundaryUnion:
    """The walls of several FVM domains, seen together from the particle frame.

    The domains keep their remeshing regions apart (see
    :func:`~openonda.coupler.domain_separation.check_remeshing_regions_apart`),
    so a particle is near the walls of at most one domain and the projections of
    the domains never act on the same particle. The queries and attributes are
    those of :class:`PlacedSolidBoundary`.

    Parameters
    ----------
    boundaries : sequence
        Walls in frame coordinates: the ``SolidBoundary`` of a domain at rest in
        the frame, or a :class:`PlacedSolidBoundary`.
    """

    def __init__(self, boundaries: Sequence[SolidBoundary | PlacedSolidBoundary]) -> None:
        self.boundaries = tuple(boundaries)
        self.revision = tuple(boundary.revision for boundary in self.boundaries)
        self.correction_allowance = max(
            boundary.correction_allowance for boundary in self.boundaries
        )
        self.bounds = points_bounds(
            np.concatenate([boundary.bounds.reshape(3, 2).T for boundary in self.boundaries])
        )

    def contains(self, points: np.ndarray, *, include_boundary: bool = False) -> np.ndarray:
        """Return the mask of the points inside the solid of a domain."""
        return np.logical_or.reduce(
            [
                boundary.contains(points, include_boundary=include_boundary)
                for boundary in self.boundaries
            ]
        )

    def near_surface(self, points: np.ndarray, margin: float) -> np.ndarray:
        """Return the mask of the points that may lie within ``margin`` in m of a wall."""
        return np.logical_or.reduce(
            [boundary.near_surface(points, margin) for boundary in self.boundaries]
        )

    def clear_of_solid(self, points: np.ndarray, distance: float) -> np.ndarray:
        """Return the mask of the points known to have no solid within ``distance`` in m."""
        return np.logical_and.reduce(
            [boundary.clear_of_solid(points, distance) for boundary in self.boundaries]
        )

    def segments_cross_wall(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Return the mask of the segments that enter the solid of a domain."""
        return np.logical_or.reduce(
            [boundary.segments_cross_wall(starts, ends) for boundary in self.boundaries]
        )

    def constrain_motion(
        self,
        positions: np.ndarray,
        spacing: float,
        *,
        starts: np.ndarray | None = None,
        coordinate_scale: float | None = None,
        overtaken: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Project the wall crossings of each domain in turn; their particles are distinct."""
        result = np.asarray(positions).copy()
        changed = np.zeros(len(result), dtype=bool)
        displacement = np.zeros((len(result), 3), dtype=np.float64)
        maximum = 0.0
        for boundary in self.boundaries:
            corrected, moved, delta, largest = boundary.constrain_motion(
                result,
                spacing,
                starts=starts,
                coordinate_scale=coordinate_scale,
                overtaken=overtaken,
            )
            result[moved] = corrected[moved]
            displacement[moved] += delta
            changed |= moved
            maximum = max(maximum, largest)
        return result, changed, displacement[changed], maximum


class WallProjection:
    """Projects Runge-Kutta stage positions and accepted positions back into the fluid.

    The particle solver calls it as its wall guard. The first Runge-Kutta stage
    supplies the start of each particle path. That stage holds the particles
    where they were before the walls moved, so it also puts back those that a
    wall has overtaken. Evaluations without a stage index, for diagnostics and
    backups, never change the reference. The strengths stay as they are; the
    displacements and the change of the impulse are added to
    ``physics.last_solid_projection``.

    Parameters
    ----------
    boundary : SolidBoundary, PlacedSolidBoundary or SolidBoundaryUnion
        Walls in frame coordinates.
    physics : PhysicsEngine
        Physics engine of the particle solver.
    spacing : float
        Particle spacing in m.
    logger : logging.Logger
        Logger of the projection warnings.
    """

    def __init__(
        self,
        boundary: SolidBoundary | PlacedSolidBoundary | SolidBoundaryUnion,
        physics: PhysicsEngine,
        spacing: float,
        logger: logging.Logger,
    ) -> None:
        self.boundary = boundary
        self.physics = physics
        self.spacing = spacing
        self.logger = logger
        # Particle positions of the first stage of the step.
        self._reference: np.ndarray | None = None
        self._pending_logs: list[tuple] | None = None
        # Whether the walls have moved since the particles last met them.
        self._walls_moved = not isinstance(boundary, SolidBoundary)

    def begin_trial(self) -> None:
        """Hold the projection warnings until this Runge-Kutta step is accepted."""
        self._pending_logs = []

    def end_trial(self, *, accepted: bool) -> list[tuple]:
        """Return the held warnings of an accepted step; those of a rejected one are dropped."""
        pending = self._pending_logs or []
        self._pending_logs = None
        self._reference = None
        if not accepted:
            return []
        self._walls_moved = False
        return pending

    def stage(self, state: StageState) -> bool:
        """Project the positions of a stage in place; return whether any particle moved."""
        is_first = state.stage_index == 0
        starts = None if state.stage_index is None or is_first else self._reference
        positions, moved = self._project(
            state.position,
            state.vortex_strength,
            int(state.count),
            kind="stage",
            starts=starts,
            overtaken=is_first and self._walls_moved,
        )
        if is_first:
            self._reference = positions
        return moved

    def accepted(self, position: Any, strength: Any, count: int) -> None:
        """Project the positions at the end of a step in place."""
        self._project(position, strength, count, kind="accepted", starts=self._reference)
        self._reference = None

    def _project(
        self,
        position: Any,
        strength: Any,
        count: int,
        *,
        kind: str,
        starts: np.ndarray | None,
        overtaken: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Return the projected host positions and whether any particle moved.

        ``position`` and ``strength`` are the device fields; ``kind`` names the
        budget entries, ``"stage"`` or ``"accepted"``.
        """
        positions = self.physics.transfers.download(position, count)
        if count == 0:
            return positions, False
        # A particle can only be inside a wall or cross it from as far as the largest
        # correction, plus the length of its path.
        reach = _CORRECTION_SPACINGS * self.spacing + self.boundary.correction_allowance
        if starts is not None:
            reach += float(np.max(np.linalg.norm(positions - starts, axis=1)))
        near = self.boundary.near_surface(positions, reach)
        if starts is not None:
            near |= self.boundary.near_surface(starts, reach)
        rows = np.flatnonzero(near)
        if not len(rows):
            return positions, False
        corrected, changed, displacement, maximum = self.boundary.constrain_motion(
            positions[rows],
            self.spacing,
            starts=None if starts is None else starts[rows],
            coordinate_scale=float(np.max(np.abs(positions))),
            overtaken=overtaken,
        )
        if not np.any(changed):
            return positions, False
        positions = positions.copy()
        positions[rows] = corrected
        self.physics.transfers.upload(positions, position)
        strengths = self.physics.transfers.download(strength, count)[rows[changed]]
        self._record(kind, displacement, strengths, maximum)
        return positions, True

    def _record(
        self, kind: str, displacement: np.ndarray, strengths: np.ndarray, maximum: float
    ) -> None:
        """Add the moved particles to the projection budget and report them."""
        impulse_change = 0.5 * np.cross(displacement, strengths).sum(axis=0)
        if self.physics.last_solid_projection is None:
            self.physics.last_solid_projection = empty_solid_projection()
        budget = self.physics.last_solid_projection
        budget[f"{kind}_count"] += len(displacement)
        budget[f"{kind}_displacement_l1"] += float(np.linalg.norm(displacement, axis=1).sum())
        budget[f"{kind}_impulse_change"] += impulse_change
        warning = (
            "Solid-wall exclusion projected %d %s particles; max displacement %.3e m, "
            "|Gamma| L1 %.3e, impulse change %s",
            len(displacement),
            kind,
            maximum,
            float(np.linalg.norm(strengths, axis=1).sum()),
            impulse_change,
        )
        if self._pending_logs is None:
            self.logger.warning(*warning)
        else:
            self._pending_logs.append(warning)


__all__ = [
    "PlacedSolidBoundary",
    "SolidBoundaryUnion",
    "WallProjection",
    "empty_solid_projection",
]
