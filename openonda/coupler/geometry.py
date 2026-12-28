"""Solid walls described by the triangulated faces of the FVM wall patches."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from functools import partial
import hashlib
from typing import TYPE_CHECKING

import numpy as np

from openonda.vpm.wall_errors import WallCorrectionTooLargeError

from .clearance_grid import ClearanceGrid
from .triangle_grid import TriangleGrid

if TYPE_CHECKING:
    from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance

# Wall corners closer than this fraction of the wall size are one point.
_COINCIDENT_CORNERS = 1.0e-10
# Kept distance queries: their number and the memory of their results in bytes.
_CACHED_QUERIES = 8
_CACHED_BYTES = 256 * 1024 * 1024
# Rounds of corrections after which a particle is taken as trapped between walls.
_CORRECTION_ROUNDS = 12
# Largest wall correction of a particle in particle spacings, besides the travel of the wall.
CORRECTION_SPACINGS = 0.25


def _points(values: np.ndarray) -> np.ndarray:
    """Return coordinates as float64 of shape ``(N, 3)``."""
    return np.asarray(values, dtype=np.float64).reshape(-1, 3)


def _merge_coincident_corners(triangles: np.ndarray) -> np.ndarray:
    """Give the ends of edges of round-off length one position and drop the triangles this empties.

    A mesher can project two vertices of a wall face onto the same surface point. The
    triangle between them has a normal of arbitrary direction. A wall without such an
    edge is returned as it is.
    """
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    lengths = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    short = lengths <= _COINCIDENT_CORNERS * float(np.ptp(triangles, axis=(0, 1)).max())
    if not np.any(short):
        return triangles
    corners, corner = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    corner = corner.reshape(-1, 3)
    ends = (corner[short], np.roll(corner, 1, axis=1)[short])
    links = coo_array((np.ones(len(ends[0])), ends), shape=(len(corners),) * 2)
    _, group = connected_components(links, directed=False)
    _, first = np.unique(group, return_index=True)
    corner = first[group][corner]
    kept = np.all(corner != np.roll(corner, 1, axis=1), axis=1)
    return corners[corner[kept]]


def _surface_distance(points: np.ndarray, connectivity: np.ndarray) -> vtkImplicitPolyDataDistance:
    """Return the VTK distance function of the triangles ``connectivity`` of ``points``."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance

    vertices = vtkPoints()
    vertices.SetData(numpy_to_vtk(points, deep=True))
    offsets = np.arange(0, connectivity.size + 1, 3, dtype=np.int64)
    faces = vtkCellArray()
    faces.SetData(
        numpy_to_vtkIdTypeArray(offsets, deep=True),
        numpy_to_vtkIdTypeArray(connectivity.astype(np.int64).ravel(), deep=True),
    )
    surface = vtkPolyData()
    surface.SetPoints(vertices)
    surface.SetPolys(faces)
    distance = vtkImplicitPolyDataDistance()
    distance.SetInput(surface)
    return distance


def _evaluate_distance(surface: vtkImplicitPolyDataDistance, points: np.ndarray) -> np.ndarray:
    """Return the signed distance in m of the points to the surface, one query each."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    values = numpy_to_vtk(np.empty(len(points), dtype=np.float64), deep=True)
    surface.FunctionValue(
        numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True), values
    )
    return vtk_to_numpy(values).copy()


def _face_side(
    surface: TriangleGrid, smallest: float, points: np.ndarray, reach: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return the signed distance in m of the points that the nearest triangles decide.

    The second result flags these points: those on the same side of all triangles
    nearest to them, and farther than ``smallest`` (m), a margin far above the rounding of
    the distance. The other points, far from the wall, on it or next to a saddle, need the
    distance query. The search finds the points within ``reach`` (m) of the wall, unless that
    takes far more triangles than the query.
    """
    distance, found = surface.face_distances(points, reach)
    return distance, found & (np.abs(distance) > smallest)


def _open_edges(connectivity: np.ndarray) -> np.ndarray:
    """Return the vertex pairs of the edges that do not lie between two triangles."""
    first, second = connectivity.ravel(), np.roll(connectivity, -1, axis=1).ravel()
    n_vertices = int(connectivity.max()) + 1
    # One number for each pair sorts much faster than the pairs.
    edge = np.minimum(first, second) * n_vertices + np.maximum(first, second)
    edge, count = np.unique(edge, return_counts=True)
    return np.column_stack(np.divmod(edge[count != 2], n_vertices))


def _shared_corners(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the different points among ``corners``, sorted, and the point of each corner."""
    order = np.lexsort(corners.T[::-1])
    ordered = corners[order]
    is_new = np.ones(len(corners), dtype=bool)
    is_new[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    vertex = np.empty(len(corners), dtype=np.int64)
    vertex[order] = np.cumsum(is_new) - 1
    return ordered[is_new], vertex


class TriangulatedWall:
    """Signed distance to one wall surface, positive in the fluid, from its triangles.

    A surface that ends on the domain bounds, such as a cylinder between two end
    planes, separates fluid and solid only inside the domain: it is not continued or
    closed outside.

    Parameters
    ----------
    triangles : numpy.ndarray
        Wall triangles of shape ``(T, 3, 3)`` in m, ordered so that their normals point
        out of the fluid, as those of the FVM wall faces.
    domain_bounds : numpy.ndarray
        Bounds (xmin, xmax, ymin, ymax, zmin, zmax) of the FVM domain in m. Points
        outside them count as fluid at infinite distance.

    Attributes
    ----------
    revision : str
        Digest of the triangles and the bounds.
    surface_bounds : numpy.ndarray
        Bounds of the surface in m, in the order of ``domain_bounds``.
    interior_tolerance : float
        Distance in m below which a point lies on the wall: round-off of the coordinates.
    solid_in_surface_bounds : bool
        Whether the solid lies inside the bounding box of the surface. It does not for
        walls around the fluid.

    Raises
    ------
    ValueError
        If the triangles are missing, not finite or without area, or if the bounds do
        not increase.
    """

    def __init__(self, triangles: np.ndarray, domain_bounds: np.ndarray) -> None:
        triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
        if not len(triangles) or not np.all(np.isfinite(triangles)):
            raise ValueError("Wall triangles must be nonempty and finite")
        self._bounds = np.array(domain_bounds, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(self._bounds)) or np.any(self._bounds[1::2] <= self._bounds[::2]):
            raise ValueError("Wall domain bounds must be finite and increasing")
        triangles = _merge_coincident_corners(triangles)
        self.revision = hashlib.blake2b(
            np.ascontiguousarray(triangles).tobytes() + self._bounds.tobytes(), digest_size=16
        ).hexdigest()

        # The reversed triangles have normals out of the solid, on whose side VTK
        # counts the distance as positive.
        points, vertex = _shared_corners(triangles[:, ::-1].reshape(-1, 3))
        connectivity = vertex.reshape(-1, 3)
        self._distance = _surface_distance(points, connectivity)
        # Bound methods here would tie the wall and its clearance grid together, and a
        # deforming body, with new walls in every interval, would never free the old ones.
        self._evaluate_distance = partial(_evaluate_distance, self._distance)
        self.surface_bounds = np.column_stack((points.min(axis=0), points.max(axis=0))).ravel()

        normals = np.cross(triangles[:, 2] - triangles[:, 0], triangles[:, 1] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        if np.any(lengths == 0.0):
            raise ValueError("Wall triangles must have nonzero area")
        self._normals = normals / lengths[:, None]
        self._triangles = TriangleGrid(triangles, self._normals)

        scale = max(
            float(np.max(self.surface_bounds[1::2] - self.surface_bounds[::2])),
            float(np.max(np.abs(triangles))),
            1.0e-6,
        )
        self.interior_tolerance = 16.0 * np.finfo(np.float64).eps * scale
        self._face_side = partial(_face_side, self._triangles, 1.0e6 * self.interior_tolerance)
        self._cache: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self._cache_bytes = 0

        open_edges = _open_edges(connectivity)
        edge_vectors = triangles - np.roll(triangles, 1, axis=1)
        cell_size = 2.0 * float(np.median(np.linalg.norm(edge_vectors, axis=2)))
        self._clearance = ClearanceGrid(
            self._evaluate_distance,
            self._face_side,
            self._triangles.approach,
            self._bounds,
            points[open_edges],
            cell_size,
        )
        # The normals of a closed surface around a solid point into its volume, which
        # is then negative. Walls around the fluid enclose a positive volume.
        first, second, third = triangles.transpose(1, 0, 2)
        volume = float(np.einsum("ij,ij->i", first, np.cross(second, third)).sum() / 6.0)
        encloses_solid = not len(open_edges) and volume < 0.0
        self.solid_in_surface_bounds = encloses_solid or self._fluid_outside_surface_bounds()

    def _fluid_outside_surface_bounds(self) -> bool:
        """Return whether the domain is fluid outside the bounding box of an open surface.

        A surface that ends on the domain bounds has one side on each face of its bounding
        box: no wall passes through the slab between that face and the domain bounds.
        """
        if not self._clearance.open_edges_on_bounds:
            return False
        for axis in range(3):
            for side in range(2):
                slab = self._bounds.copy()
                slab[2 * axis + 1 - side] = self.surface_bounds[2 * axis + side]
                if slab[2 * axis + 1] > slab[2 * axis]:
                    centre = 0.5 * (slab[::2] + slab[1::2])
                    if self._evaluate_distance(centre[None])[0] <= self.interior_tolerance:
                        return False
        return True

    def _in_bounds(self, points: np.ndarray) -> np.ndarray:
        """Return the mask of the points inside the domain bounds."""
        return np.all((points >= self._bounds[::2]) & (points <= self._bounds[1::2]), axis=1)

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Return the distance in m to the wall, negative in the solid.

        The distance of a point outside the domain bounds is infinite. The results of
        the last queries are kept, as the transfer asks for the same nodes repeatedly.
        """
        query = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        if not np.all(np.isfinite(query)):
            raise ValueError("Wall queries must be finite")
        key = hashlib.blake2b(query.view(np.uint8), digest_size=16).digest()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key].copy()
        result = np.full(len(query), np.inf)
        inside = self._in_bounds(query)
        if np.any(inside):
            result[inside] = self._evaluate_distance(query[inside])
        self._cache[key] = result
        self._cache_bytes += result.nbytes
        while len(self._cache) > _CACHED_QUERIES or self._cache_bytes > _CACHED_BYTES:
            self._cache_bytes -= self._cache.popitem(last=False)[1].nbytes
        return result.copy()

    def closest_surface(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the nearest wall point of each point and the unit normal there into the fluid."""
        query = _points(points)
        closest = np.empty_like(query)
        normals = np.empty_like(query)
        for index, point in enumerate(query):
            distance = self._distance.EvaluateFunctionAndGetClosestPoint(point, closest[index])
            offset = point - closest[index]
            length = np.linalg.norm(offset)
            if length > 1.0e-14:
                normals[index] = offset / length * (1.0 if distance >= 0 else -1.0)
            else:
                self._distance.EvaluateGradient(point, normals[index])
                normals[index] /= np.linalg.norm(normals[index])
        return closest, normals

    def first_intersections(
        self, starts: np.ndarray, ends: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the first entry of each segment into the solid.

        The segments are tested against the triangles themselves, so a solid thinner
        than the segment is found. Tangency and exits from the solid do not count.

        Returns
        -------
        fraction : numpy.ndarray
            Parameter in [0, 1] of the entry along each segment, infinite without one.
        normals : numpy.ndarray
            Unit normal into the fluid of the triangle entered, zero without one.
        """
        starts, ends = _points(starts), _points(ends)
        lengths = np.linalg.norm(ends - starts, axis=1)
        fraction = np.full(len(starts), np.inf)
        normals = np.zeros_like(starts)
        nearby = np.flatnonzero(
            (lengths > 0)
            & np.all(np.maximum(starts, ends) >= self.surface_bounds[::2], axis=1)
            & np.all(np.minimum(starts, ends) <= self.surface_bounds[1::2], axis=1)
        )
        if len(nearby):
            # A segment shorter than the clearance of its start cannot reach the wall.
            fluid, solid = self._clear_of_wall(
                starts[nearby], lengths[nearby] + self.interior_tolerance, outside_is_fluid=False
            )
            nearby = nearby[~(fluid | solid)]
        if len(nearby):
            entry, triangle = self._triangles.first_entries(starts[nearby], ends[nearby])
            found = triangle >= 0
            fraction[nearby[found]] = entry[found]
            normals[nearby[found]] = self._normals[triangle[found]]
        return fraction, normals

    def _clear_of_wall(
        self, points: np.ndarray, margin: float | np.ndarray, *, outside_is_fluid: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Classify the points that are provably farther than ``margin`` (m) from the wall.

        Returns the flags of the points known to be in the fluid and of those known to
        be in the solid, both farther than ``margin`` from the wall; ``margin`` is a
        scalar or one value per point. A point with neither flag needs its distance.
        Points outside the domain bounds, where the distance is infinite, count as
        fluid when ``outside_is_fluid`` and get neither flag otherwise.
        """
        inside_bounds = self._in_bounds(points)
        fluid = ~inside_bounds if outside_is_fluid else np.zeros(len(points), dtype=bool)
        solid = np.zeros(len(points), dtype=bool)
        inside = np.flatnonzero(inside_bounds)
        if len(inside):
            distance, same_side = self._clearance.lookup(points[inside])
            slack = 1.0e-9 * max(self._clearance.radius, self.interior_tolerance)
            limit = margin[inside] if np.ndim(margin) else margin
            clear = same_side & (np.abs(distance) - self._clearance.radius > limit + slack)
            fluid[inside[clear & (distance > 0.0)]] = True
            solid[inside[clear & (distance < 0.0)]] = True
        return fluid, solid

    def distance_below(self, points: np.ndarray, margin: float) -> np.ndarray:
        """Return the signed distance in m, infinite where its magnitude exceeds ``margin`` (m).

        The points known to be farther than ``margin`` from the wall are not queried: those
        outside the margin of the bounding box and those in a clear cell of the clearance
        grid. A finite result can still exceed the margin.
        """
        query = _points(points)
        result = np.full(len(query), np.inf)
        near = np.flatnonzero(self.near_surface(query, margin))
        if len(near):
            fluid, solid = self._clear_of_wall(query[near], margin)
            result[near[solid]] = -np.inf
            near = near[~(fluid | solid)]
        if len(near):
            # A point not known to be clear lies at most this far from the wall.
            reach = margin + 4.0 * self._clearance.radius
            distance, decided = self._face_side(query[near], reach)
            result[near[decided]] = distance[decided]
            near = near[~decided]
        if len(near):
            result[near] = self.signed_distance(query[near])
        return result

    def near_surface(self, points: np.ndarray, margin: float | np.ndarray) -> np.ndarray:
        """Return the mask of the points within ``margin`` (m) of the bounding box of the surface.

        Every point counts as near a surface with solid outside its bounding box, such
        as walls around the fluid.
        """
        query = _points(points)
        if not self.solid_in_surface_bounds:
            return np.ones(len(query), dtype=bool)
        margin = np.expand_dims(margin, -1)
        lower, upper = self.surface_bounds[::2] - margin, self.surface_bounds[1::2] + margin
        return np.all((query >= lower) & (query <= upper), axis=1)

    def clear_of_solid(self, points: np.ndarray, distance: float | np.ndarray) -> np.ndarray:
        """Return the mask of the points known to have no solid within ``distance`` (m).

        The distance is one value or one for each point. A point without the flag can still be clear: it needs a query of its own.
        """
        query = _points(points)
        margin = distance + 2.0 * self.interior_tolerance
        clear = ~self.near_surface(query, margin)
        if self._clearance.open_edges_on_bounds:
            near = np.flatnonzero(~clear)
            limit = margin[near] if np.ndim(margin) else margin
            clear[near] = self._clear_of_wall(query[near], limit, outside_is_fluid=False)[0]
        return clear

    def contains(self, points: np.ndarray, *, include_boundary: bool) -> np.ndarray:
        """Return the mask of the points in the solid, with those on the wall on request."""
        query = _points(points)
        result = np.zeros(len(query), dtype=bool)
        near = np.flatnonzero(self.near_surface(query, 2.0 * self.interior_tolerance))
        if len(near):
            fluid, solid = self._clear_of_wall(query[near], self.interior_tolerance)
            result[near[solid]] = True
            near = near[~(fluid | solid)]
        if len(near):
            distance, decided = self._face_side(query[near])
            result[near[decided]] = distance[decided] < 0.0
            near = near[~decided]
        if len(near):
            distance = self.signed_distance(query[near])
            result[near] = (
                distance <= self.interior_tolerance
                if include_boundary
                else distance < -self.interior_tolerance
            )
        return result


class SolidBoundary:
    """The walls of one or more bodies, for the transfer, the particles and their diffusion.

    Parameters
    ----------
    bodies : iterable of TriangulatedWall
        Wall surfaces, in the coordinates of the queries.

    Attributes
    ----------
    bodies : tuple[TriangulatedWall, ...]
        The wall surfaces.
    bounds : numpy.ndarray
        Bounds (xmin, xmax, ymin, ymax, zmin, zmax) of all walls in m.
    revision : tuple[str, ...]
        Digests of the wall surfaces.
    correction_allowance : float
        Travel in m of the walls over a step, by which a correction may exceed its
        usual limit: zero, as these walls are at rest.
    """

    correction_allowance = 0.0

    def __init__(self, bodies: Iterable[TriangulatedWall]) -> None:
        self.bodies = tuple(bodies)
        bounds = np.stack([body.surface_bounds for body in self.bodies])
        self.bounds = np.empty(6)
        self.bounds[::2] = bounds[:, ::2].min(axis=0)
        self.bounds[1::2] = bounds[:, 1::2].max(axis=0)
        self.revision = tuple(body.revision for body in self.bodies)
        self._tolerance = max(body.interior_tolerance for body in self.bodies)

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Return the distance in m to the nearest wall, negative in the solid."""
        points = _points(points)
        return np.minimum.reduce([body.signed_distance(points) for body in self.bodies])

    def signed_distance_near(self, points: np.ndarray, margin: float) -> np.ndarray:
        """Return the signed distance in m where it is below ``margin`` (m), and +inf elsewhere.

        Deeper than ``margin`` in the solid the result can be -inf.
        """
        points = _points(points)
        result = np.minimum.reduce([body.distance_below(points, margin) for body in self.bodies])
        result[result >= margin] = np.inf
        return result

    def near_surface(self, points: np.ndarray, margin: float) -> np.ndarray:
        """Return the mask of the points that may lie within ``margin`` (m) of a wall."""
        points = _points(points)
        return np.logical_or.reduce([body.near_surface(points, margin) for body in self.bodies])

    def clear_of_solid(self, points: np.ndarray, distance: float | np.ndarray) -> np.ndarray:
        """Return the mask of the points known to have no solid within ``distance`` (m)."""
        points = _points(points)
        return np.logical_and.reduce(
            [body.clear_of_solid(points, distance) for body in self.bodies]
        )

    def contains(self, points: np.ndarray, *, include_boundary: bool = False) -> np.ndarray:
        """Return the mask of the points in the solid, with those on the wall on request."""
        points = _points(points)
        return np.logical_or.reduce(
            [body.contains(points, include_boundary=include_boundary) for body in self.bodies]
        )

    def closest_surface(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the nearest wall point of each point and the unit normal there into the fluid."""
        points = _points(points)
        owner = np.argmin([body.signed_distance(points) for body in self.bodies], axis=0)
        closest, normals = np.empty_like(points), np.empty_like(points)
        for index, body in enumerate(self.bodies):
            selected = owner == index
            if np.any(selected):
                closest[selected], normals[selected] = body.closest_surface(points[selected])
        return closest, normals

    def first_intersections(
        self, starts: np.ndarray, ends: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the first entry of each segment into a body.

        The results are those of :meth:`TriangulatedWall.first_intersections`.
        """
        starts, ends = _points(starts), _points(ends)
        if starts.shape != ends.shape:
            raise ValueError("Wall segments need matching start and end arrays")
        fraction = np.full(len(starts), np.inf)
        normals = np.zeros_like(starts)
        for body in self.bodies:
            entry, normal = body.first_intersections(starts, ends)
            earlier = entry < fraction
            fraction[earlier], normals[earlier] = entry[earlier], normal[earlier]
        return fraction, normals

    def segments_cross_wall(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Return the mask of the segments that enter the solid before their end."""
        return self.first_intersections(starts, ends)[0] < 1.0 - 1e-10

    def constrain_motion(
        self,
        positions: np.ndarray,
        spacing: float,
        *,
        starts: np.ndarray | None = None,
        coordinate_scale: float | None = None,
        allowance: float = 0.0,
        overtaken: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Move the particles that crossed a wall back into the fluid.

        A particle goes to the wall it entered, or to the nearest one if it lies in the
        solid, plus a margin above the round-off of the stored positions. Corners and
        several bodies take more than one round.

        Parameters
        ----------
        positions : numpy.ndarray
            Particle positions of shape ``(N, 3)`` in m, in their storage precision.
        spacing : float
            Particle spacing in m.
        starts : numpy.ndarray, optional
            Positions in m before the motion. With them a particle that passed through
            a thin solid is found too.
        coordinate_scale : float, optional
            Largest coordinate in m, which sets the round-off of the positions; by
            default that of ``positions``.
        allowance : float, default=0
            Distance in m by which a correction may exceed a quarter of the spacing: the
            travel of the walls over the interval.
        overtaken : bool, default=False
            Has no effect: walls at rest overtake no particle.

        Returns
        -------
        positions : numpy.ndarray
            Positions in the fluid, in the precision of the input.
        changed : numpy.ndarray
            Mask of the particles moved.
        displacement : numpy.ndarray
            Displacement in m of the moved particles.
        maximum : float
            Largest displacement in m.

        Raises
        ------
        WallCorrectionTooLargeError
            If a particle would move by more than a quarter of the spacing plus ``allowance``.
        RuntimeError
            If no fluid is found next to walls that intersect.
        """
        original = np.asarray(positions)
        corrected = original.astype(np.float64)
        previous = None if starts is None else np.array(starts, dtype=np.float64)
        if coordinate_scale is None:
            coordinate_scale = float(np.max(np.abs(corrected), initial=0.0))
        round_off = np.finfo(original.dtype).eps * max(spacing, coordinate_scale)
        margin = max(4 * self._tolerance, 32 * round_off, 1e-7 * spacing)

        def move_to_nearest_wall(selected: np.ndarray) -> None:
            closest, normal = self.closest_surface(corrected[selected])
            corrected[selected] = closest + margin * normal
            if previous is not None:
                previous[selected] = corrected[selected]

        for _ in range(_CORRECTION_ROUNDS):
            crossed = previous is not None and self._return_crossings(previous, corrected, margin)
            inside = self.contains(corrected)
            if np.any(inside):
                move_to_nearest_wall(inside)
            maximum = float(np.max(np.linalg.norm(corrected - original, axis=1), initial=0.0))
            if maximum > CORRECTION_SPACINGS * spacing + allowance:
                raise WallCorrectionTooLargeError(
                    "VPM wall correction exceeds a quarter of particle spacing; "
                    f"maximum={maximum:.6e} m, spacing={spacing:.6e} m. Reduce the time step."
                )
            if crossed or np.any(inside):
                continue
            result = corrected.astype(original.dtype)
            # A point clear of the facet it crossed can lie within the storage rounding of
            # the next facet of a concave wall: it gets the margin from that one too.
            rounded_into_solid = self.contains(result)
            if np.any(rounded_into_solid):
                move_to_nearest_wall(rounded_into_solid)
                continue
            displacement = result.astype(np.float64) - original
            changed = np.any(displacement != 0, axis=1)
            return result, changed, displacement[changed], maximum
        raise RuntimeError("Wall projection did not find fluid support at an intersecting boundary")

    def _return_crossings(self, previous: np.ndarray, corrected: np.ndarray, margin: float) -> bool:
        """Move points whose path entered the solid to the wall they met, in place.

        The paths then start at the wall, ``margin`` (m) into the fluid. Returns whether
        any path entered the solid.
        """
        entry, normals = self.first_intersections(previous, corrected)
        crossing = np.isfinite(entry)
        if not np.any(crossing):
            return False
        path = corrected[crossing] - previous[crossing]
        contact = previous[crossing] + entry[crossing, None] * path
        normal = normals[crossing]
        clearance = np.einsum("ij,ij->i", corrected[crossing] - contact, normal)
        corrected[crossing] += np.maximum(margin - clearance, 0)[:, None] * normal
        previous[crossing] = contact + margin * normal
        return True


__all__ = ["CORRECTION_SPACINGS", "SolidBoundary", "TriangulatedWall"]
