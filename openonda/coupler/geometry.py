"""Solid classification from the actual body-fitted FVM wall faces."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import inspect

import numpy as np

from openonda.vpm.wall_errors import WallCorrectionTooLargeError

from .triangle_grid import TriangleGrid

# Wall corners closer than this fraction of the wall size are one point
_COINCIDENT_CORNERS = 1.0e-10
_DISTANCE_CACHE_MAX_BYTES = 256 * 1024 * 1024
# Largest number of cells of the clearance grid of a wall (17 bytes each).
_CLEARANCE_MAX_CELLS = 4_000_000


class _ClearanceGrid:
    """Lower bounds of the wall distance on a coarse grid, filled where it is asked for.

    Each cell holds the signed wall distance ``d_c`` at its centre. The distance is
    1-Lipschitz, so every point of a cell of half diagonal ``r`` lies at least
    ``|d_c| - r`` from the wall. Where that bound is positive no wall passes through
    the cell, and its points are on the side of its centre. The side is taken from the
    centre. The sign of the distance can change beyond an open edge of the surface
    without a wall in between. A surface whose open edges all lie on the domain bounds
    has no such region inside the domain. For any other surface the side is taken from
    the centre only where the nearest wall point of every point of the cell is away
    from the open edges.

    Parameters
    ----------
    wall : TriangulatedWall
        Wall whose distance the cells sample.
    open_edge_points : numpy.ndarray
        Points on the open edges of the surface, of shape ``(M, 3)``, at most
        ``open_edge_spacing`` apart along each edge.
    open_edge_spacing : float
        Largest distance in m between neighbouring ``open_edge_points``.
    cell_size : float
        Requested cell size in m; it grows to keep the number of cells bounded.
    """

    def __init__(self, wall, open_edge_points, open_edge_spacing, cell_size):
        self._wall = wall
        lower, upper = wall._bounds[::2], wall._bounds[1::2]
        extent = upper - lower
        size = max(float(cell_size), float(np.cbrt(np.prod(extent) / _CLEARANCE_MAX_CELLS)))
        self._shape = np.maximum(np.ceil(extent / size), 1).astype(np.int64)
        self._lower = lower.copy()
        self._size = extent / self._shape
        self.radius = 0.5 * float(np.linalg.norm(self._size))
        count = int(np.prod(self._shape))
        self._distance = np.full(count, np.nan)
        self._same_side = np.zeros(count, dtype=bool)
        self._open_edge_spacing = float(open_edge_spacing)
        self._open_edges = None
        bounds_scale = float(np.max(np.abs(wall._bounds)))
        on_bounds = np.any(
            (np.abs(open_edge_points - lower) <= 1.0e-9 * bounds_scale)
            | (np.abs(open_edge_points - upper) <= 1.0e-9 * bounds_scale),
            axis=1,
        )
        self.open_edges_on_bounds = bool(np.all(on_bounds))
        if not self.open_edges_on_bounds:
            from scipy.spatial import cKDTree

            self._open_edges = cKDTree(open_edge_points)

    def lookup(self, points):
        """Return the centre distance and the same-side flag of the cell of each point.

        The points must lie inside the domain bounds of the wall.
        """
        index = np.floor((points - self._lower) / self._size).astype(np.int64)
        np.clip(index, 0, self._shape - 1, out=index)
        cell = (index[:, 0] * self._shape[1] + index[:, 1]) * self._shape[2] + index[:, 2]
        distance = self._distance[cell]
        unknown = np.isnan(distance)
        if np.any(unknown):
            new = np.unique(cell[unknown])
            centre = (
                self._lower
                + (np.column_stack(np.unravel_index(new, tuple(self._shape))) + 0.5) * self._size
            )
            value = self._wall._evaluate_distance(centre)
            self._distance[new] = value
            reach = np.abs(value) + 2.0 * self.radius
            if self._open_edges is None:
                self._same_side[new] = True
            else:
                to_edge = self._open_edges.query(centre)[0] - 0.5 * self._open_edge_spacing
                self._same_side[new] = to_edge > reach
            distance = self._distance[cell]
        return distance, self._same_side[cell]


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


class TriangulatedWall:
    """Signed wall distance, positive in fluid, from oriented FVM triangles.

    Native face normals point out of the fluid. Reverse wall faces for
    VTK's outward-from-solid convention. Open surfaces crossing a domain
    boundary are only classified inside that domain: they are not continued
    or closed outside it. Coordinates/distances are metres; the mesh
    must be static and its wall faces consistently oriented.
    """

    def __init__(self, triangles: np.ndarray, domain_bounds: np.ndarray) -> None:
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance

        triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
        if not len(triangles) or not np.all(np.isfinite(triangles)):
            raise ValueError("Wall triangles must be nonempty and finite")
        triangles = _merge_coincident_corners(triangles)
        self.revision = hashlib.blake2b(
            np.ascontiguousarray(triangles).tobytes()
            + np.ascontiguousarray(domain_bounds, dtype=np.float64).tobytes(),
            digest_size=16,
        ).hexdigest()
        points, connectivity = np.unique(
            triangles[:, ::-1].reshape(-1, 3), axis=0, return_inverse=True
        )
        vertices = vtkPoints()
        vertices.SetData(numpy_to_vtk(points, deep=True))
        faces = vtkCellArray()
        faces.SetData(
            numpy_to_vtkIdTypeArray(
                np.arange(0, connectivity.size + 1, 3, dtype=np.int64), deep=True
            ),
            numpy_to_vtkIdTypeArray(connectivity.astype(np.int64), deep=True),
        )
        self._surface = vtkPolyData()
        self._surface.SetPoints(vertices)
        self._surface.SetPolys(faces)
        self.surface_bounds = np.asarray(self._surface.GetBounds(), dtype=np.float64)
        self._distance = vtkImplicitPolyDataDistance()
        self._distance.SetInput(self._surface)
        normals = np.cross(triangles[:, 2] - triangles[:, 0], triangles[:, 1] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        if np.any(lengths == 0.0):
            raise ValueError("Wall triangles must have nonzero area")
        self._normals = normals / lengths[:, None]
        self._segments = TriangleGrid(triangles, self._normals)
        self._bounds = np.asarray(domain_bounds, dtype=np.float64).reshape(6).copy()
        if not np.all(np.isfinite(self._bounds)) or np.any(self._bounds[1::2] <= self._bounds[::2]):
            raise ValueError("Wall domain bounds must be finite and increasing")
        body_scale = float(np.max(self.surface_bounds[1::2] - self.surface_bounds[::2]))
        # Surface coordinates and VTK distance queries are float64. Particle
        # storage precision is handled by the projection margin, not by
        # erasing a float32-sized band from every solid interior.
        coordinate_scale = float(np.max(np.abs(triangles)))
        self.interior_tolerance = (
            16.0 * np.finfo(np.float64).eps * max(body_scale, coordinate_scale, 1.0e-6)
        )
        self._cache: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        # A closed surface (every edge shared by two triangles) whose native normals
        # point inward encloses a negative volume: its solid lies inside it, so no
        # point outside its bounding box is in the solid. Walls around the fluid
        # enclose a positive volume and keep the full query.
        edges = np.sort(
            np.stack(
                [
                    connectivity.reshape(-1, 3)[:, [0, 1]],
                    connectivity.reshape(-1, 3)[:, [1, 2]],
                    connectivity.reshape(-1, 3)[:, [2, 0]],
                ],
                axis=1,
            ).reshape(-1, 2),
            axis=1,
        )
        _, edge_count = np.unique(edges, axis=0, return_counts=True)
        enclosed_volume = float(
            np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum()
            / 6.0
        )
        encloses_solid = bool(np.all(edge_count == 2)) and enclosed_volume < 0.0
        # Points far from the wall are classified from a coarse grid of distances
        # instead of one distance query each.
        edge_vertices, edge_count = np.unique(edges, axis=0, return_counts=True)
        open_edges = points[edge_vertices[edge_count != 2]]
        triangle_edge = triangles - np.roll(triangles, 1, axis=1)
        cell_size = 2.0 * float(np.median(np.linalg.norm(triangle_edge, axis=2)))
        samples = np.empty((0, 3))
        if len(open_edges):
            lengths = np.linalg.norm(open_edges[:, 1] - open_edges[:, 0], axis=1)
            pieces = np.maximum(np.ceil(lengths / (0.5 * cell_size)), 1).astype(np.int64)
            owner = np.repeat(np.arange(len(open_edges)), pieces + 1)
            step = np.arange(len(owner)) - np.repeat(np.cumsum(pieces + 1) - pieces - 1, pieces + 1)
            fraction = (step / pieces[owner])[:, None]
            samples = open_edges[owner, 0] + fraction * (
                open_edges[owner, 1] - open_edges[owner, 0]
            )
        self._clearance = _ClearanceGrid(self, samples, 0.5 * cell_size, cell_size)
        self.solid_in_surface_bounds = encloses_solid or self._fluid_outside_surface_bounds()

    def _fluid_outside_surface_bounds(self) -> bool:
        """Whether the domain is fluid everywhere outside the bounding box of an open surface.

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

    @classmethod
    def from_box(cls, bounds, domain_bounds):
        """Represent a box through the same surface-query interface as any wall."""
        lower, upper = np.asarray(bounds)[::2], np.asarray(bounds)[1::2]
        vertices = np.array(
            [
                [x, y, z]
                for x in (lower[0], upper[0])
                for y in (lower[1], upper[1])
                for z in (lower[2], upper[2])
            ]
        )
        faces = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
        # Faces above point into the solid, like native FVM wall faces.
        triangles = np.array(
            [vertices[[a, c, b]] for a, b, c, d in faces]
            + [vertices[[a, d, c]] for a, b, c, d in faces]
        )
        return cls(triangles, domain_bounds)

    def closest_surface(self, points):
        """Return nearest surface points and normals directed into the fluid."""
        query = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        closest = np.empty_like(query)
        normals = np.empty_like(query)
        for index, point in enumerate(query):
            distance = self._distance.EvaluateFunctionAndGetClosestPoint(point, closest[index])
            delta = point - closest[index]
            length = np.linalg.norm(delta)
            if length > 1e-14:
                normals[index] = delta / length * (1.0 if distance >= 0 else -1.0)
            else:
                self._distance.EvaluateGradient(point, normals[index])
                normals[index] /= np.linalg.norm(normals[index])
        return closest, normals

    def first_intersections(self, starts, ends):
        """First entry into the solid along each segment, including thin solids.

        The segments are tested against the actual triangles (see
        :class:`~openonda.coupler.triangle_grid.TriangleGrid`). Tangency and exit
        faces do not count as entries; no shape fit or sampling interval is used.
        """
        starts = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
        ends = np.asarray(ends, dtype=np.float64).reshape(-1, 3)
        delta = ends - starts
        lengths = np.linalg.norm(delta, axis=1)
        fraction = np.full(len(starts), np.inf)
        normals = np.zeros_like(starts)
        bounds = self.surface_bounds
        nearby = np.flatnonzero(
            (lengths > 0)
            & np.all(np.maximum(starts, ends) >= bounds[::2], axis=1)
            & np.all(np.minimum(starts, ends) <= bounds[1::2], axis=1)
        )
        if len(nearby):
            # A segment shorter than the clearance of its start cannot reach the wall.
            fluid, solid = self._clear_of_wall(
                starts[nearby], lengths[nearby] + self.interior_tolerance, outside_is_fluid=False
            )
            nearby = nearby[~(fluid | solid)]
        if len(nearby):
            entry, triangle = self._segments.first_entries(starts[nearby], ends[nearby])
            found = triangle >= 0
            fraction[nearby[found]] = entry[found]
            normals[nearby[found]] = self._normals[triangle[found]]
        return fraction, normals

    def _evaluate_distance(self, points: np.ndarray) -> np.ndarray:
        """Signed distance of points inside the domain bounds, one surface query each."""
        from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

        values = numpy_to_vtk(np.empty(len(points), dtype=np.float64), deep=True)
        self._distance.FunctionValue(
            numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True), values
        )
        return vtk_to_numpy(values).copy()

    def _clear_of_wall(
        self, points: np.ndarray, margin, *, outside_is_fluid: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Classify the points that are provably farther than ``margin`` (m) from the wall.

        Returns the flags of the points known to be in the fluid and of those known to
        be in the solid, both farther than ``margin`` from the wall; ``margin`` is a
        scalar or one value per point. A point with neither flag needs its distance.
        Points outside the domain bounds, where the distance is infinite, count as
        fluid when ``outside_is_fluid`` and get neither flag otherwise.
        """
        outside = ~np.all((points >= self._bounds[::2]) & (points <= self._bounds[1::2]), axis=1)
        fluid = outside if outside_is_fluid else np.zeros(len(points), dtype=bool)
        solid = np.zeros(len(points), dtype=bool)
        inside = np.flatnonzero(~outside)
        if len(inside):
            distance, same_side = self._clearance.lookup(points[inside])
            slack = 1.0e-9 * max(self._clearance.radius, self.interior_tolerance)
            limit = margin[inside] if np.ndim(margin) else margin
            clear = same_side & (np.abs(distance) - self._clearance.radius > limit + slack)
            fluid[inside[clear & (distance > 0.0)]] = True
            solid[inside[clear & (distance < 0.0)]] = True
        return fluid, solid

    def _face_side(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Plane distance of the points whose nearest wall point lies inside one triangle.

        Returns the distance, positive in the fluid, and the flags of the points it
        decides: those nearest to the inside of one triangle and farther from it than
        a margin far above the rounding of the distance. The other points, nearest to
        an edge or a vertex or on the wall, need the surface query.
        """
        distance, found = self._segments.face_distances(points)
        return distance, found & (np.abs(distance) > 1.0e6 * self.interior_tolerance)

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        query = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        if not np.all(np.isfinite(query)):
            raise ValueError("Wall queries must be finite")
        key = hashlib.blake2b(query.view(np.uint8), digest_size=16).digest()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key].copy()
        result = np.full(len(query), np.inf)
        inside_box = np.all((query >= self._bounds[::2]) & (query <= self._bounds[1::2]), axis=1)
        if np.any(inside_box):
            result[inside_box] = self._evaluate_distance(query[inside_box])
        # Moving RK queries rarely repeat. Bound retained storage independently
        # of particle count, while keeping small repeated grid queries useful.
        if result.nbytes > _DISTANCE_CACHE_MAX_BYTES:
            return result
        self._cache[key] = result
        self._cache_bytes += result.nbytes
        while len(self._cache) > 8 or self._cache_bytes > _DISTANCE_CACHE_MAX_BYTES:
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= evicted.nbytes
        return result.copy()

    def near_surface(self, points: np.ndarray, margin: float) -> np.ndarray:
        """Return the points within ``margin`` (m) of the bounding box of the surface.

        Every point counts as near a surface with solid outside its bounding box, such
        as walls around the fluid.
        """
        query = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not self.solid_in_surface_bounds:
            return np.ones(len(query), dtype=bool)
        return np.all(
            (query >= self.surface_bounds[::2] - margin)
            & (query <= self.surface_bounds[1::2] + margin),
            axis=1,
        )

    def clear_of_solid(self, points: np.ndarray, distance: float) -> np.ndarray:
        """Return the points known to have no solid within ``distance`` (m) of them.

        A point without the flag can still be clear: it needs a query of its own.
        """
        query = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        margin = distance + 2.0 * self.interior_tolerance
        clear = ~self.near_surface(query, margin)
        if self._clearance.open_edges_on_bounds:
            near = np.flatnonzero(~clear)
            clear[near] = self._clear_of_wall(query[near], margin, outside_is_fluid=False)[0]
        return clear

    def contains(self, points: np.ndarray, *, include_boundary: bool = True) -> np.ndarray:
        query = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        result = np.zeros(len(query), dtype=bool)
        near = np.flatnonzero(self.near_surface(query, 2.0 * self.interior_tolerance))
        if len(near):
            fluid, solid = self._clear_of_wall(query[near], self.interior_tolerance)
            result[near[solid]] = True
            close = near[~(fluid | solid)]
            if len(close):
                # Next to a triangle face the side is the side of its plane.
                distance, decided = self._face_side(query[close])
                result[close[decided]] = distance[decided] < 0.0
                close = close[~decided]
            if len(close):
                distance = self.signed_distance(query[close])
                result[close] = (
                    distance <= self.interior_tolerance
                    if include_boundary
                    else distance < -self.interior_tolerance
                )
        return result


class SolidBoundary:
    """One geometric description for transfer, particle motion and grid diffusion.

    Each wall supplies signed distance, membership, exact nearest points and
    first segment intersections from its triangulated surface.
    """

    # Distance in m that a wall projection may move a particle beyond its usual reach; a wall
    # placed ahead in time widens it by the travel of the wall
    correction_allowance = 0.0

    def __init__(self, bodies):
        self.bodies = tuple(bodies)
        values = np.asarray([body.surface_bounds for body in self.bodies], dtype=np.float64)
        self.bounds = np.empty(6)
        self.bounds[::2] = values[:, ::2].min(axis=0)
        self.bounds[1::2] = values[:, 1::2].max(axis=0)
        self.tolerance = max(getattr(body, "interior_tolerance", 0.0) for body in self.bodies)

    @property
    def revision(self):
        return tuple(body.revision for body in self.bodies)

    def signed_distance(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        result = np.full(len(points), np.inf)
        for body in self.bodies:
            result = np.minimum(result, body.signed_distance(points))
        return result

    def signed_distance_near(self, points, margin):
        """Return the signed distance where it is below ``margin`` (m), and +inf elsewhere.

        Points known to lie farther than ``margin`` on the fluid side are not queried:
        those outside the margin of the bounding box of a closed body, those in a
        clear cell of the clearance grid, and those beyond the margin from the triangle
        face nearest to them.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        result = np.full(len(points), np.inf)
        for body in self.bodies:
            near = np.flatnonzero(body.near_surface(points, margin))
            if len(near):
                # A point in the fluid, clear of the wall by the margin, keeps +inf.
                fluid, _ = body._clear_of_wall(points[near], margin)
                close = near[~fluid]
                if len(close):
                    # So does a point beyond the margin from the triangle face nearest to it.
                    distance, decided = body._face_side(points[close])
                    close = close[~(decided & (distance >= margin * (1.0 + 1.0e-9)))]
                result[close] = np.minimum(result[close], body.signed_distance(points[close]))
        result[result >= margin] = np.inf
        return result

    def near_surface(self, points, margin):
        """Return the points within ``margin`` (m) of a body; see TriangulatedWall.near_surface."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        result = np.zeros(len(points), dtype=bool)
        for body in self.bodies:
            result |= body.near_surface(points, margin)
        return result

    def clear_of_solid(self, points, distance):
        """Return the points known to have no solid within ``distance`` (m) of them."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        result = np.ones(len(points), dtype=bool)
        for body in self.bodies:
            result &= body.clear_of_solid(points, distance)
        return result

    def contains(self, points, *, include_boundary=False):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        result = np.zeros(len(points), dtype=bool)
        for body in self.bodies:
            result |= body.contains(points, include_boundary=include_boundary)
        return result

    def grid_geometry_queries(self):
        """Verify standard static wall queries for exact diffusion-grid reuse.

        No fitted geometry or bounding-box classification is introduced. The
        signature covers the current predicate implementation and every array
        or VTK input controlling it, including mutable data behind the revision
        label. Unknown body implementations retain ordinary uncached queries.
        """
        from openonda.vpm.physics.diffusion.body_geometry import ImmutableBodyGeometryQueries

        geometry_signature = self._grid_geometry_signature()
        if geometry_signature is None:
            return None
        return ImmutableBodyGeometryQueries(
            self.contains,
            self.segments_cross_wall,
            self._grid_geometry_signature,
            geometry_signature[1],
            geometry_signature[2],
        )

    def _grid_geometry_signature(self):
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance

        if (
            (SolidBoundary, TriangulatedWall) != _GRID_GEOMETRY_CLASSES
            or type(self) is not SolidBoundary
            or type(self.bodies) is not tuple
            or not self.bodies
        ):
            return None
        for instance, cls in (
            (self, SolidBoundary),
            *((body, TriangulatedWall) for body in self.bodies),
        ):
            if type(instance) is not cls:
                return None
            for name, method in _GRID_GEOMETRY_METHODS[cls].items():
                if name in vars(instance) or inspect.getattr_static(cls, name, None) is not method:
                    return None
        digest = hashlib.sha256()
        runtime = []
        for body in self.bodies:
            if (
                type(body.revision) is not str
                or type(body._surface) is not vtkPolyData
                or type(body._distance) is not vtkImplicitPolyDataDistance
                or type(body._segments) is not TriangleGrid
                or body._distance.GetTransform() is not None
            ):
                return None
            coordinates = body._surface.GetPoints().GetData()
            topology = []
            for cells in (
                body._surface.GetVerts(),
                body._surface.GetLines(),
                body._surface.GetPolys(),
                body._surface.GetStrips(),
            ):
                topology.extend(
                    (
                        vtk_to_numpy(cells.GetOffsetsArray()),
                        vtk_to_numpy(cells.GetConnectivityArray()),
                    )
                )
            arrays = (
                vtk_to_numpy(coordinates),
                *topology,
                body._normals,
                body._bounds,
                body.surface_bounds,
            )
            for array in arrays:
                array = np.asarray(array)
                if array.dtype.kind not in "fiu" or not np.all(np.isfinite(array)):
                    return None
                digest.update(str((array.dtype.str, array.shape)).encode())
                digest.update(np.ascontiguousarray(array).tobytes())
            tolerance = float(body.interior_tolerance)
            if not np.isfinite(tolerance) or tolerance < 0:
                return None
            digest.update(np.float64(tolerance).tobytes())
            for values in (
                body._distance.GetTolerance(),
                body._distance.GetNoValue(),
                body._distance.GetNoGradient(),
                body._distance.GetNoClosestPoint(),
            ):
                digest.update(np.asarray(values, dtype=np.float64).tobytes())
            digest.update(
                str((id(body), id(body._surface), id(body._distance), id(body._segments))).encode()
            )
            runtime.append((body._distance.GetMTime(),))
        return self.revision, digest.digest(), tuple(runtime)

    def closest_surface(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        distances = np.stack([body.signed_distance(points) for body in self.bodies])
        owners = np.argmin(distances, axis=0)
        closest, normals = np.empty_like(points), np.empty_like(points)
        for index, body in enumerate(self.bodies):
            selected = owners == index
            if np.any(selected):
                closest[selected], normals[selected] = body.closest_surface(points[selected])
        return closest, normals

    def first_intersections(self, starts, ends):
        starts = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
        ends = np.asarray(ends, dtype=np.float64).reshape(-1, 3)
        if starts.shape != ends.shape:
            raise ValueError("Wall segments need matching start and end arrays")
        fraction = np.full(len(starts), np.inf)
        normals = np.zeros_like(starts)
        for body in self.bodies:
            hit, normal = body.first_intersections(starts, ends)
            earlier = hit < fraction
            fraction[earlier], normals[earlier] = hit[earlier], normal[earlier]
        return fraction, normals

    def segments_cross_wall(self, starts, ends):
        """Whether a segment enters solid, even with two fluid endpoints."""
        return self.first_intersections(starts, ends)[0] < 1.0 - 1e-10

    def constrain_motion(
        self, positions, spacing, *, starts=None, coordinate_scale=None, allowance=0.0
    ):
        """Project bounded wall crossings onto fluid, without changing strength.

        Segment queries stop tunnelling through thin walls. Successive local
        projections handle corners and multiple bodies; all corrected points
        and paths are verified against the complete geometry before return, the points
        at their storage precision.
        ``coordinate_scale`` (m) sets the storage-precision margin; by default the
        largest coordinate of ``positions``. A correction may reach a quarter
        spacing plus ``allowance`` (m), the travel of deforming walls over the
        interval.
        """
        original = np.asarray(positions)
        corrected = np.asarray(positions, dtype=np.float64).copy()
        reference = None if starts is None else np.asarray(starts, dtype=np.float64).copy()
        largest = (
            float(np.max(np.abs(corrected), initial=0.0))
            if coordinate_scale is None
            else float(coordinate_scale)
        )
        scale = max(spacing, largest)
        margin = max(4 * self.tolerance, 32 * np.finfo(original.dtype).eps * scale, 1e-7 * spacing)
        for _ in range(12):
            hits = np.full(len(corrected), np.inf)
            if reference is not None:
                hits, normals = self.first_intersections(reference, corrected)
                crossing = np.isfinite(hits)
                if np.any(crossing):
                    contact = reference[crossing] + hits[crossing, None] * (
                        corrected[crossing] - reference[crossing]
                    )
                    normal = normals[crossing]
                    inward = np.einsum("ij,ij->i", corrected[crossing] - contact, normal)
                    corrected[crossing] += np.maximum(margin - inward, 0)[:, None] * normal
                    reference[crossing] = contact + margin * normal
            inside = self.contains(corrected)
            if np.any(inside):
                closest, normal = self.closest_surface(corrected[inside])
                corrected[inside] = closest + margin * normal
                if reference is not None:
                    reference[inside] = corrected[inside]
            maximum = float(np.max(np.linalg.norm(corrected - original, axis=1), initial=0.0))
            if maximum > 0.25 * spacing + allowance:
                raise WallCorrectionTooLargeError(
                    "VPM wall correction exceeds a quarter of particle spacing; "
                    f"maximum={maximum:.6e} m, spacing={spacing:.6e} m. Reduce the time step."
                )
            if not np.any(inside) and not np.any(np.isfinite(hits)):
                result = corrected.astype(original.dtype)
                lost = self.contains(result)
                if np.any(lost):
                    # A point clear of the facet it crossed can lie within the storage rounding
                    # of the next facet of a concave wall: it gets the margin from that one too
                    closest, normal = self.closest_surface(corrected[lost])
                    corrected[lost] = closest + margin * normal
                    if reference is not None:
                        reference[lost] = corrected[lost]
                    continue
                displacement = result.astype(np.float64) - original
                selected = np.any(displacement != 0, axis=1)
                return result, selected, displacement[selected], maximum
        raise RuntimeError("Wall projection did not find fluid support at an intersecting boundary")


_GRID_GEOMETRY_CLASSES = (SolidBoundary, TriangulatedWall)
_GRID_GEOMETRY_METHODS = {
    cls: {
        name: inspect.getattr_static(cls, name)
        for name, value in vars(cls).items()
        if not name.startswith("__")
        and (callable(value) or isinstance(value, (staticmethod, classmethod, property)))
    }
    for cls in _GRID_GEOMETRY_CLASSES
}
