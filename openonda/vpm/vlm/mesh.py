"""Mesh generation for the vortex-lattice method: panels, their connections and the far wake legs."""

from collections.abc import Iterator

import numpy as np
import taichi as ti

from .config import VLMMeshConfig
from .geometry import MIRRORED_AXIS, VLM_SMALL_VELOCITY, Aircraft, WingSegment
from .lattice import SegmentBlock, VLMLattice

# Root edges within this fraction of the root chord of the symmetry plane lie on it.
_SYMMETRY_ROOT_TOLERANCE = 1e-6
# Panel areas [m^2] and chords [m] below this value have no direction.
_SMALL_PANEL = 1e-12
# Length of the far trailing legs of the standalone horseshoe, in geometry length units.
TRAILING_LEG_LENGTH = 10000.0


def _check_wing_topology(aircraft: Aircraft) -> None:
    """Reject wings whose strips would be stitched across edges that do not meet."""
    for wing_uid, wing in aircraft.wings.items():
        segments = list(wing.segments.values())
        for lower, upper in zip(segments[:-1], segments[1:], strict=True):
            if lower.n_chordwise_panels != upper.n_chordwise_panels:
                raise ValueError(
                    f"wing {wing_uid!r}: adjacent segments {lower.uid!r} and {upper.uid!r} have "
                    f"n_chordwise_panels {lower.n_chordwise_panels} and "
                    f"{upper.n_chordwise_panels}; their strips meet panel to panel only with "
                    "equal counts"
                )
        if wing.symmetry > 0 and segments:
            root = segments[0].vertex_position
            axis = MIRRORED_AXIS[wing.symmetry]
            chord = float(np.linalg.norm(root["d"] - root["a"]))
            offset = max(abs(float(root["a"][axis])), abs(float(root["d"][axis])))
            if offset > _SYMMETRY_ROOT_TOLERANCE * chord:
                raise ValueError(
                    f"wing {wing_uid!r}: the root edge of segment {segments[0].uid!r} is "
                    f"{offset:.3e} m off the symmetry plane; a mirrored wing must meet its "
                    "image at the root"
                )


def generate_vlm_mesh(aircraft: Aircraft, lattice: VLMLattice, spacing: VLMMeshConfig) -> None:
    """Fill ``lattice`` with the panels of ``aircraft``.

    Parameters
    ----------
    aircraft : Aircraft
        Surface geometry, with as many panels as the lattice.
    lattice : VLMLattice
        Lattice whose geometry, topology, segment blocks and filament core are set.
    spacing : VLMMeshConfig
        Distribution of the panels along the span of every wing segment.

    Raises
    ------
    ValueError
        If adjacent segments have unequal chordwise counts, or a mirrored wing does not start on
        its symmetry plane.
    """
    _check_wing_topology(aircraft)
    blocks: list[SegmentBlock] = []
    parts: list[dict[str, np.ndarray]] = []
    start = 0
    for wing_id, segment_id, segment, mirrored_axis in _segments_and_images(aircraft):
        block = SegmentBlock(
            wing_id=wing_id,
            segment_id=segment_id,
            is_mirrored=mirrored_axis is not None,
            start=start,
            n_chordwise=segment.n_chordwise_panels,
            n_spanwise=segment.n_spanwise_panels,
        )
        blocks.append(block)
        parts.append(_segment_panels(segment, spacing, mirrored_axis))
        start = block.panels.stop
    lattice.segment_blocks = blocks

    np_dtype = lattice.np_dtype
    panels = {
        name: np.concatenate([part[name] for part in parts]).astype(np_dtype) for name in parts[0]
    }
    bound_left, bound_right = panels.pop("bound_left"), panels.pop("bound_right")
    far_leg = TRAILING_LEG_LENGTH * panels.pop("chord_direction")
    panels["vortex_point_position"] = np.stack(
        (bound_left + far_leg, bound_left, bound_right, bound_right + far_leg), axis=1
    )
    # On the extension of a filament the velocity is zero, but |s x r| carries a round-off of
    # eps |s| |r|, which the core has to exceed. At a distance h the core changes the velocity
    # by O(core^2 / h^2) = O(eps).
    bound_span = np.linalg.norm(bound_right.astype(np.float64) - bound_left, axis=1)
    lattice.filament_core_radius = float(np.sqrt(np.finfo(np_dtype).eps) * bound_span.mean())
    for name, values in panels.items():
        getattr(lattice, name).from_numpy(values)
    for name, indices in _topology(blocks, lattice.n_panels).items():
        getattr(lattice, name).from_numpy(indices.astype(np.int32))


def _segments_and_images(
    aircraft: Aircraft,
) -> Iterator[tuple[int, int, WingSegment, int | None]]:
    """Yield wing id, segment id, segment and mirrored coordinate (None for the segment itself)."""
    for wing_id, wing in enumerate(aircraft.wings.values()):
        for segment_id, segment in enumerate(wing.segments.values()):
            yield wing_id, segment_id, segment, None
            if wing.symmetry > 0:
                yield wing_id, segment_id, segment, MIRRORED_AXIS[wing.symmetry]


def _segment_panels(
    segment: WingSegment, spacing: VLMMeshConfig, mirrored_axis: int | None
) -> dict[str, np.ndarray]:
    """Return the panel geometry of one segment, or of its image in the plane of ``mirrored_axis``.

    An image keeps the root-to-tip order of its corners, on which the wake shedding relies, and
    gets a negated normal instead.
    """
    a, b, c, d = (segment.vertex_position[key].copy() for key in "abcd")
    if mirrored_axis is not None:
        for vertex in (a, b, c, d):
            vertex[mirrored_axis] = -vertex[mirrored_axis]
    n_chordwise, n_spanwise = segment.n_chordwise_panels, segment.n_spanwise_panels
    edges = _spanwise_edges(n_spanwise, spacing)
    s_left, s_right = np.repeat(edges[:-1], n_chordwise), np.repeat(edges[1:], n_chordwise)
    chord_index = np.tile(np.arange(n_chordwise), n_spanwise)
    chord_step = 1.0 / n_chordwise
    c_front, c_back = chord_index * chord_step, (chord_index + 1) * chord_step
    c_centre = 0.5 * (c_front + c_back)

    def point(s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Return the bilinear map of the span and chord fractions ``s`` and ``t``."""
        s, t = s[:, None], t[:, None]
        return a + (b - a) * s + (d - a) * t + (a - b + c - d) * s * t

    p, q = point(s_left, c_front), point(s_right, c_front)
    r, s = point(s_right, c_back), point(s_left, c_back)
    area_vector = np.cross(r - p, q - s)
    area = 0.5 * _lengths(area_vector)
    normal = _directions(area_vector, 2.0 * area, area > _SMALL_PANEL, (0.0, 0.0, 1.0))
    chord = 0.5 * (r + s) - 0.5 * (p + q)
    chord_length = _lengths(chord)
    bound_left = point(s_left, c_centre - 0.25 * chord_step)
    bound_right = point(s_right, c_centre - 0.25 * chord_step)
    return {
        "panel_corner_position": np.stack((p, q, r, s), axis=1),
        "bound_left": bound_left,
        "bound_right": bound_right,
        "bound_vortex_midpoint": 0.5 * (bound_left + bound_right),
        "collocation_point": point(0.5 * (s_left + s_right), c_centre + 0.25 * chord_step),
        "normal": normal if mirrored_axis is None else -normal,
        "area": area,
        "chord_direction": _directions(
            chord, chord_length, chord_length > _SMALL_PANEL, (1.0, 0.0, 0.0)
        ),
    }


def _lengths(vectors: np.ndarray) -> np.ndarray:
    """Return the length of each row.

    Backups are tied to the last bit of the normals, and a norm over an axis rounds differently
    from the norm of a single vector.
    """
    return np.array([np.linalg.norm(vector) for vector in vectors])


def _directions(
    vectors: np.ndarray, lengths: np.ndarray, valid: np.ndarray, default: tuple[float, float, float]
) -> np.ndarray:
    """Return ``vectors / lengths`` where ``valid`` and ``default`` elsewhere."""
    directions = np.tile(np.array(default), (len(vectors), 1))
    directions[valid] = vectors[valid] / lengths[valid, None]
    return directions


def _topology(blocks: list[SegmentBlock], n_panels: int) -> dict[str, np.ndarray]:
    """Return the block labels, the panel neighbours and the leading- and trailing-edge flags."""
    labels = {name: np.empty(n_panels, dtype=int) for name in ("wing_id", "segment_id")}
    is_mirrored = np.empty(n_panels, dtype=int)
    trailing_edge_index = np.empty(n_panels, dtype=int)
    neighbors = np.full((n_panels, 4), -1)
    for block in blocks:
        grid = block.grid
        for name, values in labels.items():
            values[block.panels] = getattr(block, name)
        is_mirrored[block.panels] = block.is_mirrored
        trailing_edge_index[block.panels] = np.repeat(grid[:, -1], block.n_chordwise)
        neighbors[grid[1:], 0] = grid[:-1]
        neighbors[grid[:-1], 1] = grid[1:]
        neighbors[grid[:, 1:], 2] = grid[:, :-1]
        neighbors[grid[:, :-1], 3] = grid[:, 1:]
    _stitch_segments(blocks, neighbors)
    return {
        **labels,
        "is_mirrored": is_mirrored,
        "neighbor_indices": neighbors,
        "trailing_edge_index": trailing_edge_index,
        "is_trailing_edge": trailing_edge_index == np.arange(n_panels),
        "is_leading_edge": neighbors[:, 2] == -1,
    }


def _stitch_segments(blocks: list[SegmentBlock], neighbors: np.ndarray) -> None:
    """Connect the segments of each wing half along the span, and mirrored halves at the root.

    Without the connection every segment boundary would shed a wake like a wing tip.
    """
    halves: dict[tuple[int, bool], list[SegmentBlock]] = {}
    for block in blocks:
        halves.setdefault((block.wing_id, block.is_mirrored), []).append(block)
    for (wing_id, is_mirrored), half in halves.items():
        for inner, outer in zip(half[:-1], half[1:], strict=True):
            neighbors[inner.grid[-1], 1] = outer.grid[0]
            neighbors[outer.grid[0], 0] = inner.grid[-1]
        if is_mirrored:
            root, image_root = halves[wing_id, False][0].grid[0], half[0].grid[0]
            neighbors[root, 0] = image_root
            neighbors[image_root, 0] = root


@ti.kernel
def align_far_legs(lattice: ti.template(), leg_length: float):
    """Turn the far trailing legs of every panel along its local relative velocity.

    The legs stay in the panel plane: the component of an inclined stream normal to the panel would
    lift the wake off the wing and with it the downwash that tapers the load at the tips.
    """
    for i in range(lattice.n_panels):
        velocity = lattice.external_velocity[i] - lattice.kinematic_velocity[i]
        speed = velocity.norm()
        direction = ti.Vector([1.0, 0.0, 0.0])
        if speed > VLM_SMALL_VELOCITY:
            direction = velocity / speed
        normal = lattice.normal[i]
        in_plane = direction - direction.dot(normal) * normal
        magnitude = in_plane.norm()
        if magnitude > VLM_SMALL_VELOCITY:
            direction = in_plane / magnitude
        for near, far in ti.static(((1, 0), (2, 3))):
            lattice.vortex_point_position[i, far] = (
                lattice.vortex_point_position[i, near] + direction * leg_length
            )


def _spanwise_edges(n: int, spacing: VLMMeshConfig) -> np.ndarray:
    """Return the ``n + 1`` panel edges of one wing segment as fractions of its span."""
    if spacing.spacing != "geometric" or n < 2 or spacing.ratio < 1.0 + 1e-9:
        return np.linspace(0, 1, n + 1)
    if spacing.region == "both":
        n_first = n // 2
        first = _geometric_edges(n_first, spacing.ratio, start=0.0, width=0.5)
        second = _geometric_edges(n - n_first, spacing.ratio, start=0.5, width=0.5, reverse=True)
        edges = np.concatenate([first, second[1:]])
    else:
        ratio = spacing.ratio if spacing.region == "start" else 1.0 / spacing.ratio
        edges = _geometric_edges(n, ratio, start=0.0, width=1.0)
    # The rounding of the cumulative sum must not move the last edge off the segment end.
    return edges / edges[-1]


def _geometric_edges(
    n: int, ratio: float, *, start: float, width: float, reverse: bool = False
) -> np.ndarray:
    """Return the edges of ``n`` geometric cells whose last is ``ratio`` times as wide as the first."""
    if n < 2:
        return np.linspace(start, start + width, n + 1)
    growth = ratio ** (1.0 / (n - 1))
    widths = np.cumprod(np.concatenate(([1.0], np.full(n - 1, growth))))
    if reverse:
        widths = widths[::-1]
    widths = widths * (width / np.sum(widths))
    return np.cumsum(np.concatenate(([start], widths)))
