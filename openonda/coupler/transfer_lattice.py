"""The transfer lattice: its nodes, blending weights and walls, and the particles spread on it.

The lattice is fixed in body coordinates. It covers the remeshing region, whose particles each
transfer replaces, and shares its spacing with the diffusion grid of the particle solver, so
that particles on nodes stay on nodes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from openonda.core._numba import cacheable_njit as njit
from openonda.core.lattice_box import LatticeBox
from openonda.core.m4_kernel import m4_prime_scalar

from .geometry import SolidBoundary

NEAR_WALL_SPACINGS = 3.0
"""Thickness in particle spacings of the layer of nodes next to a wall whose circulation is
kept apart from that of the outer flow."""

_M4_PRIME_SUPPORT = 2.0
"""Half width in spacings of the M4' kernel."""
_SHELL_REACH = 2
"""Largest distance in nodes per axis over which strength moves out of a wall."""
_ON_NODE = 1.0e-5
"""Distance in spacings within which a particle lies on a node."""
_ON_PLANE = 1.0e-8
"""Distance in spacings within which a node lies on a slip plane."""

WallScatterCorrection = Callable[
    [np.ndarray, np.ndarray, LatticeBox], tuple[np.ndarray, np.ndarray, dict]
]
"""Corrections that move M4' deposits from behind a wall into the fluid, see
:meth:`~openonda.vpm.physics.diffusion.wall.BodyWall.compute_m4_wall_corrections`."""


@dataclass(frozen=True)
class BlendingProfile:
    """Weight of the FVM vorticity as a function of the depth below the transfer surface.

    The weight is zero down to ``start_depth`` and rises with a cosine to one at
    ``end_depth``. A zero ``end_depth`` gives a sharp step at the surface. With a positive
    ``band_weight`` it rises to that value at ``end_depth`` only, keeps it down to
    ``band_depth`` and rises to one over the same distance again.

    Attributes
    ----------
    start_depth, end_depth : float
        Depths in m between which the weight rises.
    band_weight : float
        Weight of the outer band, in [0, 1).
    band_depth : float
        Depth in m at which the outer band ends.
    """

    start_depth: float
    end_depth: float
    band_weight: float = 0.0
    band_depth: float = 0.0

    def weight(self, depth: np.ndarray) -> np.ndarray:
        """Return the weight in [0, 1] at depths in m, which are negative outside the surface."""
        if self.end_depth == 0.0:
            return (depth > 0.0).astype(np.float64)
        rise = self._rise(depth, self.start_depth)
        if self.band_weight == 0.0:
            return rise
        inner_rise = self._rise(depth, self.band_depth)
        return self.band_weight * rise + (1.0 - self.band_weight) * inner_rise

    def _rise(self, depth: np.ndarray, start: float) -> np.ndarray:
        phase = np.clip((depth - start) / (self.end_depth - self.start_depth), 0.0, 1.0)
        return 0.5 * (1.0 - np.cos(np.pi * phase))


def smoothstep(values: np.ndarray, start: float, width: float) -> np.ndarray:
    """Return the smooth rise ``3 s^2 - 2 s^3`` from zero at ``start`` to one ``width`` above."""
    phase = np.clip((values - start) / width, 0.0, 1.0)
    return phase * phase * (3.0 - 2.0 * phase)


def blending_weight(
    positions: np.ndarray,
    region_bounds: np.ndarray,
    profile: BlendingProfile,
    *,
    slip_planes: bool = False,
) -> np.ndarray:
    """Return the blending weight at points, of shape ``(N,)``.

    Parameters
    ----------
    positions : numpy.ndarray
        Points in m, shape ``(N, 3)``.
    region_bounds : numpy.ndarray
        Bounds (xmin, xmax, ymin, ymax, zmin, zmax) in m of the transfer region, whose faces
        are the transfer surface.
    profile : BlendingProfile
        Weight as a function of the depth below the surface.
    slip_planes : bool, default=False
        Whether the z faces are slip planes. The weight does not fall towards them, and is
        zero beyond them.
    """
    axes = 2 if slip_planes else 3
    lower, upper = region_bounds[::2], region_bounds[1::2]
    depth = np.minimum(positions - lower, upper - positions)[:, :axes].min(axis=1)
    weight = profile.weight(depth)
    if slip_planes:
        weight[(positions[:, 2] < lower[2]) | (positions[:, 2] > upper[2])] = 0.0
    return weight


class ShellMoves(NamedTuple):
    """Moves of strength from nodes just inside a wall to nodes in the fluid.

    Attributes
    ----------
    source, receiver : numpy.ndarray
        Flat nodes of each move.
    share : numpy.ndarray
        Fraction of the strength of the source that the move carries.
    """

    source: np.ndarray
    receiver: np.ndarray
    share: np.ndarray


@dataclass(frozen=True, eq=False)
class TransferLattice:
    """Nodes of the transfer lattice with their weights, in body coordinates.

    Arrays hold one entry per node, in C order of the node indices. They are read only.

    Attributes
    ----------
    transfer_region_bounds, remeshing_region_bounds : numpy.ndarray
        Bounds (xmin, xmax, ymin, ymax, zmin, zmax) in m of the region that takes the FVM
        vorticity, and of the one whose particles are remeshed.
    box : LatticeBox
        Origin, spacing and shape of the lattice.
    positions : numpy.ndarray
        Node positions in m, shape ``(n, 3)``.
    slip_planes : tuple[float, float] or None
        Coordinates z in m of the slip planes, ``None`` for a flow in three dimensions.
    blending_weight : numpy.ndarray
        Weight of the FVM vorticity, zero outside the FVM domain.
    in_fvm_domain : numpy.ndarray
        Mask of the nodes inside the bounds of the FVM domain.
    in_solid : numpy.ndarray
        Mask of the nodes inside a wall.
    in_fluid : numpy.ndarray
        Mask of the nodes that can hold a particle: outside the walls and between the slip
        planes.
    in_shell : numpy.ndarray
        Mask of the solid nodes less than one spacing from the wall. Their lattice cubes reach
        into the fluid, so they hold part of the vorticity at the wall.
    fluid_weight : numpy.ndarray
        Fraction of the particle strength that a node keeps: one in the fluid, zero deep in the
        solid and beyond the slip planes, with a smooth fall over the shell.
    near_wall : numpy.ndarray or None
        Mask of the nodes less than ``NEAR_WALL_SPACINGS`` from the wall, or in it; ``None``
        without walls.
    wall_crossing_links : numpy.ndarray or None
        Lattice links that touch the solid or cross a wall, of the lattice shape: bit ``axis``
        is set on the lower node of the link along that axis. ``None`` without walls.
    shell_moves : ShellMoves or None
        Where the strength of the shell nodes goes, ``None`` without walls.
    wall_scatter_correction : callable or None
        Correction of the M4' deposits next to walls, ``None`` without walls.
    """

    transfer_region_bounds: np.ndarray
    remeshing_region_bounds: np.ndarray
    box: LatticeBox
    positions: np.ndarray
    slip_planes: tuple[float, float] | None
    blending_weight: np.ndarray
    in_fvm_domain: np.ndarray
    in_solid: np.ndarray
    in_fluid: np.ndarray
    in_shell: np.ndarray
    fluid_weight: np.ndarray
    near_wall: np.ndarray | None = None
    wall_crossing_links: np.ndarray | None = None
    shell_moves: ShellMoves | None = None
    wall_scatter_correction: WallScatterCorrection | None = None

    @property
    def particle_volume(self) -> float:
        """Volume in m^3 of a particle on a node, that of a lattice cube."""
        return self.box.spacing**3

    def move_shell_strength(self, strength: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Return the node strengths with those of the shell nodes moved into the fluid.

        The other solid nodes lose their strength. Also returns the sums of the strength
        magnitudes that moved, and of the shell nodes without a fluid node in reach.
        """
        if self.shell_moves is None:
            return strength, 0.0, 0.0
        source, receiver, share = self.shell_moves
        moved = strength.copy()
        _add_rows(moved, receiver, share[:, None] * strength[source])
        moved[self.in_solid] = 0.0
        has_receiver = np.zeros(len(strength), dtype=bool)
        has_receiver[source] = True
        magnitude = np.linalg.norm(strength[self.in_shell], axis=1)
        kept = has_receiver[self.in_shell]
        return moved, float(magnitude[kept].sum()), float(magnitude[~kept].sum())


def build_transfer_lattice(
    transfer_region_bounds: np.ndarray,
    fvm_domain_bounds: np.ndarray,
    particle_spacing: float,
    *,
    anchor: np.ndarray,
    remeshing_extension_length: float,
    profile: BlendingProfile,
    slip_planes: bool = False,
    walls: SolidBoundary | None = None,
    wall_scatter_correction: WallScatterCorrection | None = None,
) -> TransferLattice:
    """Build the lattice that covers the remeshing region and the M4' support of its particles.

    Parameters
    ----------
    transfer_region_bounds, fvm_domain_bounds : numpy.ndarray
        Bounds (xmin, xmax, ymin, ymax, zmin, zmax) in m.
    particle_spacing : float
        Node spacing in m.
    anchor : numpy.ndarray
        Position in m that the lattice has a node at.
    remeshing_extension_length : float
        Distance in m by which the remeshing region exceeds the transfer region.
    profile : BlendingProfile
        Blending weight below the transfer surface.
    slip_planes : bool, default=False
        Whether the z faces of the transfer region are slip planes. The remeshing region then
        ends there, and the nodes beyond only hold the M4' support.
    walls : SolidBoundary, optional
        Walls of the FVM domain.
    wall_scatter_correction : callable, optional
        Correction of the M4' deposits next to walls. Needed for particles off the nodes.
    """
    region = transfer_region_bounds
    remeshing_region = region + remeshing_extension_length * np.array([-1.0, 1.0] * 3)
    if slip_planes:
        remeshing_region[4:] = region[4:]
    support = _M4_PRIME_SUPPORT * particle_spacing
    lower, upper = remeshing_region[::2] - support, remeshing_region[1::2] + support
    first = np.floor(_snap_to_integer((lower - anchor) / particle_spacing))
    origin = anchor + first * particle_spacing
    cells = np.ceil(_snap_to_integer((upper - origin) / particle_spacing)).astype(int)
    box = LatticeBox(origin, particle_spacing, tuple((cells + 1).tolist()))
    positions = box.positions(box.indices(np.arange(np.prod(box.shape))))

    in_fvm_domain = _inside_box(positions, fvm_domain_bounds)
    weight = blending_weight(positions, region, profile, slip_planes=slip_planes)
    in_slab = np.ones(len(positions), dtype=bool)
    if slip_planes:
        margin = _ON_PLANE * particle_spacing
        in_slab = (positions[:, 2] >= region[4] - margin) & (positions[:, 2] <= region[5] + margin)
    lattice = TransferLattice(
        transfer_region_bounds=region,
        remeshing_region_bounds=remeshing_region,
        box=box,
        positions=positions,
        slip_planes=(float(region[4]), float(region[5])) if slip_planes else None,
        blending_weight=weight * in_fvm_domain,
        in_fvm_domain=in_fvm_domain,
        in_solid=np.zeros(len(positions), dtype=bool),
        in_fluid=in_slab,
        in_shell=np.zeros(len(positions), dtype=bool),
        fluid_weight=in_slab.astype(np.float64),
    )
    if walls is None:
        return lattice
    return _with_walls(lattice, walls, wall_scatter_correction)


def _snap_to_integer(values: np.ndarray) -> np.ndarray:
    """Return values with those within round-off of an integer set to it."""
    nearest = np.rint(values)
    tolerance = 64.0 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(values))
    return np.where(np.abs(values - nearest) <= tolerance, nearest, values)


def _inside_box(positions: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Return the mask of the points inside bounds, or within round-off of them."""
    tolerance = 64.0 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(bounds))
    return np.all(
        (positions >= bounds[::2] - tolerance[::2]) & (positions <= bounds[1::2] + tolerance[1::2]),
        axis=1,
    )


def _with_walls(
    lattice: TransferLattice,
    walls: SolidBoundary,
    wall_scatter_correction: WallScatterCorrection | None,
) -> TransferLattice:
    """Return the lattice with the masks, links and shell moves of its walls."""
    spacing = lattice.box.spacing
    in_solid = walls.contains(lattice.positions, include_boundary=False)
    distance = walls.signed_distance_near(lattice.positions, NEAR_WALL_SPACINGS * spacing)
    in_fluid = lattice.in_fluid & ~in_solid
    in_shell = lattice.in_fluid & in_solid & (distance > -spacing)
    return replace(
        lattice,
        in_solid=in_solid,
        in_fluid=in_fluid,
        in_shell=in_shell,
        fluid_weight=lattice.fluid_weight * smoothstep(distance, -spacing, spacing),
        near_wall=distance < NEAR_WALL_SPACINGS * spacing,
        wall_crossing_links=_wall_crossing_links(lattice, walls, in_solid, distance),
        shell_moves=_shell_moves(lattice, walls, in_shell, in_fluid & lattice.in_fvm_domain),
        wall_scatter_correction=wall_scatter_correction,
    )


def _wall_crossing_links(
    lattice: TransferLattice, walls: SolidBoundary, in_solid: np.ndarray, distance: np.ndarray
) -> np.ndarray:
    """Return the links that touch the solid or cross a wall, see :class:`TransferLattice`."""
    shape = lattice.box.shape
    nodes = np.arange(len(lattice.positions)).reshape(shape)
    links = np.zeros(len(lattice.positions), dtype=np.uint8)
    # A link of one spacing can cross a wall only if one of its ends is that close to it.
    close = distance <= lattice.box.spacing * (1.0 + _ON_NODE)
    for axis in range(3):
        along = np.moveaxis(nodes, axis, 0)
        lower, upper = along[:-1].ravel(), along[1:].ravel()
        crosses = in_solid[lower] | in_solid[upper]
        query = np.flatnonzero(~crosses & (close[lower] | close[upper]))
        crosses[query] = walls.segments_cross_wall(
            lattice.positions[lower[query]], lattice.positions[upper[query]]
        )
        links[lower[crosses]] |= np.uint8(1 << axis)
    return links.reshape(shape)


def _shell_moves(
    lattice: TransferLattice, walls: SolidBoundary, in_shell: np.ndarray, receives: np.ndarray
) -> ShellMoves:
    """Return the moves of each shell node to the nearest receiving nodes in reach.

    Nodes at the same distance take equal parts, which keeps the symmetries of the wall and
    the lattice. The straight way to a receiver leaves the solid once, so strength never goes
    around a thin edge into another fluid region.
    """
    box, positions = lattice.box, lattice.positions
    reach = np.arange(-_SHELL_REACH, _SHELL_REACH + 1)
    offsets = np.stack(np.meshgrid(reach, reach, reach, indexing="ij"), axis=-1).reshape(-1, 3)
    squared_distance = np.sum(offsets**2, axis=1)
    pending = np.flatnonzero(in_shell)
    moves = [(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0))]
    for value in np.unique(squared_distance):
        candidates = box.indices(pending)[:, None, :] + offsets[squared_distance == value]
        row, column = np.nonzero(box.contains(candidates))
        receiver = box.flat(candidates[row, column])
        row, receiver = row[receives[receiver]], receiver[receives[receiver]]
        reached = ~walls.segments_cross_wall(positions[pending[row]], positions[receiver])
        row, receiver = row[reached], receiver[reached]
        count = np.bincount(row, minlength=len(pending))
        moves.append((pending[row], receiver, 1.0 / count[row]))
        pending = pending[count == 0]
    source, receiver, share = (np.concatenate(columns) for columns in zip(*moves, strict=True))
    order = np.argsort(source, kind="stable")
    return ShellMoves(source[order], receiver[order], share[order])


@njit(cache=True)
def _add_rows(target: np.ndarray, rows: np.ndarray, values: np.ndarray) -> None:
    """Add each row of ``values`` to the row of ``target`` at the same place of ``rows``."""
    for index in range(len(rows)):
        for component in range(3):
            target[rows[index], component] += values[index, component]


@njit(cache=True)
def _scatter_m4_prime(
    coordinates: np.ndarray, vortex_strength: np.ndarray, shape: tuple[int, int, int]
) -> np.ndarray:
    """Return the M4' deposits of particles at fractional node indices, shape ``(*shape, 3)``."""
    deposit = np.zeros((*shape, 3))
    weights = np.empty((3, 4))
    first = np.empty(3, dtype=np.int64)
    for particle in range(len(coordinates)):
        for axis in range(3):
            coordinate = coordinates[particle, axis]
            first[axis] = np.floor(coordinate) - 1
            for offset in range(4):
                weights[axis, offset] = m4_prime_scalar(coordinate - (first[axis] + offset))
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    weight = weights[0, i] * weights[1, j] * weights[2, k]
                    for component in range(3):
                        deposit[first[0] + i, first[1] + j, first[2] + k, component] += (
                            weight * vortex_strength[particle, component]
                        )
    return deposit


def _on_node_tolerance(
    position: np.ndarray, node_position: np.ndarray, spacing: float, dtype: np.dtype
) -> np.ndarray:
    """Return the distance in m within which a stored coordinate next to walls is that of a node.

    Storage round-off must not move a particle off its node, since the M4' kernel would then
    spread it through the wall.
    """
    round_off = 4.0 * np.finfo(dtype).eps * np.maximum(np.abs(position), np.abs(node_position))
    if np.any(round_off >= 0.01 * spacing):
        raise ValueError(
            "The vorticity transfer next to a wall cannot resolve the particle spacing at "
            f"{dtype.name} position precision"
        )
    return np.maximum(_ON_NODE * spacing, round_off)


def scatter_m4_prime_to_lattice(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    lattice: TransferLattice,
    *,
    position_dtype: np.dtype,
) -> np.ndarray:
    """Return the particle strengths on the nodes in m^3/s, zero inside walls.

    A particle on a node gives it its whole strength, the others spread theirs with the M4'
    kernel. Next to walls the deposits behind the wall are moved into the fluid.

    Parameters
    ----------
    position, vortex_strength : numpy.ndarray
        Float64 positions in m and strengths in m^3/s, shape ``(N, 3)``.
    lattice : TransferLattice
        Lattice whose remeshing region holds the particles.
    position_dtype : numpy.dtype
        Precision in which the particle solver stores the positions.

    Raises
    ------
    ValueError
        If a particle lies outside the remeshing region, or off the nodes next to walls
        without a wall correction.
    """
    region = lattice.remeshing_region_bounds
    if np.any(position < region[::2]) or np.any(position > region[1::2]):
        raise ValueError("remeshed particles must lie inside the remeshing region")
    box = lattice.box
    coordinates = box.coordinates(position)
    nearest = np.rint(coordinates).astype(np.int64)
    node_position = box.positions(nearest)
    has_walls = lattice.wall_crossing_links is not None
    tolerance: float | np.ndarray = _ON_NODE * box.spacing
    if has_walls:
        tolerance = _on_node_tolerance(position, node_position, box.spacing, position_dtype)
    on_node = np.all(np.abs(position - node_position) <= tolerance, axis=1)

    strength = np.zeros((len(lattice.positions), 3))
    _add_rows(strength, box.flat(nearest[on_node]), vortex_strength[on_node])
    if not np.all(on_node):
        free_position, free_strength = position[~on_node], vortex_strength[~on_node]
        deposit = _scatter_m4_prime(coordinates[~on_node], free_strength, box.shape)
        strength += deposit.reshape(-1, 3)
        if has_walls:
            if lattice.wall_scatter_correction is None:
                raise ValueError("particles off the nodes next to a wall need a wall correction")
            nodes, values, _ = lattice.wall_scatter_correction(free_position, free_strength, box)
            _add_rows(strength, nodes, values)
    strength[lattice.in_solid] = 0.0
    return strength


__all__ = [
    "NEAR_WALL_SPACINGS",
    "BlendingProfile",
    "ShellMoves",
    "TransferLattice",
    "WallScatterCorrection",
    "blending_weight",
    "build_transfer_lattice",
    "scatter_m4_prime_to_lattice",
    "smoothstep",
]
