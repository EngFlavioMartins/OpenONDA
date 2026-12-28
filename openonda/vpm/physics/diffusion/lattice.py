"""The grid of the DVH and GBD diffusion schemes.

:class:`DiffusionLattice` owns the device grids, their origin and largest extent, and the copies
between the grids and host arrays. ``dvh.py`` and ``gbd.py`` hold the schemes that use it.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import taichi as ti

from openonda.core.lattice_box import LatticeBox
from openonda.core.log_style import StepLog
from openonda.core.profiling import Profiler

from ...runtime.device_fields import TaichiField
from ...runtime.host_transfers import TRANSFER_CHUNK_SIZE, HostTransfers
from .kernels import add_to_nodes, download_nodes, fill_zero, mask_solid, upload_nodes
from .moment_correction import empty_gbd_moment_correction
from .wall import BodyWall, empty_gbd_wall_transfer

_MIN_NODES = 5  # per axis of an active box

# Geometric growth keeps the number of grid allocations and kernel compilations small
_FIRST_HEADROOM = 1.5
_GROWTH_HEADROOM = 2.0


def _padded_nodes(length: float, margin: float, spacing: float) -> int:
    """Return the nodes that span ``length`` with a ``margin`` on both sides, all in m."""
    return max(_MIN_NODES, math.ceil((length + 2 * margin) / spacing) + 1)


class DiffusionLattice:
    """Device grids and lattice origin shared by the DVH and GBD steps.

    Attributes
    ----------
    wall : BodyWall
        Solid nodes and wall links of the lattice.
    slip_slab_bounds : tuple[float, float] or None
        z of the slip planes in m, set by a slip-slab induction.
    core_radius_ratio : float
        Core radius of a regenerated particle in lattice spacings.
    current_grid, other_grid : ti.Field
        Strength in m^3/s of the nodes, and the grid that takes the next stage.
    viscosity_grid : ti.Field
        Effective viscosity in m^2/s of the nodes.
    body_mask_grid, body_link_grid : ti.Field
        One inside the solid; bit ``d`` marks the link along axis ``d`` that crosses a wall.
    last_gbd_diffusion_substeps : int
        Explicit stages of the latest GBD step.
    last_gbd_moment_correction, last_gbd_wall_transfer : dict
        Moment correction and wall transfer of the latest GBD step.
    profiler, logger
        Step profiler and log of the owning solver.
    """

    def __init__(self) -> None:
        self.wall = BodyWall(self)
        self.slip_slab_bounds: tuple[float, float] | None = None
        self.core_radius_ratio: float = 2.5
        self.last_gbd_diffusion_substeps: int = 1
        self.last_gbd_moment_correction = empty_gbd_moment_correction()
        self.last_gbd_wall_transfer = empty_gbd_wall_transfer()
        self.profiler = Profiler(enabled=False)
        self.logger = StepLog.disabled()

        # Lattice of a configured domain: bounds in m, position in m of node 0 and nodes per axis
        self._domain_bounds: np.ndarray | None = None
        self.fixed_origin: np.ndarray | None = None
        self._max_shape: tuple[int, int, int] | None = None

        # One Taichi allocation holds every grid; a larger one replaces it
        self._tree: TaichiField = None
        self._shape: tuple[int, ...] | None = None
        self.current_grid: TaichiField = None
        self.other_grid: TaichiField = None
        self._first_grid: TaichiField = None
        self.viscosity_grid: TaichiField = None
        self.body_mask_grid: TaichiField = None
        self.body_link_grid: TaichiField = None
        self._transfers = HostTransfers()

    def swap_grids(self) -> None:
        """Make the grid of the latest stage the current one."""
        self.current_grid, self.other_grid = self.other_grid, self.current_grid

    def reset_grids(self) -> None:
        """Start a step on the first grid, for which the scatter kernels are compiled."""
        if self.current_grid is not self._first_grid:
            self.swap_grids()

    def configure_domain(
        self, domain_bounds: Sequence[float], spacing: float, padding: float
    ) -> None:
        """Fix the lattice to a domain and allocate its padded extent once.

        Parameters
        ----------
        domain_bounds : sequence of float
            Bounds ``(xmin, xmax, ymin, ymax, zmin, zmax)`` of the particles in m.
        spacing : float
            Node spacing in m.
        padding : float
            Margin of the lattice around the domain, in spacings.
        """
        bounds = np.asarray(domain_bounds, dtype=np.float64)
        margin = padding * spacing
        shape = [
            _padded_nodes(high - low, margin, spacing)
            for low, high in zip(domain_bounds[::2], domain_bounds[1::2], strict=True)
        ]
        origin = [low - margin for low in domain_bounds[::2]]
        slab = self.slip_slab_bounds
        if slab is not None:
            if not np.allclose(bounds[4:], slab, rtol=0.0, atol=1e-7):
                raise ValueError(
                    "slip-slab grid diffusion needs domain_bounds z equal to the slip planes: "
                    f"domain z=({bounds[4]:.6g}, {bounds[5]:.6g}), "
                    f"planes=({slab[0]:.6g}, {slab[1]:.6g})"
                )
            if padding < 3.0:
                raise ValueError("slip-slab grid diffusion requires at least three cells of z halo")
            # Slip planes lie on half nodes, so that a slab one spacing wide holds one layer. The
            # lattice of a coupled run may move the origin down by under one cell; the extra
            # node keeps the full upper halo.
            origin[2] = slab[0] - (math.ceil(padding) + 0.5) * spacing
            shape[2] = math.ceil((slab[1] + margin - origin[2]) / spacing) + 2
        self._max_shape = (shape[0], shape[1], shape[2])
        self._domain_bounds = bounds
        self.fixed_origin = np.array(origin, dtype=np.float32)
        if self._shape != self._max_shape:
            self._allocate(self._max_shape)
            self.logger.section(
                "diffusion grid preallocated", ("shape", "x".join(map(str, self._max_shape)))
            )

    def align_origin(self, anchor: Sequence[float], spacing: float) -> None:
        """Move the origin of a fixed lattice down by under one cell, onto the nodes of another.

        ``anchor`` is the position in m of a node of the transfer lattice of a coupled run. Shared
        nodes spare the interpolation between the two lattices in every coupling interval.
        """
        if self.fixed_origin is None:
            return
        node = np.asarray(anchor, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(node)) or not np.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("grid lattice anchor and spacing must be finite")
        origin = np.asarray(self.fixed_origin, dtype=np.float64)
        self.fixed_origin = (node + np.floor((origin - node) / spacing) * spacing).astype(
            np.float32
        )

    def fit_box(
        self,
        position: np.ndarray,
        spacing: float,
        padding: float,
        *,
        include_halo: bool = False,
        z_range: tuple[float, float] | None = None,
    ) -> LatticeBox:
        """Return the active box around the particles, on grids that hold it.

        Parameters
        ----------
        position : numpy.ndarray
            Particle positions in m, shape (N, 3).
        spacing : float
            Node spacing in m.
        padding : float
            Margin of the box around the particles, in spacings.
        include_halo : bool, default=False
            Cover particles outside a configured domain too. Without it they are left out.
        z_range : tuple[float, float] or None, default=None
            z range in m that a configured lattice has to cover: the slip planes and their halo.
        """
        if self.fixed_origin is None:
            origin, shape = self._free_box(position, spacing, padding)
        else:
            origin, shape = self._domain_box(position, spacing, padding, include_halo, z_range)
        self._ensure_capacity(shape)
        return LatticeBox(origin.astype(np.float32), float(spacing), shape)

    @staticmethod
    def _free_box(
        position: np.ndarray, spacing: float, padding: float
    ) -> tuple[np.ndarray, tuple[int, int, int]]:
        """Return the origin and shape of a box that follows the particles."""
        if not np.isfinite(position).all():
            raise ValueError("Diffusion requires finite particle positions")
        margin = padding * spacing
        low = position.min(axis=0) - margin
        high = position.max(axis=0) + margin
        shape = [
            max(_MIN_NODES, int(np.ceil((high[axis] - low[axis]) / spacing)) + 1)
            for axis in range(3)
        ]
        return low, (shape[0], shape[1], shape[2])

    def _domain_box(
        self,
        position: np.ndarray,
        spacing: float,
        padding: float,
        include_halo: bool,
        z_range: tuple[float, float] | None,
    ) -> tuple[np.ndarray, tuple[int, int, int]]:
        """Return the origin and shape of the box on the nodes of the configured lattice.

        The origin lies a whole number of cells from that of the lattice, so every node keeps its
        position from step to step.
        """
        anchor = np.asarray(self.fixed_origin, dtype=np.float64)
        cap = np.asarray(self._max_shape, dtype=np.int64)
        covered = np.isfinite(position).all(axis=1)
        if not include_halo:
            covered &= np.all(
                (position >= self._domain_bounds[::2]) & (position <= self._domain_bounds[1::2]),
                axis=1,
            )
        points = position[covered]
        if len(points) == 0:
            return anchor, (_MIN_NODES,) * 3

        margin = float(padding) * float(spacing)
        low = points.min(axis=0) - margin
        high = points.max(axis=0) + margin
        if z_range is not None:
            low[2] = min(low[2], z_range[0])
            high[2] = max(high[2], z_range[1])
        first = np.floor((low - anchor) / spacing).astype(np.int64)
        last = np.ceil((high - anchor) / spacing).astype(np.int64)
        first = np.clip(first, 0, np.maximum(cap - _MIN_NODES, 0))
        last = np.clip(last, first + _MIN_NODES - 1, cap - 1)
        origin = anchor + first * spacing
        if z_range is not None:
            top = origin[2] + int(last[2] - first[2]) * spacing
            tolerance = 2.0e-5 * spacing
            if origin[2] > z_range[0] + tolerance or top < z_range[1] - tolerance:
                raise ValueError(
                    "configured GBD z extent cannot retain the slip-plane mirror/diffusion halo "
                    f"[{z_range[0]:.6g}, {z_range[1]:.6g}]; "
                    "increase GBD domain padding or reduce the diffusion interval"
                )
        shape = tuple(int(n) for n in last - first + 1)
        return origin, (shape[0], shape[1], shape[2])

    def _ensure_capacity(self, requested: tuple[int, int, int]) -> None:
        """Allocate larger grids when the box does not fit the present ones."""
        if self._shape is not None and all(
            n <= size for n, size in zip(requested, self._shape, strict=True)
        ):
            return
        if self._shape is None:
            shape = tuple(math.ceil(n * _FIRST_HEADROOM) for n in requested)
        else:
            shape = tuple(
                math.ceil(n * _GROWTH_HEADROOM) if n > size else size
                for n, size in zip(requested, self._shape, strict=True)
            )
        self._allocate(shape)
        self.logger.section(
            "diffusion grid allocation", ("requested shape", requested), ("allocated shape", shape)
        )

    def _allocate(self, shape: tuple[int, ...]) -> None:
        """Replace the grids, releasing the memory of the previous ones."""
        if self._tree is not None:
            ti.sync()
            self._tree.destroy()
        self.wall.uploaded = False
        self._transfers = HostTransfers()
        self.current_grid = ti.Vector.field(3, dtype=ti.f32)
        self.other_grid = ti.Vector.field(3, dtype=ti.f32)
        self._first_grid = self.current_grid
        self.body_mask_grid = ti.field(dtype=ti.i32)
        self.body_link_grid = ti.field(dtype=ti.i32)
        self.viscosity_grid = ti.field(dtype=ti.f32)
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, shape).place(
            self.current_grid,
            self.other_grid,
            self.body_mask_grid,
            self.body_link_grid,
            self.viscosity_grid,
        )
        self._tree = builder.finalize()
        self._shape = shape

    def clear(self, grid: TaichiField, box: LatticeBox) -> None:
        """Set a strength grid to zero in the active box."""
        fill_zero(grid, *box.shape)

    def clear_solid(self, box: LatticeBox) -> None:
        """Set the strength of the nodes inside the solid to zero."""
        if self.wall.active:
            mask_solid(self.current_grid, self.body_mask_grid, *box.shape)

    def upload(self, grid: TaichiField, values: np.ndarray, *, skip_zeros: bool = False) -> None:
        """Write a host array of shape ``(nx, ny, nz)`` or ``(nx, ny, nz, 3)`` into a grid.

        ``skip_zeros`` leaves out the chunks without a nonzero value, for a grid that is
        zero already.
        """
        nodes = values.reshape(-1, *values.shape[3:])
        for start in range(0, len(nodes), TRANSFER_CHUNK_SIZE):
            chunk = nodes[start : start + TRANSFER_CHUNK_SIZE]
            if skip_zeros and not np.any(chunk):
                continue
            buffer = self._transfers.buffer(grid, "upload")
            buffer[: len(chunk)] = chunk
            upload_nodes(buffer, grid, start, len(chunk), *values.shape[1:3], values.ndim == 4)
            ti.sync()

    def download(self, grid: TaichiField, box: LatticeBox) -> np.ndarray:
        """Return the active box of a strength grid as an array of shape ``(nx, ny, nz, 3)``."""
        values = np.empty((math.prod(box.shape), 3), dtype=np.float32)
        buffer = self._transfers.buffer(grid, "download")
        for start in range(0, len(values), TRANSFER_CHUNK_SIZE):
            count = min(TRANSFER_CHUNK_SIZE, len(values) - start)
            download_nodes(grid, buffer, start, count, *box.shape[1:])
            ti.sync()
            values[start : start + count] = buffer[:count]
        return values.reshape(*box.shape, 3)

    def add_to_current(self, nodes: np.ndarray, values: np.ndarray, box: LatticeBox) -> None:
        """Add strengths in m^3/s, shape (n, 3), to flat nodes, which can repeat."""
        nodes, place = np.unique(nodes, return_inverse=True)
        sums = np.empty((len(nodes), 3), dtype=np.float32)
        for component in range(3):
            sums[:, component] = np.bincount(place, values[:, component], minlength=len(nodes))
        # Device drivers keep a buffer for every array shape, so all chunks have the same one
        node_chunk = np.empty(TRANSFER_CHUNK_SIZE, dtype=np.int32)
        value_chunk = np.empty((TRANSFER_CHUNK_SIZE, 3), dtype=np.float32)
        for start in range(0, len(nodes), TRANSFER_CHUNK_SIZE):
            count = min(TRANSFER_CHUNK_SIZE, len(nodes) - start)
            node_chunk[:count] = nodes[start : start + count]
            value_chunk[:count] = sums[start : start + count]
            add_to_nodes(self.current_grid, node_chunk, value_chunk, count, *box.shape[1:])
            ti.sync()
