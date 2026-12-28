"""Panel lattice of the vortex-lattice method: geometry, circulation, loads and the shed wake row."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
import taichi as ti


@dataclass(frozen=True)
class SegmentBlock:
    """Contiguous panels of one wing segment or of its mirror image.

    The panels are numbered strip after strip along the span, and from the leading to the trailing
    edge within a strip.
    """

    wing_id: int
    segment_id: int
    is_mirrored: bool
    start: int
    n_chordwise: int
    n_spanwise: int

    @property
    def panels(self) -> slice:
        """Panel range of the block."""
        return slice(self.start, self.start + self.n_chordwise * self.n_spanwise)

    @property
    def grid(self) -> np.ndarray:
        """Panel indices, shape ``(n_spanwise, n_chordwise)``."""
        return np.arange(self.panels.start, self.panels.stop).reshape(
            self.n_spanwise, self.n_chordwise
        )


@ti.data_oriented
class VLMLattice:
    """Taichi fields of a lattice of horseshoe vortices, one entry per panel.

    The corners of a panel are ordered P, Q, R, S: P-Q is its upstream and S-R its downstream edge,
    with P and S on the left. Its vortex points are the far end of the left trailing leg, the left
    and the right end of the bound leg at a quarter of the panel chord, and the far end of the right
    trailing leg. Velocities are in m/s, forces in N and circulations in m^2/s.

    Parameters
    ----------
    n_panels : int
        Number of panels.
    dtype : taichi dtype, default=ti.f32
        Precision of the floating-point fields.

    Attributes
    ----------
    filament_core_radius : float
        Regularization length of the bound filaments in m, set by the mesh generator.
    segment_blocks : list[SegmentBlock]
        Panels of every segment and mirrored half in lattice order, set by the mesh generator.
    reference_speed : float
        Speed in m/s that normalizes the pressure coefficients of the last load evaluation.
    force_density : float or None
        Fluid density in kg/m^3 of the last load evaluation; None before the first.

    Raises
    ------
    RuntimeError
        If Taichi is not initialized: its fields take the precision and backend of ``ti.init``.
    """

    def __init__(self, n_panels: int, dtype: ti.DataType = ti.f32) -> None:
        if ti.lang.impl.get_runtime().prog is None:
            raise RuntimeError(
                "The VLM lattice needs an initialized Taichi runtime; construct the VPM solver first"
            )
        self.n_panels = int(n_panels)
        self.dtype = dtype
        self.np_dtype = np.float32 if dtype == ti.f32 else np.float64
        self.filament_core_radius = 0.0
        self.segment_blocks: list[SegmentBlock] = []
        self.reference_speed = 1.0
        self.force_density: float | None = None

        n = self.n_panels
        # Geometry [m]
        self.panel_corner_position = ti.Vector.field(3, dtype, shape=(n, 4))
        self.vortex_point_position = ti.Vector.field(3, dtype, shape=(n, 4))
        # Three quarters of the panel chord, where the normal velocity vanishes
        self.collocation_point = ti.Vector.field(3, dtype, shape=n)
        self.bound_vortex_midpoint = ti.Vector.field(3, dtype, shape=n)
        self.normal = ti.Vector.field(3, dtype, shape=n)
        self.area = ti.field(dtype, shape=n)

        # Topology; the neighbours are left, right, upstream and downstream, -1 at an edge
        self.wing_id = ti.field(ti.i32, shape=n)
        self.segment_id = ti.field(ti.i32, shape=n)
        self.group_id = ti.field(ti.i32, shape=n)
        self.is_mirrored = ti.field(ti.i32, shape=n)
        self.is_leading_edge = ti.field(ti.i32, shape=n)
        self.is_trailing_edge = ti.field(ti.i32, shape=n)
        self.neighbor_indices = ti.field(ti.i32, shape=(n, 4))
        # Trailing-edge panel of the chordwise strip that holds the panel
        self.trailing_edge_index = ti.field(ti.i32, shape=n)

        # Horseshoe circulation, and its sum from the leading edge to the panel
        self.circulation = ti.field(dtype, shape=n)
        self.circulation_old = ti.field(dtype, shape=n)
        self.cumulative_circulation = ti.field(dtype, shape=n)
        self.cumulative_circulation_old = ti.field(dtype, shape=n)
        # Normal velocity [1/m] at panel i of a unit circulation on panel j
        self.aerodynamic_influence_coefficient = ti.field(dtype, shape=(n, n))
        self.right_hand_side = ti.field(dtype, shape=n)

        # Fluid, body and incident velocity at the collocation points and at the bound midpoints
        self.velocity = ti.Vector.field(3, dtype, shape=n)
        self.kinematic_velocity = ti.Vector.field(3, dtype, shape=n)
        self.relative_velocity = ti.Vector.field(3, dtype, shape=n)
        self.external_velocity = ti.Vector.field(3, dtype, shape=n)
        self.bound_vortex_velocity = ti.Vector.field(3, dtype, shape=n)
        self.bound_kinematic_velocity = ti.Vector.field(3, dtype, shape=n)
        self.bound_relative_velocity = ti.Vector.field(3, dtype, shape=n)
        self.bound_external_velocity = ti.Vector.field(3, dtype, shape=n)

        # Loads; the moment correction [N m] is that of the unsteady pressure about the bound
        # midpoint, where the Kutta-Joukowski force acts
        self.panel_force = ti.Vector.field(3, dtype, shape=n)
        self.unsteady_panel_force = ti.Vector.field(3, dtype, shape=n)
        self.unsteady_pressure_jump_coefficient = ti.field(dtype, shape=n)
        self.panel_moment_correction = ti.Vector.field(3, dtype, shape=n)

        # Bound vector strength [m^3/s] of every strip carried through a particle step
        self.transported_bound = ti.Vector.field(3, dtype, shape=n)
        self.bound_exchange_rate = ti.Vector.field(3, dtype, shape=n)

        # Near-wake row: from the left and right trailing-edge corner to the old edge convected
        # with the fluid, and the fluid velocity at those corners
        self.wake_offset = ti.Vector.field(3, dtype, shape=(n, 2))
        self.trailing_edge_velocity = ti.Vector.field(3, dtype, shape=(n, 2))

        # Particles shed in one step: two trailing and one transverse element per strip
        capacity = 3 * n
        self.n_wake_particles = ti.field(ti.i32, shape=())
        self.wake_position = ti.Vector.field(3, dtype, shape=capacity)
        self.wake_velocity = ti.Vector.field(3, dtype, shape=capacity)
        self.wake_vortex_strength = ti.Vector.field(3, dtype, shape=capacity)
        self.wake_core_radius = ti.field(dtype, shape=capacity)
        self.wake_volume = ti.field(dtype, shape=capacity)
        self.wake_group_id = ti.field(ti.i32, shape=capacity)

    def upload(self, field: ti.Field, values: ArrayLike) -> None:
        """Write host ``values``, or one value for all panels, in the precision of the lattice."""
        components = (3,) if isinstance(field, ti.MatrixField) else ()
        values = np.broadcast_to(values, field.shape + components)
        field.from_numpy(np.ascontiguousarray(values, dtype=self.np_dtype))

    @ti.kernel
    def save_old_circulation(self):
        """Keep the circulation of the last solve for the unsteady loads."""
        for i in range(self.n_panels):
            self.circulation_old[i] = self.circulation[i]
            self.cumulative_circulation_old[i] = self.cumulative_circulation[i]
