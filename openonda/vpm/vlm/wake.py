"""Near-wake row of the vortex lattice: its particles and their share in the circulation solve.

Every step sheds one row behind the trailing edge. Each strip owns the trailing element on its left
side and a transverse element along the far edge of the row; a tip also has the element on its
right. The row spans from the trailing edge to its previous position, convected with the fluid.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import taichi as ti

if TYPE_CHECKING:
    from ..particles.container import Particles
    from ..physics.engine import PhysicsEngine
    from .lattice import VLMLattice
    from .solver import VLMSolver

# Span [m] and length [m] below which a strip sheds nothing.
_SMALL_ROW = 1e-12


@ti.func
def _append_wake_particle(
    lattice: ti.template(), position, velocity, strength, radius, volume, group
):
    """Store one particle; the count keeps running when the buffer is full, for the caller to check."""
    index = ti.atomic_add(lattice.n_wake_particles[None], 1)
    if index < lattice.wake_position.shape[0]:
        lattice.wake_position[index] = position
        lattice.wake_velocity[index] = velocity
        lattice.wake_vortex_strength[index] = strength
        lattice.wake_core_radius[index] = radius
        lattice.wake_volume[index] = volume
        lattice.wake_group_id[index] = group


@ti.kernel
def _shed_row(lattice: ti.template(), core_overlap: float, cancellation_tolerance: float):
    """Turn the near-wake row into particles at the midpoints of its trailing and far edges.

    Adjacent strips share one trailing element with the difference of their circulations. At the
    root of a mirrored wing both halves run from root to tip, so there the circulations add up; a
    sum within ``cancellation_tolerance`` of the parts is round-off and sheds nothing.
    """
    for i in range(lattice.n_panels):
        if lattice.is_trailing_edge[i] == 1:
            gamma = lattice.cumulative_circulation[i]
            left, right = lattice.panel_corner_position[i, 3], lattice.panel_corner_position[i, 2]
            dl, dr = lattice.wake_offset[i, 0], lattice.wake_offset[i, 1]
            ul, ur = lattice.trailing_edge_velocity[i, 0], lattice.trailing_edge_velocity[i, 1]
            span = (right - left).norm()
            length = 0.5 * (dl.norm() + dr.norm())
            if span > _SMALL_ROW and length > _SMALL_ROW:
                group = lattice.group_id[i]
                volume = 3.141592653589793 * (span / 2) ** 2 * length
                left_index = lattice.neighbor_indices[i, 0]
                delta_left = gamma
                threshold = 0.0
                owns_left = 1
                if left_index != -1:
                    gamma_left = lattice.cumulative_circulation[left_index]
                    if lattice.is_mirrored[i] != lattice.is_mirrored[left_index]:
                        delta_left += gamma_left
                        threshold = cancellation_tolerance * (ti.abs(gamma) + ti.abs(gamma_left))
                        owns_left = ti.cast(i < left_index, ti.i32)
                    else:
                        delta_left -= gamma_left
                if owns_left == 1 and ti.abs(delta_left) > threshold:
                    radius = core_overlap * ti.max(dl.norm(), span)
                    _append_wake_particle(
                        lattice, left + 0.5 * dl, ul, -delta_left * dl, radius, volume, group
                    )
                if lattice.neighbor_indices[i, 1] == -1 and gamma != 0.0:
                    radius = core_overlap * ti.max(dr.norm(), span)
                    _append_wake_particle(
                        lattice, right + 0.5 * dr, ur, gamma * dr, radius, volume, group
                    )
                far_left, far_right = left + dl, right + dr
                strength = lattice.transported_bound[i] - gamma * (far_right - far_left)
                if strength.norm() > 0.0:
                    radius = core_overlap * ti.max(length, span)
                    midpoint = 0.5 * (far_left + far_right)
                    velocity = 0.5 * (ul + ur)
                    _append_wake_particle(
                        lattice, midpoint, velocity, strength, radius, volume, group
                    )


def compute_cumulative_circulation(lattice: "VLMLattice") -> None:
    """Sum the circulation of every strip from its leading edge to each panel."""
    circulation = lattice.circulation.to_numpy()
    cumulative = np.empty(lattice.n_panels)
    for block in lattice.segment_blocks:
        cumulative[block.panels] = np.cumsum(circulation[block.grid], axis=1).ravel()
    lattice.upload(lattice.cumulative_circulation, cumulative)


def prepare_near_wake(
    vlm: "VLMSolver", time_step_size: float, physics: "PhysicsEngine", particles: "Particles"
) -> None:
    """Set the near-wake row from the previous trailing edge convected over ``time_step_size`` (s)."""
    lattice = vlm.lattice
    strips = np.flatnonzero(lattice.is_trailing_edge.to_numpy())
    edge = lattice.panel_corner_position.to_numpy()[strips][:, [3, 2]]
    old_edge = edge if vlm.previous_corners is None else vlm.previous_corners[strips][:, [3, 2]]
    fluid = physics.compute_target_velocity(
        particles, edge.reshape(-1, 3), include_freestream=True
    ).reshape(-1, 2, 3)
    offset = lattice.wake_offset.to_numpy()
    velocity = lattice.trailing_edge_velocity.to_numpy()
    offset[strips] = old_edge - edge + fluid * time_step_size
    velocity[strips] = fluid
    lattice.upload(lattice.wake_offset, offset)
    lattice.upload(lattice.trailing_edge_velocity, velocity)


def shed_wake_particles(vlm: "VLMSolver") -> int:
    """Fill the wake buffer of the lattice with the particles of the row and return their number."""
    lattice = vlm.lattice
    lattice.n_wake_particles[None] = 0
    compute_cumulative_circulation(lattice)
    _shed_row(lattice, vlm.config.wake_core_overlap, 32.0 * np.finfo(lattice.np_dtype).eps)
    count = lattice.n_wake_particles[None]
    capacity = lattice.wake_position.shape[0]
    if count > capacity:
        raise RuntimeError(f"VLM wake buffer overflow: {count} particles exceed {capacity}")
    return count


@dataclass(frozen=True)
class _RowElement:
    """Particle of the near-wake row whose strength is linear in the strip circulations.

    ``coefficients`` holds one vector in m per strip, and ``constant`` the strength in m^3/s that
    does not depend on the new circulation.
    """

    position: np.ndarray
    core_radius: float
    coefficients: np.ndarray
    constant: np.ndarray


def _strip_index(lattice: "VLMLattice", strips: np.ndarray) -> np.ndarray:
    """Return for every panel the position of its strip in ``strips``, the trailing-edge panels."""
    return np.searchsorted(strips, lattice.trailing_edge_index.to_numpy())


def _row_elements(
    vlm: "VLMSolver", strips: np.ndarray, strip_index: np.ndarray
) -> list[_RowElement]:
    """Return the particles that :func:`_shed_row` will shed, before the circulation is known."""
    lattice = vlm.lattice
    corners = lattice.panel_corner_position.to_numpy()
    offsets = lattice.wake_offset.to_numpy()
    old_bound = lattice.transported_bound.to_numpy()
    neighbors = lattice.neighbor_indices.to_numpy()
    mirrored = lattice.is_mirrored.to_numpy()
    overlap = vlm.config.wake_core_overlap
    elements: list[_RowElement] = []
    for strip, panel in enumerate(strips):
        left, right = corners[panel, 3], corners[panel, 2]
        dl, dr = offsets[panel]
        span, left_length, right_length = (np.linalg.norm(v) for v in (right - left, dl, dr))
        length = 0.5 * (left_length + right_length)
        if span <= _SMALL_ROW or length <= _SMALL_ROW:
            continue
        left_index, right_index = neighbors[panel, :2]
        shared_root = left_index != -1 and mirrored[panel] != mirrored[left_index]
        if not shared_root or panel < left_index:
            coefficients = np.zeros((len(strips), 3))
            coefficients[strip] -= dl
            if left_index != -1:
                coefficients[strip_index[left_index]] += -dl if shared_root else dl
            radius = float(overlap * max(left_length, span))
            elements.append(_RowElement(left + 0.5 * dl, radius, coefficients, np.zeros(3)))
        if right_index == -1:
            coefficients = np.zeros((len(strips), 3))
            coefficients[strip] = dr
            radius = float(overlap * max(right_length, span))
            elements.append(_RowElement(right + 0.5 * dr, radius, coefficients, np.zeros(3)))
        far_left, far_right = left + dl, right + dr
        coefficients = np.zeros((len(strips), 3))
        coefficients[strip] = far_left - far_right
        radius = float(overlap * max(length, span))
        midpoint = 0.5 * (far_left + far_right)
        elements.append(_RowElement(midpoint, radius, coefficients, old_bound[panel]))
    return elements


def near_wake_influence(vlm: "VLMSolver") -> tuple[np.ndarray, np.ndarray]:
    """Return the share of the new wake row in the circulation system.

    Returns
    -------
    matrix : ndarray, shape (n_panels, n_panels)
        Normal velocity in 1/m at each collocation point for unit panel circulations.
    velocity : ndarray, shape (n_panels,)
        Normal velocity in m/s of the bound strength that the row inherits.
    """
    lattice = vlm.lattice
    strips = np.flatnonzero(lattice.is_trailing_edge.to_numpy())
    strip_index = _strip_index(lattice, strips)
    points, normals = lattice.collocation_point.to_numpy(), lattice.normal.to_numpy()
    matrix = np.zeros((lattice.n_panels, len(strips)))
    velocity = np.zeros(lattice.n_panels)

    def normal_velocity(element: _RowElement, strength: np.ndarray) -> np.ndarray:
        """Return the normal velocity at the collocation points of a particle of ``strength``."""
        radius = element.core_radius
        displacement = points - element.position
        induced = vlm.wake_kernel.velocity_pair(displacement, strength, radius, radius)
        return np.einsum("ij,ij->i", induced, normals)

    for element in _row_elements(vlm, strips, strip_index):
        for strip in np.flatnonzero(np.any(element.coefficients != 0, axis=1)):
            matrix[:, strip] += normal_velocity(element, element.coefficients[strip])
        if np.any(element.constant):
            velocity += normal_velocity(element, element.constant)
    return matrix[:, strip_index], velocity
