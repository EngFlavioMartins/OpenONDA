"""Velocity of the bound vortex filaments and the kernels that evaluate it.

Kernels take a :class:`~openonda.vpm.vlm.lattice.VLMLattice` for the circulation and topology, and
``geometry`` for the filament positions: the lattice itself or a :class:`StageGeometry`. With
``coupled`` the trailing legs of a panel end at the trailing edge of its strip, where the particle
wake starts; otherwise they run to the far points of the horseshoe.
"""

import warnings

import numpy as np
import scipy.linalg
import taichi as ti

from ..numerics.tensors import stretching_rate
from .lattice import VLMLattice


@ti.data_oriented
class StageGeometry:
    """Filament positions of ``lattice`` at one Runge-Kutta stage; the lattice stays as accepted."""

    def __init__(self, lattice: VLMLattice) -> None:
        shape = (lattice.n_panels, 4)
        self.vortex_point_position = ti.Vector.field(3, lattice.dtype, shape=shape)
        self.panel_corner_position = ti.Vector.field(3, lattice.dtype, shape=shape)


@ti.func
def regularized_segment_velocity_and_gradient(target, pa, pb, circulation, core_radius):
    """Return the velocity at ``target`` of the filament from ``pa`` to ``pb`` and its gradient.

    The velocity is the exact line integral of ``Gamma x r / (4 pi (r^2 + core_radius^2)^1.5)``,
    finite on the filament itself; ``gradient[i, j]`` is ``d velocity[i] / d target[j]``.
    """
    r1 = target - pa
    r2 = target - pb
    segment = pb - pa
    cross = segment.cross(r1)
    radius_sq = core_radius * core_radius
    d1 = ti.sqrt(r1.dot(r1) + radius_sq)
    d2 = ti.sqrt(r2.dot(r2) + radius_sq)
    denominator = cross.dot(cross) + radius_sq * segment.dot(segment)
    velocity = target * 0.0
    gradient = target.outer_product(target) * 0.0
    if denominator > 0.0 and d1 > 0.0 and d2 > 0.0:
        projection = segment.dot(r1 / d1 - r2 / d2)
        factor = circulation / (4.0 * 3.141592653589793)
        velocity = factor * projection * cross / denominator
        projection_gradient = (
            segment / d1
            - r1 * segment.dot(r1) / (d1 * d1 * d1)
            - segment / d2
            + r2 * segment.dot(r2) / (d2 * d2 * d2)
        )
        for column in ti.static(range(3)):
            unit = target * 0.0
            unit[column] = 1.0
            cross_gradient = segment.cross(unit)
            derivative = factor * (
                (projection_gradient[column] * cross + projection * cross_gradient) / denominator
                - projection
                * cross
                * (2.0 * cross.dot(cross_gradient))
                / (denominator * denominator)
            )
            for row in ti.static(range(3)):
                gradient[row, column] = derivative[row]
    return velocity, gradient


@ti.func
def _segment_velocity(target, pa, pb, circulation, core_radius):
    """Return the velocity part of :func:`regularized_segment_velocity_and_gradient`."""
    velocity, _ = regularized_segment_velocity_and_gradient(
        target, pa, pb, circulation, core_radius
    )
    return velocity


@ti.func
def _leg_ends(panel, geometry: ti.template(), lattice: ti.template(), coupled):
    """Return the outer ends of the left and of the right trailing leg of ``panel``.

    With the trailing edge of the strip as the end, the streamwise vorticity along a strip adds up
    to the circulation that its wake carries away.
    """
    left = geometry.vortex_point_position[panel, 0]
    right = geometry.vortex_point_position[panel, 3]
    if coupled == 1:
        trailing_edge = lattice.trailing_edge_index[panel]
        left = geometry.panel_corner_position[trailing_edge, 3]
        right = geometry.panel_corner_position[trailing_edge, 2]
    return left, right


@ti.func
def _panel_velocity_and_gradient(
    target, panel, geometry: ti.template(), lattice: ti.template(), coupled, core_radius
):
    """Return the velocity and gradient of the three legs of one panel at ``target``."""
    circulation = lattice.circulation[panel]
    left, right = _leg_ends(panel, geometry, lattice, coupled)
    bound_left = geometry.vortex_point_position[panel, 1]
    bound_right = geometry.vortex_point_position[panel, 2]
    v1, g1 = regularized_segment_velocity_and_gradient(
        target, left, bound_left, circulation, core_radius
    )
    v2, g2 = regularized_segment_velocity_and_gradient(
        target, bound_left, bound_right, circulation, core_radius
    )
    v3, g3 = regularized_segment_velocity_and_gradient(
        target, bound_right, right, circulation, core_radius
    )
    return v1 + v2 + v3, g1 + g2 + g3


@ti.kernel
def assemble_influence_matrix(lattice: ti.template(), coupled: ti.i32, core_radius: float):
    """Set entry (i, j) to the normal velocity at panel i of a unit circulation on panel j."""
    for i, j in ti.ndrange(lattice.n_panels, lattice.n_panels):
        target = lattice.collocation_point[i]
        left, right = _leg_ends(j, lattice, lattice, coupled)
        bound_left = lattice.vortex_point_position[j, 1]
        bound_right = lattice.vortex_point_position[j, 2]
        velocity = _segment_velocity(target, left, bound_left, 1.0, core_radius)
        velocity += _segment_velocity(target, bound_left, bound_right, 1.0, core_radius)
        velocity += _segment_velocity(target, bound_right, right, 1.0, core_radius)
        lattice.aerodynamic_influence_coefficient[i, j] = velocity.dot(lattice.normal[i])


@ti.kernel
def assemble_right_hand_side(lattice: ti.template()):
    """Set entry i to minus the normal velocity of the incident flow relative to panel i."""
    for i in range(lattice.n_panels):
        incident = lattice.external_velocity[i] - lattice.kinematic_velocity[i]
        lattice.right_hand_side[i] = -lattice.normal[i].dot(incident)


@ti.kernel
def compute_collocation_velocity(lattice: ti.template(), coupled: ti.i32, core_radius: float):
    """Set the fluid velocity at the collocation points: incident flow plus bound filaments."""
    for i in range(lattice.n_panels):
        target = lattice.collocation_point[i]
        induced = target * 0.0
        for j in range(lattice.n_panels):
            value, _ = _panel_velocity_and_gradient(
                target, j, lattice, lattice, coupled, core_radius
            )
            induced += value
        lattice.velocity[i] = lattice.external_velocity[i] + induced


@ti.kernel
def compute_bound_velocity(lattice: ti.template(), coupled: ti.i32, core_radius: float):
    """Set the fluid velocity at the bound midpoints, without the self-induction of the bound leg."""
    for i in range(lattice.n_panels):
        target = lattice.bound_vortex_midpoint[i]
        induced = target * 0.0
        for j in range(lattice.n_panels):
            circulation = lattice.circulation[j]
            left, right = _leg_ends(j, lattice, lattice, coupled)
            bound_left = lattice.vortex_point_position[j, 1]
            bound_right = lattice.vortex_point_position[j, 2]
            value = _segment_velocity(target, left, bound_left, circulation, core_radius)
            if i != j:
                value += _segment_velocity(
                    target, bound_left, bound_right, circulation, core_radius
                )
            value += _segment_velocity(target, bound_right, right, circulation, core_radius)
            induced += value
        lattice.bound_vortex_velocity[i] = lattice.bound_external_velocity[i] + induced


@ti.kernel
def compute_bound_leg_forces(lattice: ti.template(), density: float):
    """Set the Kutta-Joukowski force ``rho Gamma V x l`` of the bound leg of every panel [N]."""
    for i in range(lattice.n_panels):
        leg = lattice.vortex_point_position[i, 2] - lattice.vortex_point_position[i, 1]
        relative = lattice.bound_vortex_velocity[i] - lattice.bound_kinematic_velocity[i]
        lattice.panel_force[i] = density * lattice.circulation[i] * relative.cross(leg)


@ti.kernel
def add_induced_velocity_at_targets(
    target_position: ti.template(),
    target_velocity: ti.template(),
    geometry: ti.template(),
    lattice: ti.template(),
    n_targets: ti.i32,
    coupled: ti.i32,
    core_radius: float,
):
    """Add the bound velocity at the first ``n_targets`` points."""
    for i in range(n_targets):
        induced = target_position[i] * 0.0
        for panel in range(lattice.n_panels):
            value, _ = _panel_velocity_and_gradient(
                target_position[i], panel, geometry, lattice, coupled, core_radius
            )
            induced += value
        target_velocity[i] += induced


@ti.kernel
def add_stage_rates_with_bound_exchange(
    position: ti.template(),
    strength: ti.template(),
    radius: ti.template(),
    velocity: ti.template(),
    rate: ti.template(),
    gradient_out: ti.template(),
    geometry: ti.template(),
    lattice: ti.template(),
    count: ti.i32,
    coupled: ti.i32,
    mode: ti.i32,
    weighted_dt: float,
    has_gradient: ti.template(),
    core_radius: float,
):
    """Add the bound velocity and stretching to the particle stage rates, and their reaction.

    The opposite strength rate of each strip goes to ``bound_exchange_rate`` at its trailing-edge
    panel, in one atomic update per strip: the panels of a strip are contiguous. The field holds
    the rate of one stage, so that small f32 increments are not rounded against the bound vector.
    A diagnostic evaluation passes a zero ``weighted_dt`` and leaves the exchange alone.
    """
    for i in range(count):
        target = position[i]
        induced = ti.Vector.zero(velocity.dtype, 3)
        gradient = ti.Matrix.zero(rate.dtype, 3, 3)
        strip_rate = ti.Vector.zero(rate.dtype, 3)
        core = ti.max(radius[i], core_radius)
        for panel in range(lattice.n_panels):
            value, jacobian = _panel_velocity_and_gradient(
                target, panel, geometry, lattice, coupled, core
            )
            induced += value
            gradient += jacobian
            if weighted_dt != 0.0:
                strip_rate += stretching_rate(jacobian, strength[i], mode)
                if lattice.is_trailing_edge[panel] == 1:
                    for axis in ti.static(range(3)):
                        ti.atomic_add(lattice.bound_exchange_rate[panel][axis], -strip_rate[axis])
                    strip_rate = ti.Vector.zero(rate.dtype, 3)
        velocity[i] += induced
        rate[i] += stretching_rate(gradient, strength[i], mode)
        if ti.static(has_gradient):
            gradient_out[i] += gradient


@ti.kernel
def accumulate_bound_transport(lattice: ti.template(), weighted_dt: float):
    """Add the strip rates of one stage, weighted by its Runge-Kutta weight and the step size."""
    for i in range(lattice.n_panels):
        lattice.transported_bound[i] += weighted_dt * lattice.bound_exchange_rate[i]


@ti.kernel
def initialize_bound_transport(lattice: ti.template()):
    """Start each strip from its circulation times its trailing-edge vector [m^3/s]."""
    for i in range(lattice.n_panels):
        lattice.transported_bound[i] = ti.Vector.zero(lattice.dtype, 3)
        if lattice.is_trailing_edge[i] == 1:
            edge = lattice.panel_corner_position[i, 2] - lattice.panel_corner_position[i, 3]
            lattice.transported_bound[i] = lattice.cumulative_circulation[i] * edge


class CirculationSolver:
    """Solve ``influence @ circulation = right_hand_side`` with SciPy LU factors.

    Factorization costs O(N^3); right-hand sides of an identical matrix reuse
    the factors. A singular system raises before the factors are replaced.
    """

    def __init__(self) -> None:
        self._matrix: np.ndarray | None = None
        self._factors: tuple[np.ndarray, np.ndarray] | None = None

    def solve(self, influence: np.ndarray, right_hand_side: np.ndarray) -> np.ndarray:
        """Return the circulation in m^2/s in the precision of the system.

        Parameters
        ----------
        influence : ndarray, shape (n_panels, n_panels)
            Normal velocity at the collocation points of unit circulations, in 1/m.
        right_hand_side : ndarray, shape (n_panels,)
            Minus the normal velocity of the incident flow in m/s.

        Raises
        ------
        numpy.linalg.LinAlgError
            If the influence matrix is singular or the solution is not finite.
        """
        if self._matrix is None or not np.array_equal(influence, self._matrix):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", scipy.linalg.LinAlgWarning)
                    factors = scipy.linalg.lu_factor(influence)
            except scipy.linalg.LinAlgWarning as error:
                raise np.linalg.LinAlgError("VLM influence matrix is singular") from error
            self._matrix, self._factors = influence, factors
        circulation = scipy.linalg.lu_solve(self._factors, right_hand_side)
        if not np.all(np.isfinite(circulation)):
            raise np.linalg.LinAlgError("VLM circulation solve produced non-finite values")
        return circulation
