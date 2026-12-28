"""Loads of the vortex lattice: Kutta-Joukowski forces, unsteady pressure and their integrals."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
import taichi as ti

from openonda.core.kinematics import RigidMotion

from .filament import compute_bound_leg_forces, compute_bound_velocity, compute_collocation_velocity
from .wake import compute_cumulative_circulation

if TYPE_CHECKING:
    from .solver import VLMSolver

# Speeds [m/s] and dynamic pressures [Pa] below this value do not normalize a load.
_SMALL_REFERENCE = 1e-10


@ti.func
def _triangle_load(a, b, c, pressure, reference):
    """Return the pressure force on an oriented triangle and its moment about ``reference``."""
    force = 0.5 * pressure * (b - a).cross(c - a)
    moment = ((a + b + c) / 3.0 - reference).cross(force)
    return force, moment


@ti.kernel
def add_unsteady_pressure_loads(
    lattice: ti.template(), density_over_dt: float, inverse_dynamic_pressure: float
):
    """Add the load of ``rho d(potential jump)/dt``, constant on either side of the bound leg.

    The fore part of a panel carries the cumulative circulation of the panels upstream, the aft part
    also that of the panel itself. Oriented triangles and signed circulations serve both halves of
    a mirrored surface.
    """
    for i in range(lattice.n_panels):
        a, b = lattice.vortex_point_position[i, 1], lattice.vortex_point_position[i, 2]
        p, q = lattice.panel_corner_position[i, 0], lattice.panel_corner_position[i, 1]
        r, s = lattice.panel_corner_position[i, 2], lattice.panel_corner_position[i, 3]
        reference = 0.5 * (a + b)
        aft = density_over_dt * (
            lattice.cumulative_circulation[i] - lattice.cumulative_circulation_old[i]
        )
        fore = aft - density_over_dt * (lattice.circulation[i] - lattice.circulation_old[i])
        f1, m1 = _triangle_load(p, a, b, fore, reference)
        f2, m2 = _triangle_load(p, b, q, fore, reference)
        f3, m3 = _triangle_load(a, s, r, aft, reference)
        f4, m4 = _triangle_load(a, r, b, aft, reference)
        force = f1 + f2 + f3 + f4
        lattice.unsteady_panel_force[i] = force
        lattice.panel_moment_correction[i] = m1 + m2 + m3 + m4
        lattice.panel_force[i] += force
        area_vector = 0.5 * (r - p).cross(q - s)
        area_squared = area_vector.dot(area_vector)
        lattice.unsteady_pressure_jump_coefficient[i] = 0.0
        if area_squared > 0.0:
            lattice.unsteady_pressure_jump_coefficient[i] = (
                force.dot(area_vector) / area_squared * inverse_dynamic_pressure
            )


def lift_direction(reference_direction: np.ndarray) -> np.ndarray:
    """Return the unit wind-axis lift direction for the unit ``reference_direction``.

    It is the vertical (z) direction with its component along the reference
    direction removed; a reference direction along z leaves the vertical itself.
    """
    vertical = np.array([0.0, 0.0, 1.0])
    direction = vertical - np.dot(vertical, reference_direction) * reference_direction
    magnitude = np.linalg.norm(direction)
    return direction / magnitude if magnitude > 1e-10 else vertical


def resolve_reference_velocity(
    vlm: "VLMSolver",
    explicit: np.ndarray | None = None,
    background: np.ndarray | None = None,
) -> np.ndarray:
    """Return the velocity in m/s of the flow relative to the surfaces.

    Force coefficients and wind axes refer to it. In order, it is ``explicit``;
    the freestream declared in the VLM configuration; ``background``, the flow
    velocity of the caller, when it is not zero; and otherwise the flow minus
    the representative velocity of the moving surfaces. Without ``background``
    the flow is the mean velocity at the collocation points; with it, the
    surfaces' velocity is subtracted from zero.

    Raises
    ------
    ValueError
        If nothing is declared and the surfaces do not move relative to a
        still flow, so that the reference velocity is zero.
    """
    if explicit is not None:
        return np.asarray(explicit, dtype=float)
    for velocity in (vlm.config.freestream_velocity, background):
        if velocity is not None and np.linalg.norm(velocity) > _SMALL_REFERENCE:
            return np.array(velocity)
    resolved = -vlm.representative_surface_velocity()
    if background is None:
        resolved += np.mean(vlm.lattice.external_velocity.to_numpy(), axis=0)
    if np.linalg.norm(resolved) <= _SMALL_REFERENCE:
        raise ValueError(
            "The VLM reference velocity is zero: no reference velocity was given, "
            "VLMConfig.freestream_velocity is not set, and the surfaces do not move "
            "relative to a still flow. Set VLMConfig.freestream_velocity or pass a reference velocity."
        )
    return resolved


def panel_kinematic_velocity(
    motion: RigidMotion, rotation_centre: np.ndarray, time: float, points: np.ndarray
) -> np.ndarray:
    """Return the rigid-body velocity ``V + Omega x (x - c)`` in m/s at ``points``."""
    rotation = np.cross(motion.get_angular_velocity(time), points - rotation_centre)
    return motion.get_velocity(time) + rotation


def compute_postprocess(
    vlm: "VLMSolver",
    external_velocity: ArrayLike,
    reference_velocity: ArrayLike,
    density: float,
    time_step_size: float | None = None,
    coupled: bool = False,
    bound_external_velocity: ArrayLike | None = None,
) -> None:
    """Compute the velocities and the panel loads of a solved lattice.

    Parameters
    ----------
    vlm : VLMSolver
        Solver whose lattice fields are updated.
    external_velocity : array_like, shape (3,) or (n_panels, 3)
        Incident velocity in m/s at the collocation points.
    reference_velocity : ndarray, shape (3,)
        Velocity in m/s whose magnitude normalizes the pressure coefficients.
    density : float
        Fluid density in kg/m^3.
    time_step_size : float or None
        Time in s since the previous circulation; the unsteady pressure needs it.
    coupled : bool, default=False
        End the trailing legs at the trailing edge, where the particle wake starts.
    bound_external_velocity : array_like, shape (3,) or (n_panels, 3), or None
        Incident velocity in m/s at the bound midpoints; None takes ``external_velocity``.

    Raises
    ------
    ValueError
        If the unsteady pressure is configured without a positive ``time_step_size``.
    """
    unsteady = vlm.config.force.unsteady
    if unsteady and not (time_step_size and np.isfinite(time_step_size) and time_step_size > 0.0):
        raise ValueError("Unsteady VLM pressure requires a finite positive time_step_size")
    lattice = vlm.lattice
    core_radius = lattice.filament_core_radius
    reference_speed = float(np.linalg.norm(reference_velocity))
    if reference_speed < _SMALL_REFERENCE:
        reference_speed = 1.0
    lattice.force_density = float(density)
    lattice.reference_speed = reference_speed
    compute_cumulative_circulation(lattice)

    lattice.upload(lattice.external_velocity, external_velocity)
    compute_collocation_velocity(lattice, int(coupled), core_radius)
    lattice.upload(
        lattice.relative_velocity,
        lattice.velocity.to_numpy() - lattice.kinematic_velocity.to_numpy(),
    )

    if bound_external_velocity is None:
        bound_external_velocity = external_velocity
    lattice.upload(lattice.bound_external_velocity, bound_external_velocity)
    points = lattice.bound_vortex_midpoint.to_numpy()
    kinematic_velocity = np.zeros_like(points)
    for name, motion in vlm.motions.items():
        panels = vlm.surface_panels[name]
        kinematic_velocity[panels] = panel_kinematic_velocity(
            motion, vlm.surface_rotation_centre(name), vlm.current_time, points[panels]
        )
    lattice.upload(lattice.bound_kinematic_velocity, kinematic_velocity)
    compute_bound_velocity(lattice, int(coupled), core_radius)
    lattice.upload(
        lattice.bound_relative_velocity,
        lattice.bound_vortex_velocity.to_numpy() - kinematic_velocity,
    )

    compute_bound_leg_forces(lattice, density)
    if unsteady:
        add_unsteady_pressure_loads(
            lattice, density / time_step_size, 2.0 / (density * reference_speed**2)
        )
    else:
        lattice.unsteady_panel_force.fill(0.0)
        lattice.panel_moment_correction.fill(0.0)
        lattice.unsteady_pressure_jump_coefficient.fill(0.0)


def _wind_axis_loads(force: np.ndarray, direction: np.ndarray) -> tuple[float, float, float]:
    """Return the lift, drag and side force [N] for the unit reference ``direction``."""
    lift_axis = lift_direction(direction)
    side_axis = np.cross(direction, lift_axis)
    return float(force @ lift_axis), float(force @ direction), float(force @ side_axis)


def _moment_reference_point(vlm: "VLMSolver") -> np.ndarray:
    """Return the moment reference in m: the lattice centroid, which follows a single surface."""
    centroid = vlm.placed_centroid
    if len(vlm.surfaces) > 1:
        return centroid
    pose = next(iter(vlm.surface_poses.values()))
    return pose.apply(centroid[np.newaxis])[0]


def _quarter_chord_point(vlm: "VLMSolver") -> np.ndarray:
    """Return the area-weighted quarter-chord point in m of the strips in their current position."""
    lattice = vlm.lattice
    corners = lattice.panel_corner_position.to_numpy()
    leading = lattice.is_leading_edge.to_numpy() == 1
    trailing = lattice.trailing_edge_index.to_numpy()[leading]
    leading_midpoint = 0.5 * (corners[leading, 0] + corners[leading, 1])
    trailing_midpoint = 0.5 * (corners[trailing, 2] + corners[trailing, 3])
    chord = np.linalg.norm(trailing_midpoint - leading_midpoint, axis=1)
    span = np.linalg.norm(corners[leading, 1] - corners[leading, 0], axis=1)
    return np.average(
        0.75 * leading_midpoint + 0.25 * trailing_midpoint, axis=0, weights=chord * span
    )


def _density_ratio(vlm: "VLMSolver", density: float) -> float:
    """Return ``density`` over that of the stored panel loads, which scale linearly with it."""
    stored = vlm.lattice.force_density
    return 1.0 if stored is None else density / stored


def _nonzero_speed(velocity: np.ndarray) -> float:
    """Return the speed in m/s of a reference velocity; raise a ValueError if it is zero."""
    speed = float(np.linalg.norm(velocity))
    if speed <= _SMALL_REFERENCE:
        raise ValueError("VLM force coefficients need a nonzero reference velocity")
    return speed


def compute_forces(
    vlm: "VLMSolver",
    density: float,
    reference_velocity: np.ndarray | None = None,
    reference_area: float | None = None,
    reference_chord: float | None = None,
    reference_span: float | None = None,
) -> dict[str, float | np.ndarray]:
    """Integrate the panel loads to forces, moments and their coefficients.

    Force coefficients are ``F / (0.5 rho V^2 S)``; the pitching moment is also divided by the
    reference chord, the rolling and yawing moments by the reference span.

    Parameters
    ----------
    vlm : VLMSolver
        Solver with a solved lattice and evaluated loads.
    density : float
        Fluid density in kg/m^3; the stored loads are scaled to it.
    reference_velocity : ndarray, shape (3,), or None
        Velocity in m/s of the coefficients and wind axes; None takes
        :func:`resolve_reference_velocity`.
    reference_area, reference_chord, reference_span : float or None
        Reference values in m^2 and m; None takes those of the aircraft.

    Returns
    -------
    dict
        Forces in N, moments in N m, coefficients and reference values.

    Raises
    ------
    RuntimeError
        If the lattice is not solved.
    ValueError
        If the reference velocity is zero.
    """
    if not vlm.solved:
        raise RuntimeError("Must solve system before computing forces")
    lattice = vlm.lattice
    scale = _density_ratio(vlm, density)
    panel_force = lattice.panel_force.to_numpy() * scale
    panel_moment = lattice.panel_moment_correction.to_numpy() * scale
    reference_velocity = resolve_reference_velocity(vlm, reference_velocity)
    speed = _nonzero_speed(reference_velocity)
    refs = vlm.aircraft.refs
    area = float(refs["area"]) if reference_area is None else reference_area
    chord = float(refs["chord"]) if reference_chord is None else reference_chord
    span = float(refs["span"]) if reference_span is None else reference_span

    force = np.sum(panel_force, axis=0)
    lift, drag, side_force = _wind_axis_loads(force, reference_velocity / speed)
    midpoint = lattice.bound_vortex_midpoint.to_numpy()
    reference_point = _moment_reference_point(vlm)
    moment, quarter_chord_moment = (
        np.sum(np.cross(midpoint - point, panel_force) + panel_moment, axis=0)
        for point in (reference_point, _quarter_chord_point(vlm))
    )
    dynamic_pressure = 0.5 * density * speed**2
    force_scale = dynamic_pressure * area
    moment_scales = {
        "rolling": force_scale * span,
        "pitching": force_scale * chord,
        "yawing": force_scale * span,
    }
    unsteady = lattice.unsteady_panel_force.to_numpy().sum(axis=0) * scale
    return {
        **{f"force_{axis}": value for axis, value in zip("xyz", force, strict=True)},
        "lift": lift,
        "drag": drag,
        "side_force": side_force,
        **{f"moment_{axis}": value for axis, value in zip("xyz", moment, strict=True)},
        **{
            f"force_coefficient_{axis}": value / force_scale
            for axis, value in zip("xyz", force, strict=True)
        },
        "lift_coefficient": lift / force_scale,
        "drag_coefficient": drag / force_scale,
        "side_force_coefficient": side_force / force_scale,
        **{
            f"{name}_moment_coefficient": value / moment_scale
            for (name, moment_scale), value in zip(moment_scales.items(), moment, strict=True)
        },
        **{
            f"{name}_moment_coefficient_quarter_chord": value / moment_scale
            for (name, moment_scale), value in zip(
                moment_scales.items(), quarter_chord_moment, strict=True
            )
        },
        "dynamic_pressure": dynamic_pressure,
        "reference_area": area,
        "reference_point": reference_point,
        "reference_chord": chord,
        "reference_span": span,
        **{
            f"unsteady_force_{axis}": float(value)
            for axis, value in zip("xyz", unsteady, strict=True)
        },
    }


def compute_total_bound_vortex_strength(vlm: "VLMSolver") -> np.ndarray:
    """Return the vector strength of the bound field [m^3/s], zero before the first solve.

    In coupled mode the three on-wing legs of a panel add up to the vector between the
    trailing-edge ends of its strip; the standalone lattice counts the bound legs only.
    """
    if not vlm.solved:
        return np.zeros(3)
    lattice = vlm.lattice
    if vlm.coupled:
        corners = lattice.panel_corner_position.to_numpy()[lattice.trailing_edge_index.to_numpy()]
        legs = corners[:, 2] - corners[:, 3]
    else:
        points = lattice.vortex_point_position.to_numpy()
        legs = points[:, 2] - points[:, 1]
    return np.sum(lattice.circulation.to_numpy()[:, np.newaxis] * legs, axis=0)


def compute_bound_linear_impulse(vlm: "VLMSolver") -> np.ndarray:
    """Return half of the integral of ``x cross omega`` over the bound field [m^4/s].

    It counts the same legs as :func:`compute_total_bound_vortex_strength` and
    depends on the origin, because the bound field alone is not closed.
    """
    if not vlm.solved:
        return np.zeros(3)
    lattice = vlm.lattice
    circulation = lattice.circulation.to_numpy().astype(np.float64)
    points = lattice.vortex_point_position.to_numpy().astype(np.float64)
    crosses = np.cross(points[:, 1], points[:, 2])
    if vlm.coupled:
        trailing = lattice.trailing_edge_index.to_numpy()
        corners = lattice.panel_corner_position.to_numpy()[trailing].astype(np.float64)
        crosses += np.cross(corners[:, 3], points[:, 1])
        crosses += np.cross(points[:, 2], corners[:, 2])
    return 0.5 * np.sum(circulation[:, None] * crosses, axis=0)


def compute_per_surface_forces(
    vlm: "VLMSolver", density: float, reference_velocity: np.ndarray | None = None
) -> dict[str, dict[str, float]]:
    """Return the loads, power and position of each surface; empty before the first solve.

    Coefficients refer to the reference area of the whole aircraft, and moments to the current
    rotation centre of the surface.

    Parameters
    ----------
    vlm : VLMSolver
        Solver with evaluated loads.
    density : float
        Fluid density in kg/m^3.
    reference_velocity : ndarray, shape (3,), or None
        Velocity in m/s of the coefficients and wind axes; None takes
        :func:`resolve_reference_velocity`.

    Raises
    ------
    ValueError
        If the reference velocity is zero.
    """
    if not vlm.solved:
        return {}
    lattice = vlm.lattice
    scale = _density_ratio(vlm, density)
    panel_force = lattice.panel_force.to_numpy() * scale
    panel_moment = lattice.panel_moment_correction.to_numpy() * scale
    midpoint = lattice.bound_vortex_midpoint.to_numpy()
    panel_centre = lattice.panel_corner_position.to_numpy().mean(axis=1)
    area = lattice.area.to_numpy()
    reference_velocity = resolve_reference_velocity(vlm, reference_velocity)
    speed = _nonzero_speed(reference_velocity)
    force_scale = 0.5 * density * speed**2 * float(vlm.aircraft.refs["area"])
    results = {}
    for name, motion in vlm.motions.items():
        panels = vlm.surface_panels[name]
        centre = vlm.surface_rotation_centre(name)
        force = panel_force[panels].sum(axis=0)
        moment = (
            np.cross(midpoint[panels] - centre, panel_force[panels]) + panel_moment[panels]
        ).sum(axis=0)
        translation_velocity = motion.get_velocity(vlm.current_time)
        angular_velocity = motion.get_angular_velocity(vlm.current_time)
        rotational_power = float(moment @ angular_velocity)
        translational_power = float(force @ translation_velocity)
        lift, drag, _ = _wind_axis_loads(force, reference_velocity / speed)
        vectors = {
            "force": force,
            "moment": moment,
            "rotation_centre": centre,
            "translation_velocity": translation_velocity,
            "angular_velocity": angular_velocity,
            "position": vlm.surface_poses[name].translation,
            "centroid": np.average(panel_centre[panels], axis=0, weights=area[panels]),
        }
        results[name] = {
            "lift": lift,
            "drag": drag,
            "lift_coefficient": lift / force_scale,
            "drag_coefficient": drag / force_scale,
            "panel_count": panels.stop - panels.start,
            "rotational_power": rotational_power,
            "translational_power": translational_power,
            "power": rotational_power + translational_power,
            **{
                f"{label}_{axis}": float(value)
                for label, vector in vectors.items()
                for axis, value in zip("xyz", vector, strict=True)
            },
        }
    return results
