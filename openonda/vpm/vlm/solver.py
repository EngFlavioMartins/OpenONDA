"""Vortex-lattice solver: lifting surfaces in prescribed motion, coupled to the particle wake."""

from collections.abc import Iterator
from contextlib import contextmanager
import copy
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
import taichi as ti

from openonda.core.cleanup import on_failure
from openonda.core.kinematics import (
    RigidMotion,
    RigidPose,
    RotatingMotion,
    StaticMotion,
    advance_pose,
)
from openonda.core.log_style import StepLog
from openonda.core.profiling import Stopwatch

from ..kernels import make_vortex_kernel
from ..runtime.backend import active_precision
from .config import VLMConfig, VLMSurface
from .filament import (
    CirculationSolver,
    StageGeometry,
    accumulate_bound_transport,
    add_induced_velocity_at_targets,
    add_stage_rates_with_bound_exchange,
    assemble_influence_matrix,
    assemble_right_hand_side,
    initialize_bound_transport,
)
from .geometry import VLM_SMALL_VELOCITY, Aircraft, Wing, load_surface
from .lattice import VLMLattice
from .loads import (
    compute_bound_linear_impulse,
    compute_forces,
    compute_per_surface_forces,
    compute_postprocess,
    compute_total_bound_vortex_strength,
    panel_kinematic_velocity,
    resolve_reference_velocity,
)
from .mesh import TRAILING_LEG_LENGTH, align_far_legs, generate_vlm_mesh
from .restart import restart_configuration_hash
from .wake import near_wake_influence, prepare_near_wake, shed_wake_particles

if TYPE_CHECKING:
    from ..particles.container import Particles
    from ..physics.engine import PhysicsEngine
    from ..physics.induction.base import StageRates, StageState

# Lattice fields that move rigidly with their surface; the normals only rotate.
_POINT_FIELDS = (
    "panel_corner_position",
    "vortex_point_position",
    "collocation_point",
    "bound_vortex_midpoint",
)


def _map_rigidly(geometry: dict[str, np.ndarray], pose: RigidPose, panels: slice) -> None:
    """Map the geometry of ``panels`` through ``pose`` in place."""
    for name in _POINT_FIELDS:
        values = geometry[name][panels]
        geometry[name][panels] = pose.apply(values.reshape(-1, 3)).reshape(values.shape)
    geometry["normal"][panels] = geometry["normal"][panels] @ pose.rotation.T


def _combined_aircraft(surfaces: dict[str, Aircraft]) -> Aircraft:
    """Return the only aircraft, or one with the wings of all of them."""
    if len(surfaces) == 1:
        return next(iter(surfaces.values()))
    wings = {}
    for name, aircraft in surfaces.items():
        for wing_uid, wing in aircraft.wings.items():
            uid = f"{name}_{wing_uid}"
            wings[uid] = Wing(uid=uid, segments=wing.segments, symmetry=wing.symmetry)
    return Aircraft(uid="combined", wings=wings)


class VLMSolver:
    """Circulation and loads of thin lifting surfaces.

    Horseshoe vortices on the panels satisfy zero normal flow at the collocation points. Attached to
    a VPM solver, the trailing vorticity leaves the surfaces as particles; alone, the horseshoes
    extend downstream.

    Parameters
    ----------
    config : VLMConfig
        Surfaces, mesh spacing, motions, fluid and load options.
    logger : StepLog or None
        Receives the records and warnings of the solver; without it the solver is silent.

    Attributes
    ----------
    surfaces : dict[str, Aircraft]
        Geometry of each surface by name.
    motions : dict[str, RigidMotion]
        Prescribed motion of each surface.
    surface_poses : dict[str, RigidPose]
        Accumulated motion of each surface from its placed position.
    surface_panels : dict[str, slice]
        Lattice panels of each surface.
    placed_centroid : ndarray, shape (3,)
        Area-weighted centroid in m of the placed lattice.
    aircraft : Aircraft
        All surfaces as one aircraft, with the reference values of the coefficients.
    solved, coupled : bool
        Whether the circulation belongs to the current geometry, and whether the last solve left
        the wake to the particles.
    current_time : float
        Physical time in s of the surface poses.
    last_forces : dict or None
        Loads of the last coupled step, see :func:`~openonda.vpm.vlm.loads.compute_forces`.
    reference_velocity : ndarray, shape (3,), or None
        Reference velocity in m/s of the last coupled step.
    previous_corners : ndarray, shape (n_panels, 4, 3), or None
        Panel corners in m before the last motion.
    wake_kernel : VortexKernel
        Kernel of the shed particles; the VPM solver sets its own.
    restart_hash : str
        Hash of the configuration and the placed geometry, stored with every backup.
    """

    def __init__(self, config: VLMConfig, logger: StepLog | None = None) -> None:
        self.config = config
        self.logger = logger or StepLog.disabled()
        self.density = config.density
        self.wake_kernel = make_vortex_kernel("gaussian")

        self.surfaces: dict[str, Aircraft] = {}
        self.motions: dict[str, RigidMotion] = {}
        self.surface_poses: dict[str, RigidPose] = {}
        self.surface_panels: dict[str, slice] = {}
        self._declarations: dict[str, VLMSurface] = {}
        for surface in config.surfaces:
            self._register_surface(surface)
        self.aircraft = _combined_aircraft(self.surfaces)

        self._lattice: VLMLattice | None = None
        # Placed geometry in float64; every later position is its image under the surface poses
        self._placed_geometry: dict[str, np.ndarray] = {}
        self.placed_centroid = np.zeros(3)
        self.restart_hash = ""

        self.solved = False
        self.coupled = False
        self.current_time = 0.0
        self.last_forces: dict[str, float | np.ndarray] | None = None
        self.reference_velocity: np.ndarray | None = None
        self.previous_corners: np.ndarray | None = None
        self._circulation_solver = CirculationSolver()
        self._stage_geometry: StageGeometry | None = None
        self._stage_time: float | None = None
        self._bound_transport_ready = False

    def _register_surface(self, surface: VLMSurface) -> None:
        """Load one declared surface."""
        aircraft = (
            load_surface(surface.surface)
            if isinstance(surface.surface, str)
            else copy.deepcopy(surface.surface)
        )
        name = surface.name or aircraft.uid
        if name in self.surfaces:
            raise ValueError(f"Duplicate VLM surface name: {name}")
        start = sum(other.total_n_panels() for other in self.surfaces.values())
        self.surfaces[name] = aircraft
        self.motions[name] = surface.kinematics or StaticMotion()
        self.surface_poses[name] = RigidPose()
        self.surface_panels[name] = slice(start, start + aircraft.total_n_panels())
        self._declarations[name] = surface
        self.logger.section(
            "VLM surface",
            ("name", name),
            ("panels", aircraft.total_n_panels()),
            ("group", surface.group_id),
        )

    @property
    def lattice(self) -> VLMLattice:
        """Panel lattice, allocated by :meth:`generate_mesh`."""
        if self._lattice is None:
            raise RuntimeError("The VLM lattice does not exist before generate_mesh()")
        return self._lattice

    def generate_mesh(self) -> None:
        """Allocate and fill the lattice at the first call; later calls do nothing.

        Taichi has to be initialized: construct the VPM solver first.
        """
        if self._lattice is not None:
            return
        clock = Stopwatch()
        dtype = ti.f32 if active_precision() == "f32" else ti.f64
        lattice = VLMLattice(self.aircraft.total_n_panels(), dtype)
        generate_vlm_mesh(self.aircraft, lattice, self.config.mesh)
        self._lattice = lattice
        area = lattice.area.to_numpy()

        geometry = {
            name: getattr(lattice, name).to_numpy().astype(np.float64)
            for name in (*_POINT_FIELDS, "normal")
        }
        group_id = np.empty(lattice.n_panels, dtype=np.int32)
        for name, surface in self._declarations.items():
            panels, placement = self.surface_panels[name], surface.placement()
            group_id[panels] = surface.group_id
            if not placement.is_identity():
                _map_rigidly(geometry, placement, panels)
        self._placed_geometry = geometry
        self.placed_centroid = np.average(
            geometry["panel_corner_position"].mean(axis=1), axis=0, weights=area
        )
        lattice.group_id.from_numpy(group_id)
        self._write_geometry(geometry)
        self.restart_hash = restart_configuration_hash(self)
        self.logger.section(
            "VLM mesh generated",
            ("panels", lattice.n_panels),
            ("wings", len(self.aircraft.wings)),
            ("area", float(area.sum()), "m^2"),
            ("elapsed", clock.seconds, "s"),
        )

    def _surface_geometry(self, poses: dict[str, RigidPose]) -> dict[str, np.ndarray]:
        """Return the lattice geometry in float64 with each surface at ``poses``.

        The far trailing points are not part of the body, because the last solve turned them into
        the flow: each far leg of the lattice follows the rotation of its surface instead.
        """
        geometry = {name: values.copy() for name, values in self._placed_geometry.items()}
        points = self.lattice.vortex_point_position.to_numpy().astype(np.float64)
        far_legs = points[:, [0, 3]] - points[:, [1, 2]]
        for name, pose in poses.items():
            panels = self.surface_panels[name]
            _map_rigidly(geometry, pose, panels)
            turn = pose.rotation @ self.surface_poses[name].rotation.T
            far_legs[panels] = far_legs[panels] @ turn.T
        bound = geometry["vortex_point_position"][:, [1, 2]]
        geometry["vortex_point_position"][:, [0, 3]] = bound + far_legs
        return geometry

    def _write_geometry(self, geometry: dict[str, np.ndarray]) -> None:
        """Write float64 geometry to the fields of the lattice."""
        for name, values in geometry.items():
            self.lattice.upload(getattr(self.lattice, name), values)

    def _moving_surfaces(self) -> dict[str, RigidMotion]:
        """Return the motions of the surfaces that are not static."""
        return {
            name: motion
            for name, motion in self.motions.items()
            if not isinstance(motion, StaticMotion)
        }

    def _advanced_poses(self, duration: float) -> dict[str, RigidPose]:
        """Return the surface poses ``duration`` seconds after the current time."""
        poses = dict(self.surface_poses)
        for name, motion in self._moving_surfaces().items():
            poses[name] = advance_pose(motion, poses[name], self.current_time, duration)
        return poses

    def surface_rotation_centre(self, surface_name: str) -> np.ndarray:
        """Return the current position in m of a surface's rotation centre.

        The rotation centre of the surface motion is given in the placed
        coordinates and moves with the accumulated surface pose.
        """
        centre = np.asarray(self.motions[surface_name].rotation_centre, dtype=np.float64)
        return self.surface_poses[surface_name].apply(centre[np.newaxis])[0]

    def _rotor_velocity(self, name: str, motion: RotatingMotion) -> np.ndarray:
        """Return the tip speed in m/s of a rotating surface along its rotation axis."""
        axis = np.asarray(motion.rotation_axis)
        points = self.lattice.collocation_point.to_numpy()[self.surface_panels[name]]
        radius = points - self.surface_rotation_centre(name)
        radius -= np.outer(radius @ axis, axis)
        tip_radius = float(np.max(np.linalg.norm(radius, axis=1), initial=0.0))
        return axis * (abs(motion.angular_speed) * tip_radius)

    def representative_surface_velocity(self) -> np.ndarray:
        """Return the velocity in m/s that represents the surface motion in reference values.

        It is the largest among the translation velocities and the tip speeds of the rotating
        surfaces, each taken along its rotation axis; zero for static surfaces.
        """
        candidates = [np.zeros(3)]
        for name, motion in self._moving_surfaces().items():
            candidates.append(motion.get_velocity(self.current_time))
            if isinstance(motion, RotatingMotion):
                candidates.append(self._rotor_velocity(name, motion))
        return max(candidates, key=lambda velocity: float(np.linalg.norm(velocity)))

    def advance_time(self, time_step_size: float, current_time: float) -> None:
        """Move the surfaces over ``time_step_size`` (s) to ``current_time`` (s)."""
        self.generate_mesh()
        lattice = self.lattice
        self.previous_corners = lattice.panel_corner_position.to_numpy()
        self._stage_time = None
        self.current_time = float(current_time) - time_step_size
        poses = self._advanced_poses(time_step_size)
        self.current_time = float(current_time)
        kinematic_velocity = np.zeros((lattice.n_panels, 3))
        moving = self._moving_surfaces()
        if moving:
            geometry = self._surface_geometry(poses)
            self.surface_poses = poses
            self._write_geometry(geometry)
            for name, motion in moving.items():
                panels = self.surface_panels[name]
                kinematic_velocity[panels] = panel_kinematic_velocity(
                    motion,
                    self.surface_rotation_centre(name),
                    self.current_time,
                    geometry["collocation_point"][panels],
                )
            self.solved = False
        lattice.upload(lattice.kinematic_velocity, kinematic_velocity)

    def _shortest_panel_chord(self) -> float:
        """Return the shortest chordwise panel edge at the root or tip of a segment, in m."""
        chords = []
        for wing in self.aircraft.wings.values():
            for segment in wing.segments.values():
                a, b, c, d = (segment.vertex_position[key] for key in "abcd")
                chord = min(np.linalg.norm(d - a), np.linalg.norm(c - b))
                chords.append(float(chord / segment.n_chordwise_panels))
        chords = [chord for chord in chords if chord > VLM_SMALL_VELOCITY]
        if not chords:
            raise ValueError("VLM geometry has no positive panel chord length")
        return min(chords)

    def check_coupling_stability(
        self, time_step_size: float, freestream_velocity: ArrayLike
    ) -> float:
        """Return the wake Courant number and warn when it exceeds one.

        The number is ``U dt / c`` with the shortest chordwise panel edge ``c`` and the sum ``U`` of
        the freestream speed and the largest surface speed. Up to one, the wake moves by no more
        than a panel in a step.

        Parameters
        ----------
        time_step_size : float
            Time step size in s.
        freestream_velocity : array_like, shape (3,)
            Velocity of the background flow in m/s.
        """
        chord = self._shortest_panel_chord()
        speed = float(np.linalg.norm(freestream_velocity)) + float(
            np.linalg.norm(self.representative_surface_velocity())
        )
        courant = speed * time_step_size / chord
        if courant > 1.0:
            self.logger.warning(
                "VLM-VPM wake convection is under-resolved: "
                f"wake_courant_number={courant:.3g} > 1. Reduce time_step_size to "
                f"<= {chord / speed:.3g} s."
            )
        return courant

    def solve(
        self, external_velocity: ArrayLike | None = None, coupled: bool = False
    ) -> np.ndarray:
        """Solve the circulation of the current geometry.

        Parameters
        ----------
        external_velocity : array_like, shape (3,) or (n_panels, 3), or None
            Incident velocity in m/s at the collocation points; None takes the values already in the
            lattice.
        coupled : bool, default=False
            Leave the wake to the VPM particles and include the row shed after this solve.

        Returns
        -------
        ndarray, shape (n_panels,)
            Horseshoe circulations in m^2/s.
        """
        self.generate_mesh()
        lattice = self.lattice
        self._stage_time = None
        self.coupled = bool(coupled)
        if external_velocity is not None:
            lattice.upload(lattice.external_velocity, external_velocity)
        align_far_legs(lattice, TRAILING_LEG_LENGTH)
        assemble_influence_matrix(lattice, int(coupled), lattice.filament_core_radius)
        assemble_right_hand_side(lattice)
        # The unsteady load is the difference from the circulation of the previous step.
        lattice.save_old_circulation()
        influence = lattice.aerodynamic_influence_coefficient.to_numpy()
        right_hand_side = lattice.right_hand_side.to_numpy()
        if coupled:
            row_influence, row_velocity = near_wake_influence(self)
            influence += row_influence
            right_hand_side -= row_velocity
        circulation = self._circulation_solver.solve(influence, right_hand_side)
        lattice.upload(lattice.circulation, circulation)
        self.solved = True
        return circulation

    def _geometry_at(self, stage_time: float) -> VLMLattice | StageGeometry:
        """Return the filament positions at ``stage_time`` (s); the lattice itself does not move."""
        if not self._moving_surfaces():
            return self.lattice
        if self._stage_geometry is None:
            self._stage_geometry = StageGeometry(self.lattice)
        if self._stage_time != stage_time:
            duration = stage_time - self.current_time
            at_current_time = abs(duration) < 1.0e-14
            poses = self.surface_poses if at_current_time else self._advanced_poses(duration)
            geometry = self._surface_geometry(poses)
            for name in ("vortex_point_position", "panel_corner_position"):
                self.lattice.upload(getattr(self._stage_geometry, name), geometry[name])
            self._stage_time = stage_time
        return self._stage_geometry

    def add_stage_velocity(
        self, target_position: ti.Field, target_velocity: ti.Field, count: int, stage_time: float
    ) -> None:
        """Add the velocity of the bound filaments at the first ``count`` targets.

        The circulation is that of the last solve; the surfaces are at their position at
        ``stage_time`` (s).
        """
        if not self.solved or count <= 0:
            return
        add_induced_velocity_at_targets(
            target_position,
            target_velocity,
            self._geometry_at(float(stage_time)),
            self.lattice,
            int(count),
            int(self.coupled),
            self.lattice.filament_core_radius,
        )

    @contextmanager
    def particle_transport_step(self) -> Iterator[None]:
        """Track the bound strength that stretching exchanges with the wake over one particle step.

        The next shed row inherits the result. A failed step restores the previous state. Backups
        do not hold the exchange, because they are written after the row is shed.
        """
        lattice = self.lattice
        transported_before = lattice.transported_bound.to_numpy()
        self._bound_transport_ready = False
        initialize_bound_transport(lattice)
        with on_failure(lambda _: self._reject_bound_exchange(transported_before)):
            yield
        self._bound_transport_ready = True

    def _reject_bound_exchange(self, transported_before: np.ndarray) -> None:
        """Restore the bound strength of before a failed particle step."""
        self.lattice.transported_bound.from_numpy(transported_before)
        self.lattice.bound_exchange_rate.fill(0.0)
        self._bound_transport_ready = False

    def add_stage_rates(
        self,
        state: "StageState",
        stage_time: float,
        rates: "StageRates",
        mode: int,
        weighted_dt: float,
    ) -> None:
        """Add the bound velocity and stretching to the particle rates of one stage.

        Parameters
        ----------
        state : StageState
            Particles of the stage.
        stage_time : float
            Physical time of the stage in s.
        rates : StageRates
            Particle rates to add to.
        mode : int
            Stretching formulation, see :func:`~openonda.vpm.numerics.tensors.stretching_rate`.
        weighted_dt : float
            Runge-Kutta weight of the stage times the step size in s, with which the opposite
            strength goes to the strips; zero for a diagnostic evaluation.
        """
        if not self.solved or state.count <= 0:
            return
        lattice = self.lattice
        if weighted_dt != 0.0:
            lattice.bound_exchange_rate.fill(0.0)
        add_stage_rates_with_bound_exchange(
            state.position,
            state.vortex_strength,
            state.core_radius,
            rates.velocity,
            rates.vortex_strength_rate,
            rates.velocity_gradient,
            self._geometry_at(float(stage_time)),
            lattice,
            state.count,
            int(self.coupled),
            mode,
            weighted_dt,
            rates.velocity_gradient is not None,
            lattice.filament_core_radius,
        )
        if weighted_dt != 0.0:
            accumulate_bound_transport(lattice, weighted_dt)

    def compute_postprocess(
        self,
        external_velocity: ArrayLike,
        reference_velocity: ArrayLike,
        density: float,
        time_step_size: float | None = None,
        coupled: bool = False,
        bound_external_velocity: ArrayLike | None = None,
    ) -> None:
        """Compute velocities and panel loads; see :func:`loads.compute_postprocess`."""
        compute_postprocess(
            self,
            external_velocity,
            reference_velocity,
            density,
            time_step_size,
            coupled,
            bound_external_velocity,
        )

    def compute_forces(
        self,
        density: float,
        reference_velocity: np.ndarray | None = None,
        reference_area: float | None = None,
        reference_chord: float | None = None,
        reference_span: float | None = None,
    ) -> dict[str, float | np.ndarray]:
        """Return the integrated forces and moments; see :func:`loads.compute_forces`."""
        return compute_forces(
            self, density, reference_velocity, reference_area, reference_chord, reference_span
        )

    def compute_per_surface_forces(
        self, density: float, reference_velocity: np.ndarray | None = None
    ) -> dict[str, dict[str, float]]:
        """Return the forces of each surface; see :func:`loads.compute_per_surface_forces`."""
        return compute_per_surface_forces(self, density, reference_velocity)

    def compute_total_bound_vortex_strength(self) -> np.ndarray:
        """Return the bound vector strength in m^3/s."""
        return compute_total_bound_vortex_strength(self)

    def compute_bound_linear_impulse(self) -> np.ndarray:
        """Return the bound linear impulse per unit density in m^4/s."""
        return compute_bound_linear_impulse(self)

    def advance_coupled(
        self,
        particles: "Particles",
        physics: "PhysicsEngine",
        freestream_velocity: tuple[float, float, float],
        time_step_size: float,
        time: float,
    ) -> None:
        """Move the surfaces to ``time``, solve them in the transported wake and shed a new row.

        The loads are evaluated with the new particles; those move in the next step.

        Parameters
        ----------
        particles : Particles
            Wake particles, already transported to ``time``; the new row is appended.
        physics : PhysicsEngine
            Evaluates the particle velocity at the lattice.
        freestream_velocity : tuple[float, float, float]
            Velocity of the background flow in m/s.
        time_step_size, time : float
            Step size and new physical time in s.

        Raises
        ------
        ValueError
            If the new row does not fit into the particle container.
        """
        self.generate_mesh()
        lattice = self.lattice
        if not self._bound_transport_ready:
            # Without particles there was no transport step: keep the bound strength of before the
            # motion for the first row.
            initialize_bound_transport(lattice)
        self.advance_time(time_step_size, time)
        self.reference_velocity = resolve_reference_velocity(
            self, background=np.array(freestream_velocity)
        )

        collocation_point = lattice.collocation_point.to_numpy()
        bound_midpoint = lattice.bound_vortex_midpoint.to_numpy()
        external_velocity = physics.compute_target_velocity(particles, collocation_point)
        prepare_near_wake(self, time_step_size, physics, particles)
        self.solve(external_velocity, coupled=True)
        self._append_wake_row(particles)
        self._bound_transport_ready = False

        self.compute_postprocess(
            physics.compute_target_velocity(particles, collocation_point),
            self.reference_velocity,
            self.density,
            time_step_size=time_step_size,
            coupled=True,
            bound_external_velocity=physics.compute_target_velocity(particles, bound_midpoint),
        )
        self.last_forces = self.compute_forces(self.density, self.reference_velocity)

    def _append_wake_row(self, particles: "Particles") -> None:
        """Shed the near-wake row and add its particles."""
        lattice = self.lattice
        count = shed_wake_particles(self)
        if count == 0:
            return
        added = particles.add_vortex_particles_from_fields_grouped(
            count,
            lattice.wake_position,
            lattice.wake_velocity,
            lattice.wake_vortex_strength,
            lattice.wake_core_radius,
            lattice.wake_volume,
            lattice.wake_group_id,
            kinematic_viscosity=self.config.kinematic_viscosity,
        )
        if not added:
            raise ValueError(
                f"VLM wake insertion exceeds particle capacity: {particles.n_particles_total}"
                f" + {count} > {particles.capacity}. Increase max_n_particles."
            )

    def restore_state(
        self,
        *,
        solved: bool,
        coupled: bool,
        time: float,
        reference_velocity: np.ndarray,
        poses: dict[str, RigidPose],
    ) -> None:
        """Continue from the lattice fields and surface poses of a backup."""
        self.surface_poses = poses
        self.solved = solved
        self.coupled = coupled
        self.current_time = time
        self.reference_velocity = reference_velocity
        self._stage_time = None
        self._bound_transport_ready = False
        if solved:
            self.last_forces = self.compute_forces(self.density, reference_velocity)
