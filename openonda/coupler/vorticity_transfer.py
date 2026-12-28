"""Vorticity transfer: the FVM vorticity replaces the particles inside the transfer region."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from openonda.core import log_style
from openonda.core.parallel import collective_phase
from openonda.runtime import threads_of_waiting_ranks
from openonda.vpm.physics.diffusion.wall import BodyWall

from .fvm_target import FVMTargetStrength
from .geometry import SolidBoundary, TriangulatedWall
from .interpolation import FVMVelocityInterpolator
from .particle_transfer import transfer_vorticity_to_particles
from .reporting import format_coupler_log
from .transfer_lattice import (
    BlendingProfile,
    TransferLattice,
    WallScatterCorrection,
    build_transfer_lattice,
)
from .transfer_result import TransferResult, transfer_log_event

if TYPE_CHECKING:
    from openonda.fvm import FVMSolver
    from openonda.vpm import VPMSolver

    from .domain import CoupledDomain

logger = logging.getLogger("openonda.coupler")

REMESHING_TRAVEL_FACTOR = 1.5
"""Extension of the remeshing region over the free-stream travel of one coupling interval. It
covers particles in the wake that move faster than the free stream."""

_VELOCITY_NEIGHBOURS = 4
"""FVM cells that give the velocity at a point."""


def remeshing_extension_length(speed: float, interval: float, particle_spacing: float) -> float:
    """Return the distance in m by which the remeshing region exceeds the transfer region.

    It holds the travel of a particle in one coupling interval and the M4' support of two
    spacings.

    Parameters
    ----------
    speed : float
        Largest free-stream speed in m/s relative to the mesh.
    interval : float
        Longest coupling interval in s.
    particle_spacing : float
        Particle spacing in m.
    """
    return REMESHING_TRAVEL_FACTOR * speed * interval + 2.0 * particle_spacing


def _vorticity(gradient: np.ndarray) -> np.ndarray:
    """Return the vorticity in 1/s for gradients ``G[i, j] = d(u_j)/d(x_i)``."""
    return np.stack(
        [
            gradient[:, 1, 2] - gradient[:, 2, 1],
            gradient[:, 2, 0] - gradient[:, 0, 2],
            gradient[:, 0, 1] - gradient[:, 1, 0],
        ],
        axis=1,
    )


class VorticityTransfer:
    """Transfer of the vorticity of one FVM domain to the particles.

    Inside the transfer region the FVM vorticity replaces the particle vorticity according to
    the blending weight; the wake outside it is kept. The geometry is held in body coordinates.
    :meth:`read_mesh` and then :meth:`build` prepare it for a mesh, and :meth:`transfer` runs
    once at the start and after every coupling interval.

    Parameters
    ----------
    domain : CoupledDomain
        FVM domain with its settings, frame and bounds.
    maximum_speed : float
        Largest free-stream speed in m/s relative to the mesh during the run.

    Attributes
    ----------
    lattice : TransferLattice
        Transfer lattice, on the root rank.
    lattice_anchor : numpy.ndarray or None
        Node of the lattice in m, ``None`` off the root rank.
    wall_triangles : numpy.ndarray
        Triangles of the FVM walls in m, shape ``(n, 3, 3)``.
    solid_boundary : SolidBoundary or None
        Walls of the FVM domain, ``None`` without walls and off the root rank.
    step : int
        Number of transfers, one at the start and one for each coupling step.
    last_transfer_surface_flow : dict[str, float]
        Mean outward normal FVM velocity in m/s on each face of the transfer surface.
    last_transfer_surface_vorticity : dict[str, float]
        Mean magnitude of the normal FVM vorticity on each face, relative to the mean
        vorticity magnitude of the FVM domain. The replacement cuts the vortex lines that cross
        the surface.
    """

    lattice: TransferLattice
    wall_triangles: np.ndarray
    _cell_centre: np.ndarray
    _cell_volume: np.ndarray
    _transfer_region_bounds: np.ndarray
    _fvm_target: FVMTargetStrength

    def __init__(self, domain: CoupledDomain, *, maximum_speed: float) -> None:
        coupler, config = domain.coupler, domain.config
        numerics = coupler.vpm_case.numerics
        spacing = coupler.vpm_particle_spacing
        self._config = config
        self._frame = domain.frame
        self._fvm_domain_bounds = domain.fvm_domain_bounds
        self._vpm_solver = coupler.vpm_solver
        self._particle_spacing = spacing
        self._core_radius = coupler.vpm_core_radius_ratio * spacing
        self._kinematic_viscosity = coupler.kinematic_viscosity
        self._lowest_plane = float(numerics.induction.z_min) if coupler.is_planar else None
        self._profile = BlendingProfile(
            *config.blend_depths(spacing), config.band_blending_weight, config.band_depth(spacing)
        )
        self._extension = remeshing_extension_length(
            maximum_speed, coupler.maximum_coupling_time_step_size, spacing
        )
        self._surface_threshold = float(numerics.viscous.gbd_threshold)
        self._wall_fallback_limit = numerics.viscous.gbd_wall_fallback_limit
        self._cells_at_face: dict[str, tuple[np.ndarray, int, float]] = {}
        self.lattice_anchor: np.ndarray | None = None
        self.solid_boundary: SolidBoundary | None = None
        self.step = 0
        self.last_transfer_surface_flow: dict[str, float] = {}
        self.last_transfer_surface_vorticity: dict[str, float] = {}

    @property
    def wall_revisions(self) -> tuple[str, ...]:
        """Digests of the wall shapes, empty without walls."""
        return () if self.solid_boundary is None else self.solid_boundary.revision

    def read_mesh(self, fvm: FVMSolver) -> None:
        """Read the FVM cells and walls (collective); only the root rank receives them."""
        self._cell_centre = self._frame.mesh_to_body(fvm.gather_cell_centre_coordinates())
        self._cell_volume = fvm.gather_cell_volume()
        self.wall_triangles = self._frame.mesh_to_body(fvm.gather_wall_surface_triangles())
        self._transfer_region_bounds = self._config.transfer_region(
            self._fvm_domain_bounds, self._particle_spacing, self._lowest_plane is not None
        )

    def natural_lattice_anchor(self) -> np.ndarray:
        """Return the node in m that the lattice of this mesh has by itself (root rank).

        It holds the smallest coordinates of the cell centres, which do not depend on the
        order of the cells. Between slip planes both planes lie halfway between nodes.
        """
        anchor = self._cell_centre.min(axis=0)
        if self._lowest_plane is not None:
            anchor[2] = self._lowest_plane + 0.5 * self._particle_spacing
        return anchor

    def build(self, fvm: FVMSolver, lattice_anchor: np.ndarray | None, *, log: bool = True) -> None:
        """Build the walls, the lattice and the interpolation for the mesh read last (collective).

        Parameters
        ----------
        fvm : FVMSolver
            FVM solver of the domain.
        lattice_anchor : numpy.ndarray or None
            Node of the lattice in m in body coordinates, ``None`` off the root rank.
        log : bool, default=True
            Whether to log the lattice. A deforming mesh builds it again in every interval.

        Raises
        ------
        ValueError
            If the transfer region holds no FVM cell.
        """
        with collective_phase(fvm.parallel.comm, "transfer geometry"):
            if lattice_anchor is not None:
                with threads_of_waiting_ranks():
                    self._build_on_root(fvm, lattice_anchor, log)

    def _build_on_root(self, fvm: FVMSolver, lattice_anchor: np.ndarray, log: bool) -> None:
        """Do the work of :meth:`build` on the root rank."""
        self.lattice_anchor = lattice_anchor
        self.solid_boundary = None
        if len(self.wall_triangles):
            wall = TriangulatedWall(self.wall_triangles, self._fvm_domain_bounds)
            self.solid_boundary = SolidBoundary((wall,))
        deforms = fvm.mesh_motion is not None and fvm.mesh_motion.deformation is not None
        self.lattice = build_transfer_lattice(
            self._transfer_region_bounds,
            self._fvm_domain_bounds,
            self._particle_spacing,
            anchor=lattice_anchor,
            remeshing_extension_length=self._extension,
            profile=self._profile,
            slip_planes=self._lowest_plane is not None,
            walls=self.solid_boundary,
            wall_scatter_correction=self._wall_scatter_correction(self._frame.moves or deforms),
        )
        interpolator = FVMVelocityInterpolator(
            self._cell_centre,
            cKDTree(self._cell_centre),
            neighbour_count=_VELOCITY_NEIGHBOURS,
            solid_boundary=self.solid_boundary,
        )
        self._fvm_target = FVMTargetStrength(self.lattice, interpolator, self.solid_boundary)
        self._cells_at_face = self._cells_at_transfer_surface()
        region = self._transfer_region_bounds
        cells_inside = self._cell_centre[
            np.all(
                (self._cell_centre >= region[::2]) & (self._cell_centre <= region[1::2]),
                axis=1,
            )
        ]
        if not len(cells_inside):
            raise ValueError("the transfer region contains no FVM cell centre")
        if log:
            self._log_lattice(cells_inside)

    def _wall_scatter_correction(self, walls_move: bool) -> WallScatterCorrection | None:
        """Return the correction of the M4' deposits next to the walls, ``None`` without walls.

        The particle solver holds fixed walls itself. It sees moving ones in the particle
        frame at another time, so the transfer then takes its own in body coordinates.
        """
        walls = self.solid_boundary
        if walls is None:
            return None
        body_wall = self._vpm_solver.physics.lattice.wall
        if walls_move:
            body_wall = BodyWall(self._vpm_solver.physics.lattice)
            body_wall.configure_body_classifier(
                walls.contains,
                query_bounds=walls.bounds,
                segments_cross_wall=walls.segments_cross_wall,
                clear_of_solid=walls.clear_of_solid,
            )
        return partial(
            body_wall.compute_m4_wall_corrections, wall_fallback_limit=self._wall_fallback_limit
        )

    def _cells_at_transfer_surface(self) -> dict[str, tuple[np.ndarray, int, float]]:
        """Return the cells on each face of the transfer surface with its axis and outward sign.

        A cell lies on a face if its centre is no farther from it than the cell size. Faces
        without cells are left out.
        """
        lower, upper = self._transfer_region_bounds[::2], self._transfer_region_bounds[1::2]
        size = np.cbrt(self._cell_volume)
        within = (self._cell_centre >= lower) & (self._cell_centre <= upper)
        faces = {}
        for axis in range(3):
            beside = np.all(np.delete(within, axis, axis=1), axis=1)
            for side, bound, sign in (("min", lower, -1.0), ("max", upper, 1.0)):
                near = np.abs(self._cell_centre[:, axis] - bound[axis]) <= size
                cells = np.flatnonzero(beside & near)
                if len(cells):
                    faces[f"{'xyz'[axis]}{side}"] = (cells, axis, sign)
        return faces

    def _log_lattice(self, cell_centre: np.ndarray) -> None:
        """Log the size of the lattice and the planes that bound its regions downstream.

        ``cell_centre`` holds the centres in m of the FVM cells in the transfer region.
        """
        profile = self._profile
        blending: list[log_style.Row] = [("blending", "off")]
        if profile.end_depth > 0.0:
            blending = [
                ("blend start depth, delta_0", f"{profile.start_depth:.4g}", "m"),
                ("blend end depth, delta_1", f"{profile.end_depth:.4g}", "m"),
            ]
        logger.info(
            format_coupler_log(
                "replacement region",
                ("fvm cells", f"{len(cell_centre):,}"),
                *blending,
                ("remeshing extension, L_remesh", f"{self._extension:.4g}", "m"),
                ("transfer-lattice nodes", f"{len(self.lattice.positions):,}"),
                *self._downstream_plane_rows(cell_centre),
                ("fvm target strength", "Stokes integral of the reconstructed FVM velocity"),
            )
        )

    def _downstream_plane_rows(self, cell_centre: np.ndarray) -> list[log_style.Row]:
        """Return the log rows of the lattice planes that end each region downstream."""
        lattice = self.lattice
        stream = self._config.freestream_velocity_vector
        axis = int(np.argmax(np.abs(stream)))
        side, sign = (1, 1.0) if stream[axis] >= 0.0 else (0, -1.0)
        # Coordinates along the stream, which grow downstream for either direction.
        planes = sign * (
            lattice.box.origin[axis] + lattice.box.spacing * np.arange(lattice.box.shape[axis])
        )
        surface = sign * lattice.transfer_region_bounds[2 * axis + side]
        edge = sign * lattice.remeshing_region_bounds[2 * axis + side]
        weight = lattice.blending_weight.reshape(lattice.box.shape)
        largest_weight = np.moveaxis(weight, axis, 0).reshape(len(planes), -1).max(axis=1)
        values = {
            "last FVM cell centre": np.max(sign * cell_centre[:, axis]),
            "transfer surface": surface,
            "last plane with FVM vorticity": planes[largest_weight > 0.0].max(),
            "first plane of the inset band": planes[planes > surface].min(),
            "last plane of the remeshing region": planes[planes <= edge].max(),
            "first plane of the kept particles": planes[planes > edge].min(),
            "last transfer-lattice plane": planes.max(),
        }
        return [
            (f"{name}, {'xyz'[axis]}", f"{sign * value:.6f}", "m") for name, value in values.items()
        ]

    def _replacement_threshold(self, reference_speed: float, interval: float) -> float:
        """Return the strength threshold in m^3/s of the replacement region for one interval.

        It is ``tau h^3 sqrt(U dt / h)``, so that the strength removed per convective time
        ``h / U`` does not depend on the interval, and at least the threshold of the diffusion
        step at the transfer surface.
        """
        spacing = self._particle_spacing
        threshold = self._config.transfer_removal_threshold * spacing**3
        factor = float(np.sqrt(reference_speed * interval / spacing))
        return max(threshold * factor, self._surface_threshold)

    def transfer(
        self,
        vpm: VPMSolver,
        velocity: np.ndarray,
        velocity_gradient: np.ndarray,
        *,
        interval: float,
        freestream_speed: float,
        reference_speed: float,
        solid_velocity: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> TransferResult:
        """Transfer the vorticity of an FVM state to the particles (root rank).

        Parameters
        ----------
        vpm : VPMSolver
            Particle solver. It keeps its particles if a check of the new ones fails.
        velocity : numpy.ndarray
            Cell velocities in m/s relative to the mesh, in body axes, shape ``(M, 3)``.
        velocity_gradient : numpy.ndarray
            Cell gradients ``G[i, j] = d(u_j)/d(x_i)`` in 1/s, shape ``(M, 3, 3)``.
        interval : float
            Length of the coupling interval in s.
        freestream_speed : float
            Free-stream speed in m/s relative to the mesh.
        reference_speed : float
            Speed in m/s of the flow through the outer boundary, see
            :func:`~openonda.coupler.boundary.reference_speed`.
        solid_velocity : callable, optional
            Velocity in m/s at body points of a deforming solid.

        Raises
        ------
        RuntimeError
            If a check of :func:`transfer_vorticity_to_particles` fails.
        """
        self.step += 1
        vorticity = _vorticity(velocity_gradient)
        scale = float(np.linalg.norm(vorticity, axis=1).mean()) + np.finfo(np.float64).tiny
        self.last_transfer_surface_flow = {
            name: float(np.mean(sign * velocity[cells, axis]))
            for name, (cells, axis, sign) in self._cells_at_face.items()
        }
        self.last_transfer_surface_vorticity = {
            name: float(np.mean(np.abs(vorticity[cells, axis]))) / scale
            for name, (cells, axis, _) in self._cells_at_face.items()
        }
        result = transfer_vorticity_to_particles(
            vpm,
            self.lattice,
            self._fvm_target.evaluate(velocity, velocity_gradient, solid_velocity),
            self._config,
            walls=self.solid_boundary,
            frame=self._frame,
            replacement_threshold=self._replacement_threshold(reference_speed, interval),
            surface_threshold=self._surface_threshold,
            core_radius=self._core_radius,
            kinematic_viscosity=self._kinematic_viscosity,
            courant_number=freestream_speed * interval / self._extension,
        )
        self._report(result)
        return result

    def _report(self, result: TransferResult) -> None:
        """Log a transfer when due, and warn of fluid regions without a moment correction."""
        if self.step % self._config.transfer_diagnostic_interval_steps == 0:
            logger.info(transfer_log_event(self.step, result))
        if result.moment_fallback_component_count:
            logger.warning(
                format_coupler_log(
                    "moment correction fallback",
                    ("coupling step", self.step),
                    (
                        "fluid components without a correction",
                        result.moment_fallback_component_count,
                    ),
                    (
                        "their strength, l1",
                        f"{result.moment_fallback_vortex_strength_l1:.3e}",
                        "m^3/s",
                    ),
                )
            )


__all__ = ["VorticityTransfer", "remeshing_extension_length"]
