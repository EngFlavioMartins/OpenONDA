"""Pressure and viscous loads on boundary patches, and the wall resolution ``y+``."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from ..mesh.data import BoundaryPatchData, GeometryData, MeshData


@dataclass(frozen=True)
class SurfaceLoads:
    """Load of the fluid on one boundary patch.

    Attributes
    ----------
    pressure_force, viscous_force : numpy.ndarray
        Force in N, shape ``(3,)``.
    moment : numpy.ndarray
        Moment of the total force about the moment centre in N*m, shape ``(3,)``.
    wall_power : float
        Power in W the fluid does on the wall: face forces times the wall velocity.
    """

    pressure_force: np.ndarray
    viscous_force: np.ndarray
    moment: np.ndarray
    wall_power: float

    @property
    def total_force(self) -> np.ndarray:
        """Sum of the pressure and the viscous force in N."""
        return self.pressure_force + self.viscous_force

    def __add__(self, other: SurfaceLoads) -> SurfaceLoads:
        """Return the load on two parts of a patch together."""
        return SurfaceLoads(
            self.pressure_force + other.pressure_force,
            self.viscous_force + other.viscous_force,
            self.moment + other.moment,
            self.wall_power + other.wall_power,
        )


@dataclass(frozen=True)
class WallResolution:
    """Smallest, largest and mean ``y+`` over the ``n_faces`` faces of one patch."""

    minimum: float
    maximum: float
    mean: float
    n_faces: int

    def __add__(self, other: WallResolution) -> WallResolution:
        """Return the statistics of two parts of a patch together."""
        n_faces = self.n_faces + other.n_faces
        return WallResolution(
            min(self.minimum, other.minimum),
            max(self.maximum, other.maximum),
            (self.mean * self.n_faces + other.mean * other.n_faces) / n_faces,
            n_faces,
        )


_PatchResult = TypeVar("_PatchResult", SurfaceLoads, WallResolution)


def merge_patch_results(
    parts: Iterable[Mapping[str, _PatchResult]],
) -> dict[str, _PatchResult]:
    """Combine the results per patch name of the ranks that share the patches."""
    merged: dict[str, _PatchResult] = {}
    for part in parts:
        for name, result in part.items():
            merged[name] = merged[name] + result if name in merged else result
    return merged


def _face_viscous_forces(
    velocity: np.ndarray,
    velocity_gradient: np.ndarray,
    dynamic_viscosity: float | np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
    faces: slice,
    normals: np.ndarray,
) -> np.ndarray:
    """Return the viscous force in N of the wall on the fluid at boundary ``faces``.

    The derivative along the normal is that of the boundary diffusion term, the
    difference of the face and the owner velocity over the wall distance; the
    tangential derivatives are those of the owner cell.
    """
    owners = mesh_data["owners"][faces]
    n_cells, n_interior = mesh_data["n_cells"], mesh_data["n_interior_faces"]
    ghosts = slice(n_cells + faces.start - n_interior, n_cells + faces.stop - n_interior)
    difference = velocity[ghosts] - velocity[owners]
    normal_derivative = difference / geo_data["wall_distance"][faces, np.newaxis]
    gradient = velocity_gradient[owners]
    gradient += (
        normals[:, :, np.newaxis]
        * (normal_derivative - np.einsum("fi,fij->fj", normals, gradient))[:, np.newaxis, :]
    )
    divergence = np.trace(gradient, axis1=1, axis2=2)
    traction = (
        normal_derivative
        + np.einsum("fij,fj->fi", gradient, normals)
        - (2.0 / 3.0) * divergence[:, np.newaxis] * normals
    )
    if np.ndim(dynamic_viscosity):
        dynamic_viscosity = dynamic_viscosity[owners, np.newaxis]
    return dynamic_viscosity * traction * geo_data["face_area"][faces, np.newaxis]


def compute_surface_loads(
    velocity: np.ndarray,
    kinematic_pressure: np.ndarray,
    velocity_gradient: np.ndarray,
    dynamic_viscosity: float | np.ndarray,
    density: float,
    mesh_data: MeshData,
    geo_data: GeometryData,
    patches: Sequence[BoundaryPatchData],
    moment_centre: np.ndarray,
    parts: Mapping[str, Callable[[np.ndarray], np.ndarray]] | None = None,
) -> dict[str, SurfaceLoads]:
    """Integrate the pressure and the viscous stress over boundary patches.

    Parameters
    ----------
    velocity : numpy.ndarray
        Velocity in m/s of the cells and the boundary faces, shape ``(n, 3)``.
    kinematic_pressure : numpy.ndarray
        Pressure over density in m^2/s^2, shape ``(n,)``.
    velocity_gradient : numpy.ndarray
        Gradient ``G[cell, i, j] = d u_j / d x_i`` in 1/s of at least the cells.
    dynamic_viscosity : float or numpy.ndarray
        Dynamic viscosity in Pa*s, one value or one per cell.
    density : float
        Density in kg/m^3.
    mesh_data, geo_data : dict
        Mesh and geometry of the solver.
    patches : sequence of dict
        Boundary patches to integrate.
    moment_centre : numpy.ndarray
        Point the moment is taken about in m, shape ``(3,)``.
    parts : mapping of str to callable, optional
        Parts of the patches with a load of their own. A function takes the face
        centres in m, shape ``(n, 3)``, and returns which of them belong to the part.

    Returns
    -------
    dict[str, SurfaceLoads]
        Load of the fluid on every patch, keyed by the patch name, and on every
        part, keyed by ``<patch>/<part>``.
    """
    offset = mesh_data["n_cells"] - mesh_data["n_interior_faces"]
    loads = {}
    for patch in patches:
        faces = slice(patch["start_face"], patch["start_face"] + patch["n_faces"])
        ghosts = slice(offset + faces.start, offset + faces.stop)
        area_vectors = geo_data["face_area_vector"][faces]
        normals = area_vectors / geo_data["face_area"][faces, np.newaxis]
        pressure_forces = density * kinematic_pressure[ghosts, np.newaxis] * area_vectors
        viscous_forces = -_face_viscous_forces(
            velocity, velocity_gradient, dynamic_viscosity, mesh_data, geo_data, faces, normals
        )
        forces = pressure_forces + viscous_forces
        centres = geo_data["face_centre"][faces]
        moments = np.cross(centres - moment_centre, forces)
        powers = np.einsum("fi,fi->f", forces, velocity[ghosts])
        members = {patch["name"]: np.ones(len(centres), dtype=bool)}
        for name, contains in (parts or {}).items():
            members[f"{patch['name']}/{name}"] = np.asarray(contains(centres), dtype=bool)
        for name, member in members.items():
            loads[name] = SurfaceLoads(
                pressure_force=np.sum(pressure_forces[member], axis=0),
                viscous_force=np.sum(viscous_forces[member], axis=0),
                moment=np.sum(moments[member], axis=0),
                wall_power=float(np.sum(powers[member])),
            )
    return loads


def compute_wall_resolution(
    velocity: np.ndarray,
    kinematic_viscosity: float,
    mesh_data: MeshData,
    geo_data: GeometryData,
    patches: Sequence[BoundaryPatchData],
) -> dict[str, WallResolution]:
    """Return ``y+ = u_tau d / nu`` of the first cell at boundary patches.

    ``d`` is the distance from the cell centre to the face plane. The friction
    velocity ``u_tau`` follows from the laminar shear stress of the tangential
    velocity difference over ``d``.

    Parameters
    ----------
    velocity : numpy.ndarray
        Velocity in m/s of the cells and the boundary faces, shape ``(n, 3)``.
    kinematic_viscosity : float
        Molecular kinematic viscosity in m^2/s.
    mesh_data, geo_data : dict
        Mesh and geometry of the solver.
    patches : sequence of dict
        Boundary patches to evaluate. The velocity is relative to the wall on a
        patch of type ``wall``.

    Returns
    -------
    dict[str, WallResolution]
        Statistics over the faces of every patch, keyed by the patch name.
    """
    offset = mesh_data["n_cells"] - mesh_data["n_interior_faces"]
    statistics = {}
    for patch in patches:
        faces = slice(patch["start_face"], patch["start_face"] + patch["n_faces"])
        relative = velocity[mesh_data["owners"][faces]]
        if patch.get("type") == "wall":
            relative = relative - velocity[offset + faces.start : offset + faces.stop]
        normals = geo_data["face_area_vector"][faces] / geo_data["face_area"][faces, np.newaxis]
        normal_velocity = np.sum(relative * normals, axis=1)[:, np.newaxis] * normals
        tangential_speed = np.linalg.norm(relative - normal_velocity, axis=1)
        distance = geo_data["wall_distance"][faces]
        friction_velocity = np.sqrt(kinematic_viscosity * tangential_speed / distance)
        y_plus = friction_velocity * distance / kinematic_viscosity
        statistics[patch["name"]] = WallResolution(
            float(np.min(y_plus)), float(np.max(y_plus)), float(np.mean(y_plus)), len(y_plus)
        )
    return statistics
