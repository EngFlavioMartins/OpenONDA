"""Configuration of the prescribed motion of an FVM mesh: rigid, optionally with deforming walls.

The motion classes themselves are shared with the VLM surfaces and live in
:mod:`openonda.core.kinematics`; this module adds the initial placement of the
mesh and its description for the run metadata and restart digest.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math

import numpy as np

from openonda.core.deformation import DeformationMotion
from openonda.core.kinematics import RigidMotion, RigidPose, finite_placement, placement_pose

__all__ = ["MeshDeformation", "MeshMotion", "mesh_motion_to_dict"]


@dataclass(frozen=True, slots=True)
class MeshDeformation:
    """Deformation of the wall patches of a mesh and of the cells around them.

    Every mesh point at the distance ``r`` from the nearest point of
    ``patches`` in the placed mesh moves by ``w(r) d(X, t)``, with ``d`` from
    ``kinematics`` and the weight ``w = 1`` up to ``rigid_distance``, then a
    smooth (quintic) decay to zero over ``blend_distance``. The walls thus
    follow ``d`` exactly, the cells next to them keep their shape, and the mesh
    beyond ``rigid_distance + blend_distance`` does not deform. A coupled
    domain keeps its outer boundary outside that distance.

    Parameters
    ----------
    kinematics : DeformationMotion
        Deformation field in body coordinates.
    patches : tuple of str
        Names of the deforming wall patches.
    rigid_distance : float
        Distance in m over which the mesh follows the walls without change.
    blend_distance : float
        Distance in m over which the deformation decays to zero; it should be
        several times the largest displacement to keep the cells in shape.
    """

    kinematics: DeformationMotion
    patches: tuple[str, ...]
    rigid_distance: float
    blend_distance: float

    def __post_init__(self) -> None:
        if not isinstance(self.kinematics, DeformationMotion):
            raise TypeError("MeshDeformation.kinematics must be a DeformationMotion instance")
        patches = (self.patches,) if isinstance(self.patches, str) else tuple(self.patches)
        if not patches or not all(isinstance(name, str) and name for name in patches):
            raise ValueError("MeshDeformation.patches must name at least one patch")
        object.__setattr__(self, "patches", patches)
        rigid = float(self.rigid_distance)
        blend = float(self.blend_distance)
        if not math.isfinite(rigid) or rigid < 0.0:
            raise ValueError("MeshDeformation.rigid_distance must be finite and non-negative")
        if not math.isfinite(blend) or blend <= 0.0:
            raise ValueError("MeshDeformation.blend_distance must be finite and positive")
        object.__setattr__(self, "rigid_distance", rigid)
        object.__setattr__(self, "blend_distance", blend)

    @property
    def outer_distance(self) -> float:
        """Distance in m from the walls beyond which the mesh does not deform."""
        return self.rigid_distance + self.blend_distance

    def weight(self, distance: np.ndarray) -> np.ndarray:
        """Return the blending weight ``w`` for wall distances in m."""
        scaled = np.clip(
            (np.asarray(distance, dtype=np.float64) - self.rigid_distance) / self.blend_distance,
            0.0,
            1.0,
        )
        return 1.0 - scaled**3 * (10.0 - 15.0 * scaled + 6.0 * scaled * scaled)


@dataclass(frozen=True, slots=True)
class MeshMotion:
    """Rigid-body motion of the whole FVM mesh.

    The mesh, every boundary patch on it, and every moment centre on it move
    with ``kinematics``. Wall patches become moving no-slip walls; inlet,
    outlet and freestream values stay in the absolute (inertial) frame. Cell
    velocity and pressure are absolute-frame quantities.

    Parameters
    ----------
    kinematics : RigidMotion
        Motion of the mesh after its initial placement: a prescribed motion,
        or an :class:`~openonda.fvm.motion.elastic.ElasticMount` that the
        fluid force on its wall patches drives.
    translation : array-like, shape (3,) or None
        Initial translation of the constructed mesh in m.
    rotation_degrees : array-like, shape (3,) or None
        Initial rotations about global x, y and z in degrees.
    rotation_centre : array-like, shape (3,) or None
        Pivot of the initial rotation in m, in mesh coordinates.
    deformation : MeshDeformation or None
        Deformation of wall patches and the cells around them, in the mesh
        coordinates before the rigid motion; ``None`` keeps the mesh rigid.
        Use :class:`~openonda.core.kinematics.StaticMotion` as ``kinematics``
        for a body that only deforms.

    Notes
    -----
    The rotation centre of ``kinematics`` is given in the placed (global)
    coordinates. A mesh with ``empty`` patches (a 2-D model) may only move in
    their plane.
    """

    kinematics: RigidMotion
    translation: tuple[float, float, float] | None = None
    rotation_degrees: tuple[float, float, float] | None = None
    rotation_centre: tuple[float, float, float] | None = None
    deformation: MeshDeformation | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kinematics, RigidMotion):
            raise TypeError("MeshMotion.kinematics must be a RigidMotion instance")
        if self.deformation is not None and not isinstance(self.deformation, MeshDeformation):
            raise TypeError("MeshMotion.deformation must be a MeshDeformation or None")
        translation, rotation_degrees, rotation_centre = finite_placement(
            "MeshMotion", self.translation, self.rotation_degrees, self.rotation_centre
        )
        object.__setattr__(self, "translation", translation)
        object.__setattr__(self, "rotation_degrees", rotation_degrees)
        object.__setattr__(self, "rotation_centre", rotation_centre)

    def placement(self) -> RigidPose:
        """Return the initial placement pose of the constructed mesh."""
        return placement_pose(self.translation, self.rotation_degrees, self.rotation_centre)


def _motion_to_dict(motion: RigidMotion) -> dict[str, object]:
    """Describe one rigid motion by class name and constructor fields.

    A field with ``metadata={"restart": False}`` may change when a run is continued
    and stays out of the description.
    """
    data: dict[str, object] = {"type": type(motion).__name__}
    for item in fields(motion):
        if item.metadata.get("restart") is False:
            continue
        value = getattr(motion, item.name)
        if item.name == "components":
            value = [_motion_to_dict(component) for component in value]
        data[item.name] = value
    return data


def mesh_motion_to_dict(motion: MeshMotion) -> dict[str, object]:
    """Describe a mesh motion by its placement and kinematics.

    Velocity functions of a :class:`~openonda.core.kinematics.ManeuverMotion`
    are kept as the function objects; the restart digest identifies them by
    qualified name.
    """
    data: dict[str, object] = {
        "kinematics": _motion_to_dict(motion.kinematics),
        "translation": motion.translation,
        "rotation_degrees": motion.rotation_degrees,
        "rotation_centre": motion.rotation_centre,
    }
    # A rigid motion keeps its earlier description, and so its restart digest.
    if motion.deformation is not None:
        deformation = motion.deformation
        data["deformation"] = {
            "kinematics": _motion_to_dict(deformation.kinematics),
            "patches": list(deformation.patches),
            "rigid_distance": deformation.rigid_distance,
            "blend_distance": deformation.blend_distance,
        }
    return data
