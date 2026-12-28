"""Transfer of the configured boundary conditions to the patches of the mesh."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..config.boundaries import BoundaryConfig
from ..mesh.data import BoundaryPatchData, MeshData


def configure_boundaries(mesh_data: MeshData, conditions: Sequence[BoundaryConfig]) -> None:
    """Store the boundary conditions of a case in the patches of its mesh, in place.

    Parameters
    ----------
    mesh_data : MeshData
        Mesh of this rank. A patch can have no faces here.
    conditions : sequence of BoundaryConfig
        Conditions of the case, for any of the patches of the whole mesh.

    Raises
    ------
    ValueError
        If the whole mesh has no patch of that name, or a velocity is neither
        uniform nor given for every face of the patch.
    """
    patches = {patch["name"]: patch for patch in mesh_data["boundary"]}
    # First face and number of faces of each patch of the whole mesh.
    ranges = mesh_data.get("global_boundary_ranges") or {
        name: (patch["start_face"], patch["n_faces"]) for name, patch in patches.items()
    }
    for condition in conditions:
        if condition.name not in ranges:
            raise ValueError(
                f"Configured boundary {condition.name!r} was not found in the mesh; "
                f"its patches are {sorted(ranges)}"
            )
        first_face, n_faces = ranges[condition.name]
        velocity = np.asarray(condition.velocity_value, dtype=np.float64)
        if velocity.shape not in {(3,), (n_faces, 3)}:
            raise ValueError(
                f"Velocity value for patch {condition.name!r} has shape {velocity.shape}; "
                f"expected (3,) or {(n_faces, 3)}"
            )
        patch = patches.get(condition.name)
        if patch is None:
            continue
        if velocity.ndim == 2 and "global_face_id" in mesh_data:
            start = patch["start_face"]
            faces = mesh_data["global_face_id"][start : start + patch["n_faces"]]
            velocity = velocity[faces - first_face]
        _configure_patch(patch, condition, velocity)


def _configure_patch(
    patch: BoundaryPatchData, condition: BoundaryConfig, velocity: np.ndarray
) -> None:
    """Store one condition, with its velocity on the faces of this rank, in a patch."""
    patch["velocity_type"] = condition.velocity_type
    patch["pressure_type"] = condition.pressure_type
    patch["kinematic_pressure_value"] = condition.kinematic_pressure_value
    if condition.mesh_type is not None:
        patch["type"] = condition.mesh_type
    else:
        patch.setdefault("type", "patch")
    if condition.neighbour_patch is not None:
        patch["neighbour_patch"] = condition.neighbour_patch
    if velocity.ndim == 1:
        patch["velocity_value"] = velocity
        patch.pop("velocity_value_field", None)
    else:
        patch["velocity_value_field"] = velocity
