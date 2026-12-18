"""Rigid-body motion and wall deformation of the finite-volume mesh.

The prescribed motion classes are the shared ones of
:mod:`openonda.core.kinematics`; this package holds the mesh placement, the
elastically mounted body driven by the fluid force, and the moving-mesh
runtime.
"""

from .check import MotionCheckReport, MotionLimits, check_mesh_motion
from .elastic import ElasticMount
from .mesh_motion import MeshDeformation, MeshMotion

__all__ = [
    "ElasticMount",
    "MeshDeformation",
    "MeshMotion",
    "MotionCheckReport",
    "MotionLimits",
    "check_mesh_motion",
]
