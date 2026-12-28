"""Incompressible finite-volume solver of OpenONDA.

A case is one immutable :class:`FVMCase`; :class:`FVMSolver` constructs and
runs it. Meshes are generated with :mod:`openonda.fvm.mesher`::

    import numpy as np
    from openonda import fvm

    x = np.linspace(0.0, 2.0, 17)
    mesh = fvm.mesher.box_mesh_3d(x, x, np.array([0.0, 0.125]), empty_spanwise=True)
    case = fvm.FVMCase(name="box", run=fvm.RunPlan(end_time=1.0), mesh=mesh, boundaries=...)
    with fvm.FVMSolver(case) as solver:
        solver.run()

The first case of ``docs/user_guide/fvm_cases.md`` gives the boundaries and numerics in full.
"""

from openonda.core.deformation import (
    DeformationMotion,
    FlappingWingDeformation,
    FunctionDeformation,
    PulsatingDeformation,
    TravellingWaveDeformation,
)
from openonda.core.forcing import VelocityRamp
from openonda.core.kinematics import (
    CompositeMotion,
    HeavingMotion,
    ManeuverMotion,
    PitchingMotion,
    RigidMotion,
    RigidPose,
    RotatingMotion,
    SmoothRampMotion,
    StaticMotion,
    TranslatingMotion,
)
from openonda.core.schedules import EverySteps, EveryTime, FinalOnly

from . import mesher
from .config import (
    Backup,
    BoundaryConfig,
    ComputeConfig,
    DiscretizationConfig,
    FVMCase,
    InitialFields,
    LinearSolverConfig,
    LoggingConfig,
    MaximumCourantTimeStep,
    MeshQualityConfig,
    Numerics,
    Output,
    PimpleConfig,
    RunAcceptanceLimits,
    RunPlan,
    Samplers,
    TransportConfig,
    TurbulenceConfig,
    VelocityBoundary,
)
from .core.solver import AcceptanceLimitError, FVMSolver
from .diagnostics.fields import (
    compute_continuity_error,
)
from .grid_study import analyse_grid_study, update_grid_study
from .io.analysis import AnalysisSnapshot
from .motion import (
    ElasticMount,
    MeshDeformation,
    MeshMotion,
    MotionCheckReport,
    MotionLimits,
    check_mesh_motion,
)
from .sampling import ForceSampler, LineSampler, MotionSampler, SurfaceSampler, YPlusSampler

__all__ = [
    "AcceptanceLimitError",
    "AnalysisSnapshot",
    "Backup",
    "BoundaryConfig",
    "CompositeMotion",
    "ComputeConfig",
    "DeformationMotion",
    "DiscretizationConfig",
    "ElasticMount",
    "EverySteps",
    "EveryTime",
    "FVMCase",
    "FVMSolver",
    "FinalOnly",
    "FlappingWingDeformation",
    "ForceSampler",
    "FunctionDeformation",
    "HeavingMotion",
    "InitialFields",
    "LineSampler",
    "LinearSolverConfig",
    "LoggingConfig",
    "ManeuverMotion",
    "MaximumCourantTimeStep",
    "MeshDeformation",
    "MeshMotion",
    "MeshQualityConfig",
    "MotionCheckReport",
    "MotionLimits",
    "MotionSampler",
    "Numerics",
    "Output",
    "PimpleConfig",
    "PitchingMotion",
    "PulsatingDeformation",
    "RigidMotion",
    "RigidPose",
    "RotatingMotion",
    "RunAcceptanceLimits",
    "RunPlan",
    "Samplers",
    "SmoothRampMotion",
    "StaticMotion",
    "SurfaceSampler",
    "TranslatingMotion",
    "TransportConfig",
    "TravellingWaveDeformation",
    "TurbulenceConfig",
    "VelocityBoundary",
    "VelocityRamp",
    "YPlusSampler",
    "analyse_grid_study",
    "check_mesh_motion",
    "compute_continuity_error",
    "mesher",
    "update_grid_study",
]
