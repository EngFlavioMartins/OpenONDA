"""Immutable case definition of one FVM simulation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

from ..motion.mesh_motion import MeshMotion
from ._validation import check_booleans, check_counts, check_types, set_reals, vector_or_field
from .boundaries import BoundaryConfig, VelocityBoundary
from .mesh_quality import MeshQualityConfig
from .numerics import Numerics
from .output import Backup, LoggingConfig, Output, Samplers

VelocityInput: TypeAlias = Sequence[float] | NDArray[np.float64]
MeshMapping: TypeAlias = Mapping[str, object]


class BuildableMesh(Protocol):
    """Mesh generator accepted by :class:`FVMCase`."""

    def build(self) -> MeshMapping | tuple[MeshMapping, object]:
        """Return the mesh mapping, optionally paired with a build report."""
        ...


MeshSource: TypeAlias = (
    str
    | Path
    | MeshMapping
    | BuildableMesh
    | Callable[[], MeshMapping | BuildableMesh | tuple[MeshMapping, object]]
)


@dataclass(frozen=True, slots=True)
class InitialFields:
    """Initial cell-centred velocity and kinematic pressure.

    Parameters
    ----------
    velocity : array-like, default=(0, 0, 0)
        Uniform ``(3,)`` or per-cell ``(n_cells, 3)`` velocity in m/s. The
        cell count is checked once the mesh is constructed.
    kinematic_pressure : float, default=0.0
        Uniform initial ``p/rho`` in m^2/s^2.

    Notes
    -----
    The solver reconstructs boundary ghost values, face fluxes and the time
    history from these interior fields.
    """

    velocity: VelocityInput = (0.0, 0.0, 0.0)
    kinematic_pressure: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "velocity", vector_or_field("InitialFields.velocity", self.velocity)
        )
        set_reals(self, "kinematic_pressure")


@dataclass(frozen=True, slots=True)
class RunPlan:
    """Physical-time span of an FVM run.

    Parameters
    ----------
    end_time : float
        Physical end time in s; greater than ``start_time``.
    start_time : float, default=0.0
        Physical time of the initial state in s.
    initial_output : bool, default=True
        Write the initial visualization frame and the initial samples.
    final_output : bool, default=True
        Write the final visualization frame and the final-only samples.
    """

    end_time: float
    start_time: float = 0.0
    initial_output: bool = True
    final_output: bool = True

    def __post_init__(self) -> None:
        set_reals(self, "end_time", "start_time")
        if self.end_time <= self.start_time:
            raise ValueError("RunPlan.end_time must be greater than start_time")
        check_booleans(self, "initial_output", "final_output")


@dataclass(frozen=True, slots=True, kw_only=True)
class FVMCase:
    """Complete immutable definition of one FVM simulation.

    Parameters
    ----------
    name : str
        Case name used in file names and metadata.
    directory : str or pathlib.Path, default='.'
        Case root. Results go to ``solution/`` and ``samples/`` below it; a
        generated mesh is kept as ``mesh/<mesh_name>_mesh.npz``.
    variant : str or None, default=None
        Optional sub-directory of ``solution/`` and ``samples/`` for one
        variant of the case.
    mesh_name : str or None, default=None
        Stem of the stored mesh, ``name`` when ``None``. Variants that mesh
        differently need their own, or each run rebuilds the other's mesh.
    numerics : Numerics
        Every setting that changes the computed solution.
    initial_conditions : InitialFields
        Initial velocity and kinematic pressure.
    run : RunPlan
        Physical-time span and initial/final output switches.
    output : Output
        Visualization frames.
    samplers : Samplers
        Scientific samplers.
    backup : Backup
        Restart backups.
    logging : LoggingConfig
        Log records.
    mesh : MeshSource
        Mesh mapping, a ``.npz`` file relative to ``directory``, or a mesher
        (an object with ``build()`` or a callable) that returns the mapping.
        Coordinates are in m.
    mesh_quality : MeshQualityConfig
        Mesh-quality limits checked at construction.
    boundaries : tuple[BoundaryConfig, ...]
        Boundary condition of each configured patch.
    velocity_boundaries : tuple[VelocityBoundary, ...]
        Time-dependent velocities imposed on named patches.
    cores : int, default=1
        Number of MPI ranks of the run.
    mesh_motion : MeshMotion or None, default=None
        Prescribed rigid-body motion of the whole mesh; ``None`` is static.
    """

    name: str
    directory: str | Path = "."
    variant: str | None = None
    mesh_name: str | None = None
    numerics: Numerics = field(default_factory=Numerics)
    initial_conditions: InitialFields = field(default_factory=InitialFields)
    run: RunPlan
    output: Output = field(default_factory=Output)
    samplers: Samplers = field(default_factory=Samplers)
    backup: Backup = field(default_factory=Backup)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    mesh: MeshSource
    mesh_quality: MeshQualityConfig = field(default_factory=MeshQualityConfig)
    boundaries: tuple[BoundaryConfig, ...] = ()
    velocity_boundaries: tuple[VelocityBoundary, ...] = ()
    cores: int = 1
    mesh_motion: MeshMotion | None = None

    def __post_init__(self) -> None:
        self._check_names()
        if self.mesh is None:
            raise TypeError("FVMCase.mesh is required")
        check_types(
            self,
            {
                "numerics": Numerics,
                "initial_conditions": InitialFields,
                "run": RunPlan,
                "output": Output,
                "samplers": Samplers,
                "backup": Backup,
                "logging": LoggingConfig,
                "mesh_quality": MeshQualityConfig,
            },
        )
        check_counts(self, "cores", minimum=1)
        if self.mesh_motion is not None and not isinstance(self.mesh_motion, MeshMotion):
            raise TypeError("FVMCase.mesh_motion must be a MeshMotion or None")
        object.__setattr__(self, "directory", Path(self.directory))
        object.__setattr__(self, "boundaries", tuple(self.boundaries))
        object.__setattr__(self, "velocity_boundaries", tuple(self.velocity_boundaries))
        self._check_boundaries()

    def _check_names(self) -> None:
        """Reject names that cannot be used as file names inside the case directory."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("FVMCase.name must be a non-empty string")
        if self.variant is not None and (
            not isinstance(self.variant, str)
            or not self.variant.strip()
            or Path(self.variant).is_absolute()
            or any(part in {"", ".", ".."} for part in Path(self.variant).parts)
        ):
            raise ValueError("FVMCase.variant must be None or a relative sub-directory name")
        if self.mesh_name is not None and (
            not isinstance(self.mesh_name, str)
            or not self.mesh_name.strip()
            or Path(self.mesh_name).name != self.mesh_name
        ):
            raise ValueError("FVMCase.mesh_name must be None or a file-name stem")

    def _check_boundaries(self) -> None:
        """Reject repeated patches and velocity histories of patches without a condition."""
        if any(not isinstance(item, BoundaryConfig) for item in self.boundaries):
            raise TypeError("FVMCase.boundaries must contain BoundaryConfig objects")
        names = [boundary.name for boundary in self.boundaries]
        if len(names) != len(set(names)):
            raise ValueError("FVMCase.boundaries must not repeat a patch name")
        if any(not isinstance(item, VelocityBoundary) for item in self.velocity_boundaries):
            raise TypeError("FVMCase.velocity_boundaries must contain VelocityBoundary objects")
        moved = [patch for item in self.velocity_boundaries for patch in item.patches]
        if unknown := sorted(set(moved) - set(names)):
            raise ValueError(
                f"FVMCase.velocity_boundaries refers to unconfigured patches {unknown}; "
                f"configured patches are {names}"
            )
        if len(moved) != len(set(moved)):
            raise ValueError("Each patch may have only one velocity history")

    @property
    def solution_directory(self) -> Path:
        """Return ``directory/solution`` or ``directory/solution/<variant>``."""
        root = self.directory / "solution"
        return root if self.variant is None else root / self.variant

    @property
    def samples_directory(self) -> Path:
        """Return ``directory/samples`` or ``directory/samples/<variant>``."""
        root = self.directory / "samples"
        return root if self.variant is None else root / self.variant

    @property
    def mesh_path(self) -> Path:
        """Return the path of the stored mesh, ``directory/mesh/<mesh_name>_mesh.npz``.

        A mesh that exists only in the ``assets/`` folder of the case is used there.
        """
        name = f"{self.mesh_name or self.name}_mesh.npz"
        path = self.directory / "mesh" / name
        in_assets = self.directory / "assets" / name
        return in_assets if in_assets.is_file() and not path.is_file() else path
