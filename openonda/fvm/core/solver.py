"""Incompressible finite-volume solver."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
import gc
import math
from pathlib import Path
import sys
from types import TracebackType
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core import log_style
from openonda.core.cleanup import FailureCollector, on_failure
from openonda.core.clock import time_tolerance
from openonda.core.digest import configuration_digest
from openonda.core.output_events import OutputEvent
from openonda.core.parallel import abort_unless_all_ranks_failed, collective_phase
from openonda.core.profiling import Profiler, Stopwatch
from openonda.core.restart import reset_run_outputs, select_backup
from openonda.core.solution_layout import component_directory, fvm_backup_files
from openonda.core.status import RunStatus
from openonda.runtime import RunConfig, failure_communicator

from ..assemble import convection
from ..assemble.matrix_assembly import prepare_matrix_assembly
from ..assemble.time_integration import TimeLevels
from ..config.case import FVMCase
from ..config.configuration import FVMConfiguration
from ..coupling import CouplerInterfaceMixin
from ..diagnostics import fields as diagnostics
from ..diagnostics.step import StepDiagnostics, build_step_diagnostics
from ..fields import gradients
from ..fields.boundary_values import update_pressure_boundaries, update_velocity_boundaries
from ..fields.least_squares import least_squares_geometry
from ..io import analysis, partitioned_backup, solver_io
from ..io import backup as backup_io
from ..io import logging as step_log
from ..io.mesh_storage import mesh_digest
from ..mesh import geometry
from ..mesh.coupled import configure_cyclic_boundaries
from ..mesh.validation import enforce_quality_thresholds, validate_geometry, validate_topology
from ..motion.rigid import RigidMeshMotion
from ..sampling.executor import execute_samplers
from ..schemes import validate_boundary_conditions
from ..solve.pimple_solver import PIMPLESolver
from ..turbulence import create_model
from .acceptance import AcceptanceLimitError, StepAcceptance
from .boundary_setup import configure_boundaries
from .distribution import construct_mesh, distribute_mesh
from .global_rows import GlobalRows
from .parallel import ParallelContext
from .time_step import (
    MAXIMUM_STEP_RATIO,
    maximum_courant_time_step_size,
    next_event_time,
    step_to_event,
)

if TYPE_CHECKING:
    from openonda.core.schedules import Schedule

    from ..mesh.data import GeometryData, MeshData
    from ..motion.deforming import DeformingMeshMotion


_ACCEPTED, _CANDIDATE, _FAILED = "accepted", "candidate", "failed"


def _initial_velocity_field(values: np.ndarray, n_total: int, n_cells: int) -> np.ndarray:
    """Return the initial velocity in m/s of the cells and boundary faces, ``(n_total, 3)``."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape == (3,):
        return np.tile(values, (n_total, 1))
    if values.shape == (n_cells, 3):
        result = np.zeros((n_total, 3))
        result[:n_cells] = values
        return result
    raise ValueError(
        f"InitialFields.velocity must have shape (3,) or ({n_cells}, 3); got {values.shape}"
    )


class FVMSolver(CouplerInterfaceMixin):
    """Finite-volume solver of incompressible flow with constant density.

    It builds the mesh of an :class:`FVMCase` and solves the SIMPLE, PISO or
    PIMPLE equations on it, step by step. :meth:`run` runs the whole case. Other
    drivers call :meth:`advance`, or :meth:`solve_step` followed by
    :meth:`accept_step`. The solver is a context manager. Under MPI all ranks
    call its methods in the same order.

    Parameters
    ----------
    case : FVMCase
        Definition of the case, the same on every rank.

    Attributes
    ----------
    case : FVMCase
        Definition of the case.
    case_dir, solution_dir, samples_dir : pathlib.Path
        Directory of the case, of its solution and of its samples.
    parallel : ParallelContext
        MPI ranks of the run.
    mesh_data : MeshData
        Cells, faces and patches of the mesh.
    geo_data : GeometryData
        Volumes, areas, centres and interpolation weights of the mesh.
    mesh_quality : MeshQualityReport
        Quality of the mesh of this rank.
    boundaries : list of BoundaryPatchData
        Patches with their boundary conditions.
    velocity : numpy.ndarray
        Velocity in m/s of the cells, then of the boundary faces.
    kinematic_pressure : numpy.ndarray
        Pressure over density in m^2/s^2 of the cells, then of the boundary faces.
    volumetric_face_flux : numpy.ndarray
        Volume flux in m^3/s through each face, positive from its owner to its
        neighbour.
    eddy_viscosity : numpy.ndarray or None
        Eddy viscosity of the cells in m^2/s, ``None`` before the first step or
        without a turbulence model.
    mesh_motion : RigidMeshMotion or DeformingMeshMotion or None
        Motion of the mesh.
    time : float
        Time of the last accepted step in s.
    step : int
        Number of accepted steps.
    time_step_size : float
        Size in s that was selected for the next step.
    solved_time_step_size : float
        Size in s of the last solved step.
    last_diagnostics : StepDiagnostics or None
        Record of the last solved step.
    auto_write : bool
        Whether the scheduled visualization frames are written.
    run_status : RunStatus
        State of the run.
    run_failure : BaseException or None
        Error that ended the run.

    Raises
    ------
    TypeError, ValueError, RuntimeError, FileNotFoundError
        If the case, its mesh or the parallel execution is not valid, or an
        optional dependency is missing.

    Notes
    -----
    The constructor stores a new mesh in ``mesh/<name>_mesh.npz`` and writes
    ``solution/fvm_metadata.json``. It solves nothing.
    """

    def __init__(self, case: FVMCase) -> None:
        if not isinstance(case, FVMCase):
            raise TypeError("FVMSolver requires an FVMCase")
        self.case = case
        configuration = FVMConfiguration.from_case(case)
        self._configuration = configuration
        RunConfig(cpu_cores=case.cores, parallel_mode="mpi").ensure_runtime(sys.argv[0])
        initialization = Stopwatch()
        self.case_dir = case.directory.resolve()
        self.solution_dir = case.solution_directory.resolve()
        self.samples_dir = case.samples_directory.resolve()
        self.parallel = ParallelContext.create(configuration.numerics.execution)
        self._initialize_mesh()

        self.solution_dir.mkdir(parents=True, exist_ok=True)
        self._samplers = configuration.samplers
        if self._samplers:
            self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.logger = log_style.StepLog(
            "FVM",
            self.solution_dir / "fvm.log",
            configuration.logging.schedule,
            enabled=self.parallel.is_root,
            console=configuration.logging.console,
            debug=configuration.logging.mode == "debug",
        )
        self.profiler = Profiler(
            enabled=configuration.logging.detailed_timing,
            parallel=self.parallel,
            output_path=self.solution_dir / "performance.jsonl",
        )
        self.logger.report(log_style.run_header("FVM", "f64"))

        # State of the run
        self.auto_write = True
        self.time = configuration.run.start_time
        self.step = 0
        self.n_committed_time_steps = 0
        self.time_step_size = configuration.numerics.time_step_size
        self.solved_time_step_size = self.time_step_size
        self.previous_time_step_size = self.time_step_size
        # Step size that the Courant number asks for. The next estimate grows from
        # it, and not from a step that was shortened to end at an output time.
        self._courant_time_step_size = self.time_step_size
        self._selected_courant_time_step_size: float | None = None
        self._selected_event_time: float | None = None
        self.max_courant_number = 0.0
        self.max_continuity_error = 0.0
        self.sum_absolute_continuity_error = 0.0
        self.last_diagnostics: StepDiagnostics | None = None
        self.run_status = RunStatus.not_started
        self.run_failure: BaseException | None = None
        self._acceptance = StepAcceptance(configuration.numerics.acceptance)
        self._step_phase = _ACCEPTED
        self._evolution_failure: BaseException | None = None
        self._state_revision = 0
        self._last_backup_state: tuple[int, float, int] | None = None
        self._restart_loaded = False
        self._run_started = False
        self._closed = False
        self._derived_fields: dict[object, np.ndarray] = {}
        self._velocity_boundary_values: dict[int, np.ndarray] = {}
        self._global_rows: dict[str | None, GlobalRows] = {}

        self._initialize_fields()
        self._kinematic_viscosity = float(configuration.numerics.transport.kinematic_viscosity)
        self.turbulence = create_model(
            configuration.numerics.turbulence, self.mesh_data, self.geo_data
        )
        self.eddy_viscosity: np.ndarray | None = None
        self.algorithm = PIMPLESolver(
            self.mesh_data,
            self.geo_data,
            self.boundaries,
            configuration.numerics,
            self.parallel,
            self.profiler,
        )
        self.mesh_motion: RigidMeshMotion | DeformingMeshMotion | None = None
        self._initialize_mesh_motion()
        # A backup belongs to the case and the mesh with these digests.
        self._configuration_sha256 = configuration_digest(configuration.restart_configuration())
        self._mesh_sha256 = (
            self.mesh_data["global_mesh_hash"]
            if self.parallel.is_partitioned
            else mesh_digest(self.mesh_data)
        )
        self.io = solver_io.SolverIO(self)
        self.logger.report(step_log.configuration_report(self, initialization.seconds))
        update_pressure_boundaries(
            self.kinematic_pressure, self.mesh_data, self.geo_data, self.boundaries
        )
        self.io.write_run_metadata(RunStatus.created)

    # Construction
    def _initialize_mesh(self) -> None:
        """Set the mesh of this rank, its geometry and its boundary conditions."""
        configuration = self._configuration
        mesh_data = construct_mesh(self.case, configuration, self.parallel)
        self.mesh_data: MeshData
        self.geo_data: GeometryData
        if self.parallel.is_partitioned:
            self.mesh_data, self.geo_data, self.parallel = distribute_mesh(
                self.parallel, mesh_data, configuration
            )
            # Rank 0 needs the memory of the whole mesh for its matrices and fields.
            del mesh_data
            gc.collect()
        else:
            assert mesh_data is not None
            self.mesh_data = mesh_data
            validate_topology(self.mesh_data)
            self.geo_data = geometry.compute_mesh_geometry(self.mesh_data)

        self.boundaries = self.mesh_data["boundary"]
        with collective_phase(self.parallel.comm, "FVM boundary and mesh checks"):
            configure_boundaries(self.mesh_data, configuration.boundaries)
            validate_boundary_conditions(self.boundaries)
            configure_cyclic_boundaries(self.mesh_data, self.geo_data)
            self.geo_data["gradient_scheme"] = configuration.numerics.schemes.gradient_scheme
            if self.geo_data["gradient_scheme"] == "lsq":
                # The stencils reach across periodic patches and leave out the empty ones.
                self.geo_data.update(least_squares_geometry(self.mesh_data, self.geo_data))
            self.mesh_quality = validate_geometry(self.mesh_data, self.geo_data)
            enforce_quality_thresholds(self.mesh_quality, configuration.mesh_quality)
        prepare_matrix_assembly(self.mesh_data)

    def _initialize_fields(self) -> None:
        """Set the initial velocity, pressure and face flux with their earlier time levels."""
        n_cells = self.mesh_data["n_cells"]
        n_total = n_cells + self.mesh_data["n_faces"] - self.mesh_data["n_interior_faces"]
        initial = self._configuration.initial_conditions
        self.velocity = _initial_velocity_field(initial.velocity, n_total, n_cells)
        self.kinematic_pressure = np.full(n_total, float(initial.kinematic_pressure))
        self.velocity_old = self.velocity.copy()
        self.velocity_older = self.velocity.copy()
        self._set_velocity_ghosts()
        self.parallel.exchange_halo(self.velocity[:n_cells])
        self.parallel.exchange_halo(self.kinematic_pressure[:n_cells])
        self._reset_face_fluxes()

    def _reset_face_fluxes(self) -> None:
        """Compute the face flux of all time levels from the velocity."""
        self.volumetric_face_flux = convection.compute_volumetric_face_flux(
            self.velocity, self.mesh_data, self.geo_data
        )
        self.volumetric_face_flux_old = self.volumetric_face_flux.copy()
        self.volumetric_face_flux_older = self.volumetric_face_flux.copy()

    def _set_velocity_ghosts(self) -> None:
        """Set the velocity of the boundary faces from the cells.

        Without a face flux, the velocity of the owner cell tells inflow from
        outflow on ``inlet_outlet`` and ``freestream`` patches.
        """
        n_interior = self.mesh_data["n_interior_faces"]
        owner_flux = np.zeros(self.mesh_data["n_faces"])
        owner_flux[n_interior:] = np.einsum(
            "ij,ij->i",
            self.velocity[self.mesh_data["owners"][n_interior:]],
            self.geo_data["face_area_vector"][n_interior:],
        )
        update_velocity_boundaries(
            self.velocity, owner_flux, self.boundaries, self.mesh_data, self.geo_data
        )

    def set_initial_velocity(self, values: np.ndarray | Callable[[np.ndarray], np.ndarray]) -> None:
        """Set the velocity of the cells before the first step.

        Parameters
        ----------
        values : numpy.ndarray or callable
            Velocity in m/s as for :meth:`set_initial_state`, or a function that returns it
            for the cell centres in m, shape ``(n_cells, 3)``.
        """
        if callable(values):
            values = values(self.geo_data["cell_centre"][: self.mesh_data["n_cells"]])
        self.set_initial_state(values)

    def set_initial_state(
        self, velocity: np.ndarray, kinematic_pressure: np.ndarray | None = None
    ) -> None:
        """Set the velocity and the pressure of the cells before the first step.

        The boundary conditions give the values on the boundary faces, and all
        time levels start from these fields.

        Parameters
        ----------
        velocity : numpy.ndarray
            Velocity in m/s, shape ``(n_cells, 3)``. On a partitioned mesh the
            cells are those of this rank with its halo cells, whose values are
            taken from the ranks that own them.
        kinematic_pressure : numpy.ndarray or None
            Pressure over density in m^2/s^2, shape ``(n_cells,)``. ``None``
            keeps the present pressure.

        Raises
        ------
        RuntimeError
            If the solver has made a step.
        ValueError
            If an array has another shape or values that are not finite. The
            fields are then unchanged.
        """
        self._ensure_evolution_usable()
        if self.n_committed_time_steps or self.step or self._step_phase != _ACCEPTED:
            raise RuntimeError("Initial state can only be set before the first time step")
        n_cells = self.mesh_data["n_cells"]
        velocity = np.asarray(velocity, dtype=np.float64)
        if velocity.shape != (n_cells, 3) or not np.all(np.isfinite(velocity)):
            raise ValueError(
                f"Initial velocity must be finite with shape ({n_cells}, 3); got {velocity.shape}"
            )
        if kinematic_pressure is not None:
            pressure = np.asarray(kinematic_pressure, dtype=np.float64)
            if pressure.shape != (n_cells,) or not np.all(np.isfinite(pressure)):
                raise ValueError(
                    f"Initial kinematic_pressure must be finite with shape ({n_cells},); "
                    f"got {pressure.shape}"
                )
            self.kinematic_pressure[:n_cells] = pressure
        self.velocity[:n_cells] = velocity
        self.parallel.exchange_halo(self.velocity[:n_cells])
        self._set_velocity_ghosts()
        self.velocity_old[:] = self.velocity
        self.velocity_older[:] = self.velocity
        self._reset_face_fluxes()
        update_pressure_boundaries(
            self.kinematic_pressure, self.mesh_data, self.geo_data, self.boundaries
        )
        self._fields_changed()

    # Fields that follow from the solution
    def _fields_changed(self) -> None:
        """Forget the fields derived from the velocity, the pressure, the flux or the mesh.

        Every change of these ends with this call, on all ranks. The revision
        tells whether a frame or a backup already holds the present fields.
        """
        self._derived_fields.clear()
        self._state_revision += 1

    def _derived_field(self, key: object, compute: Callable[[], np.ndarray]) -> np.ndarray:
        """Return a field that is computed once for the present solution."""
        if key not in self._derived_fields:
            self._derived_fields[key] = compute()
        return self._derived_fields[key]

    def _velocity_gradient(self) -> np.ndarray:
        """Return the velocity gradient in 1/s."""
        return self._derived_field(
            "velocity_gradient",
            lambda: gradients.gradient(self.velocity, self.mesh_data, self.geo_data),
        )

    def _vorticity_field(self) -> np.ndarray:
        """Return the vorticity of the cells in 1/s."""
        return self._derived_field(
            "vorticity",
            lambda: diagnostics.vorticity_from_gradient(
                self._velocity_gradient()[: self.mesh_data["n_cells"]]
            ),
        )

    def _courant_field(self, time_step_size: float) -> np.ndarray:
        """Return the Courant number of the cells for a step size in s."""

        def compute() -> np.ndarray:
            # On a moving mesh the fluid is convected by the flux relative to the faces.
            flux = self.volumetric_face_flux
            if self.mesh_motion is not None:
                flux = flux - self.mesh_motion.mesh_face_flux
            return diagnostics.compute_courant_number(
                flux, time_step_size, self.mesh_data, self.geo_data
            )

        return self._derived_field(("courant", float(time_step_size)), compute)

    @property
    def n_owned_cells(self) -> int:
        """Number of cells of this rank without its halo cells."""
        return self.parallel.n_owned if self.parallel.is_partitioned else self.mesh_data["n_cells"]

    def _measure_maximum_courant_number(self, time_step_size: float) -> float:
        """Return the largest Courant number of all cells for a step size in s."""
        courant = self._courant_field(time_step_size)[: self.n_owned_cells]
        return float(self.parallel.global_max(float(np.max(courant, initial=0.0))))

    def _measure_continuity_error(self) -> None:
        """Measure how far the face flux is from conserving mass."""
        error = diagnostics.compute_continuity_error(self.volumetric_face_flux, self.mesh_data)
        error = np.abs(error[: self.n_owned_cells])
        divergence = error / self.geo_data["cell_volume"][: self.n_owned_cells]
        self.max_continuity_error = float(
            self.parallel.global_max(float(np.max(divergence, initial=0.0)))
        )
        self.sum_absolute_continuity_error = float(self.parallel.global_sum(float(np.sum(error))))

    def compute_effective_viscosity(self) -> float | np.ndarray:
        """Update the eddy viscosity and return the effective viscosity in m^2/s.

        Returns
        -------
        float or numpy.ndarray
            The molecular viscosity, plus the eddy viscosity of every cell when
            there is a turbulence model.

        Raises
        ------
        NonFiniteSolutionError
            If an eddy viscosity is not finite.
        """
        if self.turbulence is None:
            return self._kinematic_viscosity
        self.eddy_viscosity = self.turbulence.compute_eddy_viscosity(self._velocity_gradient())
        self.parallel.exchange_halo(self.eddy_viscosity)
        return self._kinematic_viscosity + self.eddy_viscosity

    # Moving mesh
    def _initialize_mesh_motion(self) -> None:
        """Move the mesh to its initial place and set the velocity of its walls."""
        motion = self.case.mesh_motion
        if motion is None:
            return
        previous_surface = np.array(self.geo_data["face_area_vector"])
        if motion.deformation is None:
            self.mesh_motion = RigidMeshMotion(motion, self)
        else:
            from ..motion.deforming import DeformingMeshMotion

            self.mesh_motion = DeformingMeshMotion(motion, self)
        self._carry_face_fluxes(previous_surface)
        self.mesh_motion.update_boundaries()
        self.volumetric_face_flux_old[:] = self.volumetric_face_flux
        self.volumetric_face_flux_older[:] = self.volumetric_face_flux
        self._fields_changed()
        # An elastically mounted body starts from the fluid force of the initial fields.
        self.mesh_motion.accept(self.time)

    def _carry_face_fluxes(
        self, previous_surface: np.ndarray, *, include_current: bool = True
    ) -> None:
        """Carry the stored face fluxes onto faces whose area vectors have changed."""
        if np.array_equal(previous_surface, self.geo_data["face_area_vector"]):
            return
        levels = [
            (self.volumetric_face_flux_old, self.velocity_old),
            (self.volumetric_face_flux_older, self.velocity_older),
        ]
        if include_current:
            levels.append((self.volumetric_face_flux, self.velocity))
        for flux, velocity in levels:
            self.mesh_motion.reexpress_flux(flux, velocity, previous_surface)

    def move_mesh(self, time_step_size: float) -> None:
        """Move the mesh from its accepted place to that at the end of the next step.

        :meth:`solve_step` calls this itself. A driver calls it before, when it
        needs the mesh at the end of the step for its boundary data. A second
        call for the same step does nothing, and neither does a call for a mesh
        that stands still.

        Parameters
        ----------
        time_step_size : float
            Size of the next step in s.
        """
        motion = self.mesh_motion
        target = self.time + float(time_step_size)
        if motion is None or motion.time == target:
            return
        with self.profiler.section("move mesh"):
            previous_mesh_flux = motion.mesh_face_flux.copy()
            previous_surface = motion.move_to(target)
            if motion.carries_absolute_flux:
                # The cell volumes change with the deformation, so that a relative
                # flux would not conserve mass on the new faces.
                self._carry_face_fluxes(previous_surface)
            else:
                # The flux relative to a rigid mesh moves with the faces. This is exact for
                # fluid that moves with the mesh, and for fluid at rest or a mesh in steady
                # motion. The earlier fluxes keep their Rhie-Chow part.
                self.volumetric_face_flux += motion.mesh_face_flux - previous_mesh_flux
                self._carry_face_fluxes(previous_surface, include_current=False)
        with self.profiler.section("update mesh boundaries"):
            motion.update_boundaries()
        self._fields_changed()

    def apply_velocity_boundaries(self, time: float) -> None:
        """Set the boundary velocities that depend on time.

        Parameters
        ----------
        time : float
            Time in s at which the velocities of the case are taken.
        """
        for index, condition in enumerate(self._configuration.velocity_boundaries):
            velocity = condition.velocity.at(time)
            previous = self._velocity_boundary_values.get(index)
            if previous is not None and np.array_equal(previous, velocity):
                continue
            for patch_name in condition.patches:
                if condition.normal_only:
                    self._set_normal_velocity(patch_name, velocity)
                else:
                    n_faces = len(self.gather_boundary_face_area(patch_name))
                    self.set_dirichlet_velocity_boundary_condition(
                        np.tile(velocity, (n_faces, 1)), patch_name
                    )
            self._velocity_boundary_values[index] = velocity

    def _set_normal_velocity(self, patch_name: str, velocity: np.ndarray) -> None:
        """Prescribe the normal part of a velocity on a patch without shear.

        A slip patch without a normal velocity is a slip patch again.
        """
        normals = self.gather_boundary_face_normal(patch_name)
        normal_velocity = normals @ velocity
        self.set_mixed_velocity_boundary_condition(
            normal_velocity, np.zeros_like(normals), patch_name
        )
        is_slip = any(
            condition.name == patch_name and condition.velocity_type == "slip"
            for condition in self._configuration.boundaries
        )
        is_still = self.parallel.bcast(bool(np.all(np.abs(normal_velocity) <= 1.0e-12)))
        patch = self._local_patch(patch_name)
        if is_slip and is_still and patch is not None:
            patch["velocity_type"] = "slip"
            del patch["normal_velocity_field"], patch["tangential_velocity_normal_gradient_field"]

    # Choice of the step size
    @property
    def event_schedules(self) -> tuple[Schedule, ...]:
        """Schedules of the log, the frames, the backups and the samplers.

        A time step ends at each of their times.
        """
        configuration = self._configuration
        schedules = [configuration.logging.schedule]
        if self.auto_write and configuration.output.schedule is not None:
            schedules.append(configuration.output.schedule)
        if configuration.backup.schedule is not None:
            schedules.append(configuration.backup.schedule)
        return (*schedules, *(sampler.schedule for sampler in self._samplers))

    def _courant_time_step_sizes(self) -> tuple[float, float]:
        """Return the step size in s that the Courant number asks for, and its limit.

        The limit also keeps the ratio to the last step below
        :data:`MAXIMUM_STEP_RATIO`. A fixed step size is returned as it is.
        """
        if self._step_phase != _ACCEPTED:
            raise RuntimeError("A candidate FVM step is pending; accept or restore it first")
        numerics = self._configuration.numerics
        if numerics.time_step_control is None:
            return numerics.time_step_size, numerics.time_step_size
        size = maximum_courant_time_step_size(
            self._courant_time_step_size,
            self._measure_maximum_courant_number(self._courant_time_step_size),
            numerics.time_step_control,
        )
        return size, min(size, MAXIMUM_STEP_RATIO * self.solved_time_step_size)

    def courant_time_step_limit(self) -> float:
        """Return the largest size in s of the next step, without regard to output times."""
        return self._courant_time_step_sizes()[1]

    def select_next_time_step_size(
        self,
        *,
        additional_event_schedules: Sequence[Schedule] = (),
        stop_time: float | None = None,
    ) -> float:
        """Select the size in s of the next step and return it.

        The step ends at the next output time or at the end of the run if it
        would pass it. An adaptive step is one of equal steps to that time.

        Parameters
        ----------
        additional_event_schedules : sequence of Schedule
            Schedules of a driver, whose times also end a step.
        stop_time : float or None
            End in s of the present interval of a driver.

        Raises
        ------
        RuntimeError
            If a solved step has not been accepted.
        ValueError
            If ``stop_time`` is not later than the present time.
        """
        estimate, limit = self._courant_time_step_sizes()
        end_time = float(self._configuration.run.end_time)
        if stop_time is not None:
            if not math.isfinite(stop_time) or stop_time <= self.time:
                raise ValueError("stop_time must be finite and later than the accepted FVM time")
            end_time = min(end_time, float(stop_time))
        event_time = next_event_time(
            (*self.event_schedules, *additional_event_schedules), self.time, end_time
        )
        self.time_step_size, self._selected_event_time = step_to_event(
            limit,
            self.time,
            event_time,
            is_adaptive=self._configuration.numerics.time_step_control is not None,
        )
        self._selected_courant_time_step_size = estimate
        return self.time_step_size

    # Solution of one step
    def _ensure_evolution_usable(self) -> None:
        """Refuse to continue after a step has failed."""
        if self._evolution_failure is not None:
            raise RuntimeError(
                "FVMSolver is terminally invalid after a failed physical step; "
                "load a compatible accepted backup before continuing"
            ) from self._evolution_failure

    def _mark_evolution_failure(self, error: BaseException) -> None:
        """Record the error of a failed step, after which the fields are not usable."""
        self._evolution_failure = error
        self._step_phase = _FAILED
        self.run_status = RunStatus.failed
        self.run_failure = error
        # An error of the log must not hide that of the step.
        with suppress(Exception):
            self.logger.warning(f"step failed: {type(error).__name__}: {error}")

    def _accept_restored_state(self) -> None:
        """Continue from the fields and the clock that a backup has put into the solver."""
        self._selected_courant_time_step_size = None
        self._selected_event_time = None
        self.last_diagnostics = None
        self._step_phase = _ACCEPTED
        self._evolution_failure = None
        self._fields_changed()

    def _time_levels(self, time_step_size: float) -> TimeLevels:
        """Return the earlier time levels of a step; the first step of a run has only one."""
        scheme = self._configuration.numerics.schemes.time_scheme
        if scheme != "backward" or self.n_committed_time_steps < 1:
            return TimeLevels(time_step_size, self.velocity_old, self.volumetric_face_flux_old)
        return TimeLevels(
            time_step_size,
            self.velocity_old,
            self.volumetric_face_flux_old,
            self.velocity_older,
            self.volumetric_face_flux_older,
            self.previous_time_step_size,
        )

    def _candidate_time_step_size(self, requested: float | None) -> float:
        """Return the size in s of the step to solve, which stays the same for a repeated solve."""
        if self._step_phase == _CANDIDATE:
            size = self.solved_time_step_size
            if requested is not None and not math.isclose(
                requested, size, rel_tol=0.0, abs_tol=1.0e-14
            ):
                raise RuntimeError(
                    "Repeated FVM solves for one physical step must use the same time-step size"
                )
            return size
        size = float(self.time_step_size if requested is None else requested)
        if not math.isfinite(size) or size <= 0.0:
            raise ValueError("FVM time-step size must be finite and positive")
        return size

    def solve_step(self, time_step_size: float | None = None) -> dict[str, float]:
        """Solve the equations of the next step without advancing the time.

        A driver may call this several times for one step, with other boundary
        values each time, and then calls :meth:`accept_step`. Each solve starts
        from the last fields and advances the same accepted ones.

        Parameters
        ----------
        time_step_size : float or None
            Size of the step in s, ``None`` for the selected size. It is the
            same for all solves of a step.

        Returns
        -------
        dict[str, float]
            Residual of each equation. :attr:`last_diagnostics` has the whole
            record.

        Raises
        ------
        RuntimeError
            If an earlier step or a linear solve failed, or the step size
            differs from that of the solve before.
        AcceptanceLimitError
            If the step exceeds a limit of the case.
        ValueError
            If the step size is not finite and positive.
        """
        self._ensure_evolution_usable()
        if self.run_status in {RunStatus.not_started, RunStatus.created}:
            self.run_status = RunStatus.running
        step_size = self._candidate_time_step_size(time_step_size)
        self.solved_time_step_size = step_size
        with on_failure(self._mark_evolution_failure):
            self.move_mesh(step_size)
            # The fields derived from the last solution take 13 values per cell, memory
            # that the assembly needs.
            self._derived_fields.clear()
            with self.profiler.section("effective viscosity"):
                effective_viscosity = self.compute_effective_viscosity()
            self.volumetric_face_flux, residuals = self.algorithm.step(
                self.velocity,
                self.kinematic_pressure,
                self.volumetric_face_flux,
                effective_viscosity,
                self._time_levels(step_size),
                mesh_face_flux=(
                    None if self.mesh_motion is None else self.mesh_motion.mesh_face_flux
                ),
                velocity_gradient=self._derived_fields.pop("velocity_gradient", None),
            )
            self._fields_changed()
            step_log.record_convergence(self.logger, residuals)
            with self.profiler.section("continuity diagnostics"):
                self._measure_continuity_error()
                step_log.record_continuity(
                    self.logger, self.max_continuity_error, self.sum_absolute_continuity_error
                )
            with self.profiler.section("acceptance checks"):
                self.last_diagnostics = build_step_diagnostics(self, step_size, residuals)
                self.last_diagnostics = self._acceptance.check(self.last_diagnostics)
                for warning in self.last_diagnostics.warnings:
                    self.logger.warning(warning)
        self._step_phase = _CANDIDATE
        return residuals

    def accept_step(self, *, defer_output: bool = False, time: float | None = None) -> None:
        """Accept the solved step: advance the time and the earlier time levels.

        Parameters
        ----------
        defer_output : bool, default=False
            Whether the caller writes the output of the step later with
            :meth:`write_step_output`.
        time : float or None
            Time in s at the end of the step in the clock of a driver. It may
            differ from the sum of the step sizes by round-off. ``None`` takes
            the sum.

        Raises
        ------
        RuntimeError
            If no step was solved.
        ValueError
            If ``time`` is not that of the end of the step.
        """
        self._ensure_evolution_usable()
        if self._step_phase != _CANDIDATE:
            raise RuntimeError("Cannot accept an FVM step before a successful solve")
        size = self.solved_time_step_size
        end_time = self.time + size
        if time is not None:
            if not math.isclose(time, end_time, rel_tol=1.0e-12, abs_tol=1.0e-9 * size):
                raise ValueError(
                    f"Imposed FVM time {time!r} s does not follow {self.time!r} s "
                    f"by one time step of {size!r} s"
                )
            end_time = float(time)
        with self.profiler.section("field history"):
            self.velocity_older[:] = self.velocity_old
            self.velocity_old[:] = self.velocity
            self.volumetric_face_flux_older[:] = self.volumetric_face_flux_old
            self.volumetric_face_flux_old[:] = self.volumetric_face_flux
            self.n_committed_time_steps += 1
            self.step += 1
            self.time = end_time
        if self.mesh_motion is not None:
            with self.profiler.section("accept mesh motion"):
                self.mesh_motion.accept(self.time)
        self.io.run_metadata_written = False
        self.previous_time_step_size = size
        self._courant_time_step_size = (
            size
            if self._selected_courant_time_step_size is None
            else self._selected_courant_time_step_size
        )
        self._selected_courant_time_step_size = None
        self._selected_event_time = None
        self._acceptance.accept()
        self._step_phase = _ACCEPTED
        if not defer_output:
            self.write_step_output()

    def advance(
        self,
        *,
        defer_output: bool = False,
        time: float | None = None,
        time_step_size: float | None = None,
    ) -> None:
        """Select, solve and accept one step.

        Parameters
        ----------
        defer_output : bool, default=False
            Whether the caller writes the output of the step later with
            :meth:`write_step_output`.
        time : float or None
            Time in s at the end of the step in the clock of a driver (see
            :meth:`accept_step`).
        time_step_size : float or None
            Size in s that a driver has selected. ``None`` calls
            :meth:`select_next_time_step_size`.

        Raises
        ------
        RuntimeError, ValueError, FloatingPointError, AcceptanceLimitError
            If a solved step has not been accepted, a solve fails or the step
            exceeds a limit.
        """
        self._ensure_evolution_usable()
        if self._step_phase != _ACCEPTED:
            raise RuntimeError("A candidate FVM step is pending; call accept_step() first")
        if time_step_size is None:
            size = self.select_next_time_step_size()
            if time is None:
                time = self._selected_event_time
        else:
            size = self.time_step_size = self._candidate_time_step_size(time_step_size)
        self.apply_velocity_boundaries(self.time + size)
        self.profiler.begin_step(self.step + 1, self.time, size)
        self.logger.begin_step(self.step + 1, self.time + size, size)
        accepted = False
        try:
            self.solve_step(size)
            control = self._configuration.numerics.time_step_control
            step_log.record_courant(
                self.logger,
                size,
                self.max_courant_number,
                None if control is None else control.maximum,
            )
            self.accept_step(defer_output=defer_output, time=time)
            accepted = True
        finally:
            self._finish_step_timing(accepted)

    def _finish_step_timing(self, accepted: bool) -> None:
        """Close the step in the profiler and the log.

        After a failed step an error here is dropped, so that it does not hide
        that of the step.
        """
        try:
            iterations: dict[str, float] = {}
            for result in self.algorithm.last_linear_results:
                key = f"{result.equation or 'linear'} iterations"
                iterations[key] = iterations.get(key, 0.0) + float(result.iterations)
            record = self.profiler.end_step(details=iterations)
            published = step_log.end_step(
                self.logger, self.profiler.step_seconds, accepted=accepted
            )
            if record is not None and published:
                step_log.record_profile(self.logger, record)
        except BaseException:
            if accepted:
                raise

    # Output
    def _state(self) -> tuple[int, float, int]:
        """Return what identifies the accepted fields in this run."""
        return self.step, self.time, self._state_revision

    def _require_accepted_state(self) -> None:
        if self._step_phase != _ACCEPTED:
            raise RuntimeError("Output requires an accepted FVM state")

    def write_initial_output(self) -> None:
        """Write the first frame and the samplers with ``initial=True``.

        :meth:`run` calls this before the first step, and another driver does so
        itself. After a restart, or with ``RunPlan(initial_output=False)``, it
        does nothing.
        """
        if self._restart_loaded or not self._configuration.run.initial_output:
            return
        if self.auto_write:
            self.write_vtk()
        execute_samplers(self, OutputEvent.initial)

    def write_step_output(self) -> None:
        """Write the diagnostics of the accepted step and the output that is due."""
        self._require_accepted_state()
        configuration = self._configuration
        clock = (self.step, self.time, self.solved_time_step_size)
        with (
            self.profiler.section("diagnostics output"),
            collective_phase(self.parallel.comm, "diagnostics output"),
        ):
            self.io.write_step_diagnostics()
        with self.profiler.section("samplers"):
            execute_samplers(self, OutputEvent.accepted_step)
        if self.eddy_viscosity is not None and configuration.logging.schedule.is_due(*clock):
            self._log_eddy_viscosity()

        frames = configuration.output.schedule
        if self.auto_write and frames is not None and frames.is_due(*clock):
            with self.profiler.section("visualization output"):
                self.write_vtk()

        end_time = configuration.run.end_time
        at_end = self.time >= end_time - time_tolerance(end_time)
        backup = configuration.backup
        if (backup.schedule is not None and backup.schedule.is_due(*clock)) or (
            backup.write_at_end and at_end
        ):
            with self.profiler.section("restart backup"):
                self._save_new_backup()
        if at_end and not self._run_started:
            self.run_status = RunStatus.completed
            self.io.write_run_metadata(self.run_status)

    def _log_eddy_viscosity(self) -> None:
        """Record the range and the mean of the eddy viscosity in the log."""
        n_owned = self.n_owned_cells
        total = self.parallel.global_sum(float(np.sum(self.eddy_viscosity[:n_owned])))
        n_cells = self.parallel.global_sum(n_owned)
        step_log.record_turbulence(
            self.logger,
            self.last_diagnostics.min_eddy_viscosity,
            self.last_diagnostics.max_eddy_viscosity,
            total / n_cells,
            self._kinematic_viscosity,
        )

    def write_final_output(self) -> None:
        """Write the last frame and the samplers that are due at the end.

        :meth:`run` calls this after the last step, and another driver does so
        itself. A frame of the same fields is not written twice. With
        ``RunPlan(final_output=False)`` it does nothing.
        """
        self._require_accepted_state()
        if not self._configuration.run.final_output:
            return
        if self.auto_write and self.io.last_vtk_state != self._state():
            self.write_vtk()
        execute_samplers(self, OutputEvent.final)

    def write_vtk(self) -> None:
        """Write the accepted fields as a frame for ParaView.

        The file ``solution/fvm/fvm_{step:06d}.vtu``, or ``.pvtu`` on a
        partitioned mesh, holds the velocity, the pressure, the Courant number,
        the vorticity, the volume and size of the cells and the eddy viscosity.
        ``solution/fvm.pvd`` lists all frames. The walls of a moving mesh are
        written to ``solution/walls/`` in the same way. An error of a writer in
        the background is raised by :meth:`flush_output`.
        """
        self.io.write_vtk()

    def flush_output(self) -> None:
        """Wait for the frames that are being written, and raise the error of a writer."""
        self.io.flush()
        self.logger.flush()

    # Backups
    def _backup_path(self, step: int) -> Path:
        """Return the backup of a step in ``solution/fvm``; a directory on a partitioned mesh."""
        suffix = "" if self.parallel.is_partitioned else ".npz"
        return component_directory(self.solution_dir, "fvm") / f"fvm_{step:06d}{suffix}"

    def _save_new_backup(self) -> None:
        """Write a backup unless the present fields have one."""
        if self._last_backup_state != self._state():
            self.save_backup()
            self._last_backup_state = self._state()

    def save_backup(self, path: str | Path | None = None) -> Path:
        """Write the accepted fields and their time levels to a backup.

        Parameters
        ----------
        path : str or pathlib.Path or None
            File, or directory on a partitioned mesh. ``None`` takes
            ``solution/fvm/fvm_{step:06d}``, with the suffix ``.npz`` for a file.

        Returns
        -------
        pathlib.Path
            Path of the backup on every rank.

        Raises
        ------
        RuntimeError
            If a solved step has not been accepted, or a step failed.
        """
        with collective_phase(self.parallel.comm, "FVM backup accepted state"):
            self._ensure_evolution_usable()
            if self._step_phase != _ACCEPTED:
                raise RuntimeError("Cannot save a restart while an unaccepted FVM candidate exists")
        path = self._backup_path(self.step) if path is None else Path(path)
        with collective_phase(self.parallel.comm, "output flush before restart"):
            self.flush_output()
        if self.parallel.is_partitioned:
            path = Path(partitioned_backup.save_partitioned_backup(self, path))
        else:
            with collective_phase(self.parallel.comm, "restart backup"):
                if self.parallel.is_root:
                    backup_io.save_backup(self, path)
        # A run that starts from this backup has no preconditioners to reuse. This one
        # drops its own, so that both take the same steps.
        self.algorithm.rebuild_preconditioners()
        self.logger.event(f"Restart backup written: {path}", immediate=True)
        return path

    def load_backup(self, path: str | Path) -> None:
        """Continue from a backup, and remove later rows from the output files.

        Parameters
        ----------
        path : str or pathlib.Path
            Backup of the same mesh and numerical settings from
            :meth:`save_backup`.

        Raises
        ------
        ValueError, RuntimeError
            If the backup is damaged or belongs to another case, or an output
            file cannot be changed.
        """
        with collective_phase(self.parallel.comm, "output flush before restart"):
            self.flush_output()
        if self.parallel.is_partitioned:
            partitioned_backup.load_partitioned_backup(self, path)
        else:
            backup_io.load_backup(self, path)
        with collective_phase(self.parallel.comm, "restart output rewind"):
            if self.parallel.is_root:
                self.io.rewind_histories(self.time)
        self._restart_loaded = True
        self._last_backup_state = self._state()

    def start_from(self, selection: str | Path = "latest") -> bool:
        """Choose the state from which the run starts.

        Parameters
        ----------
        selection : {'latest', 'initial'} or path, default='latest'
            ``latest`` loads the backup of the highest step in
            ``solution/fvm``, or keeps the initial state when there is none.
            ``initial`` keeps the initial state and deletes the output of an
            earlier run. A path loads that backup.

        Returns
        -------
        bool
            Whether a backup was loaded.

        Raises
        ------
        RuntimeError
            If ``initial`` is chosen after a step or a restart.
        """
        if selection != "initial":
            with collective_phase(self.parallel.comm, "restart selection"):
                path = (
                    select_backup(selection, fvm_backup_files(self.solution_dir))
                    if self.parallel.is_root
                    else None
                )
            path = self.parallel.bcast(path)
            if path is not None:
                self.load_backup(path)
                self.logger.event(
                    f"Continuing from {path}: step {self.step}, time {self.time:.17g}"
                )
                return True

        with collective_phase(self.parallel.comm, "initial state selection"):
            if self.step or self._step_phase != _ACCEPTED or self._restart_loaded:
                raise RuntimeError(
                    "start_from('initial') requires a new FVM solver before advancing"
                )
        with collective_phase(self.parallel.comm, "initial output reset"):
            if self.parallel.is_root:
                reset_run_outputs(
                    self.solution_dir,
                    kind="fvm",
                    samples_dir=self.samples_dir,
                    sample_names={sampler.name for sampler in self._samplers},
                )
                # A time before that of every row empties the tables.
                self.io.rewind_histories(-1.0e100)
        self.io.initial_run_selected = True
        return False

    # Run
    def run(self, *, start_from: str | Path | None = "latest") -> None:
        """Run the case to its end time, once.

        This writes the first output, makes the steps, writes the last output
        and a backup, and closes the solver.
        ``solution/fvm_metadata.json`` holds the status of the run.

        Parameters
        ----------
        start_from : {'latest', 'initial'}, path or None, default='latest'
            State from which the run starts (see :meth:`start_from`); ``None``
            keeps the present one.

        Raises
        ------
        RuntimeError, FloatingPointError
            If a step or an output fails. The first error is raised after all
            ranks have closed their files.
        """
        if self._run_started:
            raise RuntimeError("FVMSolver.run() may be called only once")
        self._run_started = True
        self.run_status = RunStatus.running
        cleanup = FailureCollector()
        failure = cleanup.run(self._run_to_end, start_from)
        if failure is not None:
            self.run_failure = failure
            self.run_status = RunStatus.failed
            # The closing phases are collective, which only ranks that all failed may enter.
            abort_unless_all_ranks_failed(failure_communicator(self.parallel.comm), failure)
        # Every rank enters all closing phases, so that none waits for a rank that has failed.
        for action in (
            lambda: self._in_collective_phase("final output flush", self.flush_output),
            lambda: self._in_collective_phase(
                "solver metadata", lambda: self.io.write_run_metadata(self.run_status)
            ),
            lambda: self._in_collective_phase(
                "solver close", lambda: self.close(failure=cleanup.failure)
            ),
        ):
            cleanup.run(action)
            if cleanup.failure is not None:
                self.run_failure = cleanup.failure
                self.run_status = RunStatus.failed
        cleanup.raise_first()

    def _run_to_end(self, start_from: str | Path | None) -> None:
        """Make the steps and the output of :meth:`run`."""
        if start_from is not None:
            self.start_from(start_from)
        self._ensure_evolution_usable()
        self.apply_velocity_boundaries(self.time)
        self.write_initial_output()
        if start_from is not None and not self._restart_loaded:
            self._save_new_backup()
        end_time = self._configuration.run.end_time
        while self.time < end_time - time_tolerance(end_time):
            self.advance()
        self.write_final_output()
        if self._configuration.backup.write_at_end or start_from is not None:
            self._save_new_backup()
        self.run_status = RunStatus.completed

    def _in_collective_phase(self, name: str, action: Callable[[], object]) -> None:
        """Call ``action`` on all ranks and raise its error on all of them."""
        with collective_phase(self.parallel.comm, name):
            action()

    def close(self, *, failure: BaseException | None = None) -> None:
        """Close the writers, the linear solvers and the log. A second call does nothing.

        Parameters
        ----------
        failure : BaseException or None
            Error that ended the run, for the log.
        """
        if self._closed:
            return
        cleanup = FailureCollector()
        cleanup.run(self.io.close)
        cleanup.run(self.algorithm.close)
        if failure is not None:
            # The metadata phase is collective, which only ranks that all failed may enter.
            abort_unless_all_ranks_failed(failure_communicator(self.parallel.comm), failure)
        if failure is not None and self.run_status not in {RunStatus.failed, RunStatus.unstable}:
            self.run_status = RunStatus.failed
        if not self.io.run_metadata_written:
            cleanup.run(
                self.io.write_run_metadata,
                self.run_status if cleanup.failure is None else RunStatus.failed,
            )
        cleanup.run(
            step_log.close_log,
            self.logger,
            status=self.run_status,
            failure=failure,
            profiler=self.profiler,
        )
        cleanup.raise_first()
        self._closed = True

    def __enter__(self) -> FVMSolver:
        return self

    def __exit__(
        self,
        _error_type: type[BaseException] | None,
        error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close(failure=error)

    # Analysis by the case
    def evaluate(self, callback: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Call a function once with the fields of the whole mesh and return its result.

        ``callback(snapshot, *args, **kwargs)`` receives copies of the values of
        all cells and boundary faces, on any number of ranks (see
        :func:`openonda.fvm.io.analysis.evaluate`).
        """
        return analysis.evaluate(self, callback, *args, **kwargs)

    def write_csv(
        self,
        filename: str | Path,
        rows: Iterable[Sequence[object]],
        *,
        columns: Sequence[str],
        append: bool = False,
    ) -> None:
        """Write a table once for all ranks. A relative path is below ``solution/``."""
        analysis.write_csv(self, filename, rows, columns=columns, append=append)

    def restore_history(self, filename: str | Path) -> bool:
        """Delete the rows of a table of the case after the present time.

        A case with a time loop of its own calls this after :meth:`start_from`,
        before it adds rows. A relative path is below ``solution/``.

        Returns
        -------
        bool
            Whether the table already has a row for the present time.
        """
        return self.io.restore_history(filename)


__all__ = ["AcceptanceLimitError", "FVMSolver"]
