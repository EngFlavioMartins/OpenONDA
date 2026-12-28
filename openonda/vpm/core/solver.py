"""Solver of the vortex particle method: one case from its initial state to its end time."""

from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from functools import partial
import math
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

from openonda.core.cleanup import FailureCollector, on_failure
from openonda.core.clock import time_tolerance
from openonda.core.errors import NonFiniteSolutionError
from openonda.core.log_style import StepLog
from openonda.core.output_events import OutputEvent
from openonda.core.profiling import Profiler, Stopwatch
from openonda.core.restart import reset_run_outputs
from openonda.core.status import RunStatus

from ..config.case import Numerics, VPMCase
from ..diagnostics.particle_state import (
    ParticleStateError,
    ParticleStateMetrics,
    check_accepted_particle_state,
    measure_particle_state,
)
from ..diagnostics.resolution import particle_resolution_metrics
from ..io.backup import (
    inspect_backup,
    load_backup,
    rewind_vpm_frames,
    save_backup,
    select_vpm_backup,
)
from ..io.frames import write_solution_frames
from ..io.logging import run_finished, run_header, startup
from ..io.metadata import write_vpm_metadata
from ..kernels.base import make_vortex_kernel
from ..numerics.runge_kutta import RungeKutta
from ..particles.container import FIELD_SHAPES, Particles, inside_box
from ..particles.snapshot import ParticleSnapshot, ParticleSnapshotBuffer
from ..physics.diffusion.solenoidal_projection import SolenoidalLatticeProjection
from ..physics.engine import PhysicsEngine
from ..physics.evaluation import ParticleFieldEvaluation
from ..physics.induction.slip_slab import SlipSlabInduction
from ..physics.stage_rhs import (
    ExternalStageContribution,
    FreestreamContribution,
    StageRHS,
    VLMStageContribution,
)
from ..runtime.backend import reset_taichi_backend, start_taichi
from ..runtime.timing import remainder_section
from ..sampling.manager import SamplerManager
from ..stabilization import StabilizationManager
from ..turbulence.spectral_cusp import SpectralCuspClosure
from ..vlm.output import record_forces, record_loading
from ..vlm.solver import VLMSolver
from .evolution import EvolutionStepper

if TYPE_CHECKING:
    from ..config.viscous import ViscousConfig

# Device memory beside the induction workspace, for the particles and the diffusion grid.
_FIELD_MEMORY_BYTES = 1 << 30


def _steps_per_dvh_diffusion(viscous: "ViscousConfig", time_step_size: float) -> int:
    """Return the number of time steps whose diffusion the DVH scheme applies at once.

    The heat kernel needs a minimum width on its lattice, so shorter steps accumulate.
    """
    if (
        viscous.scheme != "dvh"
        or viscous.dvh_grid_spacing is None
        or not viscous.kinematic_viscosity
    ):
        return 1
    return max(1, math.ceil(viscous.dvh_required_time_step_size() / time_step_size))


def _check_molecular_viscosity(numerics: Numerics) -> None:
    """Require the same molecular viscosity for the particles and the lifting surfaces."""
    viscous, vlm = numerics.viscous, numerics.vlm
    particles = 0.0 if viscous.scheme == "none" else viscous.kinematic_viscosity
    if particles is None:
        raise ValueError(
            f"viscous scheme {viscous.scheme!r} requires kinematic_viscosity "
            "when a VLM setup is attached"
        )
    if not math.isclose(vlm.kinematic_viscosity, particles, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError(
            f"the particles have the molecular viscosity {particles!r} m^2/s and the VLM setup "
            f"{vlm.kinematic_viscosity!r} m^2/s; give both the same value"
        )


class VPMSolver:
    """Run one vortex particle case.

    :meth:`run` advances the case to its end time and closes the solver. A program that steps
    the solver itself uses it as a context manager and calls :meth:`advance`. The vortex
    strength of a particle is ``Gamma = omega V`` in m^3/s, with ``omega`` the vorticity and
    ``V`` the particle volume.

    Construction claims the compute device of the process, allocates the particle fields at the
    capacity of the case and creates ``solution/`` and ``samples/``.

    Parameters
    ----------
    case : VPMCase
        Numerics, initial conditions, run plan and output of the case.
    external_clock : bool, default=False
        Let a coupler set the time at the end of each step. Such a solver is stepped by the
        coupler; :meth:`run` is not available.

    Attributes
    ----------
    time : float
        Time in s of the particle state.
    step : int
        Number of steps taken.
    particles : Particles
        Particle fields on the compute device.
    physics : PhysicsEngine
        Induced velocity at arbitrary points, vorticity and diffusion lattice.
    vlm_solver : VLMSolver or None
        Lifting surfaces of the case.
    solution_dir, samples_dir : pathlib.Path
        Output folders, below ``variant`` when the case has one.
    flow_integrals : dict
        Energy, enstrophy, helicity and impulses of the last output that needed them, with the
        entries of :meth:`ParticleFieldEvaluation.compute_flow_integrals` and
        ``vortex_centroid`` in m. Empty before the first one.
    run_status : RunStatus
        State of the run, as in ``vpm_metadata.json``.
    run_failure : BaseException or None
        Error or particle state limit that ended the run.
    """

    def __init__(self, case: VPMCase, *, external_clock: bool = False) -> None:
        if not isinstance(case, VPMCase):
            raise TypeError("VPMSolver requires a VPMCase")
        self.case = case
        self.numerics = case.numerics
        # Raises when the end time is not a whole number of steps
        self._run_final_step = None if external_clock else case.n_steps
        self._external_clock = external_clock
        case_dir = Path(case.directory).resolve()
        self.solution_dir = case_dir / "solution" / (case.variant or "")
        self.samples_dir = case_dir / "samples" / (case.variant or "")

        self.time = 0.0
        self.step = 0
        self.time_step_size = case.numerics.time_step_size
        self._initial_conditions_built = False
        self._n_initial_particles = 0

        self._restart_details: dict[str, Any] | None = None
        self._restart_loaded = False
        self._restart_output_time: float | None = None
        # Particle count of a backup at the end time, which is not loaded
        self._restart_particle_count: int | None = None

        self.run_status = RunStatus.not_started
        self.run_failure: BaseException | None = None
        self._evolution_failure: BaseException | None = None
        self._run_started = False
        self._run_clock: Stopwatch | None = None
        self._run_initial_step = 0
        self._run_initial_time = 0.0
        self.wall_time = 0.0

        self._last_backup_state: tuple | None = None
        self._last_frame_state: tuple | None = None
        # State whose velocity the particle field holds, from the diagnostics of an output event
        # to its backup
        self._velocity_valid_for: tuple | None = None
        self.flow_integrals: dict[str, Any] = {}
        self._particle_resolution_metrics: dict[str, float] = {}
        self._accepted_state_metrics: ParticleStateMetrics | None = None
        self._particle_snapshot_buffers: dict[str, ParticleSnapshotBuffer] = {}

        # Boxes (xmin, xmax, ymin, ymax, zmin, zmax) in m: particles inside do not set the
        # Lagrangian CFL number. The coupler excludes the particles the FVM replaces.
        self.strain_excluded_bounds: tuple[tuple[float, ...], ...] | None = None
        # Translation in m and velocity in m/s of the particle frame in the inertial frame, when
        # a coupler lets the particles follow a moving mesh: output is in the inertial frame.
        self.output_frame: tuple[np.ndarray, np.ndarray] | None = None

        self._backend_claimed = False
        self._closed = False
        self._mesh_cleanup_failure: BaseException | None = None
        self.logger = StepLog(
            "VPM",
            self.solution_dir / "vpm.log",
            case.logging.schedule,
            console=case.logging.console,
            debug=case.logging.mode == "debug",
        )
        with on_failure(lambda _: self._release_after_failed_construction()):
            self.solution_dir.mkdir(parents=True, exist_ok=True)
            self.samples_dir.mkdir(parents=True, exist_ok=True)
            self._initialize_numerics()
            self._initialize_backend()
            self._initialize_particles_and_physics()
            self._initialize_diffusion()
            self._initialize_evolution()
            self._sampler_manager = SamplerManager(self)
            startup(self)
            write_vpm_metadata(self, status=RunStatus.created)

    def __enter__(self) -> "VPMSolver":
        """Return the solver; :meth:`close` runs when the block exits."""
        return self

    def __exit__(self, _exc_type: object, exc: BaseException | None, _traceback: object) -> None:
        """Close the solver, attaching cleanup errors to a pending exception."""
        self.close(failure=exc)

    # Construction

    def _release_after_failed_construction(self) -> None:
        """Release the log and the compute device; a further error must not hide the first."""
        with suppress(Exception):
            self.logger.close()
        if self._backend_claimed:
            with suppress(Exception):
                reset_taichi_backend(solver=self)
            self._backend_claimed = False

    def _initialize_numerics(self) -> None:
        """Set the attributes that follow from the numerical settings."""
        numerics, viscous = self.numerics, self.numerics.viscous
        self.precision = numerics.precision
        self.accumulator_dtype = ti.f64 if self.precision == "f64" else ti.f32
        self.np_dtype = np.float64 if self.precision == "f64" else np.float32
        self.write_precision = self.case.output.precision
        self.particle_kernel = numerics.particle_kernel
        self.flow_model = numerics.turbulence.flow_model
        self.viscous_scheme = viscous.scheme
        self.stabilization_config = numerics.stabilization
        self.state_limits = numerics.state_limits
        self.induction = numerics.induction.build()

        self._n_steps_per_dvh_diffusion = _steps_per_dvh_diffusion(viscous, self.time_step_size)
        self._n_steps_since_dvh_diffusion = 0
        if viscous.scheme == "rwm" and viscous.particle_spacing and viscous.kinematic_viscosity:
            limit = viscous.rwm_accuracy_time_step_size()
            if self.time_step_size > limit * (1.0 + 1e-6):
                self.logger.warning(
                    "RWM time step exceeds the accuracy limit",
                    ("time step", self.time_step_size, "s"),
                    ("accuracy limit", limit, "s"),
                    ("criterion", "particle spacing squared / (4 * kinematic viscosity)"),
                )

    def _initialize_backend(self) -> None:
        """Start Taichi on the compute device of the case."""
        numerics = self.numerics
        workspace = self.induction.estimated_workspace_bytes(numerics.max_n_particles)
        self.induction_workspace_bytes = workspace
        self.compute_device = start_taichi(
            self,
            device=self.case.run.runtime_compute_device or numerics.compute_device,
            precision=self.precision,
            debug=self.case.logging.mode == "debug",
            random_seed=numerics.random_seed,
            supported_devices=self.induction.supported_devices,
            minimum_pool_bytes=workspace + _FIELD_MEMORY_BYTES if workspace else 0,
            logger=self.logger,
        )
        self._backend_claimed = True
        self.logger.report(run_header(self.precision, str(self.compute_device)))
        # The first step output describes the state; until then the log stays quiet
        self.logger.muted = True

    def _initialize_particles_and_physics(self) -> None:
        """Allocate the particle fields and bind the induction method."""
        numerics = self.numerics
        capacity = numerics.max_n_particles
        self.particles = Particles(
            max_n_particles=capacity, float_dtype=self.precision, logger=self.logger
        )
        self.particles.set_freestream_velocity(numerics.freestream_velocity)
        self.physics = PhysicsEngine(
            particle_kernel=self.particle_kernel,
            max_n_particles=capacity,
            accumulator_dtype=self.accumulator_dtype,
        )
        self.induction.bind(self.physics, kernel=make_vortex_kernel(self.particle_kernel))
        self.physics.induction = self.induction
        self.integrator = RungeKutta(
            numerics.integrator, max_n_particles=capacity, dtype=self.accumulator_dtype
        )
        self.field_diagnostics = ParticleFieldEvaluation(
            self.particle_kernel, self.accumulator_dtype, self.logger
        )

    def _initialize_diffusion(self) -> None:
        """Configure the diffusion lattice and the turbulence closure that acts on it."""
        numerics, viscous, lattice = self.numerics, self.numerics.viscous, self.physics.lattice
        lattice.core_radius_ratio = float(viscous.core_radius_ratio)
        # A GPU allocates the diffusion grid once. Slip planes also need a fixed lattice, whose
        # nodes their images meet.
        fixed_lattice = self.compute_device in {"metal", "vulkan", "cuda"} or isinstance(
            self.induction, SlipSlabInduction
        )
        if viscous.scheme in {"dvh", "gbd"} and fixed_lattice:
            if viscous.scheme == "dvh":
                spacing, padding = viscous.dvh_grid_spacing, viscous.dvh_domain_padding
            else:
                spacing, padding = viscous.gbd_grid_spacing, viscous.gbd_domain_padding
            if numerics.domain_bounds is None or spacing is None:
                raise ValueError(
                    "DVH and GBD on a GPU or between slip planes require domain_bounds and a "
                    "grid spacing: the diffusion grid is allocated once"
                )
            lattice.configure_domain(numerics.domain_bounds, spacing, padding)
        self.solenoidal_projection = (
            SolenoidalLatticeProjection()
            if viscous.scheme == "gbd" and viscous.gbd_solenoidal_projection
            else None
        )
        turbulence = numerics.turbulence
        self.spectral_closure = (
            SpectralCuspClosure(
                kolmogorov_constant=turbulence.kolmogorov_constant,
                cutoff_wavenumber=turbulence.cutoff_wavenumber,
                use_cuda=self.compute_device == "cuda",
            )
            if turbulence.model == "spectral_cusp"
            else None
        )

    def _initialize_evolution(self) -> None:
        """Build the particle control, the lifting surfaces and the time stepper."""
        self.stabilization = StabilizationManager(self)
        active = self.stabilization.active_mechanisms()
        if active:
            self.logger.section(
                "stabilization", *(("  " + mechanism, "active") for mechanism in active)
            )
        providers: list[ExternalStageContribution] = [FreestreamContribution(self.particles)]
        self.vlm_solver: VLMSolver | None = None
        if self.numerics.vlm is not None:
            _check_molecular_viscosity(self.numerics)
            self.vlm_solver = VLMSolver(self.numerics.vlm, self.logger)
            self.vlm_solver.wake_kernel = self.induction.kernel
            self.vlm_solver.generate_mesh()
            self.vlm_solver.check_coupling_stability(
                self.time_step_size, self.numerics.freestream_velocity
            )
            providers.insert(0, VLMStageContribution(self.vlm_solver, self.physics))
        # Detailed timing waits for the device around every phase; the timer of the whole step
        # does not
        self.profiler = Profiler(enabled=self.case.logging.detailed_timing, synchronize=ti.sync)
        self.physics.lattice.profiler = self.profiler
        self.physics.lattice.logger = self.logger
        self.stage_rhs = StageRHS(
            self.induction,
            providers=tuple(providers),
            # Core spreading changes every core radius before the first stage
            retain_strength_rate=self.viscous_scheme != "cs",
            profiler=self.profiler,
        )
        self.stepper = EvolutionStepper(self)

    # Time stepping

    @property
    def time_step_size(self) -> float:
        """Time-step size in s."""
        return self._time_step_size

    @time_step_size.setter
    def time_step_size(self, value: float) -> None:
        """Set the time-step size and start the clock at the current state."""
        self._time_step_size = value
        self._anchor_clock()

    def _anchor_clock(self) -> None:
        """Count the time of the next steps from the current state."""
        self._clock_base_step = self.step
        self._clock_base_time = self.time

    def _clock_time(self, step: int) -> float:
        """Return the time in s of ``step``.

        It is computed from the base state, so its round-off does not grow with the steps.
        """
        return self._clock_base_time + (step - self._clock_base_step) * self._time_step_size

    @staticmethod
    def synchronize() -> None:
        """Wait until the compute device has finished its queued work."""
        ti.sync()

    def advance(self, *, defer_output: bool = False, time: float | None = None) -> None:
        """Advance the particles by one time step and write the output that is due.

        Parameters
        ----------
        defer_output : bool, default=False
            Leave the output to a later :meth:`write_step_output`, so that a coupler can change
            the particles first.
        time : float or None, default=None
            Time in s at the end of the step, for a solver built with ``external_clock=True``.
            It must equal ``time + time_step_size`` to round-off.

        Notes
        -----
        A step that fails leaves the particles in an undefined state; the solver then accepts no
        further step until :meth:`load_backup`.
        """
        self._require_valid_state()
        self._build_initial_conditions()
        self.logger.muted = False
        if time is not None:
            self._check_imposed_time(time)
        if not self._run_started:
            self.run_status = RunStatus.running
        step_clock = Stopwatch()
        with on_failure(self._mark_evolution_failure):
            self.stepper.advance(time=time)
        if time is not None:
            self._anchor_clock()
        if defer_output:
            return
        self.write_step_output()
        self.logger.section("STEP TIMING", ("Step total wall time", step_clock.seconds, "s"))

    def _check_imposed_time(self, time: float) -> None:
        """Require that ``time`` follows the current time by one step of an external clock."""
        if not self._external_clock:
            raise ValueError("An imposed time requires VPMSolver(case, external_clock=True)")
        expected = self.time + self.time_step_size
        if not math.isclose(time, expected, rel_tol=1.0e-12, abs_tol=1.0e-9 * self.time_step_size):
            raise ValueError(
                f"Imposed VPM time {time!r} s does not follow {self.time!r} s "
                f"by one time step of {self.time_step_size!r} s"
            )

    def _require_valid_state(self) -> None:
        """Raise when an earlier step has failed."""
        if self._evolution_failure is not None:
            raise RuntimeError(
                "an earlier step failed, so the particles are not valid; load a backup first"
            ) from self._evolution_failure

    def _mark_evolution_failure(self, error: BaseException) -> None:
        """Remember the error that left the particles in an undefined state."""
        if self._evolution_failure is None:
            self._evolution_failure = error
        self.run_status = RunStatus.failed
        self.run_failure = self._evolution_failure

    # Runs

    def start_from(self, selection: str | Path = "latest") -> bool:
        """Select the state from which the run starts.

        Parameters
        ----------
        selection : str or pathlib.Path, default='latest'
            ``"initial"`` starts from the initial conditions and deletes the output of an earlier
            run. ``"latest"`` loads the latest backup in ``solution/vpm/``, or does as
            ``"initial"`` when there is none. A path loads that backup.

        Returns
        -------
        bool
            Whether a backup was loaded.
        """
        path = None
        if selection != "initial":
            path = select_vpm_backup(selection, self.solution_dir)
        if path is None:
            self._start_from_initial_conditions()
            return False
        self._continue_from(path)
        return True

    def _start_from_initial_conditions(self) -> None:
        """Delete the output of an earlier run."""
        if self.step or self.time or self._restart_loaded:
            raise RuntimeError("start_from='initial' requires a new VPM solver before advancing")
        reset_run_outputs(
            self.solution_dir,
            kind="vpm",
            samples_dir=self.samples_dir,
            sample_names=self._sampler_manager.owned_names(),
        )

    def _continue_from(self, path: Path) -> None:
        """Load a backup and report it."""
        self.load_backup(path)
        self.logger.event(f"Continuing from {path}: step {self.step}, time {self.time:.17g}")

    def _start_run_from(self, selection: str | Path) -> bool:
        """Select the initial state of :meth:`run`; return whether steps remain to be done.

        A backup that already reaches the end time is checked but not loaded.
        """
        path = None
        if selection != "initial":
            path = select_vpm_backup(selection, self.solution_dir)
        if path is None:
            self._start_from_initial_conditions()
            return True
        found = inspect_backup(self, path)
        if found.step < self._run_final_step:
            self._continue_from(path)
            return True
        self.step, self.time = found.step, found.time
        self._anchor_clock()
        self._restart_loaded = True
        self._restart_particle_count = found.n_particles
        self._initial_conditions_built = True
        self.logger.event(
            f"Latest backup already reaches the end time: step {self.step}, time {self.time:.17g}"
        )
        return False

    def run(self, *, start_from: str | Path | None = "latest") -> None:
        """Run the case to its end time and close the solver.

        A failure is raised after the log, the metadata and the samplers for failed runs are
        written. With ``state_limit_action="stop"`` in the run plan, a particle state beyond its
        limits ends the run without an error: :attr:`run_status` and :attr:`run_failure` tell why.

        Parameters
        ----------
        start_from : str, pathlib.Path or None, default='latest'
            Initial state, as in :meth:`start_from`; ``None`` continues from the state in memory.
        """
        if self._external_clock:
            raise RuntimeError("An externally clocked VPM solver must be advanced by its driver")
        if self._run_started:
            raise RuntimeError("VPMSolver.run() may be called only once")
        steps_remain = True
        with on_failure(lambda error: self.close(failure=error)):
            if start_from is not None:
                steps_remain = self._start_run_from(start_from)
        self._run_started = True
        self._run_clock = Stopwatch()
        self._run_initial_step, self._run_initial_time = self.step, self.time

        failure: BaseException | None = None
        limit: ParticleStateError | None = None
        if steps_remain:
            try:
                limit = self._run_steps(save_initial_state=start_from is not None)
            except BaseException as error:
                failure = error
        self._run_clock.stop()
        self.run_failure = failure or limit
        if failure is not None:
            self.run_status = RunStatus.failed
        elif limit is None:
            self.run_status = RunStatus.completed
        else:
            self.run_status = RunStatus.resolution_lost if limit.restartable else RunStatus.unstable
        for finalize in (
            lambda: run_finished(self, self.run_status, self.run_failure),
            lambda: write_vpm_metadata(self, status=self.run_status),
            self.close,
        ):
            error = FailureCollector().run(finalize)
            if error is not None and failure is None:
                failure = self.run_failure = error
                self.run_status = RunStatus.failed
        if failure is not None:
            raise failure

    def _run_steps(self, *, save_initial_state: bool) -> ParticleStateError | None:
        """Advance to the end time with all output.

        Returns the limit of the particle state that stopped the run early, or None.
        """
        self._build_initial_conditions()
        if save_initial_state and not self._restart_loaded:
            self.save_backup()
        self.run_status = RunStatus.running
        write_vpm_metadata(self, status=self.run_status)
        self.logger.muted = False
        if self._restart_loaded:
            self._sampler_manager.resume()
        self.write_initial_output()
        limit: ParticleStateError | None = None
        while self.step < self._run_final_step:
            try:
                self.advance()
            except ParticleStateError as error:
                if self.case.run.state_limit_action == "raise":
                    raise
                if not error.restartable:
                    return error
                limit = error
                break
        with on_failure(partial(self._note_state_limit, limit)):
            self._write_end_backup()
            self.write_final_output()
        return limit

    @staticmethod
    def _note_state_limit(limit: ParticleStateError | None, error: BaseException) -> None:
        """Tell in an error of the final output which limit had stopped the run."""
        if limit is not None:
            error.add_note(f"Final output followed a particle state limit: {limit!r}")

    def _build_initial_conditions(self) -> None:
        """Add the particles of the initial conditions, once."""
        if self._initial_conditions_built:
            return
        for initial_condition in self.case.initial_conditions:
            particles = initial_condition.build()
            self.add_vortex_particles(
                position=particles.position,
                velocity=particles.velocity,
                vortex_strength=particles.vortex_strength,
                core_radius=particles.core_radius,
                particle_volume=particles.particle_volume,
                kinematic_viscosity=particles.kinematic_viscosity,
                group_id=particles.group_id,
                zone_id=particles.zone_id,
            )
        self._n_initial_particles = len(self.particles)
        self._initial_conditions_built = True

    def _reached_end_time(self) -> bool:
        """Tell whether the state is that of the end of the run."""
        if not self._external_clock:
            return self.step >= self._run_final_step
        final_time = float(self.case.run.end_time)
        return self.time >= final_time - time_tolerance(final_time)

    @property
    def elapsed_wall_time(self) -> float:
        """Wall-clock time in s of the run, or of the steps when :meth:`run` is not used."""
        return self.wall_time if self._run_clock is None else self._run_clock.seconds

    def close(self, *, failure: BaseException | None = None) -> None:
        """Release the compute device and close the log.

        A solver that was stepped without :meth:`run` first records ``completed`` in its metadata
        when it has reached the end time, and ``partial`` otherwise.

        Parameters
        ----------
        failure : BaseException or None, default=None
            Error that is being raised; an error of the cleanup is attached to it as a note.
        """
        if self._closed:
            return
        cleanup = FailureCollector(self._mesh_cleanup_failure)
        if cleanup.failure is None and isinstance(self.induction, SlipSlabInduction):
            self._mesh_cleanup_failure = cleanup.run(self.induction.close_mesh_session)
        mesh_failure = cleanup.failure
        cleanup.run(self.stage_rhs.close)
        for buffer in self._particle_snapshot_buffers.values():
            cleanup.run(buffer.destroy)
        self._particle_snapshot_buffers = {}
        if not self._run_started and self._initial_conditions_built:
            if self._evolution_failure is not None or mesh_failure is not None:
                self.run_status = RunStatus.failed
            elif self._reached_end_time():
                self.run_status = RunStatus.completed
            else:
                self.run_status = RunStatus.partial
            cleanup.run(write_vpm_metadata, self, status=self.run_status)
        self.logger.close()
        if (
            self._backend_claimed
            and mesh_failure is None
            and cleanup.run(reset_taichi_backend, solver=self) is None
        ):
            self._backend_claimed = False
        if cleanup.failure is None:
            self._closed = True
        elif failure is None:
            raise cleanup.failure
        else:
            failure.add_note(f"VPM cleanup also failed: {cleanup.failure!r}")

    # Output

    def write_initial_output(self) -> None:
        """Write the frame and the samples of the initial state.

        :meth:`run` calls it before the first step; a coupler calls it once at the start of a new
        run. After a restart, or without ``initial_output`` in the run plan, it does nothing.
        """
        if self._restart_loaded or not self.case.run.initial_output:
            return
        self._require_valid_state()
        self._build_initial_conditions()
        self.logger.muted = False
        self._update_output_diagnostics()
        self.write_vtk()
        self._sampler_manager.dispatch(OutputEvent.initial)

    def write_step_output(self) -> None:
        """Check the particle state and write the backup, frame and samples that are due.

        :meth:`advance` calls it unless ``defer_output=True``.
        """
        self.logger.muted = False
        clock = Stopwatch()
        with remainder_section(self.profiler, "Particle state checks"):
            self._check_particle_state()
        check_seconds = clock.lap()
        with remainder_section(self.profiler, "Flow and VLM diagnostics"):
            if self.vlm_solver is not None:
                record_forces(
                    self.vlm_solver, self.particle_vortex_strength, self.time, self.samples_dir
                )
                record_loading(self.vlm_solver, self.time, self.samples_dir)
            if self._sampler_manager.flow_integrals_due():
                self._update_flow_integrals()
        diagnostics_seconds = clock.lap()
        with remainder_section(self.profiler, "Backups, frames and samplers"):
            now = (self.step, self.time, self.time_step_size)
            backup_schedule = self.case.backup.schedule
            if backup_schedule is not None and backup_schedule.is_due(*now):
                self.save_backup()
            frame_schedule = self.case.output.schedule
            if frame_schedule is not None and frame_schedule.is_due(*now):
                self.write_vtk()
            # Only the backup of this event uses the velocity of its diagnostics
            self._velocity_valid_for = None
            self._sampler_manager.dispatch(OutputEvent.accepted_step)
        self.logger.section(
            "OUTPUT TIMING",
            ("Particle state checks", check_seconds, "s"),
            ("Flow and VLM diagnostics", diagnostics_seconds, "s"),
            ("Backups, frames and samplers", clock.lap(), "s"),
        )

    def write_final_output(self) -> None:
        """Write the frame and the samples of the final state.

        :meth:`run` calls it after the last step; a coupler calls it once at the end of the run.
        A run that stopped early also writes every sampler without a sample of the last state.
        Without ``final_output`` in the run plan it does nothing.
        """
        if not self.case.run.final_output:
            return
        self._update_output_diagnostics()
        if self._last_frame_state != self._state_key():
            self.write_vtk()
        if self._reached_end_time():
            self._sampler_manager.dispatch(OutputEvent.final)
        else:
            self._sampler_manager.write_all(OutputEvent.final)

    def flush_output(self) -> None:
        """Write the buffered log; all other output is written at once."""
        self.logger.flush()

    def write_vtk(self) -> Path:
        """Write the particles, and the lifting surfaces if any, for ParaView.

        Returns
        -------
        pathlib.Path
            ``solution/vpm/vpm_{step:06d}.vtu``, which ``solution/vpm.pvd`` lists. The surfaces
            are in ``solution/vlm/`` and ``solution/vlm.pvd``.
        """
        self._velocity_valid_for = None
        self._update_written_fields()
        frame = write_solution_frames(self)
        self._last_frame_state = self._state_key()
        return frame

    def save_backup(self, path: str | Path | None = None) -> Path:
        """Write a backup from which the run can continue.

        Parameters
        ----------
        path : str, pathlib.Path or None, default=None
            HDF5 file. ``None`` writes ``solution/vpm/vpm_{step:06d}.h5`` and the run metadata.

        Returns
        -------
        pathlib.Path
            The backup file.
        """
        clock = Stopwatch()
        self._update_written_fields()
        ti.sync()
        preparation_seconds = clock.lap()
        written = save_backup(self, path or self.solution_dir / "vpm" / f"vpm_{self.step:06d}.h5")
        self.logger.section(
            "BACKUP TIMING",
            ("Field preparation", preparation_seconds, "s"),
            ("File writing", clock.lap(), "s"),
        )
        if path is None:
            self._last_backup_state = self._state_key()
            status = RunStatus.running if self._run_started else RunStatus.partial
            write_vpm_metadata(self, status=status)
        return written

    def load_backup(
        self,
        path: str | Path,
        *,
        time_step_size: float | None = None,
        allowed_config_differences: Collection[str] = (),
        expected_config_differences: Mapping[str, tuple[object, object]] | None = None,
    ) -> None:
        """Restore the state of a backup.

        The numerical settings of the case must equal those of the backup, except for the
        differences allowed here. Samples and frames after the restored time are deleted.

        Parameters
        ----------
        path : str or pathlib.Path
            HDF5 file written by :meth:`save_backup`.
        time_step_size : float or None, default=None
            Continue with this time-step size in s. Not available for DVH, whose backup does not
            hold the diffusion time of the skipped steps.
        allowed_config_differences : collection of str, default=()
            Settings that may differ, as dotted paths such as ``"induction.theta"``.
        expected_config_differences : mapping or None, default=None
            ``path: (stored value, present value)``, required for settings that hold several
            values. ``config.restart_changes.MISSING_CONFIGURATION_VALUE`` marks a missing one.
        """
        if time_step_size is not None:
            if isinstance(time_step_size, bool) or not isinstance(time_step_size, Real):
                raise TypeError("time_step_size override must be a real number")
            time_step_size = float(time_step_size)
            if not math.isfinite(time_step_size) or time_step_size <= 0.0:
                raise ValueError("time_step_size override must be finite and positive")
            if self.viscous_scheme == "dvh":
                raise ValueError(
                    "DVH cannot continue with another time_step_size: the backup does not hold "
                    "the diffusion time of the steps since the last diffusion"
                )
        load_backup(
            self,
            Path(path),
            time_step_size=time_step_size,
            allowed_config_differences=allowed_config_differences,
            expected_config_differences=expected_config_differences,
        )
        self._anchor_clock()
        self._evolution_failure = None
        self.run_failure = None
        self._restart_loaded = True
        self._restart_output_time = self.time
        self._initial_conditions_built = True
        self._sampler_manager.rewind(self.time)
        rewind_vpm_frames(self.solution_dir, self.step, self.time)
        self._last_backup_state = self._state_key()

    def _write_end_backup(self) -> None:
        """Write the backup of the end of the run, unless this state has one."""
        if not self.case.backup.write_at_end or self._last_backup_state == self._state_key():
            return
        self._update_output_diagnostics()
        self._velocity_valid_for = self._velocity_key()
        self.save_backup()

    def _state_key(self) -> tuple[int, float, int]:
        """Identify the particle state, for output that is written once per state."""
        return (self.step, self.time, self.particles.state_revision)

    def _velocity_key(self) -> tuple:
        """Identify the particle state and the sources that determine its velocity."""
        return (
            *self._state_key(),
            tuple(self.freestream_velocity),
            id(self.stage_rhs.wall),
        )

    def _update_written_fields(self) -> None:
        """Evaluate the velocity and vorticity that backups and frames hold.

        The velocity from the diagnostics of the same output event is used once.
        """
        valid = self._velocity_valid_for == self._velocity_key()
        self._velocity_valid_for = None
        if not valid:
            self.stepper.update_velocity()
        self.physics.compute_vorticities(self.particles)

    # Diagnostics

    @property
    def phase_seconds(self) -> dict[str, float]:
        """Wall-clock time in s of each phase of the last step and its output.

        A phase that contains another holds its own part only, so the values add up to the time
        spent in the solver. The dictionary is empty without ``detailed_timing`` in the logging
        settings, because the timing waits for the compute device around every phase.
        """
        return self.profiler.step_sections

    @property
    def last_strain_rate(self) -> float | None:
        """Largest strain rate in 1/s at the state check of the last step; ``None`` before one."""
        metrics = self._accepted_state_metrics
        if metrics is None:
            return None
        return max(metrics.strain_increment_infinity, 0.0) / self.time_step_size

    def maximum_lagrangian_strain_rate(self) -> float:
        """Return the largest infinity norm of the strain rate at the particles, in 1/s."""
        self.stepper.update_velocity(gradient=True)
        state = measure_particle_state(self.particles, 1.0, self.strain_excluded_bounds)
        strain_rate = float(state.metrics.strain_increment_infinity)
        if not math.isfinite(strain_rate) or strain_rate < 0.0:
            raise NonFiniteSolutionError("The particle strain-rate field is not finite")
        return strain_rate

    def _check_particle_state(self) -> None:
        """Compare the particles with the state limits of the case."""
        self.stepper.update_velocity(gradient=True)
        limits = self.state_limits
        if limits.divergence.maximum is not None or limits.misalignment.maximum_degrees is not None:
            self._update_resolution_metrics()
        self._accepted_state_metrics = check_accepted_particle_state(
            limits=limits,
            step=self.step,
            time_step_size=self.time_step_size,
            state=measure_particle_state(
                self.particles, self.time_step_size, self.strain_excluded_bounds
            ),
            resolution=self._particle_resolution_metrics,
            previous=self._accepted_state_metrics,
        )
        self.stabilization.lagrangian_cfl = self._accepted_state_metrics.strain_increment_infinity
        self._velocity_valid_for = self._velocity_key()

    def _update_output_diagnostics(self) -> None:
        """Evaluate the velocity gradients and the flow integrals for the output."""
        self.stepper.update_velocity(gradient=True)
        self._update_flow_integrals()

    def _update_flow_integrals(self) -> None:
        """Evaluate the flow integrals, the vortex centroid and the resolution metrics."""
        self.flow_integrals = self.field_diagnostics.compute_flow_integrals(
            self.particles, self.time
        )
        weights = np.linalg.norm(self.particle_vortex_strength, axis=1)
        self.flow_integrals["vortex_centroid"] = (
            np.average(self.particle_position, axis=0, weights=weights)
            if np.any(weights)
            else np.zeros(3)
        )
        self._update_resolution_metrics()

    def _update_resolution_metrics(self) -> None:
        """Evaluate the overlap, divergence and alignment metrics of the particles.

        They come from a sample of the particles. A sample beyond a limit is confirmed with all
        particles before it can stop the run.
        """
        if len(self.particles) == 0:
            self._particle_resolution_metrics = {}
            return
        evaluate = partial(
            particle_resolution_metrics,
            self.particle_position,
            self.particle_vortex_strength,
            self.particles.core_radius_cpu(),
            # The stored vorticity is renewed for backups and frames only
            vorticity=self.particles.velocity_curl_cpu(),
            slip_slab=self.physics.lattice.slip_slab_bounds,
        )
        metrics = evaluate()
        for name, maximum in (
            ("vorticity_divergence_error", self.state_limits.divergence.maximum),
            (
                "vortex_strength_misalignment_degrees",
                self.state_limits.misalignment.maximum_degrees,
            ),
        ):
            # The negated comparison also catches a value that is not a number
            if maximum is not None and not metrics[name] <= maximum:
                metrics = evaluate(sample_all=True)
                break
        self._particle_resolution_metrics = metrics

    # Particles

    @property
    def particle_position(self) -> np.ndarray:
        """Particle positions in m, shape ``(N, 3)``."""
        return self.particles.position_cpu()

    @property
    def particle_vortex_strength(self) -> np.ndarray:
        """Vortex strengths ``Gamma = omega V`` in m^3/s, shape ``(N, 3)``."""
        return self.particles.vortex_strength_cpu()

    @property
    def particle_group_id(self) -> np.ndarray:
        """Group labels of the particles, shape ``(N,)``."""
        return self.particles.group_id_cpu()

    @property
    def freestream_velocity(self) -> np.ndarray:
        """Uniform background velocity in m/s, shape ``(3,)``."""
        return self.particles.velocity_background_cpu()

    @property
    def state_revision(self) -> int:
        """Number that changes with every change of the particles."""
        return self.particles.state_revision

    def set_freestream_velocity(self, velocity: Sequence[float] | np.ndarray) -> None:
        """Set the uniform background velocity, three components in m/s."""
        velocity = np.ravel(np.asarray(velocity, dtype=self.np_dtype))
        if velocity.shape != (3,):
            raise ValueError(f"the background velocity needs 3 components, got {velocity.size}")
        self.particles.set_freestream_velocity(velocity)

    def _molecular_viscosity(self, count: int) -> np.ndarray:
        """Return the molecular viscosity of the case in m^2/s for ``count`` particles."""
        viscosity = self.numerics.viscous.kinematic_viscosity
        if not viscosity:
            raise ValueError(
                "kinematic_viscosity is required: set it in the viscous configuration or pass "
                "one value per particle"
            )
        return np.full(count, viscosity, dtype=self.np_dtype)

    def add_vortex_particles(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        vortex_strength: np.ndarray,
        core_radius: np.ndarray,
        particle_volume: np.ndarray,
        kinematic_viscosity: np.ndarray | None = None,
        eddy_viscosity: np.ndarray | None = None,
        group_id: np.ndarray | None = None,
        zone_id: np.ndarray | None = None,
    ) -> None:
        """Add particles.

        Parameters
        ----------
        position, velocity, vortex_strength : numpy.ndarray
            In m, m/s and m^3/s, shape ``(N, 3)``.
        core_radius, particle_volume : numpy.ndarray
            In m and m^3, shape ``(N,)``.
        kinematic_viscosity : numpy.ndarray or None, default=None
            Molecular viscosity in m^2/s, shape ``(N,)``. ``None`` takes that of the viscous
            configuration.
        eddy_viscosity : numpy.ndarray or None, default=None
            Turbulent viscosity in m^2/s, shape ``(N,)``; zero by default.
        group_id, zone_id : numpy.ndarray or None, default=None
            Integer labels, shape ``(N,)``; zero by default.
        """
        first = len(self.particles)
        if kinematic_viscosity is None:
            kinematic_viscosity = self._molecular_viscosity(len(position))
        self.particles.add(
            position=position,
            velocity=velocity,
            vortex_strength=vortex_strength,
            core_radius=core_radius,
            particle_volume=particle_volume,
            kinematic_viscosity=kinematic_viscosity,
            eddy_viscosity=eddy_viscosity,
            group_id=group_id,
            zone_id=zone_id,
        )
        magnitude = np.linalg.norm(np.asarray(vortex_strength, dtype=np.float64), axis=1)
        self.stabilization.on_add(magnitude, particle_volume, first)

    def replace_vortex_particles(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        vortex_strength: np.ndarray,
        core_radius: np.ndarray,
        particle_volume: np.ndarray,
        kinematic_viscosity: np.ndarray | None = None,
        eddy_viscosity: np.ndarray | None = None,
        group_id: np.ndarray | None = None,
        zone_id: np.ndarray | None = None,
    ) -> None:
        """Replace all particles; the arguments are those of :meth:`add_vortex_particles`."""
        if kinematic_viscosity is None:
            kinematic_viscosity = self._molecular_viscosity(len(position))
        self.particles.replace(
            position=position,
            velocity=velocity,
            vortex_strength=vortex_strength,
            core_radius=core_radius,
            particle_volume=particle_volume,
            kinematic_viscosity=kinematic_viscosity,
            eddy_viscosity=eddy_viscosity,
            group_id=group_id,
            zone_id=zone_id,
        )
        magnitude = np.linalg.norm(np.asarray(vortex_strength, dtype=np.float64), axis=1)
        self.stabilization.on_replacement(magnitude, particle_volume)

    def set_particle_properties(self, **properties: np.ndarray) -> None:
        """Replace the values of particle fields.

        Parameters
        ----------
        **properties : numpy.ndarray
            New values by field name, one row per particle, with the fields and units of
            :class:`~openonda.vpm.particles.container.Particles`.
        """
        for name, values in properties.items():
            if name not in FIELD_SHAPES:
                raise ValueError(
                    f"unknown particle field {name!r}; choose from {list(FIELD_SHAPES)}"
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"the new values of {name} are not finite")
        for name, values in properties.items():
            self.particles.set_field(name, np.asarray(values))
        self.logger.section(
            "particle fields updated",
            ("fields", f"{len(properties):,}"),
            *(("  " + name, "updated") for name in properties),
        )

    def remove_all_particles(self) -> None:
        """Remove every particle."""
        self.stabilization.on_removal(slice(0))
        self.particles.remove_all()

    def remove_particles_by_bounds(
        self, bounds: Sequence[float], invert_selection: bool = False
    ) -> int:
        """Remove the particles inside a box.

        Parameters
        ----------
        bounds : sequence of float
            ``[xmin, xmax, ymin, ymax, zmin, zmax]`` in m; an infinite bound leaves its side open.
        invert_selection : bool, default=False
            Remove the particles outside the box instead.

        Returns
        -------
        int
            Number of particles removed.
        """
        inside = inside_box(self.particle_position, bounds)
        removed = self.particles.remove_by_bounds(bounds, outside=invert_selection)
        if removed:
            self.stabilization.on_removal(inside if invert_selection else ~inside)
            self.logger.section(
                "particles removed",
                ("particles", f"{removed:,}"),
                ("region", "outside box" if invert_selection else "inside box"),
                *(
                    (f"bounds, {axis}", f"[{low:.6g}, {high:.6g}]", "m")
                    for axis, low, high in zip("xyz", bounds[::2], bounds[1::2], strict=True)
                ),
            )
        return removed

    def capture_particle_snapshot(self, *, slot: str) -> ParticleSnapshot:
        """Copy the particles on the device, to undo later changes.

        Parameters
        ----------
        slot : str
            Name of the storage. A snapshot is valid until the next one with the same name.
        """
        count = len(self.particles)
        buffer = self._particle_snapshot_buffers.get(slot)
        if buffer is None or buffer.capacity < count:
            # A tenth of headroom: twice the particles may not fit on the device
            capacity = min(self.particles.capacity, max(1, math.ceil(1.1 * count)))
            replacement = ParticleSnapshotBuffer(capacity, self.particles.dtype)
            if buffer is not None:
                buffer.destroy()
            buffer = self._particle_snapshot_buffers[slot] = replacement
        return buffer.capture(self.particles)

    def restore_particle_snapshot(self, snapshot: ParticleSnapshot) -> None:
        """Put the particles of a snapshot back."""
        snapshot.restore(self.particles)
        if self.stabilization.reference_vortex_strength is not None:
            self.stabilization.on_replacement(*snapshot.strength_magnitude_and_volume())


__all__ = ["VPMSolver"]
