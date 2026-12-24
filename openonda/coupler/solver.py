"""Coupled FVM--VPM solver: one particle set around one or more FVM domains."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
import logging
from pathlib import Path
import sys
import time
import traceback
from typing import Any, TypeVar

import numpy as np

from openonda.core.cleanup import FailureCollector, note_cleanup_failure, on_failure
from openonda.core.clock import time_tolerance
from openonda.core.file_output import append_jsonl
from openonda.core.parallel import collective_phase
from openonda.core.restart import reset_run_outputs, select_backup
from openonda.core.schedules import Schedule
from openonda.core.solution_layout import coupled_backup_directories
from openonda.core.status import RunStatus
from openonda.fvm import Backup as FVMBackup
from openonda.fvm import FVMCase, FVMSolver
from openonda.fvm.core.time_step import next_event_time, step_to_event
from openonda.runtime import detected_world_size
from openonda.vpm import Backup as VPMBackup
from openonda.vpm import VPMCase, VPMSolver

from .backup import coupled_backup_path, load_coupled_backup, save_coupled_backup
from .case_checks import (
    as_tuple,
    check_cases,
    check_particle_domain,
    nominal_fvm_substeps_per_vpm_step,
)
from .config import CouplerConfig
from .coupling_iteration import IntervalSolution, solve_interval
from .domain import CoupledDomain
from .domain_separation import (
    check_interval_regions_apart,
    check_remeshing_regions_apart,
    lattice_phase,
)
from .frame import MeshFrame
from .particle_geometry import configure_particle_geometry, place_moving_geometry
from .records import json_value, step_diagnostics, write_coupler_metadata
from .reporting import (
    PhaseSeconds,
    begin_coupling_step,
    close_coupler_logging,
    configure_coupler_logging,
    finish_coupling_step,
    flush_log,
    log_step_seconds,
    log_time_stepping,
)
from .solid import empty_solid_projection
from .vorticity_transfer import ParticleSetBalance, TransferResult, VorticityTransfer

logger = logging.getLogger("openonda.coupler")

_Value = TypeVar("_Value")

FAILURE_RENDEZVOUS_SECONDS = 300.0
"""Longest time in s the ranks of a failed run wait for each other before the job is aborted."""

PARTICLE_STRAIN_CFL = 0.9
"""Part of the particle strain limit that the strain over one coupling interval may reach."""


def _abort_unless_all_ranks_failed(comm: Any, error: BaseException) -> None:
    """Abort the MPI job if some rank does not fail within the rendezvous time.

    A failure inside a collective phase reaches all ranks, which then meet here.
    A failure outside one leaves the other ranks in a collective that never
    completes, and the job would wait there until its time limit.
    """
    if comm is None or comm.Get_size() < 2:
        return
    request = comm.Ibarrier()
    deadline = time.monotonic() + FAILURE_RENDEZVOUS_SECONDS
    while not request.Test():
        if time.monotonic() > deadline:
            sys.stderr.write(
                f"Rank {comm.Get_rank()} failed alone; aborting the MPI job:\n"
                + "".join(traceback.format_exception(error))
            )
            sys.stderr.flush()
            comm.Abort(1)
        time.sleep(0.05)


def _check_moment_correction(vpm: VPMSolver, limit: float) -> None:
    """Stop when the weak-strength removal of the last particle step needed too large a correction."""
    fraction = vpm.physics.lattice.last_gbd_moment_correction["correction_fraction"]
    if fraction > limit:
        raise RuntimeError(
            "the GBD weak-strength removal needed a moment correction above its limit: "
            f"fraction={fraction:.6e}, limit={limit:.6e}"
        )


class CoupledSolver:
    """Inner FVM solutions coupled to one outer VPM wake.

    Each FVM domain has its own mesh, mesh motion, outer boundary and transfer
    region; all share one particle set and one coupling clock. The FVM CFL
    controller of each domain selects its substeps. The VPM interval is at
    most the nominal substeps of every domain times its CFL step, and the
    coupler shortens the interval when the particle strain limit requires it.
    Physical-time samples, frames, backups and the run horizon remain exact
    event times.

    One coupling interval advances the particles once to the predictor and
    evaluates the boundary data of every domain from the whole particle
    field. Every FVM domain then advances over the interval with its own
    substeps; the vorticity of every domain replaces the particles of its
    transfer region, on its own transfer lattice in the coordinates of its
    body; and the boundary data of all domains are evaluated again from the
    particles after all transfers. Coupling iterations repeat the FVM
    intervals and the transfers until the boundary data of every domain
    converge, and restart all domains together.

    With one FVM domain on a moving mesh the VPM runs in the frame
    translating with the rotation centre of the mesh, with the freestream
    relative to it. With several domains the VPM runs in the inertial frame.
    The coupling geometry of every domain stays in its body coordinates
    (:class:`~openonda.coupler.frame.MeshFrame`). Before the first step the
    remeshing regions of every two domains are checked to stay apart over the
    run (:func:`~openonda.coupler.domain_separation.check_remeshing_regions_apart`).

    Parameters
    ----------
    fvm_case : FVMCase or sequence of FVMCase
        Inner flow, mesh and FVM output of each domain. Under MPI every rank
        constructs the coupled solver; the FVM domains run on all ranks.
        With several domains each FVM case has the VPM case's directory and
        the variant ``"<VPM variant>/<domain>"``, so that it writes below the
        coupled solution directory, and the case names differ.
    vpm_case : VPMCase
        Particle wake and its output; the VPM runs on the root rank. Its
        configured time-step size is the maximum coupling interval. With one
        domain its directory and variant are those of the FVM case.
    config : CouplerConfig or sequence of CouplerConfig
        Vorticity transfer, coupling iterations and coupled backups, one per
        FVM domain. The settings of
        :data:`~openonda.coupler.config.types.DOMAIN_SETTINGS` belong to their
        domain; all others must be equal.

    Attributes
    ----------
    config : CouplerConfig
        Coupling settings of the first domain; their shared settings hold for all.
    domains : tuple[CoupledDomain, ...]
        The FVM domains in the order given.
    vpm_case : VPMCase
        Case of the particle solver.
    fvm_solver, fvm_case, frame, vorticity_transfer
        Those of the single domain of a one-domain run.
    vpm_solver : VPMSolver or None
        VPM solver on the root rank, ``None`` elsewhere.
    comm : mpi4py.MPI.Comm or None
        Communicator of the run, ``None`` in a serial run.
    is_root : bool
        Whether this rank holds the particles and writes the records.
    solution_dir : pathlib.Path
        ``solution/`` of the case, below the VPM variant.
    is_planar : bool
        Whether the particles lie between slip planes normal to z.
    end_time : float
        End time of the run in s.
    vpm_time_step_size, maximum_coupling_time_step_size : float
        Current and largest coupling interval in s.
    vpm_particle_spacing, vpm_diffusion_grid_spacing : float
        Spacings in m of the particles and of their diffusion lattice.
    kinematic_viscosity : float
        Kinematic viscosity in m^2/s.
    density : float
        Fluid density in kg/m^3.
    freestream_velocity : numpy.ndarray
        VPM freestream in m/s, relative to the particle frame.
    absolute_freestream_velocity : numpy.ndarray
        Inertial-frame freestream in m/s.
    coupling_diagnostics : list[dict]
        Diagnostics of the coupling steps of this process, also appended to
        ``solution/coupler_diagnostics.jsonl``.
    run_status : RunStatus
        State of the run, as recorded in ``solution/coupler_metadata.json``.
    run_failure : BaseException or None
        Error that ended :meth:`run`.

    Notes
    -----
    Coupled backups (``solution/coupled/coupled_{step:06d}/``) replace the
    backups of the solvers: the cases take no backup schedule and the solvers
    write no backup at their end. Every coupled backup also writes the FVM
    and particle frames of its time. Whenever the VPM writes a particle frame
    (``VPMCase.output``), every FVM domain writes a frame at the same time.
    The records of one domain in ``coupler_diagnostics.jsonl`` and in
    ``coupler_metadata.json`` are at the top level of a one-domain run and
    below ``domains.<name>`` with several domains. The solver is a context
    manager.

    Examples
    --------
    >>> with CoupledSolver(fvm_case, vpm_case, CouplerConfig()) as solver:
    ...     solver.run(start_from="latest")
    >>> with CoupledSolver((upstream, downstream), vpm_case, (config_a, config_b)) as solver:
    ...     solver.run(start_from="latest")
    """

    def __init__(
        self,
        fvm_case: FVMCase | Sequence[FVMCase],
        vpm_case: VPMCase,
        config: CouplerConfig | Sequence[CouplerConfig],
    ) -> None:
        fvm_cases = as_tuple(fvm_case, FVMCase, "FVMCase")
        configs = as_tuple(config, CouplerConfig, "CouplerConfig")
        check_cases(fvm_cases, vpm_case, configs)
        self.config = configs[0]
        self.vpm_case = vpm_case
        self.case_dir = Path(vpm_case.directory).resolve()
        self.solution_dir = self.case_dir / "solution" / (vpm_case.variant or "")
        self._read_case_settings(fvm_cases[0])

        self.freestream_velocity = self.config.freestream_velocity_vector
        self.absolute_freestream_velocity = self.freestream_velocity.copy()
        self.coupling_diagnostics: list[dict[str, Any]] = []
        self.run_status = RunStatus.not_started
        self.run_failure: BaseException | None = None
        self._closed = False
        self._run_started = False
        self._started = False
        self._restart_loaded = False
        self._step = 0
        self._time = 0.0
        # End of the coming interval in s, once it is selected
        self._interval_end: float | None = None
        # Coupling steps of the last frames and of the last backup
        self._frame_step: int | None = None
        self._backup_step: int | None = None
        self._particle_set_balance = ParticleSetBalance(
            self.config, self.config.transfer_diagnostic_interval_steps
        )

        self._resources = ExitStack()
        self.domains: tuple[CoupledDomain, ...] = ()
        self.vpm_solver: VPMSolver | None = None
        self.comm: Any = None
        self.is_root = True
        with on_failure(self._abort_construction):
            self._construct_solvers(fvm_cases, configs)
            self._check_launch()
            self._read_domains()
            self._build_transfers()
            self.run_status = RunStatus.created
            self.write_run_metadata(status=self.run_status)

    # Construction

    def _read_case_settings(self, fvm_case: FVMCase) -> None:
        """Read the settings that all solvers share from the cases."""
        numerics = self.vpm_case.numerics
        viscous = numerics.viscous
        transport = fvm_case.numerics.transport
        self.vpm_time_step_size = float(numerics.time_step_size)
        self.maximum_coupling_time_step_size = self.vpm_time_step_size
        self.end_time = float(self.vpm_case.run.end_time)
        self.kinematic_viscosity = float(transport.kinematic_viscosity)
        self.density = float(transport.density)
        self.vpm_particle_spacing = float(viscous.particle_spacing)
        self.vpm_core_radius_ratio = float(viscous.core_radius_ratio)
        self.vpm_diffusion_grid_spacing = float(
            viscous.particle_spacing
            if viscous.gbd_grid_spacing is None
            else viscous.gbd_grid_spacing
        )
        self.is_planar = numerics.induction.method == "slip_slab"

    def _construct_solvers(
        self, fvm_cases: Sequence[FVMCase], configs: Sequence[CouplerConfig]
    ) -> None:
        """Construct the FVM solvers, and the particle solver on the root rank (collective)."""
        domains = []
        for fvm_case, config in zip(fvm_cases, configs, strict=True):
            fvm_solver = self._resources.enter_context(
                FVMSolver(replace(fvm_case, backup=FVMBackup(write_at_end=False)))
            )
            domains.append(
                CoupledDomain(self, fvm_case, config, fvm_solver, follows_mesh=len(fvm_cases) == 1)
            )
        self.domains = tuple(domains)
        parallel = domains[0].fvm_solver.parallel
        self.comm, self.is_root = parallel.comm, parallel.is_root
        if self.is_root:
            configure_coupler_logging(self.solution_dir / "coupler.log")
        with collective_phase(self.comm, "VPM construction"):
            if self.is_root:
                self.vpm_solver = self._resources.enter_context(
                    VPMSolver(
                        replace(self.vpm_case, backup=VPMBackup(write_at_end=False)),
                        external_clock=True,
                    )
                )

    def _abort_construction(self, error: BaseException) -> None:
        """Release the resources entered before the construction failed."""
        self._resources.__exit__(type(error), error, error.__traceback__)
        if self.is_root:
            close_coupler_logging()

    def _check_launch(self) -> None:
        """Refuse several processes of a launcher that each run a serial FVM solver."""
        n_processes = detected_world_size() if self.comm is None else self.comm.Get_size()
        for domain in self.domains:
            if n_processes > 1 and domain.fvm_solver.n_ranks == 1:
                raise RuntimeError(
                    f"Launched under MPI with {n_processes} processes but the FVM solver of "
                    f"{domain.name!r} is serial; set FVMCase.cores or launch one process"
                )

    def _read_domains(self) -> None:
        """Read the motion and bounds of the FVM domains and check them (collective)."""
        for domain in self.domains:
            step_size = domain.fvm_time_step_size
            domain.nominal_fvm_substeps_per_vpm_step = nominal_fvm_substeps_per_vpm_step(
                self.vpm_time_step_size, step_size
            )
            domain.frame.examine_motion(self.time, self.end_time, step_size, planar=self.is_planar)
            domain.read_bounds()
            domain.config.validate_transfer_region(
                domain.fvm_domain_bounds, self.vpm_particle_spacing, self.is_planar
            )
            # A moving FVM domain sweeps a larger region of the particle domain.
            swept_bounds = domain.frame.swept_bounds(
                domain.fvm_domain_bounds, self.time, self.end_time, step_size
            )
            check_particle_domain(self.vpm_case, domain.config, swept_bounds)
        if self.is_root:
            log_time_stepping(self)

    def _build_transfers(self) -> None:
        """Build the vorticity transfer of every domain and the particle geometry (collective)."""
        for domain in self.domains:
            domain.create_transfer()
        anchors: list[np.ndarray | None] = [None] * len(self.domains)
        with collective_phase(self.comm, "transfer lattice phase"):
            if self.is_root:
                anchors = self._lattice_anchors()
        for domain, anchor in zip(self.domains, anchors, strict=True):
            domain.build_transfer(anchor)
        with collective_phase(self.comm, "VPM geometry configuration"):
            if self.is_root:
                if len(self.domains) > 1:
                    check_remeshing_regions_apart(
                        self.domains,
                        self.time,
                        self.end_time,
                        min(domain.fvm_time_step_size for domain in self.domains),
                    )
                configure_particle_geometry(
                    self.vpm_solver,
                    self.domains,
                    self.vpm_particle_spacing,
                    self.vpm_diffusion_grid_spacing,
                    self.time,
                )

    def _lattice_anchors(self) -> list[np.ndarray]:
        """Return the transfer-lattice node in m of each domain, all on one lattice phase.

        The lattice of a mesh that moves in the particle frame leaves this phase
        as the mesh moves.
        """
        anchors = [domain.vorticity_transfer.natural_lattice_anchor() for domain in self.domains]
        if len(anchors) == 1:
            return anchors
        phase, spacing = lattice_phase(anchors), self.vpm_particle_spacing
        return [phase + np.round((anchor - phase) / spacing) * spacing for anchor in anchors]

    # The single domain of a one-domain run

    def _single_domain(self) -> CoupledDomain:
        """Return the FVM domain of a one-domain run."""
        if len(self.domains) != 1:
            raise AttributeError(
                f"The coupled run has {len(self.domains)} FVM domains; use CoupledSolver.domains"
            )
        return self.domains[0]

    @property
    def fvm_solver(self) -> FVMSolver:
        """The FVM solver of a one-domain run."""
        return self._single_domain().fvm_solver

    @property
    def fvm_case(self) -> FVMCase:
        """The FVM case of a one-domain run."""
        return self._single_domain().fvm_case

    @property
    def frame(self) -> MeshFrame:
        """The mesh frame of a one-domain run."""
        return self._single_domain().frame

    @property
    def vorticity_transfer(self) -> VorticityTransfer:
        """The vorticity transfer of a one-domain run."""
        return self._single_domain().vorticity_transfer

    # Clock

    @property
    def step(self) -> int:
        """Number of completed coupling steps."""
        return self._step

    @property
    def time(self) -> float:
        """Accepted physical time in s; the FVM solvers pass it while they solve an interval."""
        return self._time

    def coupling_time(self, step: int) -> float:
        """Return the time in s of the present coupling step or of the next one.

        An interval that reaches an output time or the end of the run ends
        exactly on it.
        """
        if step == self.step:
            return self.time
        if step == self.step + 1:
            if self._interval_end is None:
                return self.time + self.vpm_time_step_size
            return self._interval_end
        raise ValueError("The coupled clock knows only the present and the next coupling step")

    def _has_ended(self) -> bool:
        """Return whether the run has reached its end time."""
        return self.time >= self.end_time - time_tolerance(self.end_time)

    def broadcast(self, value: _Value) -> _Value:
        """Return the ``value`` of the root rank on every rank (collective)."""
        return self.domains[0].fvm_solver.parallel.bcast(value)

    # Run

    def __enter__(self) -> CoupledSolver:
        return self

    def __exit__(
        self, _error_type: object, error: BaseException | None, _traceback: object
    ) -> None:
        self.close(failure=error)

    def start_from(self, selection: str | Path = "latest") -> bool:
        """Select the initial state or a coupled backup before the first coupling step.

        Parameters
        ----------
        selection : {'latest', 'initial'} or path, default='latest'
            ``latest`` loads the coupled backup with the highest step and
            starts from the initial state when there is none; ``initial``
            deletes the earlier output series and starts from the initial
            state; a path loads that coupled backup.

        Returns
        -------
        bool
            Whether a backup was loaded.
        """
        if selection == "initial":
            self._start_from_initial_state()
            return False
        backup = None
        with collective_phase(self.comm, "coupled backup selection"):
            if self.is_root:
                backup = select_backup(selection, coupled_backup_directories(self.solution_dir))
        backup = self.broadcast(backup)
        if backup is None:
            self._start_from_initial_state()
            return False
        self.load_backup(backup)
        if self.is_root:
            logger.info(
                f"Continuing from {backup}: coupling step {self.step}, time {self.time:.17g}"
            )
        return True

    def _start_from_initial_state(self) -> None:
        """Delete the earlier output series and keep the initial state (collective)."""
        if self.step or self._restart_loaded or self._started:
            raise RuntimeError("start_from('initial') requires a new coupled solver")
        with collective_phase(self.comm, "coupled output reset"):
            if self.is_root:
                reset_run_outputs(self.solution_dir, kind="coupled")
        for domain in self.domains:
            domain.fvm_solver.start_from("initial")
        with collective_phase(self.comm, "VPM output reset"):
            if self.is_root:
                self.vpm_solver.start_from("initial")

    def run(self, *, start_from: str | Path | None = "latest") -> None:
        """Run the coupled case to ``RunPlan.end_time`` and close the solver.

        Parameters
        ----------
        start_from : {'latest', 'initial'}, path or None, default='latest'
            Passed to :meth:`start_from` before the run; ``None`` continues
            from the state in memory.

        Notes
        -----
        A fresh run writes the initial frames and samples of the solvers
        with their ``write_initial_output``; a restarted run does not repeat
        them. The run then advances the coupling steps, writes the scheduled output
        and backups, a final coupled backup with ``Backup.write_at_end``, and
        the final frames and final-only samples with ``write_final_output``.
        The run status is recorded in ``solution/coupler_metadata.json``.
        Every MPI rank calls this method.
        """
        if self._run_started:
            raise RuntimeError("CoupledSolver.run() may be called only once")
        self._run_started = True
        self.run_status = RunStatus.running
        outcome = FailureCollector()
        error = outcome.run(self._run_to_end, start_from)
        if error is not None:
            self.run_status = RunStatus.failed
            # The failure is logged before any further collective, which other ranks may not reach.
            logger.error(
                "Coupled run failed on rank %d at t = %.6g s",
                0 if self.comm is None else self.comm.Get_rank(),
                self.time,
                exc_info=error,
            )
            _abort_unless_all_ranks_failed(self.comm, error)
        else:
            self.run_status = RunStatus.completed
        if outcome.run(self.write_run_metadata, status=self.run_status) is not None:
            self.run_status = RunStatus.failed
        self.run_failure = outcome.failure
        self.close(failure=outcome.failure)
        outcome.raise_first()

    def _run_to_end(self, start_from: str | Path | None) -> None:
        """Select the start state, advance to the end time and write the final output."""
        if start_from is not None:
            self.start_from(start_from)
        restored = self._restart_loaded
        self._start()
        if not restored:
            self._write_initial_output()
            if start_from is not None:
                self.save_backup()
        self.write_run_metadata(status=self.run_status)
        while not self._has_ended():
            self.advance()
        self._write_final_output()

    def _start(self) -> None:
        """Prepare the first coupling step of this process once (collective).

        A fresh state first receives the FVM vorticity at the initial time,
        so every VPM interval starts from the FVM state of the same time.
        """
        if self._started:
            return
        for domain in self.domains:
            domain.fvm_solver.apply_velocity_boundaries(domain.fvm_solver.time)
        with collective_phase(self.comm, "initial freestream"):
            self._update_freestream(self.time, at_interval_end=False)
        for domain in self.domains:
            domain.read_outer_boundary()
        if self.step == 0 and not self._restart_loaded:
            self.transfer_vorticity()
        for domain in self.domains:
            domain.initialize_boundary_data()
        self._started = True

    # Coupling step

    def advance(self) -> None:
        """Advance one coupling step and write its due output and backup.

        The particles advance over the interval once and give the boundary data
        at its end. With these data the FVM domains are solved over the
        interval, their vorticity is transferred to the particles, and the
        boundary data are evaluated again; coupling iterations repeat this. The
        due samples, frames and coupled backup follow. Every MPI rank calls
        this method.
        """
        if self._closed:
            raise RuntimeError("The coupled solver is closed")
        self._start()
        if self._has_ended():
            raise RuntimeError("The coupled run has reached its end time")
        if not self._run_started:
            self.run_status = RunStatus.running
        started = time.perf_counter()
        time_end = self._select_coupling_interval()
        self._place_domains(time_end)
        seconds = PhaseSeconds()
        with seconds.phase("vpm"):
            self._advance_vpm(time_end)
        predictor = [domain.predict_boundary_data() for domain in self.domains]
        solution = solve_interval(self, predictor)
        for name, phase, extra_seconds in (
            ("vpm_boundary_condition", "boundary", 0.0),
            ("fvm", "fvm", solution.fvm_seconds),
            ("transfer", "transfer", solution.transfer_seconds),
        ):
            seconds[name] = extra_seconds + sum(
                domain.interval_seconds[phase] for domain in self.domains
            )
        self._step, self._time = self.step + 1, time_end
        self._interval_end = None
        self._finish_step(solution, seconds, started)

    def _select_coupling_interval(self) -> float:
        """Select the size of the coming interval and return its end time in s (collective).

        It is the largest step that respects the Courant limit of every FVM
        domain and the strain limit of the particles, and lands on the next
        output time.
        """
        limits = [self.maximum_coupling_time_step_size]
        for domain in self.domains:
            fvm_step = domain.fvm_solver.courant_time_step_limit()
            if domain.maximum_fvm_time_step_size is not None:
                fvm_step = min(fvm_step, domain.maximum_fvm_time_step_size)
            domain.fvm_time_step_size = fvm_step
            limits.append(domain.nominal_fvm_substeps_per_vpm_step * fvm_step)
        limits.append(self.broadcast(self._strain_time_step_limit() if self.is_root else None))
        interval, event = step_to_event(
            min(limits),
            self.time,
            next_event_time(self.event_schedules(), self.time, self.end_time),
            is_adaptive=True,
        )
        self.vpm_time_step_size = interval
        for domain in self.domains:
            domain.vorticity_transfer.coupling_time_step_size = interval
        if self.is_root:
            self.vpm_solver.time_step_size = interval
        self._interval_end = self.time + interval if event is None else event
        return self._interval_end

    def _strain_time_step_limit(self) -> float:
        """Return the largest interval in s for the strain rate of the last particle step."""
        vpm = self.vpm_solver
        limit = vpm.state_limits.lagrangian_cfl.maximum
        if limit is None:
            return self.maximum_coupling_time_step_size
        strain_rate = vpm.last_strain_rate
        if strain_rate is None:
            strain_rate = vpm.maximum_lagrangian_strain_rate()
        if strain_rate == 0.0:
            return self.maximum_coupling_time_step_size
        return PARTICLE_STRAIN_CFL * limit / strain_rate

    def event_schedules(self) -> tuple[Schedule, ...]:
        """Return the schedules of all output and backups, whose times end a coupling interval.

        The FVM schedules are among them: an FVM output time inside an interval
        would cut off a short FVM step.
        """
        case = self.vpm_case
        schedules = [
            schedule for domain in self.domains for schedule in domain.fvm_solver.event_schedules
        ]
        schedules += [case.logging.schedule, case.output.schedule, self.config.backup.schedule]
        schedules += [sampler.schedule for sampler in case.samplers.samples]
        return tuple(schedule for schedule in schedules if schedule is not None)

    def _place_domains(self, time_end: float) -> None:
        """Take the meshes and the free stream to the interval end in s (collective)."""
        for domain in self.domains:
            domain.place_for_interval(time_end)
        with collective_phase(self.comm, "FVM domains at the interval end"):
            if self.is_root:
                check_interval_regions_apart(self.domains, time_end)
            self._update_freestream(time_end, at_interval_end=True)

    def absolute_freestream(self, time: float) -> np.ndarray:
        """Return the free-stream velocity in m/s at ``time`` in the inertial frame."""
        if self.config.freestream is not None:
            return np.asarray(self.config.freestream.at(time), dtype=np.float64)
        return self.config.freestream_velocity_vector

    def _update_freestream(self, time: float, *, at_interval_end: bool) -> None:
        """Set the free stream at ``time`` relative to the particle frame and to every mesh.

        At the interval end the mesh velocities are their means over the
        interval, which move the particles by the displacement of the mesh.
        """
        self.absolute_freestream_velocity = self.absolute_freestream(time)
        varies = self.config.freestream is not None
        for domain in self.domains:
            frame = domain.frame
            if not (varies or frame.moving):
                continue
            mesh_velocity = (
                frame.mean_mesh_velocity(time) if at_interval_end else frame.mesh_velocity(time)
            )
            domain.freestream_velocity = self.absolute_freestream_velocity - mesh_velocity
            domain.vorticity_transfer.config = replace(
                domain.config, freestream_velocity=tuple(domain.freestream_velocity.tolist())
            )
        frame = self.domains[0].frame
        if frame.follows_mesh and (varies or frame.moving):
            self.freestream_velocity = self.domains[0].freestream_velocity
        elif varies:
            self.freestream_velocity = self.absolute_freestream_velocity
        if self.is_root:
            self.vpm_solver.set_freestream_velocity(self.freestream_velocity)

    def inertial_boundary_velocity(self, velocity: np.ndarray) -> np.ndarray:
        """Return a velocity of the particle frame, with its free stream, in the inertial frame."""
        return velocity + (self.absolute_freestream_velocity - self.freestream_velocity)

    def _advance_vpm(self, time_end: float) -> None:
        """Advance the particles to the interval end in s (collective)."""
        with collective_phase(self.comm, "VPM advance"):
            if self.is_root:
                vpm = self.vpm_solver
                vpm.physics.last_solid_projection = empty_solid_projection()
                place_moving_geometry(
                    vpm,
                    self.domains,
                    self.vpm_particle_spacing,
                    time_end,
                    at_interval_end=True,
                )
                begin_coupling_step(self.step + 1, time_end)
                vpm.advance(defer_output=True, time=time_end)
                vpm.synchronize()
                _check_moment_correction(vpm, self.config.max_moment_correction_fraction)

    def transfer_vorticity(self) -> list[TransferResult | None]:
        """Transfer the FVM vorticity of every domain to the particles (collective).

        The transfers act on distinct particles, so their order does not change
        the particle state. Returns the result of each domain on the root rank;
        the last one describes the particle set after all transfers.
        """
        results = [domain.transfer_vorticity() for domain in self.domains]
        with collective_phase(self.comm, "particle-set balance"):
            if self.is_root:
                last = self.domains[-1]
                last.last_transfer_result = results[-1] = self._particle_set_balance.update(
                    results[-1], last.vorticity_transfer.step
                )
        return results

    def _finish_step(
        self, solution: IntervalSolution, seconds: PhaseSeconds, started: float
    ) -> None:
        """Write the output, report, due backup and record of an accepted step (collective).

        A failed backup does not undo the step: its record is written, and then
        the failure is raised on every rank.

        Parameters
        ----------
        solution : IntervalSolution
            Outcome of the interval.
        seconds : PhaseSeconds
            Wall times in s of the phases of the interval.
        started : float
            Value of the performance counter in s at the start of the step.
        """
        with seconds.phase("state_checks_and_samplers"):
            self._write_step_output()
        diagnostics: dict[str, Any] = {}
        with seconds.phase("reporting"), collective_phase(self.comm, "coupled step report"):
            if self.is_root:
                diagnostics = step_diagnostics(self, solution.transfer_results, solution.iterations)
                finish_coupling_step(self)
        with seconds.phase("backup"):
            backup_is_due = self._backup_is_due()
            failure = FailureCollector().run(self.save_backup) if backup_is_due else None
        diagnostics["backup_phase"] = {
            "scheduled": backup_is_due,
            "status": "not_scheduled",
            "error": None,
        }
        if backup_is_due:
            diagnostics["backup_phase"]["status"] = "completed" if failure is None else "failed"
        total = time.perf_counter() - started
        seconds["coupling_control_and_wait"] = total - sum(seconds.values())
        seconds["total"] = total
        if failure is None:
            self._write_step_record(diagnostics, seconds)
            return
        diagnostics["backup_phase"]["error"] = f"{type(failure).__name__}: {failure}"
        note_cleanup_failure(
            failure,
            lambda: self._write_step_record(diagnostics, seconds),
            "The diagnostics record of the step",
        )
        raise failure

    def _backup_is_due(self) -> bool:
        """Return whether the backup schedule asks for one of the present step."""
        schedule = self.config.backup.schedule
        return schedule is not None and schedule.is_due(
            self.step,
            self.time,
            min(domain.fvm_solver.solved_time_step_size for domain in self.domains),
        )

    def _write_step_record(self, diagnostics: dict[str, Any], seconds: PhaseSeconds) -> None:
        """Append the record of the accepted step to the diagnostics (collective)."""
        with collective_phase(self.comm, "coupled step record"):
            if not self.is_root:
                return
            evolution = ("vpm", "vpm_boundary_condition", "fvm", "transfer")
            timing: dict[str, Any] = {
                **seconds,
                "evolution_total": sum(seconds[name] for name in evolution),
                "last_transfer_fvm_gather": sum(
                    domain.fvm_gather_seconds for domain in self.domains
                ),
            }
            # The phases of the particle solver are measured only with detailed timing.
            if phases := self.vpm_solver.phase_seconds:
                timing["vpm_phases"] = phases
            diagnostics |= {
                "step": self.step,
                "time": self.time,
                "timing_seconds": json_value(timing, "timing"),
            }
            self.coupling_diagnostics.append(diagnostics)
            append_jsonl(self.solution_dir / "coupler_diagnostics.jsonl", diagnostics)
            log_step_seconds(seconds)

    # Output

    def _fvm_frame_written(self, domain: CoupledDomain) -> bool:
        """Return whether the FVM frame of the present coupling step exists already."""
        return self._frame_step == self.step or (self.step > 0 and domain.frame_is_due())

    def _write_step_output(self) -> None:
        """Write the due output of the particles after a step, and the FVM frames that go with it."""
        with collective_phase(self.comm, "VPM particle-state check and output"):
            if self.is_root:
                self._set_vpm_output_frame()
                self.vpm_solver.write_step_output()
        schedule = self.vpm_case.output.schedule
        if schedule is not None and schedule.is_due(self.step, self.time, self.vpm_time_step_size):
            # The particles have written a frame, and every domain writes one of the same time.
            for domain in self.domains:
                if not self._fvm_frame_written(domain):
                    domain.fvm_solver.write_vtk()
            self._frame_step = self.step

    def _write_frames(self) -> None:
        """Write the missing frames of the present coupling step."""
        for domain in self.domains:
            if not self._fvm_frame_written(domain):
                domain.fvm_solver.write_vtk()
            domain.fvm_solver.flush_output()
        if self._frame_step != self.step:
            with collective_phase(self.comm, "VPM frame"):
                if self.is_root:
                    self._set_vpm_output_frame()
                    self.vpm_solver.write_vtk()
            self._frame_step = self.step

    def _set_vpm_output_frame(self) -> None:
        """Have the particle frames and samples written in the inertial frame.

        With one moving domain the particles move in the frame of the rotation
        centre of the mesh. Their output takes the translation in m and the
        velocity in m/s of that frame, so that the particles lie where the FVM
        writes its moved mesh and the samplers stay at fixed inertial points.
        """
        frame = self.domains[0].frame
        self.vpm_solver.output_frame = (
            (frame.translation(), frame.mesh_velocity(self.vpm_solver.time))
            if frame.follows_mesh and frame.moving
            else None
        )

    def _write_initial_output(self) -> None:
        """Write the initial frames and samples; a particle frame brings the FVM frames."""
        vpm_frame = self.vpm_case.run.initial_output
        for domain in self.domains:
            fvm = domain.fvm_solver
            fvm.write_initial_output()
            if vpm_frame and not domain.fvm_case.run.initial_output:
                fvm.write_vtk()
            fvm.flush_output()
        with collective_phase(self.comm, "VPM initial output"):
            if self.is_root:
                self._set_vpm_output_frame()
                self.vpm_solver.write_initial_output()
        if vpm_frame or any(domain.fvm_case.run.initial_output for domain in self.domains):
            self._frame_step = self.step

    def _write_final_output(self) -> None:
        """Write the final backup, frames and samples of the solvers."""
        if self.config.backup.write_at_end and self._backup_step != self.step:
            self.save_backup()
        vpm_frame = self.vpm_case.run.final_output
        for domain in self.domains:
            fvm = domain.fvm_solver
            has_final_output = domain.fvm_case.run.final_output
            if vpm_frame and not has_final_output and not self._fvm_frame_written(domain):
                fvm.write_vtk()
            fvm.write_final_output()
            fvm.flush_output()
        with collective_phase(self.comm, "VPM final output"):
            if self.is_root:
                self._set_vpm_output_frame()
                self.vpm_solver.write_final_output()
        if vpm_frame or any(domain.fvm_case.run.final_output for domain in self.domains):
            self._frame_step = self.step

    def write_run_metadata(self, *, status: RunStatus | str) -> Path:
        """Write ``solution/coupler_metadata.json`` with the configuration and state.

        Returns
        -------
        pathlib.Path
            The metadata file, on every rank.
        """
        destination = self.solution_dir / "coupler_metadata.json"
        with collective_phase(self.comm, "coupler metadata"):
            if self.is_root:
                write_coupler_metadata(self, destination, status)
        return destination

    def flush_output(self) -> None:
        """Finish the pending file output of all solvers and the coupler log."""
        for domain in self.domains:
            domain.fvm_solver.flush_output()
        if self.is_root:
            self.vpm_solver.flush_output()
            flush_log()

    # Backups

    def save_backup(self, path: str | Path | None = None) -> Path:
        """Save a coupled backup of the current coupling step with all frames.

        Parameters
        ----------
        path : str, pathlib.Path or None, default=None
            Backup directory; ``None`` writes
            ``solution/coupled/coupled_{step:06d}``.

        Returns
        -------
        pathlib.Path
            The backup directory, on every rank.

        Notes
        -----
        The backup holds the FVM backup and the boundary data of every
        domain and the VPM backup. The FVM and particle frames of the same
        time are written too. Collective under MPI.
        """
        self._start()
        destination = (
            coupled_backup_path(self.solution_dir, self.step) if path is None else Path(path)
        )
        save_coupled_backup(self, destination)
        self._backup_step = self.step
        self._write_frames()
        return destination

    def load_backup(
        self,
        path: str | Path,
        *,
        allowed_config_differences: Collection[str] = (),
        expected_config_differences: Mapping[str, tuple[object, object]] | None = None,
    ) -> None:
        """Restore a coupled backup into all solvers.

        Parameters
        ----------
        path : str or pathlib.Path
            Coupled backup directory written by :meth:`save_backup`.
        allowed_config_differences : collection[str], default=()
            Exact configuration paths allowed to differ from the backup;
            ``vpm.``-prefixed paths are passed to the VPM backup reader.
        expected_config_differences : mapping or None, default=None
            ``path: (stored_value, current_value)`` expectations for the
            allowed differences.

        Notes
        -----
        The output series of all solvers and the coupler diagnostics are
        rewound to the restored time. Collective under MPI.
        """
        info = load_coupled_backup(
            self,
            Path(path),
            allowed_config_differences=allowed_config_differences,
            expected_config_differences=expected_config_differences,
        )
        self._step, self._time = int(info["step"]), float(info["time"])
        self._interval_end = None
        self.vpm_time_step_size = float(info["vpm_time_step_size"])
        if self.is_root:
            self.vpm_solver.time = self.time
            self.vpm_solver.time_step_size = self.vpm_time_step_size
        for domain in self.domains:
            domain.fvm_solver.time = self.time
            # A fresh run transfers once at the start and once per coupling step.
            domain.vorticity_transfer.step = self.step + 1
        self._restart_loaded = True
        self._started = False
        self._frame_step = self._backup_step = self.step

    # Closing

    def close(self, *, failure: BaseException | None = None) -> None:
        """Close all solvers and the coupler log; safe to repeat.

        A coupled solver advanced without :meth:`run` records ``completed``
        when it reached the end time and ``partial`` otherwise. While an
        exception ``failure`` unwinds, cleanup errors are attached to it as
        notes. Every MPI rank closes its solvers.
        """
        if self._closed:
            return
        cleanup = FailureCollector()
        if self._started and not self._run_started:
            if failure is not None:
                self.run_status = RunStatus.failed
            elif self._has_ended():
                self.run_status = RunStatus.completed
            else:
                self.run_status = RunStatus.partial
            cleanup.run(self.write_run_metadata, status=self.run_status)
        error_type = None if failure is None else type(failure)
        error_traceback = None if failure is None else failure.__traceback__
        try:
            cleanup.run(self._resources.__exit__, error_type, failure, error_traceback)
        finally:
            if self.is_root:
                close_coupler_logging()
            self._closed = True
        if failure is None:
            cleanup.raise_first()
        elif cleanup.failure is not None:
            failure.add_note(f"Coupled solver cleanup also failed: {cleanup.failure!r}")
