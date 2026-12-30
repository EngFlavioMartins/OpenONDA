"""CPU threads and MPI ranks of an OpenONDA process."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Literal

_MPI_CHILD = "_OPENONDA_MPI_CHILD"
_MPIEXEC_VARIABLE = "OPENONDA_MPIEXEC"
_MPI_SIZE_VARIABLES = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "PMIX_SIZE",
    "MV2_COMM_WORLD_SIZE",
)
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_NUMBA_POOL_VARIABLE = "NUMBA_NUM_THREADS"
_WORKER_THREADS: int | None = None
_FAILURE_COMM: Any = None


def failure_communicator(default: Any = None) -> Any:
    """Return the communicator on which failed MPI ranks meet.

    Parameters
    ----------
    default : mpi4py.MPI.Comm or None
        Communicator to return when this process has no communicator of its own for failures,
        as in a serial run.
    """
    return default if _FAILURE_COMM is None else _FAILURE_COMM


def _configure_mpi_exception_reporting() -> None:
    """Report an uncaught exception and end the MPI job if only some ranks raise it.

    Rank zero prints the traceback at once. Every rank then waits for the others on a
    communicator kept for failures, apart from the collective calls of the solvers. A failure
    that is raised on all ranks lets them meet there and exit. A rank that fails alone prints
    its traceback and aborts the job, whose other ranks wait for its messages.
    """
    global _FAILURE_COMM
    from mpi4py import MPI

    from openonda.core.parallel import abort_unless_all_ranks_failed

    if _FAILURE_COMM is None:
        _FAILURE_COMM = MPI.COMM_WORLD.Dup()
    comm = _FAILURE_COMM

    def report(kind: type[BaseException], error: BaseException, trace: Any) -> None:
        is_root = comm.Get_rank() == 0
        if is_root:
            sys.__excepthook__(kind, error, trace)
        abort_unless_all_ranks_failed(comm, error, reported=is_root)

    sys.excepthook = report


def _available_cpu_count() -> int:
    """Return the number of CPUs that this process may use."""
    affinity = getattr(os, "sched_getaffinity", None)
    return len(affinity(0)) if affinity is not None else (os.cpu_count() or 1)


def worker_thread_count() -> int:
    """Return the number of CPU threads for particle calculations.

    In a coupled MPI run each rank has one BLAS and Numba thread, but rank zero can use
    all cores of the case for the particles while the other ranks wait. A particle case
    on its own uses the available CPUs. ``TI_CPU_MAX_NUM_THREADS`` overrides both.
    """
    requested = os.environ.get("TI_CPU_MAX_NUM_THREADS")
    if requested is not None:
        count = int(requested)
        if count < 1:
            raise ValueError("TI_CPU_MAX_NUM_THREADS must be positive")
        return count
    if _WORKER_THREADS is not None:
        return _WORKER_THREADS
    return _available_cpu_count()


def detected_world_size() -> int:
    """Return the number of MPI ranks from the variables of the launcher, without starting MPI.

    ``SLURM_NTASKS`` is not among them: it counts reserved cores, whether or not this
    process was started by an MPI launcher.
    """
    sizes = []
    for name in _MPI_SIZE_VARIABLES:
        value = os.environ.get(name)
        if value is not None:
            try:
                size = int(value)
                if size < 1:
                    raise ValueError("MPI world size must be positive")
            except ValueError as error:
                raise RuntimeError(f"Invalid MPI launcher variable {name}={value!r}") from error
            sizes.append(size)
    return max(sizes, default=1)


def _mpi_vendor() -> str:
    """Return the MPI implementation of mpi4py, or an empty string without mpi4py."""
    try:
        from mpi4py import MPI

        return str(MPI.get_vendor()[0])
    except (ImportError, RuntimeError):
        return ""


def _launcher_is_open_mpi(launcher: str) -> bool:
    """Whether ``launcher --version`` names Open MPI."""
    try:
        completed = subprocess.run(
            [launcher, "--version"], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "Open MPI" in completed.stdout + completed.stderr


def _affinity_options(launcher: str) -> list[str]:
    """Return the launcher options that keep the ranks on the CPUs of this process.

    Open MPI binds its ranks to the first cores of the machine, whatever CPUs ``taskset``
    or a cgroup gives the launching process. Unbound, the ranks inherit those CPUs. A
    process that may use every CPU keeps the default binding.
    """
    if _available_cpu_count() >= (os.cpu_count() or 1):
        return []
    return ["--bind-to", "none"] if _launcher_is_open_mpi(launcher) else []


def _mpi_executable() -> str:
    """Return the MPI launcher: the configured one, else the one that matches mpi4py."""
    explicit = os.environ.get(_MPIEXEC_VARIABLE, "").strip()
    if explicit:
        discovered = shutil.which(explicit)
        if discovered:
            return discovered
        raise RuntimeError(f"{_MPIEXEC_VARIABLE}={explicit!r} is not an executable launcher")

    environment_launcher = Path(sys.executable).with_name("mpiexec")
    if environment_launcher.is_file():
        return str(environment_launcher)

    vendor_launchers = {
        "Open MPI": ("mpiexec.openmpi",),
        "MPICH": ("mpiexec.mpich", "mpiexec.hydra"),
        "Intel MPI": ("mpiexec.hydra",),
    }
    for launcher in vendor_launchers.get(_mpi_vendor(), ()):
        discovered = shutil.which(launcher)
        if discovered:
            return discovered

    discovered = shutil.which("mpiexec")
    if discovered:
        return discovered
    raise RuntimeError(
        "Parallel execution requires mpiexec in the active environment; activate the OpenONDA "
        f"environment or set {_MPIEXEC_VARIABLE} to the MPI launcher"
    )


def _limit_numerical_threads(count: int) -> None:
    """Limit Numba and the BLAS libraries of this process to ``count`` threads."""
    for name in _THREAD_VARIABLES:
        os.environ[name] = str(count)
    import numba
    from threadpoolctl import threadpool_limits

    # NUMBA_NUM_THREADS fixes the size of the pool at import, and a later change breaks
    # compilation; the number of active threads can change at any time.
    numba.set_num_threads(count)
    # The environment variables have no effect on libraries that are already loaded.
    threadpool_limits(limits=count)


@contextmanager
def threads_of_waiting_ranks() -> Iterator[None]:
    """Let Numba use the cores of the other MPI ranks while they wait for this rank.

    Only the parallel Numba kernels gain from it. The pool of threads has the size
    ``NUMBA_NUM_THREADS`` that the variable had at the start of the run. Without this
    variable, or on one rank, the number of threads does not change. It never exceeds the
    CPUs that this rank may use, so a rank bound to one core keeps one thread.
    """
    import numba

    previous = numba.get_num_threads()
    count = previous
    if _WORKER_THREADS is not None and os.environ.get(_NUMBA_POOL_VARIABLE):
        cores = min(_WORKER_THREADS, _available_cpu_count(), numba.config.NUMBA_NUM_THREADS)
        count = max(previous, cores)
    numba.set_num_threads(count)
    try:
        yield
    finally:
        numba.set_num_threads(previous)


@dataclass(frozen=True)
class RunConfig:
    """Number of CPU threads or MPI ranks of a run.

    Parameters
    ----------
    cpu_cores : int, default=1
        Number of threads, or of MPI ranks when ``parallel_mode="mpi"``.
    parallel_mode : {'threads', 'mpi'}, default='threads'
        Threads stay in the current process; with MPI the script is started again
        under ``mpiexec -n cpu_cores``.
    """

    cpu_cores: int = 1
    parallel_mode: Literal["threads", "mpi"] = "threads"

    def __post_init__(self) -> None:
        if isinstance(self.cpu_cores, bool) or not isinstance(self.cpu_cores, int):
            raise TypeError("cpu_cores must be an integer")
        if self.cpu_cores < 1:
            raise ValueError("cpu_cores must be at least one")
        if self.parallel_mode not in {"threads", "mpi"}:
            raise ValueError("parallel_mode must be 'threads' or 'mpi'")

    @property
    def is_parallel(self) -> bool:
        """Whether the run uses more than one thread or rank."""
        return self.cpu_cores > 1

    def ensure_mpi(self, script: str | Path) -> None:
        """Run ``script`` on the configured number of MPI ranks.

        With several ranks and no MPI launcher yet, this call replaces the process by
        ``mpiexec``, which starts the script again. Each rank gets one numerical thread.

        Parameters
        ----------
        script : str or pathlib.Path
            Python file that ``mpiexec`` starts.

        Raises
        ------
        RuntimeError
            If the process has another number of ranks, or if no launcher is found
            that works with mpi4py.
        """
        global _WORKER_THREADS
        size = detected_world_size()
        if size > 1:
            if size != self.cpu_cores:
                raise RuntimeError(
                    f"MPI launched {size} ranks, but the case requests cores={self.cpu_cores}"
                )
            _configure_mpi_exception_reporting()
            _limit_numerical_threads(1)
            _WORKER_THREADS = self.cpu_cores
            return
        _limit_numerical_threads(1)
        _WORKER_THREADS = self.cpu_cores
        if not self.is_parallel:
            return
        if os.environ.get(_MPI_CHILD) == "1":
            raise RuntimeError(
                "mpiexec did not create the requested MPI communicator; mpi4py may be built "
                "for another MPI than this mpiexec (check 'python -c \"import mpi4py; "
                "print(mpi4py.get_config())\"')"
            )

        environment = os.environ.copy()
        environment[_MPI_CHILD] = "1"
        main = sys.modules["__main__"]
        # A script started with "python -m" is started again in the same way, which keeps
        # its relative imports.
        if (
            getattr(main, "__spec__", None) is not None
            and Path(main.__file__).resolve() == Path(script).resolve()
        ):
            entry_point = sys.orig_argv[1:]
        else:
            entry_point = [str(Path(script).resolve()), *sys.argv[1:]]
        launcher = _mpi_executable()
        command = [
            launcher,
            "-n",
            str(self.cpu_cores),
            *_affinity_options(launcher),
            sys.executable,
            *entry_point,
        ]
        os.execvpe(command[0], command, environment)

    def ensure_runtime(self, script: str | Path) -> None:
        """Set the number of threads or start the MPI ranks; call it before building a solver.

        Parameters
        ----------
        script : str or pathlib.Path
            Python file that ``mpiexec`` starts when MPI ranks are needed.

        Raises
        ------
        RuntimeError
            If a threaded case runs under ``mpiexec``, or if :meth:`ensure_mpi` fails.
        """
        global _WORKER_THREADS
        if self.parallel_mode == "mpi":
            self.ensure_mpi(script)
            return
        if detected_world_size() > 1:
            raise RuntimeError("A threaded case must not be launched with mpiexec")
        _limit_numerical_threads(self.cpu_cores)
        _WORKER_THREADS = self.cpu_cores


__all__ = ["RunConfig", "failure_communicator", "threads_of_waiting_ranks"]
