"""Start-up and release of the Taichi runtime.

:func:`start_taichi` is the only caller of ``ti.init`` in the solvers. It starts the runtime
of the process on the requested device, or joins a runtime that already runs on that device.
"""

import contextlib
import gc
import glob
from io import StringIO
import os
import platform
import re
import subprocess
import threading
import weakref

import taichi as ti

from openonda.core.log_style import StepLog
from openonda.runtime import worker_thread_count

# A process has one Taichi runtime. Solvers share it if they use the same device and precision.
# The references are weak, so a solver that is dropped without close() is not kept alive.
_BACKEND_SOLVERS: weakref.WeakSet[object] = weakref.WeakSet()
# Device and precision of the runtime started here; None if this module started none.
_BACKEND_CONFIGURATION: tuple[str, str] | None = None
_BACKEND_SOLVER_LOCK = threading.RLock()

# Share of the memory of a discrete GPU, or of the host, that Taichi may take.
_DEVICE_MEMORY_FRACTION = 0.5

# Pool on an integrated GPU, which shares the memory of the host [bytes]. It holds the
# particles, the tree and a diffusion grid of about 500,000 particles.
_INTEGRATED_GPU_POOL_BYTES = 1536 * (1 << 20)

# Loop iterations of one dispatch on a device whose driver sets no time limit.
_UNBOUNDED_DISPATCH = 1 << 30

# Floating-point and integer type of each precision. Particle counts and field indices fit
# in 32 bits at both.
_PRECISION_TYPES = {"f32": (ti.f32, ti.i32), "f64": (ti.f64, ti.i32)}


def _query_vulkan_budget() -> tuple[int, int] | None:
    """Return size and free budget [bytes] of the first Vulkan heap, or None if unknown."""
    # The query needs no window; with an unreachable DISPLAY vulkaninfo stops before the heaps.
    environment = {name: value for name, value in os.environ.items() if name != "DISPLAY"}
    try:
        result = subprocess.run(
            ["vulkaninfo"], capture_output=True, text=True, timeout=10, env=environment
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    heap = re.search(
        r"memoryHeaps\[\d+\]:\s*\n\s*size\s*=\s*(\d+).*?\n\s*budget\s*=\s*(\d+)", result.stdout
    )
    return (int(heap.group(1)), int(heap.group(2))) if heap else None


def _has_intel_graphics() -> bool:
    """Return whether a graphics card runs on a Linux driver of integrated Intel GPUs."""
    for card in glob.glob("/sys/class/drm/card[0-9]*"):
        driver = os.path.join(card, "device", "driver")
        if os.path.islink(driver) and os.path.basename(os.readlink(driver)) in {"i915", "xe"}:
            return True
    return False


def _gpu_memory_options(backend: str, minimum_pool_bytes: int, logger: StepLog) -> dict[str, float]:
    """Return the memory options of ``ti.init`` for a CUDA or Vulkan device.

    A discrete GPU gives a share of its memory. The heap of an integrated GPU is the memory of
    the host, of which the driver frees only a part, so it gets a pool of fixed size: at least
    ``minimum_pool_bytes``, as far as the budget of the driver allows.
    """
    discrete = {"device_memory_fraction": _DEVICE_MEMORY_FRACTION}
    if backend == "cuda":
        return discrete
    heap = _query_vulkan_budget()
    # A discrete card beside integrated graphics can report such a heap too, but then
    # more than 4 GiB are free.
    shared_heap = heap is not None and 0 < heap[1] < min(0.8 * heap[0], 4 * (1 << 30))
    if not shared_heap and not _has_intel_graphics():
        return discrete

    pool = max(_INTEGRATED_GPU_POOL_BYTES, minimum_pool_bytes)
    report = []
    if heap is not None:
        # The rest of the budget is for the arrays on their way to and from the device.
        share = 0.7 if minimum_pool_bytes > _INTEGRATED_GPU_POOL_BYTES else 0.5
        pool = min(pool, int(heap[1] * share))
        report = [("device budget", f"{heap[1] / (1 << 20):.0f}", "MiB")]
    logger.section(
        f"backend {backend}",
        ("memory pool", f"{pool / (1 << 20):.0f}", "MiB"),
        *report,
        ("gpu type", "integrated"),
    )
    return {"device_memory_GB": pool / (1 << 30)}


def _has_nvidia_gpu() -> bool:
    """Return whether ``nvidia-smi`` lists a working NVIDIA GPU."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return result.returncode == 0 and bool(result.stdout.strip())


def _platform_gpu() -> tuple[object, str]:
    """Return the GPU of this machine: Metal on macOS, else CUDA for NVIDIA, else Vulkan."""
    if platform.system() == "Darwin":
        return ti.metal, "metal"
    if _has_nvidia_gpu():
        return ti.cuda, "cuda"
    return ti.vulkan, "vulkan"


def _select_backend(
    device: str,
    precision: str,
    supported_devices: set[str] | frozenset[str] | None,
) -> tuple[object, str]:
    """Return the Taichi architecture and the name of the backend that ``device`` starts."""
    system = platform.system()
    if device == "cpu":
        selected = (ti.cpu, "cpu")
    elif device == "metal":
        if system != "Darwin":
            raise ValueError("compute_device='metal' is supported only on macOS")
        if precision == "f64":
            raise ValueError(
                "precision='f64' is not supported by the Metal backend; use f32 or CPU"
            )
        selected = (ti.metal, "metal")
    elif device == "cuda":
        selected = (ti.cuda, "cuda")
    elif device == "vulkan":
        if system == "Darwin":
            raise ValueError("compute_device='vulkan' is unavailable on macOS; use AUTO or METAL")
        selected = (ti.vulkan, "vulkan")
    elif device == "auto":
        if system == "Darwin" and precision == "f64":
            raise ValueError(
                "precision='f64' is not supported by the macOS GPU backend; "
                "request CPU explicitly or use f32"
            )
        selected = _platform_gpu()
    else:
        raise ValueError(f"Unknown compute_device {device!r}")
    if supported_devices is not None and selected[1] not in supported_devices:
        raise ValueError(
            f"compute_device={device!r} selects {selected[1]!r}, which this numerical "
            f"method does not support; supported devices: {sorted(supported_devices)}"
        )
    return selected


def reset_taichi_backend(*, solver: object | None = None) -> None:
    """End the Taichi runtime and free the memory of the device.

    Every field and kernel of a solver is lost with the runtime, so a runtime that a live
    solver uses is kept. Call this between two cases of one script, after closing the solver.

    Parameters
    ----------
    solver : VPMSolver, optional
        Solver that gives the runtime back; the runtime ends with the last solver that holds
        it. Without a solver the runtime ends now.

    Raises
    ------
    RuntimeError
        If no solver is given while one still uses the runtime.
    """
    global _BACKEND_CONFIGURATION
    with _BACKEND_SOLVER_LOCK:
        # Solvers that were dropped without close() may hang in reference cycles.
        gc.collect()
        if solver is None and _BACKEND_SOLVERS:
            raise RuntimeError(
                "Cannot reset the Taichi backend while a VPM solver is live; "
                "close all live solvers first"
            )
        if solver is not None:
            if solver not in _BACKEND_SOLVERS:
                return
            _BACKEND_SOLVERS.discard(solver)
            if _BACKEND_SOLVERS:
                return
        try:
            _reset_runtime()
            # Taichi objects in reference cycles keep the device busy until they are collected.
            gc.collect()
        finally:
            _BACKEND_CONFIGURATION = None


def _reset_runtime() -> None:
    """Finish the queued work of the device and end the runtime."""
    if ti.lang.impl.get_runtime().prog is not None:
        ti.sync()
    ti.reset()


def _check_field_access() -> None:
    """Write and read one field, so that a device that cannot do this fails at the start."""
    probe = ti.field(dtype=ti.i32, shape=())
    probe[None] = 1
    if probe[None] != 1:
        raise RuntimeError("Taichi backend field probe failed")


def _active_backend_name() -> str:
    """Return the device name of the running Taichi runtime."""
    active = ti.lang.impl.current_cfg().arch
    for name in ("cpu", "vulkan", "cuda", "metal"):
        if active == getattr(ti, name):
            return name
    raise RuntimeError(f"The running Taichi runtime uses the unsupported arch {active}")


def dispatch_size(watchdog_size: int) -> int:
    """Return the largest number of loop iterations for one dispatch to the device.

    Vulkan and Metal drivers stop a dispatch that runs too long, so long loops go there in
    parts of ``watchdog_size`` iterations. CUDA and the CPU take the whole loop at once.
    """
    if _active_backend_name() in {"vulkan", "metal"}:
        return int(watchdog_size)
    return _UNBOUNDED_DISPATCH


def active_precision() -> str:
    """Return the default floating-point precision of the running Taichi runtime."""
    return "f64" if ti.lang.impl.current_cfg().default_fp == ti.f64 else "f32"


def start_taichi(
    solver: object | None,
    *,
    device: str,
    precision: str,
    debug: bool = False,
    random_seed: int = 42,
    supported_devices: set[str] | frozenset[str] | None = None,
    minimum_pool_bytes: int = 0,
    logger: StepLog | None = None,
) -> str:
    """Start the Taichi runtime on ``device``, or join the running one.

    A runtime started here is joined on the same device (on any device for ``auto``) at the
    same precision. A runtime started elsewhere is joined only on the CPU. Anything else
    raises: a run never moves to another device by itself.

    Parameters
    ----------
    solver : VPMSolver or None
        Solver that holds the runtime until :func:`reset_taichi_backend` is called with it.
    device : {"auto", "cpu", "vulkan", "cuda", "metal"}
        Compute device; ``auto`` takes the GPU of the machine.
    precision : {"f32", "f64"}
        Default floating-point precision of the runtime.
    debug : bool, default=False
        Check array bounds and other errors in the kernels, which is slow.
    random_seed : int, default=42
        Seed of the random numbers in the kernels; Metal has none.
    supported_devices : set of str, optional
        Devices on which the induction method runs; all without it.
    minimum_pool_bytes : int, default=0
        Memory that the solver needs on an integrated GPU.
    logger : StepLog or None, default=None
        Log for the device and its memory.

    Returns
    -------
    str
        Device of the runtime: ``"cpu"``, ``"vulkan"``, ``"cuda"`` or ``"metal"``.

    Raises
    ------
    RuntimeError
        If a runtime with another device or precision is running, or if Taichi cannot start
        the device.
    ValueError
        If this platform or the induction method does not support the request.
    """
    global _BACKEND_CONFIGURATION
    logger = logger or StepLog.disabled()
    device = str(device).lower()
    precision = str(precision).lower()
    if precision not in _PRECISION_TYPES:
        raise ValueError(f"precision must be 'f32' or 'f64', got '{precision}'")
    with _BACKEND_SOLVER_LOCK:
        if ti.lang.impl.get_runtime().prog is None:
            _BACKEND_CONFIGURATION = None
        if _BACKEND_CONFIGURATION is not None and (
            _BACKEND_CONFIGURATION[1] != precision
            or device not in {"auto", _BACKEND_CONFIGURATION[0]}
        ):
            # A solver that was dropped without close() may hang in a reference cycle.
            gc.collect()
            if not _BACKEND_SOLVERS:
                _reset_runtime()
                _BACKEND_CONFIGURATION = None

        if ti.lang.impl.get_runtime().prog is not None:
            resolved = _join_runtime(device, precision, supported_devices, logger)
        else:
            resolved = _initialize_runtime(
                device, precision, debug, random_seed, supported_devices, minimum_pool_bytes, logger
            )
        _BACKEND_CONFIGURATION = (resolved, precision)
        if solver is not None:
            _BACKEND_SOLVERS.add(solver)
        return resolved


def _join_runtime(
    device: str,
    precision: str,
    supported_devices: set[str] | frozenset[str] | None,
    logger: StepLog,
) -> str:
    """Return the device of the running runtime if the request fits it, else raise."""
    active = _active_backend_name()
    running_precision = active_precision()
    started_here = _BACKEND_CONFIGURATION is not None and _BACKEND_CONFIGURATION[0] == active
    if started_here:
        if device not in {"auto", active}:
            raise RuntimeError(
                f"The Taichi runtime runs on {active!r} for a live solver; "
                f"compute_device={device!r} was requested. Close the live solvers first."
            )
    elif device != "cpu" or active != "cpu":
        raise RuntimeError(
            f"A Taichi runtime on {active!r} was started outside OpenONDA; "
            f"compute_device={device!r} cannot use it. Call ti.reset() before building "
            "the solver, or request compute_device='cpu' on a CPU runtime."
        )
    if running_precision != precision:
        raise RuntimeError(
            f"The running Taichi runtime has precision={running_precision!r}; "
            f"precision={precision!r} was requested"
        )
    if supported_devices is not None and active not in supported_devices:
        raise RuntimeError(
            f"The running Taichi runtime on {active!r} is not supported by this "
            f"numerical method; supported devices: {sorted(supported_devices)}"
        )
    if device == "auto":
        logger.event(f"compute device auto resolved to the running {active} runtime")
    return active


def _initialize_runtime(
    device: str,
    precision: str,
    debug: bool,
    random_seed: int,
    supported_devices: set[str] | frozenset[str] | None,
    minimum_pool_bytes: int,
    logger: StepLog,
) -> str:
    """Start Taichi on the backend that ``device`` selects and return its name."""
    arch, name = _select_backend(device, precision, supported_devices)
    if device == "auto":
        logger.event(f"compute device auto resolved to {name}")
    default_fp, default_ip = _PRECISION_TYPES[precision]
    init_kwargs = {
        "arch": arch,
        "default_fp": default_fp,
        "default_ip": default_ip,
        "debug": debug,
        "kernel_profiler": False,
        "offline_cache": False,
        "cpu_max_num_threads": worker_thread_count(),
    }
    # Metal sizes its own memory pool and takes no seed.
    if name == "cpu":
        init_kwargs["device_memory_fraction"] = _DEVICE_MEMORY_FRACTION
    elif name != "metal":
        init_kwargs.update(_gpu_memory_options(name, minimum_pool_bytes, logger))
    if name != "metal":
        init_kwargs["random_seed"] = random_seed

    try:
        startup_output = StringIO()
        try:
            with contextlib.redirect_stdout(startup_output):
                ti.init(**init_kwargs)
        finally:
            for line in startup_output.getvalue().splitlines():
                if not line.startswith("[Taichi] Starting on arch="):
                    logger.event(f"Taichi runtime: {line}")
        active_arch = ti.lang.impl.current_cfg().arch
        if active_arch != arch:
            raise RuntimeError(
                f"Taichi requested {name} but initialized {active_arch}; "
                "refusing an implicit backend fallback"
            )
        _check_field_access()
    except Exception as error:
        if ti.lang.impl.get_runtime().prog is not None:
            ti.reset()
        raise RuntimeError(
            f"Taichi could not start compute_device={device!r} on {name} at precision "
            f"{precision}; the error is chained below"
        ) from error
    logger.event(f"backend {name} initialized at precision {precision}")
    return name
