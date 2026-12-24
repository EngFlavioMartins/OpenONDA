"""Choice of the compute device, its memory pool and the shared Taichi runtime."""

from types import SimpleNamespace

import pytest
import taichi as ti

from openonda.core.log_style import StepLog
from openonda.vpm.runtime import backend

GIB = 1 << 30


class Holder:
    """Stand-in for a solver that uses the runtime."""


@pytest.fixture
def no_runtime():
    """Start and end a test without a Taichi runtime."""
    backend.reset_taichi_backend()
    yield
    backend._BACKEND_SOLVERS.clear()
    backend.reset_taichi_backend()


@pytest.fixture
def machine(monkeypatch):
    """Return a function that describes the graphics cards and system of a machine."""

    def describe(*, system="Linux", nvidia=False, heap=None, driver=None):
        def run(command, **_options):
            if command[0] == "nvidia-smi" and nvidia:
                return SimpleNamespace(returncode=0, stdout="A card\n")
            if command[0] == "vulkaninfo" and heap is not None:
                text = f"memoryHeaps[0]:\n\tsize   = {heap[0]} (x)\n\tbudget = {heap[1]} (x)\n"
                return SimpleNamespace(returncode=0, stdout=text)
            raise FileNotFoundError(command[0])

        monkeypatch.setattr(backend.subprocess, "run", run)
        monkeypatch.setattr(backend.platform, "system", lambda: system)
        monkeypatch.setattr(backend, "_has_intel_graphics", lambda: driver in {"i915", "xe"})

    return describe


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ({"system": "Darwin"}, "metal"),
        ({"nvidia": True}, "cuda"),
        ({}, "vulkan"),
        ({"system": "Windows"}, "vulkan"),
    ],
)
def test_auto_selects_the_gpu_of_the_machine(machine, description, expected):
    machine(**description)
    assert backend._select_backend("auto", "f32", None)[1] == expected


@pytest.mark.parametrize(
    ("system", "device", "precision", "message"),
    [
        ("Linux", "metal", "f32", "only on macOS"),
        ("Darwin", "metal", "f64", "not supported by the Metal backend"),
        ("Darwin", "auto", "f64", "request CPU explicitly"),
        ("Darwin", "vulkan", "f32", "unavailable on macOS"),
        ("Linux", "tpu", "f32", "Unknown compute_device"),
    ],
)
def test_impossible_requests_are_refused(machine, system, device, precision, message):
    machine(system=system)
    with pytest.raises(ValueError, match=message):
        backend._select_backend(device, precision, None)


def test_a_device_that_the_method_does_not_support_is_refused(machine):
    machine()
    with pytest.raises(ValueError, match="does not support"):
        backend._select_backend("auto", "f32", {"cpu", "cuda"})


def pool_options(minimum_pool_bytes=0, device="vulkan"):
    """Return the memory options of a GPU, without a log."""
    return backend._gpu_memory_options(device, minimum_pool_bytes, StepLog.disabled())


def test_a_discrete_gpu_gives_a_share_of_its_memory(machine):
    machine(heap=(8 * GIB, 7 * GIB))
    share = {"device_memory_fraction": 0.5}
    assert pool_options() == share
    assert pool_options(device="cuda") == share
    machine()
    assert pool_options() == share


def test_an_integrated_gpu_gets_a_fixed_pool_within_its_budget(machine):
    machine(heap=(16 * GIB, int(3.5 * GIB)))
    assert pool_options() == {"device_memory_GB": 1.5}
    assert pool_options(2 * GIB) == {"device_memory_GB": 2.0}
    assert pool_options(6 * GIB)["device_memory_GB"] == pytest.approx(0.7 * 3.5)
    machine(heap=(16 * GIB, 2 * GIB))
    assert pool_options() == {"device_memory_GB": 1.0}


def test_an_intel_driver_marks_an_integrated_gpu_without_a_known_budget(machine):
    machine(driver="xe")
    assert pool_options() == {"device_memory_GB": 1.5}


def test_solvers_share_the_runtime_until_the_last_one_ends(no_runtime):
    first, second = Holder(), Holder()
    assert backend.start_taichi(first, device="cpu", precision="f32") == "cpu"
    assert backend.start_taichi(second, device="auto", precision="f32") == "cpu"
    with pytest.raises(RuntimeError, match="close all live solvers"):
        backend.reset_taichi_backend()
    with pytest.raises(RuntimeError, match="precision='f64' was requested"):
        backend.start_taichi(Holder(), device="cpu", precision="f64")
    with pytest.raises(RuntimeError, match="Close the live solvers first"):
        backend.start_taichi(Holder(), device="cuda", precision="f32")
    backend.reset_taichi_backend(solver=first)
    assert ti.lang.impl.get_runtime().prog is not None
    backend.reset_taichi_backend(solver=second)
    assert ti.lang.impl.get_runtime().prog is None


def test_a_dropped_solver_does_not_block_another_precision(no_runtime):
    holder = Holder()
    holder.itself = holder
    backend.start_taichi(holder, device="cpu", precision="f32")
    del holder
    backend.start_taichi(Holder(), device="cpu", precision="f64")
    assert backend.active_precision() == "f64"


def test_a_runtime_started_elsewhere_is_joined_only_on_the_cpu(no_runtime):
    ti.init(arch=ti.cpu, log_level=ti.ERROR, offline_cache=False)
    with pytest.raises(RuntimeError, match="started outside OpenONDA"):
        backend.start_taichi(None, device="auto", precision="f32")
    assert backend.start_taichi(None, device="cpu", precision="f32") == "cpu"
    assert backend.dispatch_size(10) > 10
