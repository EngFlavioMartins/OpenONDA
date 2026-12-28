"""Numba threads of one MPI rank while the other ranks wait for it."""

from __future__ import annotations

import numba
import numpy as np
import pytest

from openonda import runtime
from openonda.coupler import sheet_velocity as sheet
from openonda.coupler.triangle_grid import TriangleGrid

POOL = numba.config.NUMBA_NUM_THREADS


@pytest.fixture
def one_thread(monkeypatch):
    """Give this process one active thread, as a rank of a run on ``POOL`` cores has."""
    monkeypatch.setattr(runtime, "_WORKER_THREADS", POOL)
    monkeypatch.setattr(runtime, "_available_cpu_count", lambda: POOL)
    previous = numba.get_num_threads()
    numba.set_num_threads(1)
    yield
    numba.set_num_threads(previous)


def test_the_threads_of_waiting_ranks_are_used_and_returned(monkeypatch, one_thread):
    monkeypatch.setenv("NUMBA_NUM_THREADS", str(POOL))
    with runtime.threads_of_waiting_ranks():
        assert numba.get_num_threads() == POOL
    assert numba.get_num_threads() == 1
    with pytest.raises(OSError, match="work"), runtime.threads_of_waiting_ranks():
        raise OSError("work")
    assert numba.get_num_threads() == 1


@pytest.mark.parametrize("missing", ["pool", "ranks", "cores"])
def test_one_thread_stays_one_thread(monkeypatch, one_thread, missing):
    monkeypatch.setenv("NUMBA_NUM_THREADS", str(POOL))
    if missing == "pool":
        monkeypatch.delenv("NUMBA_NUM_THREADS")
    elif missing == "ranks":
        monkeypatch.setattr(runtime, "_WORKER_THREADS", 1)
    else:
        monkeypatch.setattr(runtime, "_available_cpu_count", lambda: 1)
    with runtime.threads_of_waiting_ranks():
        assert numba.get_num_threads() == 1


@pytest.mark.parametrize("pair_limit", [0, sheet.DIRECT_PAIR_LIMIT])
def test_the_wall_velocity_does_not_depend_on_the_threads(monkeypatch, one_thread, pair_limit):
    monkeypatch.setenv("NUMBA_NUM_THREADS", str(POOL))
    monkeypatch.setattr(sheet, "DIRECT_PAIR_LIMIT", pair_limit)
    generator = np.random.default_rng(4)
    centre = generator.uniform(-0.5, 0.5, size=(2000, 3))
    targets = generator.uniform(1.0, 2.0, size=(500, 3))
    source, vortex = generator.normal(size=2000), generator.normal(size=(2000, 3))
    serial = sheet.sheet_velocity(targets, centre, source, vortex, planar=False)
    with runtime.threads_of_waiting_ranks():
        parallel = sheet.sheet_velocity(targets, centre, source, vortex, planar=False)
    np.testing.assert_array_equal(parallel, serial)


def test_the_wall_queries_do_not_depend_on_the_threads(monkeypatch, one_thread):
    monkeypatch.setenv("NUMBA_NUM_THREADS", str(POOL))
    generator = np.random.default_rng(6)
    triangles = generator.uniform(-0.5, 0.5, size=(800, 1, 3)) + generator.normal(
        scale=0.05, size=(800, 3, 3)
    )
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    grid = TriangleGrid(triangles, normals)
    points, ends = generator.uniform(-0.8, 0.8, size=(2, 3000, 3))
    serial = [*grid.face_distances(points), *grid.first_entries(points, ends)]
    with runtime.threads_of_waiting_ranks():
        parallel = [*grid.face_distances(points), *grid.first_entries(points, ends)]
    assert np.count_nonzero(serial[1]) > 1000
    assert np.count_nonzero(serial[3] >= 0) > 1000
    for one, several in zip(serial, parallel, strict=True):
        np.testing.assert_array_equal(several, one)
