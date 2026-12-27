"""Runs, tables and backups of this case, shared by the post-processing scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

CASE_DIR = Path(__file__).resolve().parents[1]
FLOWS = ("collision", "leapfrog")
CLOSURE_LABELS = {"dns": "No closure", "les_cusp": "Spectral cusp closure"}


def read_table(case: str, name: str) -> pd.DataFrame:
    """Return the table ``samples/<case>/<name>.csv``, without a leading ``# time = t`` line."""
    path = CASE_DIR / "samples" / case / f"{name}.csv"
    with path.open(encoding="utf-8") as stream:
        skip = int(stream.readline().startswith("#"))
    return pd.read_csv(path, skiprows=skip)


def _particle_settings(case: str) -> dict[str, Any]:
    """Return the settings of the grid diffusion that the solver recorded for a run."""
    path = CASE_DIR / "solution" / case / "vpm_metadata.json"
    return json.loads(path.read_text())["configuration"]["numerics"]["viscous"]


def particle_spacing(case: str) -> float:
    """Return the particle spacing of a run in m."""
    return _particle_settings(case)["particle_spacing"]


def cases(flow: str) -> list[tuple[str, str]]:
    """Return the name and closure of the runs of a flow, finest spacing first.

    Runs without the solenoidal projection are left out.
    """
    found = []
    for path in (CASE_DIR / "solution").glob(f"{flow}_*/vpm_metadata.json"):
        name = path.parent.name
        settings = _particle_settings(name)
        for closure in CLOSURE_LABELS:
            if name.startswith(f"{flow}_{closure}") and settings["gbd_solenoidal_projection"]:
                found.append((settings["particle_spacing"], closure, name))
    return [(name, closure) for _, closure, name in sorted(found)]


def backups(case: str) -> list[tuple[float, Path]]:
    """Return the times in s and the paths of the backups of a run, in time order."""
    timed = []
    for path in sorted((CASE_DIR / "solution" / case / "vpm").glob("vpm_*.h5")):
        with h5py.File(path, "r") as handle:
            timed.append((float(handle["solver"].attrs["time"]), path))
    return timed


def read_particles(path: Path) -> dict[str, np.ndarray]:
    """Return every particle field of a backup in double precision."""
    with h5py.File(path, "r") as handle:
        particles = handle["particles"]
        return {name: particles[name][()].astype(np.float64) for name in particles}
