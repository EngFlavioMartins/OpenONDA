"""Settings and sampled planes of the runs of this case."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pyvista as pv

from setup import BETA_RMAX, TUTORIAL_DIR

SAMPLES_DIR = TUTORIAL_DIR / "samples"
SOLUTION_DIR = TUTORIAL_DIR / "solution"
REALIZATION_NAME = re.compile(r"_rwm_h\d{3}_\d+$")  # one random walk; its ensemble has no number

Field = dict[str, np.ndarray]


@dataclass(frozen=True)
class RunSettings:
    """What the analysis needs from ``vpm_metadata.json``, in SI units."""

    completed: bool
    viscous_scheme: str
    turbulence_model: str
    random_seed: int
    particle_spacing: float
    velocity_peak_radius: float
    kinematic_viscosity: float
    slab_width: float
    circulations: tuple[float, float]
    vortex_separation: float
    n_initial_particles: int
    n_final_particles: int


def run_settings(record: dict) -> RunSettings:
    """Return the settings of a run from the contents of its ``vpm_metadata.json``."""
    configuration, state = record["configuration"], record["state"]
    numerics = configuration["numerics"]
    first, second = configuration["initial_conditions"]
    return RunSettings(
        completed=record["run_status"]["status"] == "completed",
        viscous_scheme=numerics["viscous"]["scheme"],
        turbulence_model=numerics["turbulence"]["model"],
        random_seed=numerics["random_seed"],
        particle_spacing=first["distribution"]["spacing"],
        velocity_peak_radius=BETA_RMAX * first["vortex_core_radius"],
        kinematic_viscosity=first["kinematic_viscosity"],
        slab_width=first["represented_length"],
        circulations=(first["circulation"], second["circulation"]),
        vortex_separation=float(np.linalg.norm(np.subtract(first["centre"], second["centre"]))),
        n_initial_particles=state["n_initial_particles"],
        n_final_particles=state["n_particles"],
    )


def read_record(solution_dir: Path) -> dict:
    """Read the ``vpm_metadata.json`` of one run."""
    return json.loads((solution_dir / "vpm_metadata.json").read_text(encoding="utf-8"))


def settings_of(name: str, solution_dir: Path = SOLUTION_DIR) -> RunSettings:
    """Return the settings of a run, or those of the first realization of an RWM ensemble."""
    if "_rwm_" in name and not REALIZATION_NAME.search(name):
        name = min(path.name for path in solution_dir.glob(f"{name}_[0-9]*"))
    return run_settings(read_record(solution_dir / name))


def read_plane(path: Path) -> Field:
    """Read a sampled plane ``z = 0`` as arrays of shape ``(n_x, n_y)``.

    Vectors become one array per component, ``velocity_x`` for example.
    """
    grid = pv.read(path)
    n_x, n_y, _ = grid.dimensions

    def on_grid(values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float).reshape(n_y, n_x).T

    field = {"x": on_grid(grid.points[:, 0]), "y": on_grid(grid.points[:, 1])}
    for name in ("velocity", "vorticity"):
        for column, axis in enumerate("xyz"):
            field[f"{name}_{axis}"] = on_grid(grid.point_data[name][:, column])
    return field


def grid_spacing(field: Field) -> tuple[float, float]:
    """Return the distances in m between the sample points along x and y."""
    return (
        float(np.median(np.diff(field["x"][:, 0]))),
        float(np.median(np.diff(field["y"][0, :]))),
    )
