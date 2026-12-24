"""Mean flow of the independent random walks of one pair, with its 95 % confidence intervals.

The circulation of the particles of each run is spread over the sampling grid of the core
spreading run and gives the plane velocity by a two-dimensional Biot-Savart sum. Means over the
runs carry Student-t intervals; the vortex features are found in the mean field, and their
intervals come from leaving out one run at a time (jackknife).
"""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, signal, stats

from openonda.core.solution_layout import vpm_backup_files
from openonda.core.vtk_output import write_collection, write_surface_frame
from openonda.vpm.io.ensemble import (
    field_ensemble,
    mean_standard_error,
    realization_metadata,
    table_ensemble,
)
from openonda.vpm.io.postprocess import particle_state

from postprocessing.run_records import (
    REALIZATION_NAME,
    Field,
    grid_spacing,
    read_plane,
    read_record,
    run_settings,
)
from postprocessing.vortex_features import PAIR_COLUMNS, PairTracker
from setup import case_label

CONFIDENCE_LEVEL = 0.95
SAMPLED = ("velocity_x", "velocity_y", "vorticity_z", "velocity_gradient_yx")
JACKKNIFE_COLUMNS = (
    "vortex_centre_0_x",
    "vortex_centre_0_y",
    "vortex_centre_1_x",
    "vortex_centre_1_y",
    *PAIR_COLUMNS,
    "peak_saddle_contrast",
)


@dataclass(frozen=True)
class Ensemble:
    """The runs of one pair: their names, their backups by step and the slab width in m."""

    names: list[str]
    backups: list[dict[int, Path]]
    slab_width: float


def confidence_multiplier(runs: int) -> float:
    """Return the half width of the confidence interval of a mean, in standard errors."""
    return float(stats.t.ppf(0.5 + 0.5 * CONFIDENCE_LEVEL, runs - 1))


def find_ensemble(solution_dir: Path, name: str) -> Ensemble:
    """Return the runs ``<name>_<number>``, checked to differ in their random seed only."""
    folders = [
        path
        for path in sorted(solution_dir.glob(f"{name}_*"))
        if REALIZATION_NAME.search(path.name)
    ]
    records = realization_metadata([read_record(folder) for folder in folders])
    return Ensemble(
        names=[folder.name for folder in folders],
        backups=[
            {int(path.stem.rsplit("_", 1)[1]): path for path in vpm_backup_files(folder)}
            for folder in folders
        ],
        slab_width=run_settings(records[0]).slab_width,
    )


def _circulation_density(grid: Field, position: np.ndarray, circulation: np.ndarray) -> np.ndarray:
    """Spread each circulation in m^2/s over the four nearest grid points; return it in 1/s."""
    dx, dy = grid_spacing(grid)
    n_x, n_y = grid["x"].shape
    fx = (position[:, 0] - grid["x"][0, 0]) / dx
    fy = (position[:, 1] - grid["y"][0, 0]) / dy
    inside = (fx >= 0.0) & (fx <= n_x - 1) & (fy >= 0.0) & (fy <= n_y - 1)
    fx, fy, circulation = fx[inside], fy[inside], circulation[inside]
    i = np.clip(np.floor(fx).astype(int), 0, n_x - 2)
    j = np.clip(np.floor(fy).astype(int), 0, n_y - 2)
    tx, ty = np.clip(fx - i, 0.0, 1.0), np.clip(fy - j, 0.0, 1.0)
    density = np.zeros((n_x, n_y))
    for di, dj, weight in (
        (0, 0, (1.0 - tx) * (1.0 - ty)),
        (1, 0, tx * (1.0 - ty)),
        (0, 1, (1.0 - tx) * ty),
        (1, 1, tx * ty),
    ):
        np.add.at(density, (i + di, j + dj), circulation * weight)
    return density / (dx * dy)


def _plane_velocity(vorticity: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the plane velocity in m/s of a gridded vorticity in 1/s without boundaries."""
    n_x, n_y = vorticity.shape
    x, y = np.meshgrid(np.arange(1 - n_x, n_x) * dx, np.arange(1 - n_y, n_y) * dy, indexing="ij")
    squared = x * x + y * y
    squared[n_x - 1, n_y - 1] = math.inf  # a cell moves its own centre by nothing
    area = dx * dy
    return (
        signal.fftconvolve(vorticity, -y / (2.0 * math.pi * squared), mode="same") * area,
        signal.fftconvolve(vorticity, x / (2.0 * math.pi * squared), mode="same") * area,
    )


def backup_plane(path: Path, grid: Field, slab_width: float) -> tuple[Field, float]:
    """Return the plane field of one backup and the part of its circulation that the grid holds."""
    state = particle_state(path)
    dx, dy = grid_spacing(grid)
    circulation = state["vortex_strength"][:, 2] / slab_width
    core_radius = float(np.mean(state["core_radius"]))
    sigma = (core_radius / (math.sqrt(2.0) * dx), core_radius / (math.sqrt(2.0) * dy))
    # The two signs are kept apart, so that the sum of their magnitudes can be compared
    positive, negative = (
        ndimage.gaussian_filter(
            _circulation_density(grid, state["position"], part),
            sigma=sigma,
            mode="constant",
            truncate=4.5,
        )
        for part in (np.clip(circulation, 0.0, None), np.clip(circulation, None, 0.0))
    )
    held = float((np.sum(positive) - np.sum(negative)) * dx * dy)
    vorticity = positive + negative
    velocity_x, velocity_y = _plane_velocity(vorticity, dx, dy)
    field = {
        "x": grid["x"],
        "y": grid["y"],
        "velocity_x": velocity_x,
        "velocity_y": velocity_y,
        "vorticity_z": vorticity,
        "velocity_gradient_yx": np.gradient(velocity_y, grid["x"][:, 0], axis=0),
        "step": state["step"],
        "time": state["time"],
    }
    return field, held / float(np.sum(np.abs(circulation)))


def mean_field(samples: dict[str, np.ndarray], grid: Field) -> Field:
    """Return the mean over the runs (axis 0) and its standard errors, for the vortex features."""
    field: Field = {"x": grid["x"], "y": grid["y"]}
    for name, values in samples.items():
        field[name], error = mean_standard_error(values)
        base, _, axis = name.rpartition("_")
        field[f"{base}_standard_error_{axis}"] = error
    field["confidence_multiplier"] = confidence_multiplier(len(values))
    return field


def _convergence(samples: dict[str, np.ndarray], mean: Field) -> dict[str, float]:
    """Return relative L2 norms: the standard error, and the first half of the runs to all."""

    def norm(*components: np.ndarray) -> float:
        return float(np.linalg.norm(np.stack(components)))

    half = max(1, len(samples["vorticity_z"]) // 2)
    result = {}
    for label, names in (
        ("velocity", ("velocity_x", "velocity_y")),
        ("vorticity", ("vorticity_z",)),
    ):
        size = norm(*(mean[name] for name in names))
        errors = (mean[f"{name[:-2]}_standard_error_{name[-1]}"] for name in names)
        halves = (samples[name][:half].mean(axis=0) - mean[name] for name in names)
        result[f"relative_standard_error_l2_{label}"] = norm(*errors) / size
        result[f"half_ensemble_relative_difference_{label}"] = norm(*halves) / size
    return result


def jackknife(estimate: dict, leave_one_out: list[dict], multiplier: float) -> dict:
    """Add the standard error and interval that leaving out one run at a time gives."""
    runs = len(leave_one_out)
    record = dict(estimate)
    for name in JACKKNIFE_COLUMNS:
        point = estimate[name]
        values = np.array([row[name] for row in leave_one_out], dtype=float)
        error = math.nan
        if math.isfinite(point) and np.isfinite(values).all():
            if name == "angle_radians":  # the axis of the pair has the period pi
                values = (values - point + 0.5 * math.pi) % math.pi - 0.5 * math.pi
            error = math.sqrt((runs - 1.0) / runs * np.sum((values - values.mean()) ** 2))
        record[f"{name}_standard_error"] = error
        record[f"{name}_ci_lower"] = point - multiplier * error
        record[f"{name}_ci_upper"] = point + multiplier * error
    record["ensemble_size"] = runs
    record["pair_resolved_leave_one_out_fraction"] = float(
        np.mean([not row["is_pair_unresolved"] for row in leave_one_out])
    )
    return record


def _write_plane(path: Path, field: Field, runs: int) -> None:
    """Write the mean field and its standard errors as a plane ``z = 0``."""

    def vector(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.stack((x, y, z), axis=-1).reshape(-1, 3).astype(np.float32)

    zero = np.zeros_like(field["x"])
    write_surface_frame(
        path,
        (field["x"], field["y"], zero),
        zero.shape,
        {
            "velocity": vector(field["velocity_x"], field["velocity_y"], zero),
            "vorticity": vector(zero, zero, field["vorticity_z"]),
            "velocity_standard_error": vector(
                field["velocity_standard_error_x"], field["velocity_standard_error_y"], zero
            ),
            "vorticity_standard_error": vector(zero, zero, field["vorticity_standard_error_z"]),
            "velocity_gradient_yx": field["velocity_gradient_yx"].ravel().astype(np.float32),
            "velocity_gradient_yx_standard_error": field["velocity_gradient_standard_error_yx"]
            .ravel()
            .astype(np.float32),
        },
        {
            "ensemble_size": np.array([runs], dtype=np.int32),
            "confidence_multiplier": np.array([field["confidence_multiplier"]]),
        },
    )


def mean_history(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Return the mean of equal tables, with the standard error and interval of each column."""
    # The strain increments are undefined at the initial state, before the first step
    undefined = {
        name
        for frame in frames
        for name in frame.select_dtypes("number")
        if not np.isfinite(frame[name]).all()
    }
    clock, columns = table_ensemble([frame.drop(columns=undefined) for frame in frames])
    multiplier = confidence_multiplier(len(frames))
    result = {name: clock[name].to_numpy() for name in clock.columns}
    for name, values in columns.items():
        mean, error = mean_standard_error(values)
        result[name] = mean
        result[f"{name}_standard_error"] = error
        result[f"{name}_ci_lower"] = mean - multiplier * error
        result[f"{name}_ci_upper"] = mean + multiplier * error
    return pd.DataFrame(result)


def average_runs(solution_dir: Path, samples_dir: Path, pair: str) -> None:
    """Write the mean fields, vortex features and integrals of the random walks of one pair."""
    name = f"{pair}_{case_label('rwm')}"
    ensemble = find_ensemble(solution_dir, name)
    runs = len(ensemble.names)
    grid_run = f"{pair}_{case_label('cs')}"
    grid = read_plane(min((samples_dir / grid_run).glob(f"{grid_run}_zq_*.vts")))
    output = samples_dir / name
    tracker, trackers = PairTracker(pair), [PairTracker(pair) for _ in ensemble.names]
    multiplier = confidence_multiplier(runs)
    features, convergence, planes = [], [], []
    for step in sorted(ensemble.backups[0]):
        members, held = zip(
            *(
                backup_plane(backups[step], grid, ensemble.slab_width)
                for backups in ensemble.backups
            ),
            strict=True,
        )
        stacked = field_ensemble(members, coordinates=("x", "y"), fields=SAMPLED)
        time = stacked["time"]
        samples = {field: stacked[field] for field in SAMPLED}
        mean = mean_field(samples, grid)
        estimate = tracker.advance(mean, time, step)
        leave_one_out = [
            trackers[omitted].advance(
                mean_field(
                    {
                        field: np.delete(values, omitted, axis=0)
                        for field, values in samples.items()
                    },
                    grid,
                ),
                time,
                step,
            )
            for omitted in range(runs)
        ]
        features.append(jackknife(estimate, leave_one_out, multiplier))
        convergence.append(
            {
                "time": time,
                "step": step,
                "ensemble_size": runs,
                **_convergence(samples, mean),
                "minimum_absolute_circulation_capture_fraction": min(held),
                "mean_absolute_circulation_capture_fraction": float(np.mean(held)),
            }
        )
        planes.append((time, f"{name}_zq_{step:06d}.vts"))
        _write_plane(output / planes[-1][1], mean, runs)
        error = convergence[-1]["relative_standard_error_l2_vorticity"]
        print(f"  [RWM] {name}: t = {time:.4g} s, relative standard error {error:.3%}")
    write_collection(output / f"{name}_zq.pvd", planes)
    integrals = mean_history(
        [pd.read_csv(samples_dir / run / "flow_integrals.csv") for run in ensemble.names]
    )
    for file_name, table in (
        ("field_diagnostics.csv", pd.DataFrame(features)),
        ("rwm_convergence.csv", pd.DataFrame(convergence)),
        ("flow_integrals.csv", integrals),
    ):
        table.to_csv(output / file_name, index=False, na_rep="nan")
