"""Read saved particle solutions and check them before they are averaged or plotted.

The readers reject missing frames, non-finite values, changing sample points and times
that do not increase, instead of averaging or plotting an incomplete run.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
import warnings

import h5py
import numpy as np

from openonda.core.solution_layout import vpm_backup_files
from openonda.core.vtk_output import read_collection
from openonda.saved_times import match_saved_times
from openonda.validation import time_mean

if TYPE_CHECKING:
    import pandas as pd

# Round-off allowance in s between times written by two samplers of one run.
_TIME_TOLERANCE = 1.0e-10


def accepted_history(data: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
    """Return the rows of a sampler history up to the last completed step.

    Parameters
    ----------
    data : pandas.DataFrame
        History with a ``time`` column in s.
    metadata : dict
        Contents of ``vpm_metadata.json``.

    Returns
    -------
    pandas.DataFrame
        Copy of the rows. A warning says when later rows are left out.
    """
    end = float(metadata["state"]["time"])
    dt = float(metadata["configuration"]["numerics"]["time_step_size"])
    if not np.isfinite(end) or dt <= 0 or not np.isfinite(dt):
        raise ValueError("metadata has an invalid time or time step")
    times = data.time.to_numpy()
    if not np.isfinite(times).all():
        raise ValueError("history has non-finite times")
    accepted = times <= end + max(_TIME_TOLERANCE, 1e-6 * dt)
    if not np.any(accepted):
        raise ValueError("history has no rows up to the last completed step")
    if not np.all(accepted):
        warnings.warn(
            f"History cut at the last completed step, t={end:.9g} s; later rows are ignored.",
            stacklevel=2,
        )
    return data.loc[accepted].copy()


def backup_clock(path: Path) -> tuple[int, float]:
    """Return the step index and time in s of one particle backup."""
    with h5py.File(path, "r") as archive:
        solver = archive["solver"]
        step, time = int(solver.attrs["step"]), float(solver.attrs["time"])
    if step < 0 or not np.isfinite(time):
        raise ValueError(f"Invalid step or time in backup: {path}")
    return step, time


def backup_frames(solution_dir: Path) -> list[tuple[float, Path]]:
    """Return ``(time, path)`` of every particle backup of a run, in time order."""
    paths = vpm_backup_files(Path(solution_dir))
    clocks = [backup_clock(path) for path in paths]
    if not clocks or np.any(np.diff(np.asarray(clocks), axis=0) <= 0):
        raise ValueError(f"Backups are missing or out of order: {solution_dir}")
    return [(time, path) for (_, time), path in zip(clocks, paths, strict=True)]


def vlm_surface(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the panel corners and circulations of the lifting surfaces in a backup.

    Parameters
    ----------
    path : pathlib.Path
        Particle backup of a run with lifting surfaces.

    Returns
    -------
    corners : numpy.ndarray
        Panel corners in m, of shape ``(N, 4, 3)``.
    circulation : numpy.ndarray
        Bound circulation in m^2/s, of shape ``(N,)``.
    """
    with h5py.File(path, "r") as archive:
        vlm = archive["solver/vlm"]
        corners = np.asarray(vlm["panel_corner_position"], dtype=float)
        circulation = np.asarray(vlm["circulation"], dtype=float)
    if corners.ndim != 3 or corners.shape[1:] != (4, 3):
        raise ValueError(f"Invalid panel corners in backup: {path}")
    if circulation.shape != (len(corners),):
        raise ValueError(f"Panel arrays of different length in backup: {path}")
    if not np.isfinite(corners).all() or not np.isfinite(circulation).all():
        raise ValueError(f"Non-finite panel values in backup: {path}")
    return corners, circulation


def loading_clock(data: pd.DataFrame, label: str) -> np.ndarray:
    """Return the times in s of a panel load history, which must increase."""
    if "time" not in data.columns:
        raise ValueError(f"{label} history has no time column")
    times = data["time"].drop_duplicates().to_numpy(dtype=float)
    if len(times) < 2 or not np.isfinite(times).all():
        raise ValueError(f"{label} history needs at least two finite times")
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{label} history has times that do not increase")
    return times


def _check_chord_panels(
    keys: pd.DataFrame, label: str, panel_column: str, expected: Sequence[int] | None
) -> None:
    """Raise unless every station and time has each chordwise panel once."""
    if keys[panel_column].isna().any():
        raise ValueError(f"{label} history has rows without a chordwise panel")
    if keys.duplicated().any():
        raise ValueError(f"{label} history has duplicate chordwise panels")
    panels = frozenset(keys[panel_column].unique() if expected is None else expected)
    if not panels:
        raise ValueError(f"{label} history has no chordwise panels")
    stations = keys.groupby(["time", "station_id"], sort=False)[panel_column].agg(frozenset)
    if any(found != panels for found in stations):
        raise ValueError(f"{label} history has stations with missing chordwise panels")


def loading_station_keys(
    data: pd.DataFrame,
    label: str,
    *,
    panel_column: str | None = None,
    expected_panel_indices: Sequence[int] | None = None,
) -> set[tuple[Hashable, ...]]:
    """Return the ``(time, station)`` pairs of a panel load history, without gaps.

    Parameters
    ----------
    data : pandas.DataFrame
        History with ``time`` and ``station_id`` columns. A spanwise history has one row
        per pair; a chordwise history has one row per pair and chordwise panel.
    label : str
        Name of the history in error messages.
    panel_column : str, optional
        Column with the chordwise panel index of a chordwise history.
    expected_panel_indices : sequence of int, optional
        Panels that every station must have; by default all that occur in the history.
    """
    stations = ["time", "station_id"]
    missing = set(stations) - set(data.columns)
    if missing:
        raise ValueError(f"{label} history lacks columns: {sorted(missing)}")
    if panel_column is None:
        keys = data[stations]
        if keys.duplicated().any():
            raise ValueError(f"{label} history has duplicate stations")
    else:
        if panel_column not in data.columns:
            raise ValueError(f"{label} history lacks the panel column {panel_column!r}")
        _check_chord_panels(
            data[[*stations, panel_column]], label, panel_column, expected_panel_indices
        )
        keys = data[stations].drop_duplicates()
    return set(keys.itertuples(index=False, name=None))


def chord_panel_indices(surface: dict[str, Any]) -> tuple[int, ...] | None:
    """Return the chordwise panel indices of a surface record, None if segments differ."""
    counts = {
        int(segment["n_chordwise_panels"])
        for wing in surface["geometry"]["wings"]
        for segment in wing["segments"]
    }
    if len(counts) != 1:
        return None
    count = counts.pop()
    if count < 1:
        raise ValueError("lifting surface has no chordwise panels")
    return tuple(range(count))


def _check_matching_clocks(span: pd.DataFrame, chord: pd.DataFrame, suffix: str) -> np.ndarray:
    """Return the times in s that the spanwise and chordwise histories share."""
    span_times = loading_clock(span, f"spanwise{suffix}")
    chord_times = loading_clock(chord, f"chordwise{suffix}")
    if len(span_times) != len(chord_times) or not np.allclose(
        span_times, chord_times, rtol=0.0, atol=_TIME_TOLERANCE
    ):
        raise ValueError(f"spanwise and chordwise{suffix} times do not match")
    return span_times


def _check_cadence(
    times: np.ndarray, cadence: float, step_size: float, start_time: float | None
) -> None:
    """Raise if two samples after ``start_time`` are further apart than the sampling interval."""
    if cadence <= 0.0:
        raise ValueError("expected_cadence must be positive")
    if step_size < 0.0:
        raise ValueError("accepted_step_size must not be negative")
    gaps = np.diff(times)
    if start_time is not None:
        gaps = gaps[times[:-1] >= start_time - _TIME_TOLERANCE]
    if np.any(gaps > cadence + step_size + _TIME_TOLERANCE):
        raise ValueError("panel load history has a gap longer than its sampling interval")


def loading_window(
    span: pd.DataFrame,
    chord: pd.DataFrame,
    *,
    duration: float,
    end_time: float | None = None,
    expected_cadence: float | None = None,
    accepted_step_size: float | None = None,
    expected_chord_panels: Sequence[int] | None = None,
    cadence_start_time: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Select the last ``duration`` seconds of the spanwise and chordwise load histories.

    Parameters
    ----------
    span, chord : pandas.DataFrame
        Histories of one run, with the same times and stations.
    duration : float
        Length of the window in s.
    end_time : float, optional
        End of the window in s, which must be the last recorded time (the default).
    expected_cadence : float, optional
        Sampling interval in s; a longer gap is an error.
    accepted_step_size : float, optional
        Time step in s, added to the allowed gap.
    expected_chord_panels : sequence of int, optional
        Chordwise panels that every station must have.
    cadence_start_time : float, optional
        Time in s from which the sampling interval holds, for a run continued with
        another time step.

    Returns
    -------
    span, chord : pandas.DataFrame
        Rows of the window, with the last sample before it, so that the ends can be
        interpolated.
    start, end : float
        Window in s.
    """
    if duration <= 0:
        raise ValueError("window duration must be positive")
    times = _check_matching_clocks(span, chord, "")
    chord_keys = loading_station_keys(
        chord,
        "chordwise",
        panel_column="chord_index",
        expected_panel_indices=expected_chord_panels,
    )
    if loading_station_keys(span, "spanwise") != chord_keys:
        raise ValueError("spanwise and chordwise stations do not match")
    if expected_cadence is not None:
        _check_cadence(times, expected_cadence, accepted_step_size or 0.0, cadence_start_time)
    recorded_end = float(times[-1])
    end_time = recorded_end if end_time is None else float(end_time)
    if not abs(recorded_end - end_time) <= _TIME_TOLERANCE:
        raise ValueError(f"panel load histories end at {recorded_end:g} s, not {end_time:g} s")
    start_time = end_time - duration
    if times[0] > start_time:
        raise ValueError("panel load histories do not cover the window")
    first = times[np.searchsorted(times, start_time, side="right") - 1]
    span_window = span[span.time >= first].copy()
    chord_window = chord[chord.time >= first].copy()
    _check_matching_clocks(span_window, chord_window, " window")
    return span_window, chord_window, start_time, end_time


def particle_state(path: Path) -> dict[str, Any]:
    """Read the particles of a backup.

    Parameters
    ----------
    path : pathlib.Path
        Particle backup.

    Returns
    -------
    dict
        One array per particle field, ``step``, ``time`` in s and, for a run with
        lifting surfaces, a dictionary ``vlm`` with their arrays.
    """
    with h5py.File(path, "r") as archive:
        solver = archive["solver"]
        count = int(solver.attrs["n_particles_total"])
        data: dict[str, Any] = {
            name: np.asarray(array[:count]) for name, array in archive["particles"].items()
        }
        data["step"] = int(solver.attrs["step"])
        data["time"] = float(solver.attrs["time"])
        if "vlm" in solver:
            data["vlm"] = {
                name: np.asarray(array)
                for name, array in solver["vlm"].items()
                if isinstance(array, h5py.Dataset)
            }
    if count < 0 or data["step"] < 0 or not np.isfinite(data["time"]):
        raise ValueError(f"Invalid step, time or particle count in backup: {path}")
    shapes = {"position": (count, 3), "vortex_strength": (count, 3), "core_radius": (count,)}
    for name, shape in shapes.items():
        values = data[name]
        if values.shape != shape or values.dtype.kind != "f" or not np.isfinite(values).all():
            raise ValueError(f"Invalid particle field {name} in backup: {path}")
    if np.any(data["core_radius"] <= 0):
        raise ValueError(f"Core radii that are not positive in backup: {path}")
    return data


def coupled_frames(solution_dir: Path) -> list[tuple[float, Path]]:
    """Return ``(time, path)`` of the backups with lifting surfaces up to the last step."""
    records = backup_frames(solution_dir)
    metadata_path = Path(solution_dir) / "vpm_metadata.json"
    if metadata_path.is_file():
        state = json.loads(metadata_path.read_text())["state"]
        records = [
            (time, path)
            for time, path in records
            if time <= state["time"] + _TIME_TOLERANCE and backup_clock(path)[0] <= state["step"]
        ]
    if not records:
        raise ValueError(f"no backups up to the last completed step: {solution_dir}")
    for _, path in records:
        vlm_surface(path)
    return records


def _common_points(grids: Sequence[Any], source: object) -> np.ndarray:
    """Return the points that all frames of a sampled surface share, in m."""
    points = np.asarray(grids[0].points)
    if not np.isfinite(points).all() or any(
        not np.array_equal(grid.points, points) for grid in grids[1:]
    ):
        raise ValueError(f"{source}: sample points are not finite or change with time")
    return points


def surface_series(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the velocity of every frame of a sampled surface.

    Parameters
    ----------
    path : str or pathlib.Path
        ParaView collection (``.pvd``) of the sampler.

    Returns
    -------
    times : numpy.ndarray
        Times in s, of shape ``(T,)``.
    points : numpy.ndarray
        Sample points in m, of shape ``(N, 3)``.
    velocity : numpy.ndarray
        Velocity in m/s, of shape ``(T, N, 3)``.
    """
    import pyvista as pv

    path = Path(path)
    frames = read_collection(path)
    if not frames:
        raise ValueError(f"{path}: no frames")
    times = np.asarray([time for time, _ in frames])
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{path}: frame times do not increase")
    grids = [pv.read(path.parent / name) for _, name in frames]
    points = _common_points(grids, path)
    velocity = np.asarray([grid["velocity"] for grid in grids])
    if velocity.shape != (len(times), len(points), 3) or not np.isfinite(velocity).all():
        raise ValueError(f"{path}: invalid velocity")
    return times, points, velocity


def _check_history(data: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    """Raise unless a history has finite columns and increasing times."""
    columns = ["time", *columns]
    missing = set(columns) - set(data.columns)
    if missing:
        raise ValueError(f"{label} history lacks columns: {sorted(missing)}")
    if len(data) < 2 or not np.isfinite(data[columns].to_numpy()).all():
        raise ValueError(f"{label} history is too short or not finite")
    if np.any(np.diff(data.time) <= 0):
        raise ValueError(f"{label} history has times that do not increase")


def _nearest_rows(clock: np.ndarray, times: np.ndarray, tolerance: float) -> np.ndarray:
    """Return the index in ``clock`` of each time, equal within ``tolerance`` (s)."""
    after = np.searchsorted(clock, times).clip(0, len(clock) - 1)
    before = np.maximum(after - 1, 0)
    rows = np.where(abs(clock[before] - times) < abs(clock[after] - times), before, after)
    if not np.allclose(clock[rows], times, rtol=0, atol=tolerance):
        raise ValueError("Flow samples do not coincide with force samples")
    return rows


def impulse_history(
    force: pd.DataFrame,
    integrals: pd.DataFrame,
    *,
    density: float,
    time_step_size: float,
    flow_interval_steps: int | None = None,
    flow_interval_time: float | None = None,
    start_time: float,
    end_time: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compare the time integral of the wing loads with the impulse of the flow.

    The impulse that the strength relaxation removes is returned on its own, not
    subtracted: it is a numerical source, and closing the balance does not justify it.

    Parameters
    ----------
    force : pandas.DataFrame
        Force of the fluid on the wing in N at every step, with ``force_x`` ... and the
        unsteady part ``unsteady_force_x`` ....
    integrals : pandas.DataFrame
        Flow integrals per density, with ``coupled_linear_impulse_x`` ... and
        ``pedrizzetti_cumulative_linear_impulse_transfer_x`` ... in m^4/s.
    density : float
        Fluid density in kg/m^3.
    time_step_size : float
        Time step in s.
    flow_interval_steps, flow_interval_time : int or float, optional
        Sampling interval of the flow integrals, in steps or in s; exactly one is given.
    start_time, end_time : float
        Window in s.

    Returns
    -------
    times : numpy.ndarray
        Times in s of the flow samples in the window, of shape ``(T,)``.
    loads, fluid, relaxation : numpy.ndarray
        Changes since the first sample in N s, of shape ``(T, 3)``: time integral of the
        force, impulse given up by the flow, and impulse removed by the relaxation.
    """

    def vector(data: pd.DataFrame, name: str) -> np.ndarray:
        return data[[f"{name}_{axis}" for axis in "xyz"]].to_numpy()

    impulse_name = "coupled_linear_impulse"
    relaxation_name = "pedrizzetti_cumulative_linear_impulse_transfer"
    _check_history(force, [f"{n}_{a}" for n in ("force", "unsteady_force") for a in "xyz"], "Force")
    _check_history(
        integrals, [f"{n}_{a}" for n in (impulse_name, relaxation_name) for a in "xyz"], "Flow"
    )
    clock = force.time.to_numpy()
    if not np.allclose(np.diff(clock), time_step_size, rtol=1e-7, atol=_TIME_TOLERANCE):
        raise ValueError("The impulse balance needs the wing loads at every time step")
    if (flow_interval_steps is None) == (flow_interval_time is None):
        raise ValueError("Give either flow_interval_steps or flow_interval_time")
    interval = float(
        flow_interval_time if flow_interval_steps is None else flow_interval_steps * time_step_size
    )
    if not np.isfinite(interval) or interval <= 0.0:
        raise ValueError("The sampling interval of the flow integrals must be positive")
    flow_times = integrals.time.to_numpy()
    if not np.allclose(np.diff(flow_times), interval, rtol=1e-7, atol=_TIME_TOLERANCE):
        raise ValueError("The flow integrals have gaps")
    if (
        flow_times[0] > start_time + interval
        or flow_times[-1] < end_time - interval - _TIME_TOLERANCE
    ):
        raise ValueError("The flow integrals do not cover the window")
    selected = integrals[(integrals.time >= start_time) & (integrals.time <= end_time)]
    times = selected.time.to_numpy()
    if len(times) < 2 or times[0] < clock[0] or times[-1] > clock[-1]:
        raise ValueError("The force and flow histories do not cover the window")
    rows = _nearest_rows(clock, times, 1e-8 * time_step_size)
    # The unsteady part is a backward difference over the step, the rest a point value.
    unsteady = vector(force, "unsteady_force")
    quasi_steady = vector(force, "force") - unsteady
    steps = np.diff(clock)[:, None] * (0.5 * (quasi_steady[:-1] + quasi_steady[1:]) + unsteady[1:])
    cumulative = np.vstack((np.zeros(3), np.cumsum(steps, axis=0)))
    fluid = -density * vector(selected, impulse_name)
    relaxation = -density * vector(selected, relaxation_name)
    return (
        times,
        cumulative[rows] - cumulative[rows[0]],
        fluid - fluid[0],
        relaxation - relaxation[0],
    )


def profile_mean(
    data: pd.DataFrame,
    start: float,
    end: float,
    *,
    coordinates: Sequence[str],
    fields: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the time mean of a sampled profile.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per time and sample point.
    start, end : float
        Window in s, covered by the history.
    coordinates, fields : sequence of str
        Columns with the point coordinates and with the values to average.

    Returns
    -------
    positions, means : numpy.ndarray
        Points sorted by coordinate and mean values, one row per point.
    """
    coordinates, fields = list(coordinates), list(fields)
    missing = {"time", *coordinates, *fields} - set(data.columns)
    if missing:
        raise ValueError(f"Profile lacks columns: {sorted(missing)}")
    times = np.sort(data.time.unique())
    frames = [data[data.time == time].sort_values(coordinates) for time in times]
    if not frames or any(frame.duplicated(coordinates).any() for frame in frames):
        raise ValueError("Profile is empty or has duplicate points")
    positions = frames[0][coordinates].to_numpy(float)
    if not np.isfinite(positions).all() or any(
        not np.array_equal(frame[coordinates].to_numpy(float), positions) for frame in frames[1:]
    ):
        raise ValueError("Profile points are not finite or change with time")
    values = np.stack([frame[fields].to_numpy(float) for frame in frames])
    return positions, time_mean(times, values, start, end)


def surface_mean(
    frames: list[tuple[float, Path]], start: float, end: float, *, field: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the points in m of a sampled surface and the time mean of one of its fields.

    Parameters
    ----------
    frames : list of (float, pathlib.Path)
        Time in s and file of every frame.
    start, end : float
        Window in s, covered by the frames.
    field : str
        Name of the point field to average.
    """
    import pyvista as pv

    if not frames:
        raise ValueError("Sampled surface has no frames")
    grids = [pv.read(path) for _, path in frames]
    points = _common_points(grids, "Sampled surface")
    values = np.asarray([grid[field] for grid in grids])
    return points, time_mean([time for time, _ in frames], values, start, end)


def common_frame_time(*series: Iterable[float]) -> float:
    """Return the last time in s that every series contains."""
    matched = match_saved_times(*series)
    if not matched.times:
        raise ValueError("The series have no common time")
    return matched.times[-1]


def saved_frame(frames: list[tuple[float, str]], time: float | None = None) -> tuple[float, str]:
    """Return the ``(time, file)`` pair at ``time`` in s, by default the last one."""
    frames = sorted(frames, key=lambda frame: frame[0])
    times = [frame_time for frame_time, _ in frames]
    match = match_saved_times(times[-1:] if time is None else [time], times)
    if not match.times:
        raise ValueError("No frame at the requested time" if frames else "No frames")
    return frames[match.indices[1][0]]
