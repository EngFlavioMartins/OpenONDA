"""Combine runs that differ only in their random seed into ensemble statistics."""

from collections.abc import Sequence
from copy import deepcopy
import json
from typing import Any

import numpy as np
import pandas as pd

from openonda.saved_times import match_saved_times, same_saved_time

_TOO_FEW_RUNS = "Ensemble statistics require at least two runs"


def _clock(step: int, time: float) -> tuple[int, float]:
    """Return a checked step index and time in s."""
    step_value, time_value = float(step), float(time)
    if (
        isinstance(step, bool)
        or not np.isfinite([step_value, time_value]).all()
        or step_value < 0
        or step_value != int(step_value)
        or time_value < 0
    ):
        raise ValueError("Ensemble runs have an invalid step or time")
    return int(step_value), time_value


def _physics(record: dict[str, Any]) -> str:
    """Return the settings that all runs of an ensemble share, as comparable text."""
    configuration = record["configuration"]
    numerics = deepcopy(configuration["numerics"])
    for name in ("random_seed", "compute_device"):
        numerics.pop(name, None)
    vlm = numerics.get("vlm")
    if vlm is not None:
        # The hash covers geometry and motion, not file names or output settings.
        numerics["vlm"] = {"configuration_hash": vlm["configuration_hash"]}
    physics = {
        "numerics": numerics,
        "initial_conditions": configuration["initial_conditions"],
    }
    return json.dumps(physics, sort_keys=True, allow_nan=False)


def realization_metadata(records: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Check that runs are independent realizations of one case.

    Parameters
    ----------
    records : sequence of dict
        Contents of the ``vpm_metadata.json`` of each run.

    Returns
    -------
    tuple of dict
        The same records.

    Raises
    ------
    ValueError
        If two runs share a name or a random seed, or if their settings or times
        differ. Output settings and the compute device may differ.
    """
    records = tuple(records)
    if len(records) < 2:
        raise ValueError(_TOO_FEW_RUNS)
    case_names, seeds, physics, clocks = [], [], [], []
    for record in records:
        if record["schema_version"] != 3 or record["solver"] != "vpm":
            raise ValueError("Ensembles require VPM metadata of schema version 3")
        case_name = record["case_name"]
        seed = record["configuration"]["numerics"]["random_seed"]
        if not isinstance(case_name, str) or not case_name:
            raise ValueError("Ensemble runs require a case name")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("Ensemble runs require an integer random seed")
        case_names.append(case_name)
        seeds.append(seed)
        physics.append(_physics(record))
        state = record["state"]
        initial = _clock(state["initial_step"], state["initial_time"])
        final = _clock(state["step"], state["time"])
        dt = float(record["configuration"]["numerics"]["time_step_size"])
        if not np.isfinite(dt) or dt <= 0 or final[0] < initial[0]:
            raise ValueError("Ensemble metadata has an invalid time step or step count")
        expected_time = initial[1] + (final[0] - initial[0]) * dt
        if not same_saved_time(final[1], expected_time):
            raise ValueError("Ensemble metadata has a time that disagrees with its step")
        clocks.append((initial, final))
    if len(set(case_names)) != len(records) or len(set(seeds)) != len(records):
        raise ValueError("Ensemble runs must have different names and random seeds")
    if len(set(physics)) != 1:
        raise ValueError("Ensemble runs have different settings")
    if any(
        current[0] != expected[0] or not same_saved_time(current[1], expected[1])
        for initial, final in clocks[1:]
        for current, expected in zip((initial, final), clocks[0], strict=True)
    ):
        raise ValueError("Ensemble runs start or end at different times")
    return records


def field_ensemble(
    records: Sequence[dict[str, Any]], *, coordinates: Sequence[str], fields: Sequence[str]
) -> dict[str, Any]:
    """Stack the sampled fields of several runs at one time.

    Parameters
    ----------
    records : sequence of dict
        ``step``, ``time`` in s, coordinates and fields of each run.
    coordinates : sequence of str
        Names of the coordinate arrays, equal in all runs.
    fields : sequence of str
        Names of the arrays to stack. A field may have component axes after the
        axes of the coordinates.

    Returns
    -------
    dict
        ``step``, ``time``, the coordinates, and each field with the runs along axis 0.
    """
    records = tuple(records)
    if len(records) < 2:
        raise ValueError(_TOO_FEW_RUNS)
    clocks = [_clock(record["step"], record["time"]) for record in records]
    step, time = clocks[0]
    if any(
        other_step != step or not same_saved_time(other_time, time)
        for other_step, other_time in clocks[1:]
    ):
        raise ValueError("Ensemble fields belong to different times")
    result: dict[str, Any] = {"step": step, "time": time}
    spatial_shape = None
    for name in coordinates:
        arrays = [np.asarray(record[name], dtype=float) for record in records]
        reference = arrays[0]
        if (
            not reference.size
            or not np.isfinite(reference).all()
            or any(not np.array_equal(array, reference) for array in arrays[1:])
        ):
            raise ValueError("Ensemble fields have invalid or different sample points")
        if spatial_shape is not None and reference.shape != spatial_shape:
            raise ValueError("Ensemble coordinates have different shapes")
        spatial_shape = reference.shape
        result[name] = reference.copy()
    if spatial_shape is None:
        raise ValueError("Ensemble fields require coordinates")
    for name in fields:
        arrays = [np.asarray(record[name], dtype=float) for record in records]
        if any(
            array.shape[: len(spatial_shape)] != spatial_shape
            or array.shape != arrays[0].shape
            or not np.isfinite(array).all()
            for array in arrays
        ):
            raise ValueError(f"Ensemble field {name!r} is not finite or differs in shape")
        result[name] = np.stack(arrays)
    return result


def table_ensemble(frames: Sequence[pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Stack the histories of several runs with equal times.

    Parameters
    ----------
    frames : sequence of pandas.DataFrame
        One history per run, with a ``time`` column in s and the same columns.

    Returns
    -------
    clock : pandas.DataFrame
        Times and text columns, which all runs share.
    stacks : dict of str to numpy.ndarray
        Each numeric column, of shape ``(runs, times)``.
    """
    frames = tuple(frames)
    if len(frames) < 2:
        raise ValueError(_TOO_FEW_RUNS)
    columns = tuple(frames[0].columns)
    if "time" not in columns or any(
        set(frame.columns) != set(columns) or not len(frame) for frame in frames
    ):
        raise ValueError("Ensemble tables are empty or have different columns")
    clock = frames[0][["time"]].reset_index(drop=True).copy()
    lengths = {len(frame) for frame in frames}
    if len(match_saved_times(*(frame["time"] for frame in frames)).times) != max(lengths):
        raise ValueError("Ensemble tables have different times")
    stacks: dict[str, np.ndarray] = {}
    for name in columns:
        if name == "time":
            continue
        series = [frame[name] for frame in frames]
        if all(pd.api.types.is_numeric_dtype(values) for values in series):
            arrays = [values.to_numpy(dtype=float) for values in series]
            if any(not np.isfinite(array).all() for array in arrays):
                raise ValueError(f"Ensemble table column {name!r} has non-finite values")
            stacks[name] = np.stack(arrays)
        else:
            values = series[0].to_numpy()
            if any(not np.array_equal(other.to_numpy(), values) for other in series[1:]):
                raise ValueError(f"Ensemble table column {name!r} differs between runs")
            clock[name] = values.copy()
    return clock, stacks


def mean_standard_error(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean over the runs (axis 0) and its standard error."""
    values = np.asarray(values, dtype=float)
    if values.ndim < 1 or len(values) < 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Mean and standard error require finite values of at least two runs")
    return values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(values))
