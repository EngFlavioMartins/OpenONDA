"""Figures of the Part II runs (cases 04 to 07), from their analysis folders, samples and
coupling diagnostics.

The plot scripts of the cases, ``assets/plot_results.py`` and ``assets/plot_validation.py``, name
their signals and panels and call these functions; each writes one PNG:

    figure_histories        signals against time, the coupled run against its comparison, with
                            the statistics window of the coupled run shaded
    figure_phase_average    phase averages over the cycles of the window (64 bins), with the
                            cycle-to-cycle standard deviation as a band
    figure_spectra          power spectral densities over the window (Welch)
    figure_wake_profiles    mean and rms of the sampled lines over the window
    figure_circulation      net circulation of the particle set against its expected value
    figure_diagnostics      coupling residuals, iterations, near-wall circulation ratio and
                            boundary mismatch per coupling interval

Statistics come from ``analysis/<run>/`` (``analyse.py``), histories from the sample files and the
diagnostics from ``solution/<run>/coupler_diagnostics.jsonl``. A figure whose data are missing is
skipped with a message. ``read_published`` reads the published values of a case,
``assets/published_values.csv``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd

from openonda.plotting import (
    CM,
    COLORS,
    LINE_WIDTH,
    MAX_FIGURE_WIDTH_CM,
    REFERENCE_STYLE,
    centered_subplots_adjust,
    fit_thesis_y_label_margins,
    save_validation_figure,
    set_thesis_style,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse  # noqa: E402

SIDES = ("coupled", "comparison")
SIDE_LABELS = {"coupled": "FVM-VPM", "comparison": "FVM"}
COUPLED_STYLE = {"color": COLORS["hybrid"], "linewidth": LINE_WIDTH}
# Markers of our values beside published ones
SIDE_MARKERS = {
    "coupled": {"marker": "o", "color": COLORS["hybrid"]},
    "comparison": {"marker": "s", "color": COLORS["reference"]},
}
# Colours of the curves of a panel that holds several, such as the three blades of the rotor
CURVE_COLOURS = (COLORS["teal"], COLORS["red"], COLORS["green"], COLORS["blue"])
WINDOW_STYLE = {"color": COLORS["background_light"], "alpha": 0.35, "linewidth": 0}
BAND_ALPHA = 0.25
# Mismatch of the FVM boundary velocity per side of the box, as the cube and wing cases
BOX_SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")
BOX_SIDE_NAMES = {
    "x-": "upstream",
    "x+": "downstream",
    "y-": "$y^-$",
    "y+": "$y^+$",
    "z-": "$z^-$",
    "z+": "$z^+$",
}
BOX_SIDE_STYLES = {
    "x-": {"color": COLORS["teal"], "linestyle": "-"},
    "x+": {"color": COLORS["red"], "linestyle": "-"},
    "y-": {"color": COLORS["green"], "linestyle": "-"},
    "y+": {"color": COLORS["green"], "linestyle": "--"},
    "z-": {"color": COLORS["blue"], "linestyle": "-"},
    "z+": {"color": COLORS["blue"], "linestyle": "--"},
}
WIDTH = MAX_FIGURE_WIDTH_CM * CM
LEGEND_COLUMNS = 4
LOG_PANEL_SPACE = 0.3  # of the panel height between stacked panels with logarithmic axes
STARTUP_FRACTION = 0.1  # of the record: the y range of a history leaves out the impulsive start


# Signals and panels


@dataclass(frozen=True)
class Curve:
    """One signal of a panel, by its name in the analysis tables (``<body>.<column>``).

    ``scale`` multiplies the values, for example a force in N into a coefficient; ``label``
    names the curve in a panel that holds several.
    """

    signal: str
    label: str | None = None
    scale: float = 1.0


@dataclass(frozen=True)
class Panel:
    ylabel: str
    curves: tuple[Curve, ...]


def panel(ylabel: str, *names: str, scale: float = 1.0) -> Panel:
    """A panel of one or more signals with the same scale and no curve labels."""
    return Panel(ylabel, tuple(Curve(name, scale=scale) for name in names))


def several(panels) -> bool:
    return any(len(item.curves) > 1 for item in panels)


def line_style(side: str, index: int | None = None) -> dict:
    """The coupled run in amber and the comparison dashed in grey; with several curves in a
    panel, a colour per curve, solid for the coupled run and dashed for the comparison."""
    if index is None:
        return dict(COUPLED_STYLE) if side == "coupled" else dict(REFERENCE_STYLE)
    return {
        "color": CURVE_COLOURS[index % len(CURVE_COLOURS)],
        "linewidth": LINE_WIDTH,
        "linestyle": "-" if side == "coupled" else "--",
    }


def legend_handles(panels, sides, labels) -> list[Line2D]:
    """Handles of the sides and, when a panel holds several curves, of the curves."""
    if not several(panels):
        return [Line2D([], [], label=labels[side], **line_style(side)) for side in sides]
    handles = [
        Line2D(
            [],
            [],
            label=labels[side],
            color=COLORS["text"],
            linewidth=LINE_WIDTH,
            linestyle="-" if side == "coupled" else "--",
        )
        for side in sides
    ]
    curves = max(panels, key=lambda item: len(item.curves)).curves
    handles += [
        Line2D([], [], label=curve.label, **line_style("coupled", index))
        for index, curve in enumerate(curves)
    ]
    return handles


# Text


def plain(text: str) -> str:
    """Text outside math mode, with the characters LaTeX reserves escaped when it typesets."""
    if plt.rcParams["text.usetex"]:
        return text.replace("&", r"\&").replace("%", r"\%")
    return text


# Data


class Analysis:
    """The files of ``analysis/<run>/``: ``summary.json`` and its tables, empty when missing."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        path = self.folder / "summary.json"
        self.summary = json.loads(path.read_text()) if path.exists() else {}

    def table(self, name: str) -> pd.DataFrame:
        path = self.folder / f"{name}.csv"
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    def side(self, side: str) -> dict:
        return self.summary.get(side, {})

    def window(self, side: str = "coupled") -> tuple[float, float] | None:
        """Start and end of the statistics window in s; None without statistics."""
        window = self.side(side).get("window")
        return (window["start_s"], window["end_s"]) if window else None

    def has_statistics(self) -> bool:
        return self.window() is not None

    def reason(self) -> str:
        """Why the analysis has no statistics."""
        if not self.summary:
            return f"no {self.folder / 'summary.json'}"
        return self.side("coupled").get("no_statistics", "no statistics window")


def value(summary: dict | None, key: str) -> tuple[float, float] | None:
    """A statistic of a summary as (value, standard error); None when it is missing."""
    entry = (summary or {}).get(key)
    if not isinstance(entry, dict) or entry.get("value") is None:
        return None
    error = entry.get("standard_error")
    return float(entry["value"]), float("nan") if error is None else float(error)


def statistics_from_samples(run: analyse.Run, side: str, samples: Path) -> dict | None:
    """The summary of one side computed from its samples by the analysis itself
    (``analyse.analyse_side``), for a run whose analysis folder lacks it; None when the samples
    are missing or hold no whole cycle."""
    tables = {
        name: {table: [] for table in ("cycles", "phases", "harmonics", "spectra")}
        for name in SIDES
    }
    try:
        summary = analyse.analyse_side(run, side, samples, tables, [])
    # NoWholeCycle (a ValueError) for a record shorter than its window
    except (FileNotFoundError, ValueError) as error:
        print(f"  {side} statistics from {samples}: {error}")
        return None
    return {key: entry for key, entry in summary.items() if not key.startswith("_")}


def run_statistics(analysis: Analysis, run: analyse.Run, samples: dict) -> dict:
    """Summaries of both sides of a run: from its analysis when that has statistics, else
    computed from the samples (``statistics_from_samples``); ``samples`` maps each side to its
    samples folder."""
    summaries = {}
    for side, folder in samples.items():
        summary = analysis.side(side) if analysis.window(side) else None
        if summary is None and folder is not None and folder.exists():
            print(f"  {side}: no statistics in {analysis.folder}; computed from {folder}")
            summary = statistics_from_samples(run, side, folder)
        summaries[side] = summary
    return summaries


def read_history(path: Path, patch: str | None = None) -> pd.DataFrame | None:
    """Accepted rows of a sample file (a time written again after a restart replaces the
    earlier row); None when the file is missing or empty."""
    if not path.exists():
        return None
    try:
        frame = analyse.read_table(path, patch)
    except pd.errors.EmptyDataError:
        return None
    return frame if len(frame) > 1 else None


def pitch_angle_deg(motion: pd.DataFrame) -> np.ndarray:
    """Pitch angle in degrees, nose up positive, of a body that turns nose up about -z (case 05):
    minus the time integral of the angular velocity about z, by the trapezoidal rule from t = 0,
    as the analysis takes it."""
    time = motion["time"].to_numpy()
    rate = motion["angular_velocity_z"].to_numpy()
    turned = np.concatenate(([0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(time))))
    return -np.degrees(turned)


def read_diagnostics(solution: Path) -> list[dict]:
    """Records of ``coupler_diagnostics.jsonl``, one per coupling interval; empty when missing."""
    path = solution / "coupler_diagnostics.jsonl"
    return analyse.read_jsonl(path) if path.exists() else []


def coupler_configuration(solution: Path) -> dict:
    """Coupler settings of the run (tolerances, near-wall bounds), from coupler_metadata.json."""
    path = solution / "coupler_metadata.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text()).get("configuration", {})


# Layout


def subplots(
    rows: int,
    columns: int = 1,
    *,
    height_cm=None,
    sharex=True,
    sharey=False,
    top_cm=1.3,
    bottom_cm=1.35,
    hspace=None,
    wspace=0.4,
):
    """Boxed panels at the thesis width, a legend line above the top row."""
    set_thesis_style()
    height = height_cm or 2.0 + 3.0 * rows
    figure, axes = plt.subplots(
        rows, columns, squeeze=False, sharex=sharex, sharey=sharey, figsize=(WIDTH, height * CM)
    )
    centered_subplots_adjust(
        figure,
        outer=0.13,
        bottom=bottom_cm / height,
        top=1.0 - top_cm / height,
        hspace=(0.12 if sharex else 0.45) if hspace is None else hspace,
        wspace=wspace,
    )
    return figure, axes


def legend_height(entries, columns):
    """Space in cm above the top row for a legend of ``entries`` in ``columns``."""
    return 0.75 + 0.6 * -(-entries // columns)


def top_legend(figure, handles, ncol=None):
    """One legend above the top row, clear of the data."""
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=ncol or len(handles),
        frameon=True,
        framealpha=1.0,
        edgecolor="0.8",
        bbox_to_anchor=(0.5, 0.995),
        handlelength=1.5,
        columnspacing=0.8,
        handletextpad=0.4,
    )


def save(figure, path: Path):
    """Set the side margins from the y labels, then check and save the figure as PNG."""
    fit_thesis_y_label_margins(figure, figure.axes)
    save_validation_figure(figure, path, figure_format="png")


def shade(axis, window, scale=1.0):
    """Light band over the statistics window."""
    if window is not None:
        axis.axvspan(window[0] * scale, window[1] * scale, **WINDOW_STYLE)


def time_axis(axis, low, high):
    """Limits and ticks of a time axis, the ticks labelled as plain numbers: the thesis formatter
    would give long records a shared exponent (0.5 x 10^2)."""
    axis.set_xlim(low, high)
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
    ticks = ticks[(ticks >= low - 1e-9 * abs(high)) & (ticks <= high + 1e-9 * abs(high))]
    axis.set_xticks(ticks, [f"{tick:g}" for tick in ticks])


def log_axis(axis):
    axis.set_yscale("log")
    axis.yaxis.set_major_locator(LogLocator(numticks=4))
    axis.yaxis.set_minor_formatter(NullFormatter())


def data_limits(axis, values, margin=0.1):
    """Y limits of an axis around finite values, with a margin of their span."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return
    low, high = values.min(), values.max()
    span = max(high - low, 0.02 * max(abs(low), abs(high)), 1e-12)
    axis.set_ylim(low - margin * span, high + margin * span)


# Figures


def figure_histories(
    series, panels, path, *, time_scale, time_label, window=None, labels=SIDE_LABELS
):
    """Signals of ``panels`` against time, the coupled run against the comparison, with the
    statistics window shaded. ``series[side][signal]`` is ``(time, values)``; the time axis
    ends with the coupled record."""
    sides = [side for side in SIDES if series.get(side)]
    end = max(times[-1] for times, _ in series["coupled"].values())
    figure, axes = subplots(len(panels), height_cm=2.0 + 2.6 * len(panels))
    multi = several(panels)
    for axis, item in zip(axes[:, 0], panels, strict=True):
        shown = []
        for side in sides:
            for index, curve in enumerate(item.curves):
                if curve.signal not in series[side]:
                    continue
                time, values = series[side][curve.signal]
                inside = time <= end + 1e-9
                values = values[inside] * curve.scale
                axis.plot(
                    time[inside] * time_scale, values, **line_style(side, index if multi else None)
                )
                shown.append(values[time[inside] >= STARTUP_FRACTION * end])
        shade(axis, window, time_scale)
        axis.set_ylabel(item.ylabel)
        if shown:
            data_limits(axis, np.concatenate(shown))
    time_axis(axes[-1, 0], 0.0, end * time_scale)
    axes[-1, 0].set_xlabel(time_label)
    top_legend(figure, legend_handles(panels, sides, labels))
    save(figure, path)


def figure_phase_average(
    analysis: Analysis, panels, path, *, phase_label=r"phase $t/T$", labels=SIDE_LABELS
):
    """Phase averages of ``panels`` over the cycles of the window in 64 bins, with the
    cycle-to-cycle standard deviation as a band, the coupled run against the comparison."""
    table = analysis.table("phase_average")
    if table.empty:
        return f"no phase averages in {analysis.folder}"
    sides = [side for side in SIDES if (table["side"] == side).any()]
    figure, axes = subplots(len(panels), height_cm=2.0 + 2.6 * len(panels))
    multi = several(panels)
    for axis, item in zip(axes[:, 0], panels, strict=True):
        for side in sides:
            for index, curve in enumerate(item.curves):
                rows = table[(table["side"] == side) & (table["signal"] == curve.signal)]
                if rows.empty:
                    continue
                phase = rows["phase"].to_numpy()
                mean = rows["mean"].to_numpy() * curve.scale
                spread = rows["cycle_std"].to_numpy() * abs(curve.scale)
                style = line_style(side, index if multi else None)
                axis.fill_between(
                    phase,
                    mean - spread,
                    mean + spread,
                    color=style["color"],
                    alpha=BAND_ALPHA,
                    linewidth=0,
                )
                axis.plot(phase, mean, **style)
        axis.set_ylabel(item.ylabel)
    axes[-1, 0].set_xlim(0.0, 1.0)
    axes[-1, 0].set_xlabel(phase_label)
    top_legend(figure, legend_handles(panels, sides, labels))
    save(figure, path)
    return None


def figure_spectra(
    analysis: Analysis,
    panels,
    path,
    *,
    frequency_scale,
    frequency_label,
    maximum,
    labels=SIDE_LABELS,
):
    """Power spectral densities of ``panels`` over the window, up to ``maximum`` on the scaled
    frequency axis; ``curve.scale`` scales the signal, so its square scales the density."""
    table = analysis.table("spectra")
    if table.empty:
        return f"no spectra in {analysis.folder}"
    sides = [side for side in SIDES if (table["side"] == side).any()]
    figure, axes = subplots(len(panels), height_cm=2.4 + 3.0 * len(panels), hspace=LOG_PANEL_SPACE)
    multi = several(panels)
    for axis, item in zip(axes[:, 0], panels, strict=True):
        shown = []
        for side in sides:
            for index, curve in enumerate(item.curves):
                rows = table[(table["side"] == side) & (table["signal"] == curve.signal)]
                rows = rows[rows["frequency"] > 0.0]
                if rows.empty:
                    continue
                frequency = rows["frequency"].to_numpy() * frequency_scale
                density = rows["psd"].to_numpy() * curve.scale**2
                axis.plot(frequency, density, **line_style(side, index if multi else None))
                shown.append(density[frequency <= maximum])
        log_axis(axis)
        if shown:
            values = np.concatenate(shown)
            values = values[values > 0]
            if values.size:
                # Six decades below the peak at most
                axis.set_ylim(max(values.min(), 1e-6 * values.max()), 3.0 * values.max())
        axis.set_ylabel(item.ylabel)
    axes[-1, 0].set_xlim(0.0, maximum)
    axes[-1, 0].set_xlabel(frequency_label)
    top_legend(figure, legend_handles(panels, sides, labels))
    save(figure, path)
    return None


def profile(table, side, line, quantity):
    """Position along a line and the mean and rms of a quantity there; None when missing."""
    rows = table[
        (table["side"] == side) & (table["line"] == line) & (table["quantity"] == quantity)
    ]
    if rows.empty:
        return None
    coordinate = max("xyz", key=lambda axis: np.ptp(rows[axis].to_numpy()))
    rows = rows.sort_values(coordinate)
    return rows[coordinate].to_numpy(), rows["mean"].to_numpy(), rows["rms"].to_numpy()


def figure_wake_profiles(
    analysis: Analysis,
    lines,
    quantities,
    path,
    *,
    position_label,
    labels=SIDE_LABELS,
    length=1.0,
    streamwise=False,
):
    """Mean and rms of ``quantities`` on ``lines`` over the window.

    ``lines`` maps the line names of the analysis to their labels and ``quantities`` the sampled
    columns to the labels of their mean and rms and to the scale that makes them dimensionless
    (the speed for a velocity, speed over length for a vorticity). Transverse lines have one row
    each, the position up the page; streamwise lines one column each, the position across it.
    """
    table = analysis.table("wake_profiles")
    if table.empty:
        return f"no wake profiles in {analysis.folder}"
    sides = [side for side in SIDES if (table["side"] == side).any()]
    columns = [(quantity, statistic) for quantity in quantities for statistic in ("mean", "rms")]
    rows, cols = (len(columns), len(lines)) if streamwise else (len(lines), len(columns))
    figure, axes = subplots(
        rows,
        cols,
        height_cm=2.2 + (2.4 if streamwise else 3.0) * rows + (0.6 if streamwise else 0.0),
        top_cm=1.9 if streamwise else 1.3,
        sharex="col" if not streamwise else True,
        sharey="row" if not streamwise else False,
        wspace=0.3 if streamwise else 0.12,
        hspace=0.12,
    )
    for line_index, (line, line_label) in enumerate(lines.items()):
        for column_index, (quantity, statistic) in enumerate(columns):
            mean_label, rms_label, scale = quantities[quantity]
            axis = axes[column_index, line_index] if streamwise else axes[line_index, column_index]
            for side in sides:
                data = profile(table, side, line, quantity)
                if data is None:
                    continue
                position, mean, rms = data
                values = (mean if statistic == "mean" else rms) / scale
                if streamwise:
                    axis.plot(position / length, values, **line_style(side))
                else:
                    axis.plot(values, position / length, **line_style(side))
            label = mean_label if statistic == "mean" else rms_label
            if streamwise:
                if line_index == 0:
                    axis.set_ylabel(label)
                if column_index == 0:
                    axis.set_title(line_label)
                if column_index == len(columns) - 1:
                    axis.set_xlabel(position_label)
            else:
                if line_index == len(lines) - 1:
                    axis.set_xlabel(label)
                if column_index == 0:
                    axis.set_ylabel(f"{position_label}, {line_label}")
                axis.locator_params(axis="x", nbins=3)
    top_legend(figure, legend_handles([], sides, labels))
    save(figure, path)
    return None


def figure_circulation(analysis: Analysis, path, *, time_scale, time_label):
    """Net circulation of the particle set (with the strength the outflow fringe removed) and with
    the FVM regions added, against its expected value, and their residuals over the total
    absolute strength of the particles."""
    table = analysis.table("circulation_budget")
    if table.empty:
        return f"no circulation budget in {analysis.folder}"
    time = table["time"].to_numpy() * time_scale
    figure, axes = subplots(2, height_cm=8.5, top_cm=1.9, hspace=LOG_PANEL_SPACE)
    axes = axes[:, 0]
    total = table["particle_circulation_z"] + table["fvm_net_strength_z"]
    axes[0].plot(
        time,
        table["particle_circulation_z"],
        color=COLORS["vpm"],
        linewidth=LINE_WIDTH,
        label="particles",
    )
    axes[0].plot(time, total, color=COLORS["fvm"], linewidth=LINE_WIDTH, label="particles and FVM")
    axes[0].plot(
        time,
        table["expected_net_strength_z"],
        color=COLORS["text"],
        linestyle=":",
        linewidth=LINE_WIDTH,
        label="expected",
    )
    axes[0].set_ylabel(r"$\Gamma_z$ (m$^3$/s)")
    for key, colour in (
        ("particle_residual_over_l1", COLORS["vpm"]),
        ("particle_and_fvm_residual_over_l1", COLORS["fvm"]),
    ):
        residual = np.abs(table[key].to_numpy())
        axes[1].plot(
            time, np.where(residual > 0, residual, np.nan), color=colour, linewidth=LINE_WIDTH
        )
    log_axis(axes[1])
    axes[1].set_ylabel(r"$|\Delta\Gamma_z|/\|\Gamma\|_1$")
    for axis in axes:
        shade(axis, analysis.window(), time_scale)
    time_axis(axes[1], 0.0, time[-1])
    axes[1].set_xlabel(time_label)
    top_legend(figure, axes[0].get_legend_handles_labels()[0])
    save(figure, path)
    return None


def diagnostic_series(records):
    """Per domain: time and, per coupling interval, the residuals of the last coupling
    iteration, the iteration count, the near-wall circulation ratio and the boundary mismatch."""
    domains: dict[str, dict[str, list]] = {}
    for record in records:
        state = analyse.coupling_state(record)
        parts = analyse.domain_records(record)
        for name, part in parts.items():
            if name == "shared":
                continue
            store = domains.setdefault(name, {})
            store.setdefault("time", []).append(float(record["time"]))
            for key, number in state.get(name, {}).items():
                store.setdefault(key, []).append(number)
            boundary = part.get("fvm_boundary_data", {})
            for side in BOX_SIDES:
                store.setdefault(side, []).append(
                    boundary.get(f"rms_velocity_mismatch_{side}", np.nan)
                )
            store.setdefault("maximum", []).append(
                boundary.get("maximum_velocity_mismatch", np.nan)
            )
            store.setdefault("ratio", []).append(
                part.get("transfer", {}).get("fvm_budget_wall_circulation_ratio", np.nan)
            )
    return {
        name: {key: np.asarray(values, dtype=float) for key, values in store.items()}
        for name, store in domains.items()
    }


def figure_diagnostics(
    records, configuration, path, *, time_scale, time_label, window=None, speed=1.0, order=None
):
    """Coupling state per coupling interval: residuals of the last coupling iteration against
    their tolerance, the iteration count, the near-wall circulation ratio of the vorticity
    transfer within its bounds, and the rms mismatch of the FVM boundary velocity per box side,
    with its maximum.

    With several domains each has a colour, in the ``order`` of their names if given: the solid
    lines are the velocity residual and the largest rms mismatch of the sides, the dashed one the
    gradient residual and the thin one the maximum mismatch.
    """
    if not records:
        return "no coupling diagnostics"
    domains = diagnostic_series(records)
    if order:
        domains = {name: domains[name] for name in order if name in domains}
    one = len(domains) == 1
    columns = LEGEND_COLUMNS if one else 2
    data = next(iter(domains.values()))
    entries = (
        3 + sum(np.isfinite(data[side]).any() for side in BOX_SIDES) if one else len(domains) + 2
    )
    figure, axes = subplots(
        4, height_cm=15.0, top_cm=legend_height(entries, columns), hspace=LOG_PANEL_SPACE
    )
    axes = axes[:, 0]
    handles = []
    for index, (name, data) in enumerate(domains.items()):
        colour = CURVE_COLOURS[index % len(CURVE_COLOURS)]
        time = data["time"] * time_scale
        # One domain: a colour per residual; several: a colour per domain, a line per residual
        for key, text, own, style in (
            ("final_normal_velocity_residual", "velocity residual", COLORS["dark"], "-"),
            ("final_normal_gradient_residual", "gradient residual", COLORS["amber"], "--"),
        ):
            if key in data:
                line = axes[0].plot(
                    time,
                    data[key],
                    color=own if one else colour,
                    linestyle="-" if one else style,
                    linewidth=LINE_WIDTH / 2 if one else LINE_WIDTH,
                    label=text,
                )
                handles += line if one else []
        if "coupling_iterations" in data:
            axes[1].step(
                time, data["coupling_iterations"], where="post", color=colour, linewidth=LINE_WIDTH
            )
        axes[2].plot(time, data["ratio"], color=colour, linewidth=LINE_WIDTH)
        sides = [side for side in BOX_SIDES if np.isfinite(data[side]).any()]
        if one:
            for side in sides:
                handles += axes[3].plot(
                    time,
                    data[side] / speed,
                    linewidth=LINE_WIDTH,
                    label=BOX_SIDE_NAMES[side],
                    **BOX_SIDE_STYLES[side],
                )
        else:
            largest = np.nanmax(np.vstack([data[side] for side in sides]), axis=0)
            handles += axes[3].plot(
                time, largest / speed, color=colour, linewidth=LINE_WIDTH, label=name
            )
        axes[3].plot(
            time,
            data["maximum"] / speed,
            color=COLORS["gray"] if one else colour,
            linewidth=LINE_WIDTH / 2,
        )
    handles += [
        *(
            []
            if one
            else [
                Line2D(
                    [],
                    [],
                    color=COLORS["text"],
                    linestyle="--",
                    linewidth=LINE_WIDTH,
                    label="gradient residual",
                )
            ]
        ),
        Line2D(
            [],
            [],
            color=COLORS["gray"] if one else COLORS["text"],
            linewidth=LINE_WIDTH / 2,
            label="maximum",
        ),
    ]
    tolerance = configuration.get("normal_velocity_tolerance")
    if tolerance:
        axes[0].axhline(tolerance, color=COLORS["text"], linestyle=":", linewidth=LINE_WIDTH)
    log_axis(axes[0])
    axes[0].set_ylabel("residual")
    axes[1].set_ylabel("iterations")
    limit = configuration.get("max_coupling_iterations")
    axes[1].set_ylim(0.5, (limit or np.nanmax(axes[1].get_ylim())) + 0.5)
    bounds = configuration.get("wall_circulation_ratio_bounds")
    if bounds:
        axes[2].axhspan(*bounds, color=COLORS["background_light"], alpha=0.4, linewidth=0)
    axes[2].axhline(1.0, color=COLORS["black"], linewidth=LINE_WIDTH / 2)
    ratio = np.concatenate([data["ratio"] for data in domains.values()])
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size:
        # The first intervals divide two small totals; the scale follows the 1st-99th percentiles
        low, high = np.percentile(ratio, (1, 99))
        axes[2].set_ylim(min(0.95, low - 0.01), max(1.05, high + 0.01))
    axes[2].set_ylabel("near-wall ratio")
    log_axis(axes[3])
    axes[3].set_ylabel(r"$|\Delta u|/U_\infty$")
    for axis in axes:
        shade(axis, window, time_scale)
    time_axis(axes[-1], 0.0, max(data["time"][-1] for data in domains.values()) * time_scale)
    axes[-1].set_xlabel(time_label)
    top_legend(figure, handles, ncol=min(len(handles), columns))
    save(figure, path)
    return None


# Published values


def read_published(path: Path) -> list[dict]:
    """Rows of a case's published_values.csv, each with ``conditions`` parsed into numbers.

    The conditions start with ``name = value`` (or ``name ≈ value``) pairs separated by
    semicolons; a value ``a–b`` is a range. ``row["at"][name]`` holds the number, or the
    ``(low, high)`` pair of a range.
    """
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    pair = re.compile(r"^\s*([^=≈;]+?)\s*[=≈]\s*([-+\d.]+)(?:\s*[–-]\s*([-+\d.]+))?\s*$")
    for row in rows:
        row["value"] = float(row["value"])
        row["uncertainty"] = float(row["uncertainty"]) if row["uncertainty"] else None
        row["at"] = {}
        for part in row["conditions"].split(";"):
            match = pair.match(part)
            if match:
                name, low, high = match.groups()
                row["at"][name] = float(low) if high is None else (float(low), float(high))
    return rows


def published(rows, quantity, conditions=None, source=None):
    """Rows of one quantity, from one source if given, whose conditions hold the given numbers,
    for example ``{"L/D": 8.0}``."""
    return [
        row
        for row in rows
        if row["quantity"] == quantity
        and (source is None or row["source"] == source)
        and all(row["at"].get(name) == number for name, number in (conditions or {}).items())
    ]


def position(row, name):
    """The condition ``name`` of a row as a position and half-width: a range plots at its
    midpoint with a horizontal bar over it."""
    entry = row["at"][name]
    if isinstance(entry, tuple):
        return 0.5 * (entry[0] + entry[1]), 0.5 * (entry[1] - entry[0])
    return entry, 0.0


def source_label(row) -> str:
    """The source of a published value for a legend: a re-plotted value names both papers."""
    return plain(row["source"].replace(", re-plotted by ", " via "))


def published_marker(axis, x, row, style, label, scale=1.0, xerr=0.0):
    """One published value with its uncertainty as an error bar when the source gives one."""
    error = row["uncertainty"]
    axis.errorbar(
        x,
        row["value"] * scale,
        yerr=None if error is None else error * scale,
        xerr=xerr or None,
        linestyle="none",
        capsize=2.0,
        elinewidth=LINE_WIDTH / 2,
        label=label,
        **style,
    )


def our_marker(axis, x, entry, side, label=None, **style):
    """A value of ours, ``(value, standard error)``, with the standard error from the cycle
    scatter as an error bar; nothing when the value is missing. ``style`` changes the marker
    of the side."""
    if entry is None:
        return
    value, error = entry
    axis.errorbar(
        x,
        value,
        yerr=error if np.isfinite(error) else None,
        linestyle="none",
        capsize=2.0,
        elinewidth=LINE_WIDTH / 2,
        label=label,
        **{**SIDE_MARKERS[side], **style},
    )


def run_parser(
    doc: str,
    case_dir: Path,
    run_help: str | None,
    default_run: str | None,
    comparison_help="case folder of the comparison run (default: --case-dir)",
):
    """Command line of a case's plot script: the run (none without ``run_help``) and the folders
    it reads and writes."""
    parser = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    if run_help:
        parser.add_argument("--run", default=default_run, help=run_help)
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=case_dir,
        help="case folder of the coupled run (default: this case)",
    )
    parser.add_argument("--comparison-dir", type=Path, help=comparison_help)
    parser.add_argument(
        "--analysis",
        type=Path,
        help="analysis folder of the run (default: <case-dir>/analysis/<name>)",
    )
    parser.add_argument(
        "--figures",
        type=Path,
        help="output folder (default: figures/ of this case, figures/<run>/ for a named run)",
    )
    return parser


def report(name: str, reason: str | None):
    """Say why a figure was not drawn."""
    if reason:
        print(f"{name}: waits, {reason}")
